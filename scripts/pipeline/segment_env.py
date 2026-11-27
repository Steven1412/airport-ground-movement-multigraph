#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第2步:单架 + 时间窗口 的 RL 环境(严格版,RL 替代 NAMOA* 的搜索)
=================================================================================
一架飞机顺序建路径:在每个决策点(转弯点/节点),从 参考实现的段构造拿可选的下一批 segment,
选 (哪条 segment + 该段速度剖面) → 用 calculateEdgeTimes 算 (时间,油耗)+每边时序+时间窗口可行性 →
选中后按 edgeTimes 预留时间窗口(adjustTimeWindows)→ 下一架看到更新后的窗 → 构造上零冲突。

RL 只需在"时间窗口可行"的候选里挑省时省油的 (段,剖面);冲突不用学、天生没有。

依赖 segment_model.SegmentModel(段构造 + segment_cost + 时间窗口图 G)。
在远程项目根目录跑:  python3 scripts/pipeline/segment_env.py
"""
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from segment_model import SegmentModel

R_DONE = 50.0        # 到达奖励
K_PROGRESS = 0.2     # 进度奖励系数(每朝终点靠近1m): 密集导航信号, 让策略没到终点也能学着朝终点走


def adjustTimeWindows(timeWindows, edgeTime):
    """照搬 union_step5/rolling_horizon_complete 的版本(正确处理部分重叠):
    从空闲窗列表里挖掉被占的 edgeTime 区间。"""
    newTimeWindows = []
    for tw in timeWindows:
        tw_start, tw_end = tw[0], tw[1]
        e_start, e_end = edgeTime[0], edgeTime[1]
        if tw_end < e_start or tw_start > e_end:
            newTimeWindows.append([tw_start, tw_end])
        else:
            if tw_start < e_start:
                newTimeWindows.append([tw_start, e_start])
            if tw_end > e_end:
                newTimeWindows.append([e_end, tw_end])
    return newTimeWindows if newTimeWindows else [[0.0, 0.0]]


class SegmentEnv:
    undo_log = None      # (可选, 默认 None = 行为逐位不变)给增量评估用: commit 前把被改的边的旧时间窗记下来

    def __init__(self, sm, preference=(0.5, 0.5, 0), max_segments=60, multiCosts=None,
                 strict_turn=False, hold_at_dest=True):
        self.sm = sm
        self.pref = tuple(preference)
        self.max_segments = max_segments
        self.mc = multiCosts        # None=按机型用满dbase(10/20, 忠实参考实现); 传2则每段只2剖面(和NAMOA* mc2干净对比)
        # strict_turn: 是否严格实现 参考实现的第4种段类型 'turn'(默认 False = 保留旧行为, 所有历史结果可复现)。
        #   参考实现(mo_astar kqpptw 分支)的判定优先级是: breakaway -> turn -> hold -> straight, 其中
        #   turn = 【从前驱节点拐进来 >=30deg 的单边段】, dbEntry=[0]*10(不查dbase), 恒速 5.14 m/s。
        #   我们原来的 _kind 永远不返回 'turn'(源码注释自己写了"留作细化"), 于是把这些段当成 straight/hold
        #   去查 dbase -> 段成本和 NAMOA* 系统性不一致。开这个开关就和 NAMOA* 对齐。
        self.strict_turn = strict_turn
        # hold_at_dest: 末段是否用 'hold'(减速到0)。默认 True = 保留旧行为。
        #   但我们对照的这版 NAMOA* 里, mo_astar 的 forced_successor 分支让【末段走 straight(末速5.14)】,
        #   hold 分支实际上到不了 -> 我们每架的最后一段比 NAMOA* 多算 40~54% 时间。
        #   要和跑出来的 NAMOA* 数字严格对齐, 就把它设成 False。
        self.hold_at_dest = hold_at_dest

    # ---------- 生命周期 ----------
    def reset(self, aircraft):
        """aircraft: dict {id, start, end, weight_class('medium'/'heavy'), type('departure'/'arrival'), start_time}。
        时间窗口来自 sm.G(其他已排飞机预留后的状态);本架不改 G, 到终点后 commit() 才预留。"""
        self.ac = aircraft
        self.cur = str(aircraft['start'])
        self.dest = str(aircraft['end'])
        self.pred = None
        self.wc = aircraft.get('weight_class', 'medium')
        self.time = float(aircraft['start_time'])
        self.total_time = 0.0
        self.total_fuel = 0.0
        self.route = [self.cur]
        self.path_reservations = []   # [(u, v, [t进, t出]), ...] 到终点后 commit
        self.done = False
        self.failed = False
        self.n_seg = 0
        return self._obs()

    def _kind(self, seg, seg_end, turns30=()):
        """段类型, 判定顺序严格照 参考实现(mo_astar): breakaway -> turn -> hold -> straight。"""
        if self.pred is None and self.ac.get('type') == 'departure' and len(self.route) == 1:
            return 'breakaway'
        if self.strict_turn and len(seg) == 1 and seg[0][0] in turns30:
            return 'turn'                 # 拐进来 >=30deg 的单边段: 恒速5.14, 不查dbase
        if seg_end == self.dest:
            return 'hold' if self.hold_at_dest else 'straight'
        return 'straight'

    def candidates(self):
        """当前决策点的所有【时间窗口可行】候选: (segment, 剖面) + 成本 + 到终点启发。"""
        cands = []
        for e in self.sm.node_edges.get(self.cur, []):
            other = e[2] if e[1] == self.cur else e[1]
            if other == self.pred:          # 不能立即掉头 (n_x != n_s)
                continue
            directed = [e[0], self.cur, other] + list(e[3:])
            try:
                if self.strict_turn:
                    segs, turns30 = self.sm.expand(directed, pred_node=self.pred,
                                                   end_node=self.dest, return_turns=True)
                else:
                    segs, turns30 = self.sm.expand(directed, pred_node=self.pred, end_node=self.dest), ()
            except Exception:
                continue
            for seg in segs:
                if not seg:
                    continue
                seg_end = seg[-1][2]
                kind = self._kind(seg, seg_end, turns30)
                try:
                    r = self.sm.segment_cost(seg, self.wc, self.time, kind, self.pref, multiCosts=self.mc)
                except Exception:
                    continue
                n = len(r['objSeg'])
                for i in range(n):
                    if not r['validSols'][i]:
                        continue
                    obj = r['objSeg'][i]
                    et = {eid: r['edgeTimes'][eid][i] for eid in r['edgeTimes']
                          if len(r['edgeTimes'][eid]) > i}
                    # 显式时间窗口校验(不依赖 validSols): 每条边的[t进,t出]必须整段落在某个空闲窗内
                    ok = True
                    for ee in seg:
                        eid2 = ee[0]
                        if eid2 in et and self.sm.G.has_edge(ee[1], ee[2]):
                            t_en, t_ex = et[eid2][0], et[eid2][1]
                            tw = self.sm.G[ee[1]][ee[2]]['tw']
                            if not any(a <= t_en and t_ex <= b for (a, b) in tw):
                                ok = False
                                break
                    if not ok:
                        continue
                    cands.append({
                        'seg': seg, 'prof': i, 'time': float(obj[0]), 'fuel': float(obj[1]),
                        'end': seg_end, 'kind': kind, 'edgeTimes': et,
                        'heur': self.sm.sp_dist(seg_end, self.dest),
                    })
        return cands

    def hold_to_next_free(self):
        """所有下一段都被占 → 跳到最早某条相邻边空闲窗开始时刻(hold 等待, 计入延误)。返回是否推进了时间。"""
        best = None
        for e in self.sm.node_edges.get(self.cur, []):
            other = e[2] if e[1] == self.cur else e[1]
            if other == self.pred or not self.sm.G.has_edge(e[1], e[2]):
                continue
            for (a, b) in self.sm.G[e[1]][e[2]]['tw']:
                if a > self.time and (best is None or a < best):
                    best = a
        if best is None:
            return False
        self.total_time += best - self.time    # hold 延误计入滑行时间
        self.time = best
        return True

    def step(self, cand):
        """执行一个候选: 前进到段末、累计成本、累计时间窗口预留、判是否到终点。返回 (reward, done)。"""
        dist_before = self.sm.sp_dist(self.cur, self.dest)     # 进度奖励用
        self.total_time += cand['time']
        self.total_fuel += cand['fuel']
        self.time += cand['time']
        for e in cand['seg']:
            eid = e[0]
            if eid in cand['edgeTimes']:
                t0, t1 = cand['edgeTimes'][eid][0], cand['edgeTimes'][eid][1]
                self.path_reservations.append((e[1], e[2], [t0, t1]))
        self.route += [s[2] for s in cand['seg']]
        self.pred = cand['seg'][-1][1]
        self.cur = cand['end']
        self.n_seg += 1
        pt, pf = self.pref[0], self.pref[1]
        progress = dist_before - cand['heur']                  # 朝终点靠近的最短路距离(m), 正=在前进
        reward = -(cand['time'] * pt + cand['fuel'] * pf) + K_PROGRESS * progress
        if self.cur == self.dest:
            self.done = True
            reward += R_DONE
        elif self.n_seg >= self.max_segments:
            self.done = True
            self.failed = True
        return reward, self.done

    def commit(self):
        """到终点后, 把本架路径占用的边时段预留进 sm.G(给后续飞机 → 零冲突)。
        对齐 参考实现 NAMOA*: 除路径边外, 还按同一时段预留每条边的 ≤60m 冲突边(不封锁自己路径上的边)。"""
        own_eids = set()
        for (u, v, _itv) in self.path_reservations:
            if self.sm.G.has_edge(u, v):
                own_eids.add(self.sm.G[u][v].get('eid'))
        for (u, v, interval) in self.path_reservations:
            if self.sm.G.has_edge(u, v):
                if self.undo_log is not None:
                    self.undo_log.append((u, v, self.sm.G[u][v]['tw']))   # 存引用即可:
                    #   adjustTimeWindows 每次返回新列表, 从不原地改 -> 旧列表对象永远有效
                self.sm.G[u][v]['tw'] = adjustTimeWindows(self.sm.G[u][v]['tw'], interval)
                eid = self.sm.G[u][v].get('eid')
                for eid2 in self.sm.conf60.get(eid, ()):        # ≤60m 冲突边也预留(忠实参考实现)
                    if eid2 in own_eids:
                        continue                                 # 不封锁自己路径上的边(和参考实现一致)
                    e2 = self.sm.xedges.get(eid2)
                    if e2 and self.sm.G.has_edge(e2[1], e2[2]):
                        if self.undo_log is not None:
                            self.undo_log.append((e2[1], e2[2], self.sm.G[e2[1]][e2[2]]['tw']))
                        self.sm.G[e2[1]][e2[2]]['tw'] = adjustTimeWindows(self.sm.G[e2[1]][e2[2]]['tw'], interval)

    def _obs(self):
        return {'cur': self.cur, 'dest': self.dest, 'time': self.time,
                'dist_to_dest': self.sm.sp_dist(self.cur, self.dest)}


# ------------------- 贪心自检: 单架能否顺序建出到终点的路径 -------------------
if __name__ == '__main__':
    import networkx as nx
    print('=== 第2步自检: 单架时间窗口环境(贪心导航) ===')
    sm = SegmentModel()
    env = SegmentEnv(sm, preference=(0.5, 0.5, 0))

    # 选一对连通、相距较远的起终点做测试
    nodes = [n for n in sm.G.nodes()]
    start, dest = None, None
    for s in nodes[:200]:
        for d in nodes[::-1][:200]:
            if s != d and sm.sp_dist(s, d) not in (0.0, float('inf')) and sm.sp_dist(s, d) > 500:
                start, dest = s, d
                break
        if start:
            break
    if not start:
        print('没找到合适的起终点对'); sys.exit()
    print(f'测试机: {start} -> {dest}, 最短路距离 {sm.sp_dist(start, dest):.0f}m')

    env.reset({'id': 'T1', 'start': start, 'end': dest,
               'weight_class': 'medium', 'type': 'departure', 'start_time': 0.0})
    steps = 0
    visited = {start}
    while not env.done and steps < 80:
        cands = env.candidates()
        if not cands:
            print(f'  第{steps}步: 无可行候选, 卡住'); break
        # 验证导航用的贪心: 最优先"朝终点"(段末到终点最短路最小), 且避免重访节点防绕圈;
        # 剖面固定用最快(0)。RL 第3步会替代这个"选哪条段+哪个剖面"的决策。
        avail = [c for c in cands if c['end'] not in visited] or cands
        best = min(avail, key=lambda c: c['heur'])
        visited.add(best['end'])
        r, done = env.step(best)
        steps += 1
        print(f'  第{steps}步: 走段{[e[0] for e in best["seg"]]} 剖面{best["prof"]} '
              f'->{best["end"]}(离终点{best["heur"]:.0f}m)  段时{best["time"]:.1f}s 段油{best["fuel"]:.2f}kg  '
              f'累计 {env.total_time:.0f}s/{env.total_fuel:.1f}kg  到终点?{done}')

    print(f'\n结果: 到达={env.done and not env.failed}, 段数={env.n_seg}, '
          f'总时间={env.total_time:.0f}s, 总油耗={env.total_fuel:.1f}kg, 路径节点数={len(env.route)}')
    if env.done and not env.failed:
        env.commit()
        occupied = sum(1 for u, v in sm.G.edges() if sm.G[u][v]['tw'] != [[0.0, 1e18]])
        print(f'✓ 单架成功建出路径并预留时间窗口(占用了{occupied}条边的时段) → 下一架会避开这些时段, 构造上零冲突。')
        print('  → 第3步: 把"贪心选候选"换成 RL 策略(GAT/GCN actor-critic)学着选(段,剖面)。')
    else:
        print('⚠️ 没到终点 —— 可能导航/终点判定要调, 把上面每步输出发我。')
