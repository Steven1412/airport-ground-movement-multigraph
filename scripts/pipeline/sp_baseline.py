#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sp_baseline.py —— 忠实 参考实现 2020 (Transp. Res. C 119:102734) 的 Shortest-Path 基线
=================================================================================
参考实现 4.2 节 SP 的真实定义(2026-08-31 逐字核对原文, 见 [[literature-directory]]):
  ① 选路: Dijkstra 找【最短物理距离】路线, 搜索时【不管时间窗口】
     ("A shortest route in terms of physical distance is found ... without considering time windows.")
  ② 算成本: 路线定了以后, 把这条固定路线切成段, 每段【套真实速度剖面(4相位, 初速0 breakaway 会加速)】,
     再按【偏好权重 w^p 选一条剖面】(Line 14, 和 AMOA*/顺序 同一权重)
     ("Once the route is found, multi-objective speed profiles are applied to this route.")
  ③ 时间窗口【事后】才考虑(丢掉不满足的剖面 / 预留)。

★关键澄清: 原文【没有"最快剖面"这个术语】。恒速 10/5.14 只是 QPPTW【选路】用的启发,
  SP 连恒速都不用(按距离选路); 最终时间/油【永远是套真实剖面算的】 → 不存在"恒速又快又省油"的免费午餐。
  原文实测(飞机61, Fig7a/8): SP 的最短距离路拐弯多→加速多→比 AMOA* 又慢(448>409s)又费油(109>95kg)。

本模块两版 SP(切段/算成本完全相同, 只差"避不避冲突"):
  - run_sp_reserve (变体A, 忠实参考实现): 顺序 FCFS + 时间窗口预留 → 边重叠冲突(和顺序-RL同口径, ≈0)
  - run_sp_naive   (变体B, 朴素基线):  同步跑, 不预留不避让 → 70m 冲突(和MARL同口径), 暴露原始冲突
两版都用【和另两方相同的权重】选剖面(公平)。

切段判据 = 参考实现 expandSegments 的 30° 偏离角(landmarks_kqpptw.py:156), 对固定路线用同一几何判据, 忠实不走样。
"""
import math
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx


# ------------------------------------------------------------------ 几何: 选路 + 切段
def sp_route(sm, start, dest):
    """Dijkstra 最短【物理距离】路线(按边长, 不管时间窗口) → 节点链。忠实 参考实现 SP 选路。"""
    return nx.shortest_path(sm.G, str(start), str(dest), weight='length')


def _deflection_deg(sm, a, b, c):
    """在节点 b 处的偏离角(度), 完全照搬 参考实现 expandSegments 的 angle():
    = 180 - (a-b-c 的内角)。直行(共线)≈0°; 直角转弯≈90°。<30° 合并, >=30° 转弯。"""
    (x1, y1), (x2, y2), (x3, y3) = sm.node_xy(a), sm.node_xy(b), sm.node_xy(c)
    l12 = math.hypot(x1 - x2, y1 - y2)
    l23 = math.hypot(x2 - x3, y2 - y3)
    l13 = math.hypot(x1 - x3, y1 - y3)
    if l12 < 1e-9 or l23 < 1e-9:
        return 0.0
    term = (l13 * l13 - l12 * l12 - l23 * l23) / (-2.0 * l12 * l23)
    term = max(-1.0, min(1.0, term))
    return math.degrees(math.pi - math.acos(term))


def route_to_segments(sm, path):
    """把固定节点链按 参考实现 30° 偏离角规则切成段。返回段的节点链列表 [[n0..nk], [nk..], ...]。"""
    if len(path) < 2:
        return []
    segs = []
    chain = [path[0], path[1]]
    for i in range(1, len(path) - 1):
        if _deflection_deg(sm, path[i - 1], path[i], path[i + 1]) < 30.0:
            chain.append(path[i + 1])            # 直行继续, 并入同段
        else:
            segs.append(chain)                    # path[i] 处转弯, 断段
            chain = [path[i], path[i + 1]]
    segs.append(chain)
    return segs


def chain_to_edges(sm, chain):
    """节点链 -> 原始边元组列表(供 seg_length/几何/segment_cost 用)。"""
    edges = []
    for u, v in zip(chain[:-1], chain[1:]):
        eid = sm.G[u][v]['eid']
        edges.append(sm.xedges[eid])
    return edges


def _seg_kind(si, chain, dest, ac_type, strict_turn=False, hold_at_dest=True):
    """段类型(和 env._kind 同顺序、同两个开关): breakaway -> turn -> hold -> straight。
    strict_turn: route_to_segments 是按 >=30deg 断段的, 所以 si>0 的【单边段】就是拐进来 >=30deg 的段
                 = 参考实现的 turn(恒速5.14, 不查dbase)。默认 False = 保留旧行为。
    hold_at_dest: 末段用 hold(减速到0) 还是 straight。默认 True = 保留旧行为;
                 设 False 才和我们跑出来的那版 NAMOA*(forced_successor 分支)对齐。"""
    if si == 0 and ac_type == 'departure':
        return 'breakaway'
    if strict_turn and si > 0 and len(chain) == 2:
        return 'turn'
    if chain[-1] == dest:
        return 'hold' if hold_at_dest else 'straight'
    return 'straight'


_DBTYPE = {'breakaway': 'breakaway', 'hold': 'hold', 'turn': 'turn'}


def _pick_profile(sm, L, wc, dbtype, pref):
    """套真实剖面 + 按权重 pref=(pt,pf) 选一条 → (剖面下标, 时间, 油)。忠实 参考实现 Line 14。"""
    opts = sm.sp.options(L, wc, dbtype)
    pt, pf = pref[0], pref[1]
    i = min(range(len(opts)), key=lambda k: pt * opts[k][0] + pf * opts[k][1])
    return i, float(opts[i][0]), float(opts[i][1])


def route_cost(sm, path, wc, ac_type, pref):
    """理想无阻(不算预留延误)下这条最短距离路线的 (时间, 油) —— 参考值。"""
    segs = route_to_segments(sm, path)
    taxi = fuel = 0.0
    for si, chain in enumerate(segs):
        edges = chain_to_edges(sm, chain)
        L = sm.seg_length(edges)
        kind = _seg_kind(si, chain, path[-1], ac_type)
        _, t, f = _pick_profile(sm, L, wc, _DBTYPE.get(kind, 'straight'), pref)
        taxi += t
        fuel += f
    return taxi, fuel, segs


def _conflicts_by_overlap(all_res):
    """不同飞机同边时段重叠计数(和 segment_rolling.roll_batch 完全一致的冲突口径)。"""
    from collections import defaultdict
    by_edge = defaultdict(list)
    for k, ta, tb, aid in all_res:
        by_edge[k].append((ta, tb, aid))
    conf = 0
    for k, ivs in by_edge.items():
        ivs.sort()
        for a in range(len(ivs)):
            for b in range(a + 1, len(ivs)):
                if ivs[b][0] >= ivs[a][1]:
                    break
                if ivs[a][2] != ivs[b][2] and ivs[b][0] < ivs[a][1] and ivs[a][0] < ivs[b][1]:
                    conf += 1
    return conf


# ------------------------------------------------------------------ 变体B: 朴素 SP(同步, 不避让, 70m冲突)
def run_sp_naive(env, sm, window, pref=(0.5, 0.5), max_steps=3000):
    """朴素 SP(用户早先诉求, 非参考实现原版): 每架沿【最短距离固定路线】用同权重剖面, 同步跑,
    不预留不避让 → 在 SegMarlEnv 里用 70m 邻近检测暴露原始冲突(和 MARL 同口径, 凸显协调价值)。"""
    env.reset(window)
    plan = {}
    for ag in env.agents:
        try:
            path = sp_route(sm, ag.cur, ag.dest)
        except Exception:
            path = []
        plan[ag.id] = {'segs': route_to_segments(sm, path) if path else [], 'i': 0}
    steps = 0
    while not env.all_done() and steps < max_steps:
        for aid in env.decision_agents():
            ag = env.agent_by_id[aid]
            info = plan[aid]
            if info['i'] >= len(info['segs']):
                env.apply_choice(aid, None)            # 路线走完还没到(异常) → 卡死
                continue
            si = info['i']
            chain = info['segs'][si]
            info['i'] += 1
            edges = chain_to_edges(sm, chain)
            L = sm.seg_length(edges)
            kind = _seg_kind(si, chain, ag.dest, ag.ac_type)
            prof, t, f = _pick_profile(sm, L, ag.wc, _DBTYPE.get(kind, 'straight'), pref)
            env.apply_choice(aid, {'seg': edges, 'prof': prof, 'kind': kind, 'end': chain[-1],
                                   'time': t, 'fuel': f, 'length': L, 'heur': 0.0})
        env.step()
        steps += 1
    arr = [ag for ag in env.agents if ag.status == 'done']
    return {'arrived': len(arr), 'total': len(env.agents),
            'stuck': sum(1 for ag in env.agents if ag.status == 'stuck'),
            'taxi': sum(ag.taxi_time for ag in arr),
            'fuel': sum(ag.fuel for ag in arr),
            'conflicts': sum(ag.conflicts for ag in env.agents) // 2}


# ------------------------------------------------------------------ 变体A: 忠实 参考实现 SP(顺序+预留, 边重叠冲突)
def _follow_reserve(senv, sm, segs, dest, ac_type, pref, max_holds=60, max_hold_time=None,
                    strict_turn=False, hold_at_dest=True):
    """让 SegmentEnv 沿固定最短距离路线逐段走, 每段按权重选【时间窗口可行】剖面; 全不可行则 hold 等空闲窗
    (忠实 参考实现 Algorithm1 的 hold/postpone)。到终点 senv.done。"""
    holds = 0
    hold_acc = 0.0          # 累计途中等待(秒)
    for si, chain in enumerate(segs):
        edges = chain_to_edges(sm, chain)
        seg_end = chain[-1]
        kind = _seg_kind(si, chain, dest, ac_type, strict_turn, hold_at_dest)
        while True:
            try:
                r = sm.segment_cost(edges, senv.wc, senv.time, kind, senv.pref, multiCosts=senv.mc)
            except Exception:
                r = None
            cand = None
            if r is not None:
                pt, pf = senv.pref[0], senv.pref[1]
                feas = []
                for i in range(len(r['objSeg'])):
                    if not r['validSols'][i]:
                        continue
                    et = {eid: r['edgeTimes'][eid][i] for eid in r['edgeTimes'] if len(r['edgeTimes'][eid]) > i}
                    ok = True
                    for ee in edges:
                        eid2 = ee[0]
                        if eid2 in et and sm.G.has_edge(ee[1], ee[2]):
                            t_en, t_ex = et[eid2][0], et[eid2][1]
                            if not any(a <= t_en and t_ex <= b for (a, b) in sm.G[ee[1]][ee[2]]['tw']):
                                ok = False
                                break
                    if ok:
                        feas.append((i, et, r['objSeg'][i]))
                if feas:
                    i, et, obj = min(feas, key=lambda z: pt * z[2][0] + pf * z[2][1])
                    cand = {'seg': edges, 'prof': i, 'time': float(obj[0]), 'fuel': float(obj[1]),
                            'end': seg_end, 'kind': kind, 'edgeTimes': et,
                            'heur': sm.sp_dist(seg_end, dest)}
            if cand is not None:
                senv.step(cand)
                break
            if holds < max_holds:                                # 全被占 → 等最早空闲窗
                _t0 = senv.time
                if senv.hold_to_next_free():
                    hold_acc += senv.time - _t0
                    # ★可选: 途中等待封顶(max_hold_time=None 时=原行为, 无上限)。
                    #   超上限判失败 → 由上层触发"推迟起飞重排"(更贴 参考实现的 postpone)
                    if max_hold_time is not None and hold_acc > max_hold_time:
                        senv.done = True
                        senv.failed = True
                        return False
                    holds += 1
                    continue
            senv.done = True
            senv.failed = True
            return False
    return senv.done and not senv.failed


def run_sp_reserve(sm, window, pref=(0.5, 0.5), multiCosts=None, max_postpone=10, plan_order=None, max_hold_time=None,
                   strict_turn=False, hold_at_dest=True):
    """忠实 参考实现 SP: 按 FCFS(start_time) 顺序, 每架沿最短距离路线 + 同权重剖面 + 时间窗口预留。
    冲突用边重叠口径(和顺序-RL 一致, 构造上≈0)。
    ★出发时刻推迟重排(照抄 参考实现 scheduling.py:829-839): 排不进→start_time+60s重排, 最多 max_postpone 次。"""
    from segment_env import SegmentEnv
    senv = SegmentEnv(sm, preference=(pref[0], pref[1], 0), multiCosts=multiCosts,
                      strict_turn=strict_turn, hold_at_dest=hold_at_dest)
    sm.reset_time_windows()
    # plan_order: 显式指定【规划/插入顺序】(排序层实验用); None=默认FCFS按起飞时刻
    order = list(plan_order) if plan_order is not None else sorted(window, key=lambda a: float(a.get('start_time', 0.0)))
    arrived = 0
    taxi = fuel = 0.0
    all_res = []
    postponed = 0
    for ac in order:
        try:
            path = sp_route(sm, str(ac['start']), str(ac['end']))
        except Exception:
            continue
        segs = route_to_segments(sm, path)
        if not segs:
            continue
        ac_type = ac.get('type', 'departure')
        base_t = float(ac.get('start_time', 0.0))
        ok = False
        for ext in range(0, max_postpone + 1):        # ext=0原始, 1..max=推迟60..600s(参考实现兜底)
            ac_try = dict(ac); ac_try['start_time'] = base_t + ext * 60.0
            senv.reset(ac_try)
            if _follow_reserve(senv, sm, segs, senv.dest, ac_type, pref, max_hold_time=max_hold_time,
                               strict_turn=strict_turn, hold_at_dest=hold_at_dest):
                ok = True
                if ext > 0:
                    postponed += 1
                break
        if ok:
            arrived += 1
            taxi += senv.total_time
            fuel += senv.total_fuel
            for (u, v, itv) in senv.path_reservations:
                all_res.append((frozenset((u, v)), itv[0], itv[1], ac['id']))
            senv.commit()
    return {'arrived': arrived, 'total': len(window), 'stuck': len(window) - arrived,
            'taxi': taxi, 'fuel': fuel, 'conflicts': _conflicts_by_overlap(all_res), 'postponed': postponed}


# ------------------------------------------------------------------ 本地自检
if __name__ == '__main__':
    from segment_model import SegmentModel
    from seg_marl_env import SegMarlEnv
    print('=== sp_baseline 自检: 最短距离选路 + 30°切段 + 剖面按权重 ===')
    sm = SegmentModel()
    nodes = list(sm.G.nodes())
    # 找几对连通远距起终点
    pairs = []
    for s in nodes[:300]:
        for d in nodes[::-1][:300]:
            if s != d and 500 < sm.sp_dist(s, d) < 4000:
                pairs.append((s, d))
                break
        if len(pairs) >= 6:
            break
    print(f'找到 {len(pairs)} 对起终点。逐对: 最短距离/段数/切段kind/理想(时间,油):')
    for (s, d) in pairs:
        path = sp_route(sm, s, d)
        taxi, fuel, segs = route_cost(sm, path, 'medium', 'departure', (0.5, 0.5))
        kinds = [_seg_kind(i, c, d, 'departure') for i, c in enumerate(segs)]
        print(f'  {s}->{d}: 距离{sm.sp_dist(s,d):6.0f}m  {len(segs)}段 {kinds}  理想 {taxi:6.1f}s / {fuel:6.2f}kg')

    # 小三方样例(变体A vs 变体B)
    win = [{'id': f'AC{i}', 'start': s, 'end': d, 'weight_class': 'medium',
            'type': 'departure', 'start_time': float(i * 15)} for i, (s, d) in enumerate(pairs)]
    env = SegMarlEnv(sm)
    b = run_sp_naive(env, sm, win, pref=(0.5, 0.5))
    a = run_sp_reserve(sm, win, pref=(0.5, 0.5))
    print(f'\n变体B(朴素/70m):   到达{b["arrived"]}/{b["total"]}  时间{b["taxi"]:.0f}s 油{b["fuel"]:.1f}kg  冲突{b["conflicts"]}')
    print(f'变体A(忠实/预留):   到达{a["arrived"]}/{a["total"]}  时间{a["taxi"]:.0f}s 油{a["fuel"]:.1f}kg  冲突{a["conflicts"]}')
    print('预期: A 冲突≈0(预留), B 可能有冲突(不避让); A 时间≥B(hold代价)。')
