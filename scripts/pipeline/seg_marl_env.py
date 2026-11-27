#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
段版 MARL 环境(simultaneous, 真实速度曲线)—— 段版重构 阶段1
=================================================================================
和边版 env.py 的区别(为什么重做):
  - 决策粒度 = 【段(segment)】: 在路口(转弯点/岔口)才决策"下一条段 + 该段速度剖面",
    段内不再逐步重选(半 MDP / options); 而非边版的每 2s 每节点决策。
  - 段内运动 = 参考实现 真实【4 相位速度曲线】(加速 a1→匀速→慢减 a2→快减 a3=0.98),
    位置由 speed_profiles.distance_at_time + segment_model.xy_at_distance 精确还原;
    而非边版的"段内平均速度匀速"简化。
  - 多图: 每段查 dbase 的 10 个速度剖面(时间-油耗权衡), 和 参考实现 / 单智能体同口径(按整段长查)。
  - 冲突: 多架【同步】沿各自曲线走, 每 T 秒内按 11 子步采样 (x,y), <70m 计冲突(论文口径, 软惩罚不冻结)。

时序模型(半 MDP + 溢出结转, 不产生路口停顿):
  每步推进 T 秒。agent 沿当前段走; 段走完(t_on_seg≥seg_time)→ 到路口, 记录溢出时间 overflow=T内多出的,
  标记 needs_decision, 本步余下停在路口(≤T 决策延迟, 位置近似)。下一步控制器给"下一段+剖面",
  apply_choice 时新段 t_on_seg 从 overflow 起算(把延迟那段时间补回运动)→ 总时间自洽, 无多余停顿。

控制器无关: 阶段1 用内置贪心(最短路+最快剖面)本地验证机制(无需 torch);
            阶段2 换成 GAT/GCN 候选打分策略(segment_rl.Policy 那种指针网络)。

本地自检(无需 torch):  python seg_marl_env.py
"""
import math
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import aircraft_params as ap
from segment_model import SegmentModel


def _seg_dyn(kind):
    """段类型 -> (dbase类型, 初速, 末段是否停)。和 segment_model.segment_cost 一致。"""
    if kind == 'breakaway':
        return 'breakaway', 0.0, False
    if kind == 'hold':
        return 'hold', 5.14, True
    if kind == 'turn':
        return 'turn', 5.14, False
    return 'straight', 5.14, False


class SegAgent:
    """一架飞机在段版环境里的状态。"""
    __slots__ = ('id', 'wc', 'start_time', 'dest', 'ac_type', 'status',
                 'cur', 'pred', 'seg', 'seg_end', 'kind', 'profile',
                 'curve', 'geom', 'entry_node', 'seg_time', 't_on_seg', 'seg_len',
                 'seg_fuel', 'carry', 'x', 'y', 'taxi_time', 'fuel', 'dist',
                 'conflicts', 'route', 'needs_decision', 'n_seg', 'holding',
                 'n_s', 'n_f', 'd_f', 's', 'stuck_steps')

    def __init__(self, aid, wc, start_time, start_node, dest, ac_type):
        self.id = aid
        self.wc = wc
        self.start_time = start_time
        self.dest = str(dest)
        self.ac_type = ac_type
        self.status = 'waiting'          # waiting -> active -> done / stuck
        self.cur = str(start_node)       # 当前所在(段起点)节点
        self.pred = None                 # 来时节点(禁掉头)
        self.seg = None                  # 正在走的段(边序列)
        self.seg_end = None              # 该段终点节点
        self.kind = 'straight'
        self.profile = 0
        self.curve = None                # curve_params dict(真实曲线)
        self.geom = None                 # (chain, cum, total)
        self.entry_node = None
        self.seg_time = 0.0
        self.t_on_seg = 0.0
        self.seg_len = 0.0
        self.seg_fuel = 0.0
        self.carry = 0.0                 # 溢出结转(上次到路口时多出的时间)
        self.x = 0.0
        self.y = 0.0
        self.taxi_time = 0.0
        self.fuel = 0.0
        self.dist = 0.0
        self.conflicts = 0
        self.route = [str(start_node)]
        self.needs_decision = False
        self.n_seg = 0
        self.holding = False
        # 边级状态(给边版图观测GAT用): 当前所在有向边 n_s->n_f, 到n_f剩余d_f, 速度s
        self.n_s = str(start_node)
        self.n_f = str(start_node)
        self.d_f = 0.0
        self.s = 0.0
        self.stuck_steps = 0


class SegMarlEnv:
    def __init__(self, sm=None, max_segments=80, verbose=False):
        self.sm = sm if sm is not None else SegmentModel()
        self.max_segments = max_segments
        self.verbose = verbose
        self.N = self.sm.sp.n_profiles()
        # 坐标原点(和边版一致: 所有坐标先平移到原点再×COORD_SCALE缩放, 稳梯度)
        xs = [float(n[1]) for n in self.sm.nodes]
        ys = [float(n[2]) for n in self.sm.nodes]
        self.ox = min(xs) if xs else 0.0
        self.oy = min(ys) if ys else 0.0
        self._dcong_cache = {}
        # ===== 边版图观测(graph_obs.GraphObsBuilder)需要的接口 =====
        self.nodes = {}
        for n in self.sm.nodes:
            self.nodes[n[0]] = {'x': float(n[1]), 'y': float(n[2]),
                                'type': n[6] if len(n) > 6 else ''}
        self.pos = {nid: (d['x'], d['y']) for nid, d in self.nodes.items()}
        self.edges = [{'u': e[1], 'v': e[2]} for e in self.sm.edges]
        self.G = self.sm.G

    def active_agents(self):
        return [ag for ag in self.agents if ag.status == 'active']

    def sp_dist(self, u, v):
        return self.sm.sp_dist(u, v)

    def _set_edge_state(self, ag):
        """把 agent 在段内的位置映射成"当前所在有向边 n_s->n_f + 到n_f剩余 + 速度"(给GAT图观测用)。"""
        if ag.seg is None or ag.curve is None or ag.geom is None:
            ag.n_s = ag.n_f = ag.cur; ag.d_f = 0.0; ag.s = 0.0
            return
        chain, cum, total = ag.geom
        s = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
        k = 0
        while k < len(ag.seg) and cum[k + 1] < s:
            k += 1
        if k >= len(ag.seg):
            k = len(ag.seg) - 1
        ag.n_s = chain[k]; ag.n_f = chain[k + 1]
        ag.d_f = max(cum[k + 1] - s, 0.0)
        ag.s = self.sm.sp.velocity_at_time(ag.curve, ag.t_on_seg)

    def global_state_features(self):
        """CTDE 中心化critic用的全局状态(和边版 global_state_features 同口径, 8维)。每步所有agent共享。"""
        G = getattr(config, 'GLOBAL_FEAT_DIM', 8)
        act = self.active_agents()
        n = len(act)
        if n == 0:
            return [0.0] * G
        SEP2 = 2.0 * config.SEPARATION_MIN
        dists = [self._dist_to_dest(a) for a in act]
        speeds = [a.s for a in act]
        pos = [(a.x, a.y) for a in act]
        near = 0
        for i in range(n):
            for j in range(i + 1, n):
                if math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]) < SEP2:
                    near += 1
        feats = [
            min(n / 42.0, 1.0),                              # 交通负载
            (sum(dists) / n) / 5000.0,                       # 平均剩余距离
            (sum(speeds) / n) / 15.0,                        # 平均速度
            min(near / max(n, 1) / 2.0, 1.0),                # 近距对密度
            min(max(dists) / 5000.0, 1.0),                   # 最远剩余
            min(min(dists) / 5000.0, 1.0),                   # 最近剩余
            min(self.t / 3600.0, 1.0),                       # 时间进度
            min(sum(1 for a in act if a.needs_decision) / max(n, 1), 1.0),  # 决策中占比
        ]
        return feats[:G] + [0.0] * max(0, G - len(feats))

    def edge_len(self, u, v):
        try:
            return float(self.sm.G[u][v]['length'])
        except Exception:
            return 0.0

    def _sp_path(self, start, dest, L=6):
        """start→dest 最短路的前 L+1 个节点(带坐标), 静态→缓存(避免每候选每步重算 shortest_path)。"""
        key = (start, dest)
        cached = self._dcong_cache.get(key)
        if cached is None:
            import networkx as nx
            try:
                path = nx.shortest_path(self.sm.G, start, dest, weight='length')[:L + 1]
            except Exception:
                path = []
            cached = [(n, self.sm.node_xy(n), self.sm.sp_dist(n, dest)) for n in path]
            self._dcong_cache[key] = cached
        return cached

    def downstream_cong(self, start, dest, poss, L=6):
        """HFTR下游前瞻(边版机制): 沿 start→dest 最短路前瞻 L 个节点, 累计下游拥堵(近处权重大)。
        让 agent '看见'选这个方向后下游堵不堵 → 学会绕开拥堵走廊。返回 (拥堵度, 迎面度) 归一。"""
        path = self._sp_path(start, dest, L)
        if not path:
            return (0.0, 0.0)
        cong = 0.0
        onc = 0.0
        R = config.SEPARATION_MIN
        for d, (node, (nx_, ny_), sd_node) in enumerate(path):
            w = 1.0 / (d + 1.0)
            for (oid, ox, oy, od) in poss:
                if abs(ox - nx_) < R and abs(oy - ny_) < R and math.hypot(ox - nx_, oy - ny_) < R:
                    cong += w
                    if od > sd_node:                        # 那架离终点更远=可能朝我这侧来=迎面
                        onc += w
        return (min(cong / 5.0, 1.0), min(onc / 3.0, 1.0))

    # ---------------- 生命周期 ----------------
    def reset(self, window_aircraft, t0=None):
        """window_aircraft: [{id,start,end,weight_class,type,start_time}, ...]。"""
        self.agents = [SegAgent(a['id'], a.get('weight_class', 'medium'),
                                float(a.get('start_time', 0.0)), a['start'], a['end'],
                                a.get('type', 'departure')) for a in window_aircraft]
        self.agent_by_id = {ag.id: ag for ag in self.agents}
        self.t0 = float(min(ag.start_time for ag in self.agents)) if t0 is None and self.agents else (t0 or 0.0)
        self.t = 0.0
        self.step_count = 0
        self._prev_conf = set()
        for ag in self.agents:                       # 初始位置 = 起点坐标
            ag.x, ag.y = self.sm.node_xy(ag.cur)
        return self.decision_agents()

    # ---------------- 候选枚举(复用单智能体的段构造)----------------
    def _kind(self, ag, seg, seg_end):
        if ag.pred is None and ag.ac_type == 'departure' and ag.n_seg == 0:
            return 'breakaway'
        if seg_end == ag.dest:
            return 'hold'
        return 'straight'                            # 单边转弯段的严格 turn 处理留作细化

    def candidates(self, ag, allow_uturn=False):
        """当前决策点(ag.cur, 来自 ag.pred)可选的 (段, 剖面) 候选。
        每个候选: {seg, prof, kind, end, time, fuel, length, heur}。曲线在 apply_choice 时才算(省)。
        allow_uturn=False时禁掉头; 若因此无候选(死胡同)→ 调用方应用 allow_uturn=True 重试逃生。"""
        cands = []
        for e in self.sm.node_edges.get(ag.cur, []):
            other = e[2] if e[1] == ag.cur else e[1]
            if other == ag.pred and not allow_uturn:  # 不能立即掉头(死胡同时 allow_uturn=True 放行)
                continue
            directed = [e[0], ag.cur, other] + list(e[3:])
            try:
                segs = self.sm.expand(directed, pred_node=(None if allow_uturn else ag.pred), end_node=ag.dest)
            except Exception:
                continue
            # 精简: 每个出向只留【最朝终点(段末到终点最短路最小)的那条段】。expand 同向返回一堆重叠变体,
            # 取进度最大的那条 = 原贪心会选的那条 → 保住路由质量, 同时把动作空间从~150砸到 方向数×剖面数。
            best = None; best_h = None
            for seg in segs:
                if not seg:
                    continue
                h = self.sm.sp_dist(seg[-1][2], ag.dest)
                if best is None or h < best_h:
                    best, best_h = seg, h
            if best is None:
                continue
            seg_end = best[-1][2]
            kind = self._kind(ag, best, seg_end)
            dbtype, _iv, _stop = _seg_dyn(kind)
            L = self.sm.seg_length(best)
            opts = self.sm.sp.options(L, ag.wc, dbtype)       # [(时间,油),...] 快→慢
            heur = self.sm.sp_dist(seg_end, ag.dest)
            for i in range(len(opts)):
                cands.append({'seg': best, 'prof': i, 'kind': kind, 'end': seg_end,
                              'time': float(opts[i][0]), 'fuel': float(opts[i][1]),
                              'length': L, 'heur': heur})
        if not cands and not allow_uturn and ag.pred is not None:
            return self.candidates(ag, allow_uturn=True)   # 死胡同 → 允许掉头逃生
        return cands

    def decision_agents(self):
        """本步需要给决策的 agent id 列表: 已出现且(刚生成 / 到路口)需要选下一段的。"""
        out = []
        for ag in self.agents:
            if ag.status == 'waiting' and (self.t0 + self.t) >= ag.start_time:
                ag.status = 'active'
                ag.needs_decision = True
            if ag.status == 'active' and ag.needs_decision:
                out.append(ag.id)
        return out

    def apply_choice(self, aid, cand):
        """给 agent 落实一个候选: 开始走这条段(算真实曲线), t_on_seg 从 carry(溢出)起算。"""
        ag = self.agent_by_id[aid]
        if cand is None:                             # 无候选 → 卡死
            ag.status = 'stuck'; ag.needs_decision = False; return
        if cand.get('hold'):                         # 等待动作: 在路口停一步(冲突避让)
            ag.holding = True
            ag.needs_decision = False
            ag.seg = None
            ag.x, ag.y = self.sm.node_xy(ag.cur)
            return
        seg = cand['seg']
        ag.seg = seg
        ag.seg_end = str(cand['end'])
        ag.kind = cand['kind']
        ag.profile = int(cand['prof'])
        ag.entry_node = ag.cur
        dbtype, iv, stop = _seg_dyn(cand['kind'])
        L = self.sm.seg_length(seg)
        ag.curve = self.sm.sp.curve_params(L, ag.wc, dbtype, ag.profile,
                                           initial_speed=iv, stops_at_end=stop)
        ag.geom = self.sm.segment_geometry(seg, entry_node=ag.entry_node)
        ag.seg_time = max(ag.curve['total_time'], 1e-6)
        ag.seg_len = L
        ag.seg_fuel = float(cand['fuel'])
        ag.t_on_seg = min(ag.carry, ag.seg_time)     # 溢出结转 → 无路口停顿
        ag.carry = 0.0
        ag.needs_decision = False
        ag.n_seg += 1
        # 落实起始位置
        s0 = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
        ag.x, ag.y = self.sm.xy_at_distance(seg, s0, geom=ag.geom)

    # ---------------- 推进一步(T 秒)----------------
    def step(self):
        """所有 active agent 沿各自当前段推进 T 秒(真实曲线, 11 子步采样)。
        返回 rewards:{aid:float}, info。到路口的 agent 置 needs_decision(下一步由控制器给候选)。
        注意: 需先对本步 decision_agents 调 apply_choice, 再调 step。
        油耗: 按【走过距离占段长的比例】× 该段dbase总油耗累加 → 整段走完正好=段油耗(与参考实现一致)。"""
        sub_dt = config.CONFLICT_DT
        SUB = config.CONFLICT_SUBSTEPS
        traj = {}                                    # aid -> [(x,y) × SUB]
        base = {}                                    # aid -> [progress_m, fuel_step, done]
        for ag in self.agents:
            if ag.status != 'active':
                continue
            if ag.holding:                           # 等待动作: 原地停 T 秒, 烧 holding 油, 之后再决策
                hold_fuel = ap.fuel_flow_at_thrust(ag.wc, ap.THRUST_HOLD) * config.T
                ag.taxi_time += config.T
                ag.fuel += hold_fuel
                ag.holding = False
                ag.needs_decision = True
                traj[ag.id] = [(ag.x, ag.y)] * SUB
                base[ag.id] = [0.0, hold_fuel, False]
                continue
            if ag.seg is None:                       # 尚无段(等决策)
                continue
            if ag.needs_decision:                    # 到了路口还没拿到决策: 本步停在路口
                traj[ag.id] = [(ag.x, ag.y)] * SUB
                base[ag.id] = [0.0, 0.0, False]
                continue
            d_before = self._dist_to_dest(ag)
            fuel_before = ag.fuel
            fuel_rate = ag.seg_fuel / max(ag.seg_len, 1e-9)     # kg/m(本段)
            s_prev = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
            pts = []
            for k in range(SUB):
                ag.t_on_seg += sub_dt
                ag.taxi_time += sub_dt
                if ag.t_on_seg >= ag.seg_time:       # 段走完 → 到路口(段终点)
                    ds = max(ag.seg_len - s_prev, 0.0)
                    ag.dist += ds
                    ag.fuel += fuel_rate * ds
                    ag.x, ag.y = self.sm.node_xy(ag.seg_end)
                    chain = ag.geom[0]
                    ag.cur = ag.seg_end
                    ag.pred = chain[-2] if len(chain) >= 2 else ag.entry_node
                    ag.route.append(ag.seg_end)
                    if ag.seg_end == ag.dest:
                        ag.status = 'done'
                    else:
                        ag.carry = ag.t_on_seg - ag.seg_time      # 溢出结转
                        ag.needs_decision = True
                        ag.seg = None
                    pts.append((ag.x, ag.y))
                    while len(pts) < SUB:            # 本步余下停在路口/终点
                        pts.append((ag.x, ag.y))
                    break
                s = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)   # 段内真实曲线位置
                ds = max(s - s_prev, 0.0)
                ag.dist += ds
                ag.fuel += fuel_rate * ds
                s_prev = s
                ag.x, ag.y = self.sm.xy_at_distance(ag.seg, s, geom=ag.geom)
                pts.append((ag.x, ag.y))
            traj[ag.id] = pts
            fuel_step = ag.fuel - fuel_before
            done = ag.status == 'done'
            d_after = 0.0 if done else self._dist_to_dest(ag)
            base[ag.id] = [max(d_before - d_after, 0.0), fuel_step, done]

        # 冲突(论文口径: 70m 欧氏, 只计数+软惩罚, 不冻结)。
        # ★关键: 奖励只罚【新发生的冲突事件】(new_conf), 不罚持续贴近的每一步(cur_pairs)——
        #   半MDP里一个transition跨~20+步, 若每步都罚持续贴近会累成-1000s→策略崩溃。事件制=对齐冲突次数指标。
        cur_pairs = self._conflict_pairs(traj)
        new_conf = cur_pairs - self._prev_conf
        self._prev_conf = cur_pairs
        conf_cnt = {}
        for ai, aj in new_conf:                      # 非对称归责: 只罚离终点更远者(让行者), 且只在事件发生那一刻
            di = self._dist_to_dest(self.agent_by_id[ai])
            dj = self._dist_to_dest(self.agent_by_id[aj])
            yielder = ai if (di, ai) >= (dj, aj) else aj
            conf_cnt[yielder] = conf_cnt.get(yielder, 0) + 1
        for ai, aj in new_conf:
            self.agent_by_id[ai].conflicts += 1
            self.agent_by_id[aj].conflicts += 1

        f_conf = getattr(self, 'f_conflict', config.F_CONFLICT)
        c_prox = getattr(self, 'c_prox', 0.0)
        c_fuel = getattr(self, 'c_fuel', config.C_FUEL)          # 燃油权重(调大→RL学慢档省油=帕累托)
        step_pen = getattr(self, 'step_penalty', config.STEP_PENALTY)   # 时间权重
        prox = self._prox_penalty(traj) if c_prox > 0 else {}
        rewards, reward_comp = {}, {}
        for aid, (prog, fstep, done) in base.items():
            r_prog = config.K_PROGRESS * prog * config.COORD_SCALE
            r_eff = -c_fuel * fstep - step_pen + (config.R_DONE if done else 0.0)
            r_safe = -f_conf * conf_cnt.get(aid, 0) - c_prox * prox.get(aid, 0.0)
            reward_comp[aid] = [r_prog, r_eff, r_safe]
            rewards[aid] = r_prog + r_eff + r_safe

        self.t += config.T
        self.step_count += 1
        for ag in self.agents:                       # 更新边级状态(给下一步GAT图观测读)
            if ag.status == 'active':
                self._set_edge_state(ag)
        info = {'active': sum(1 for a in self.agents if a.status == 'active'),
                'done': sum(1 for a in self.agents if a.status == 'done'),
                'stuck': sum(1 for a in self.agents if a.status == 'stuck'),
                'conflicts_this_step': len(new_conf),
                'would_be_conflicts': len(cur_pairs),
                'reward_comp': reward_comp}
        return rewards, info

    # ---------------- 辅助 ----------------
    def _dist_to_dest(self, ag):
        """到终点的估计距离(m): 本段剩余 + 段末到终点最短路。"""
        if ag.status == 'done':
            return 0.0
        if ag.seg is None or ag.curve is None:
            return self.sm.sp_dist(ag.cur, ag.dest)
        s = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
        remain = max(ag.seg_len - s, 0.0)
        return remain + self.sm.sp_dist(ag.seg_end, ag.dest)

    def _prox_penalty(self, traj):
        """邻近×(该让行) 稠密惩罚(让RL真的学会避让, 而非停在BC): 对"让行者"(附近有更接近终点=更高优先级他机)
        按 有多近 给每步惩罚 → 越近罚越狠。选慢档/等待/绕开能降低它 → 给策略一个稠密的"贴近高优先级就避让"梯度。
        只罚让行者(和冲突归责一致)。返回 {aid: 惩罚(每步均值, 已限幅)}。"""
        aids = list(traj.keys())
        SLOWR = getattr(config, 'SLOWDOWN_RADIUS', 100.0)
        SUB = config.CONFLICT_SUBSTEPS
        dd = {a: self._dist_to_dest(self.agent_by_id[a]) for a in aids}
        pen = {}
        for i, ai in enumerate(aids):
            ta = traj[ai]; p = 0.0
            for aj in aids:
                if aj == ai:
                    continue
                if (dd[aj], aj) < (dd[ai], ai):          # aj 更高优先级(更近终点)
                    tb = traj[aj]
                    for k in range(min(len(ta), len(tb), SUB)):
                        d = math.hypot(ta[k][0] - tb[k][0], ta[k][1] - tb[k][1])
                        if d < SLOWR:
                            p += (1.0 - d / SLOWR)
            pen[ai] = min(p / SUB, 2.0)                   # 每步均值, 限幅防爆
        return pen

    def _conflict_pairs(self, traj):
        """T 内 SUB 个采样点逐点查所有 active 机对间隔<70m。返回冲突机对集合。"""
        aids = list(traj.keys())
        SEP = config.SEPARATION_MIN
        pairs = set()
        for k in range(config.CONFLICT_SUBSTEPS):
            for i in range(len(aids)):
                for j in range(i + 1, len(aids)):
                    ai, aj = aids[i], aids[j]
                    if (ai, aj) in pairs:
                        continue
                    if len(traj[ai]) <= k or len(traj[aj]) <= k:
                        continue
                    (xi, yi), (xj, yj) = traj[ai][k], traj[aj][k]
                    if math.hypot(xi - xj, yi - yj) < SEP:
                        pairs.add((ai, aj))
        return pairs

    def all_done(self):
        return all(ag.status in ('done', 'stuck') for ag in self.agents)

    def active_positions(self):
        return [(ag.id, ag.x, ag.y, self._dist_to_dest(ag))
                for ag in self.agents if ag.status == 'active']

    # ---------------- 反应式安全层(执行端, 规则强制避让, 无需学习)----------------
    def reactive_adjust(self, ag, chosen, cand_list):
        """执行端安全层(边版验证有效的机制): 让行者(离终点更远=低优先级)在路口决策时,
        若附近有更高优先级他机 → <70m 强制等待(HOLD), 70~100m 强制本段用最慢剖面(晚点到冲突点错开)。
        优先级=到终点距离(全序)→ 最高优先级永不让、必前进 → 系统不死锁。用 env.reactive_on 门控。"""
        if not getattr(self, 'reactive_on', False) or chosen is None or chosen.get('hold'):
            return chosen
        HOLDR = getattr(config, 'HOLD_RADIUS', config.SEPARATION_MIN)
        SLOWR = getattr(config, 'SLOWDOWN_RADIUS', 100.0)
        my_d = self._dist_to_dest(ag)
        min_d = 1e18
        for (oid, ox, oy, od) in self.active_positions():
            if oid == ag.id:
                continue
            if (od, oid) < (my_d, ag.id):                # 对方更高优先级(更近终点)
                dd = math.hypot(ag.x - ox, ag.y - oy)
                if dd < min_d:
                    min_d = dd
        if min_d < HOLDR:                                # 太近: 等一步让行
            return {'hold': True, 'kind': 'hold_action', 'end': ag.cur, 'seg': None,
                    'heur': my_d, 'time': config.T, 'prof': 0, 'length': 0.0,
                    'fuel': ap.fuel_flow_at_thrust(ag.wc, ap.THRUST_HOLD) * config.T}
        if min_d < SLOWR:                                # 较近: 本段用最慢剖面, 拉开时间
            same = [c for c in cand_list if c.get('seg') is chosen.get('seg')]
            if same:
                return max(same, key=lambda c: c['prof'])
        return chosen

    # ---------------- 贪心控制器(阶段1验证用, 无需 torch)----------------
    def greedy_choice(self, ag, cand_list, fast=True, pref=None):
        """朝终点(段末最短路最小) + 剖面: pref=(pt,pf) 时按 pt·时间+pf·油 选剖面(和RL同权重);
        否则 fast=最快剖面(prof0) / else 最省油(prof N-1)。"""
        if not cand_list:
            return None
        if pref is not None:
            pt, pf = pref[0], pref[1]
            return min(cand_list, key=lambda c: (c['heur'], pt * c['time'] + pf * c['fuel']))
        prof = 0 if fast else self.N - 1
        pool = [c for c in cand_list if c['prof'] == prof] or cand_list
        return min(pool, key=lambda c: c['heur'])

    def run_greedy(self, window_aircraft, max_steps=4000, fast=True, avoid_revisit=True, pref=None):
        """用贪心控制器把一批飞机跑到底。pref=(pt,pf) 时按权重选剖面(和RL同权重公平对比)。返回统计 dict。"""
        self.reset(window_aircraft)
        visited = {ag.id: {ag.cur} for ag in self.agents}
        steps = 0
        while not self.all_done() and steps < max_steps:
            for aid in self.decision_agents():
                ag = self.agent_by_id[aid]
                cands = self.candidates(ag)
                if avoid_revisit:
                    avail = [c for c in cands if c['end'] not in visited[aid]] or cands
                else:
                    avail = cands
                choice = self.greedy_choice(ag, avail, fast=fast, pref=pref)
                choice = self.reactive_adjust(ag, choice, cands)   # 执行端安全层(reactive_on才生效)
                if choice is not None and not choice.get('hold'):
                    visited[aid].add(choice['end'])
                self.apply_choice(aid, choice)
            self.step()
            steps += 1
        arrived = [ag for ag in self.agents if ag.status == 'done']
        return {
            'steps': steps,
            'arrived': len(arrived), 'total': len(self.agents),
            'stuck': sum(1 for ag in self.agents if ag.status == 'stuck'),
            'taxi_time': sum(ag.taxi_time for ag in arrived),
            'fuel': sum(ag.fuel for ag in arrived),
            'conflicts': sum(ag.conflicts for ag in self.agents) // 2,
            'agents': self.agents,
        }


# ------------------- 本地自检(无需 torch)-------------------
if __name__ == '__main__':
    import time
    from segment_env import SegmentEnv

    print('=== 段版 MARL 环境 阶段1 自检(真实曲线 + 段决策 + 70m冲突, 贪心控制)===')
    sm = SegmentModel()
    env = SegMarlEnv(sm)
    senv = SegmentEnv(sm, preference=(1.0, 0.0, 0))     # 单智能体对拍(纯按时间, 剖面0)

    # ---- 找若干连通起终点对 ----
    nodes = [n for n in sm.G.nodes()]
    pairs = []
    for s in nodes[:400]:
        for d in nodes[::-1][:400]:
            if s != d and 300 < sm.sp_dist(s, d) < 4000:
                pairs.append((s, d)); break
        if len(pairs) >= 8:
            break
    print(f'找到 {len(pairs)} 对连通起终点。')

    # ===== 验证1: 单架 MARL env vs 单智能体 SegmentEnv, 同起终点/同贪心, 时间应接近 =====
    print('\n[验证1] 单架真实曲线运动对拍(MARL env vs 单智能体 SegmentEnv, 均剖面0/贪心朝终点):')
    print(f'  {"起->终":>16} | {"MARL时间":>9} {"MARL油":>8} {"MARL段":>6} | {"单智时间":>9} {"单智油":>8} {"单智段":>6} | 时间差%')
    ok1 = True
    for (s, d) in pairs[:6]:
        ac = {'id': 'A', 'start': s, 'end': d, 'weight_class': 'medium',
              'type': 'departure', 'start_time': 0.0}
        # MARL env 单架
        r = env.run_greedy([ac])
        ag = env.agent_by_id['A']
        # 单智能体 SegmentEnv 同样贪心
        senv.reset(ac); visited = {s}; st = 0
        while not senv.done and st < 200:
            cs = senv.candidates()
            if not cs:
                break
            av = [c for c in cs if c['end'] not in visited and c['prof'] == 0] or [c for c in cs if c['prof'] == 0] or cs
            best = min(av, key=lambda c: c['heur']); visited.add(best['end'])
            senv.step(best); st += 1
        dt = abs(ag.taxi_time - senv.total_time) / max(senv.total_time, 1e-6) * 100 if senv.done else -1
        if senv.done and ag.status == 'done' and dt > 8:
            ok1 = False
        print(f'  {s+"->"+d:>16} | {ag.taxi_time:8.1f}s {ag.fuel:7.1f}kg {ag.n_seg:5d} | '
              f'{senv.total_time:8.1f}s {senv.total_fuel:7.1f}kg {senv.n_seg:5d} | '
              f'{dt:5.1f}%  {"OK" if (senv.done and ag.status=="done") else "?到达"}')
    print(f'  验证1(运动模型一致性): {"PASS(时间差<8%)" if ok1 else "查: MARL与单智能体时间偏差大"}')

    # ===== 验证2: 多架同时跑, 全到达 + 冲突检测工作 =====
    print('\n[验证2] 多架同步(错开出发时间), 全到达 + 冲突计数:')
    window = []
    for i, (s, d) in enumerate(pairs):
        window.append({'id': f'AC{i}', 'start': s, 'end': d, 'weight_class': 'medium',
                       'type': 'departure', 'start_time': float(i * 20)})
    t0 = time.time()
    stats = env.run_greedy(window)
    el = time.time() - t0
    print(f'  {stats["arrived"]}/{stats["total"]} 到达, 卡死{stats["stuck"]}, '
          f'总时间{stats["taxi_time"]:.0f}s, 总油{stats["fuel"]:.1f}kg, '
          f'冲突{stats["conflicts"]}, 步数{stats["steps"]}, 耗时{el:.2f}s')
    for ag in stats['agents']:
        print(f'    {ag.id}: {ag.status}, {ag.n_seg}段, {ag.taxi_time:.0f}s, {ag.fuel:.1f}kg, 冲突{ag.conflicts}')
    print('\n阶段1 目标: 真实曲线运动与单智能体一致(验证1) + 多架同步能全到达/冲突可检(验证2)。')
