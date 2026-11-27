# -*- coding: utf-8 -*-
r"""
marl_t8.py —— 8 算法表第 8 行: 同步 MARL, 【用和其余 7 行同一把尺子】(2026-09-25 用户要求: 用 参考实现的度量, 不用 Yang 论文的)
=================================================================================
    python scripts/pipeline/marl_t8.py --selftest                       # 本地自检(不需要 torch 模型)
    python scripts/pipeline/marl_t8.py --model seg_marl_t8.pth --scenario runs/dsp_1/scenario.json \
        --out runs/t8marl/3000_1.json                                        # 评估一个测试场景

为什么要重写环境(原 seg_marl_env.SegMarlEnv 和其余 7 行口径不一致的四处):
  ① 菜单: 原来每段给 dbase 全部 10/20 个剖面; 表里一律 mc=2 -> 这里只给 参考实现 calculateEdgeTimes 按偏好
     选出的那 2 个(solRange = 按 pt·时间+pf·油 最低的 mc 个 dbase 下标), 和 NAMOA* / 我们的路由器看到的完全一样。
  ② 段类型: 原来末段当 'hold'(减速到停)、转弯不分; 这里照我们路由器的环境(SegmentEnv, strict_turn=True,
     hold_at_dest=False): breakaway(离场首段) -> turn(拐进来 >=30deg 的单边段) -> straight。
  ③ 停车代价: 原来用 Yang 的推力模型算怠速油、没有起步惩罚; 这里照 参考实现 database.py 第 469~478 行:
     停 h 秒 -> 时间 +h+breakaway_time, 油 +idleFuel·h+breakaway_fuel(中型 0.1524 kg/s, +2.62 s, +3.46 kg;
     重型 0.3266 kg/s, +2.91 s, +8.17 kg)。和 参考实现 一样, breakaway 只计成本、不推迟边时刻。
  ④ 冲突: 原来是 70 米欧氏两两距离; 这里和表里其余行同一个定义 —— 同一条边、不同飞机、通过时段真重叠。
运动: 段内按 参考实现 算出的【逐边进出时刻】走(边内线性插值), 所以 MARL 真实走出来的时间线 == 记账用的时间线,
      冲突区间直接取自真实轨迹。段时长/段油耗 = segment_cost 的 objSeg(同我们路由器的 env)。
其余(同步推进、半 MDP 路口决策、GAT 观测、候选特征、每个方向只留最朝终点的那条段)全部沿用 seg_marl_env。
时间线的三处修正(原环境自己记账不受影响, 但会让"真实走出来的时间线"和记账对不上, 冲突区间就不准):
  a) 原环境每步推进 CONFLICT_SUBSTEPS=11 个 0.2 秒 = 2.2 秒, 时钟却只走 T=2 秒(运动比时钟快 10%)-> 这里每步 T/0.2=10 个子步
  b) 到路口的"溢出结转"只记了越过段末的零头, 丢了本步剩下的时间(每个路口最多 2 秒)-> 这里记"到路口至今的真实时长"
  c) 出场: 原环境在 t0+t >= 出发时刻的那一步才开始走(最多晚 2 秒)-> 这里按真实出发时刻起算
  停车: 在路口决定停的那一刻, 已经在路口待了 carry 秒 -> 这一段停车 = carry + T(同一次连续停车只算一次起步惩罚)

自检(--selftest, 不需要 torch): 在一个测试场景前 3 批上用贪心控制器跑本环境, 然后把每架【没停过车】的飞机的
  段 + 剖面原样喂进我们路由器的 SegmentEnv(mc=2, 空时间窗)重算 —— 时间/油必须逐位对上(同一把尺子)。
"""
import argparse
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config                                                  # noqa: E402
from seg_marl_env import SegMarlEnv                            # noqa: E402

# 参考实现 database.py 第 469~478 行(一字不差)
IDLE_FUEL = {'medium': 0.1524, 'heavy': 0.3266}
BREAKAWAY_FUEL = {'medium': 3.92 - 0.46, 'heavy': 11.14 - 2.97}
BREAKAWAY_TIME = {'medium': 5.35 - 2.73, 'heavy': 5.35 - 2.44}


class _LinSP:
    """sm.sp 的代理: 其它一律转给原对象; 只有"按逐边进出时刻线性插值"的曲线由这里算位置/速度。"""

    def __init__(self, sp):
        self._sp = sp

    def __getattr__(self, k):
        return getattr(self._sp, k)

    @staticmethod
    def _find(curve, t):
        lin = curve['lin']
        for seg in lin:
            if t <= seg[3]:
                return seg
        return lin[-1]

    def distance_at_time(self, curve, t):
        if 'lin' not in curve:
            return self._sp.distance_at_time(curve, t)
        c0, c1, t0, t1, _v0, _v1 = self._find(curve, t)
        if t <= t0 or t1 <= t0:
            return c0 if t <= t0 else c1
        return c0 + min((t - t0) / (t1 - t0), 1.0) * (c1 - c0)

    def velocity_at_time(self, curve, t):
        if 'lin' not in curve:
            return self._sp.velocity_at_time(curve, t)
        _c0, _c1, t0, t1, v0, v1 = self._find(curve, t)
        if t1 <= t0:
            return v1
        a = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        return v0 + a * (v1 - v0)


class SegMarlEnvM(SegMarlEnv):
    """和表里其余 7 行同口径的同步 MARL 环境(见文件头 ①~④)。"""

    def __init__(self, sm, mc=2, pref=(0.5, 0.5), **kw):
        sm2 = copy.copy(sm)                      # 浅拷贝: 共用图/缓存, 只把 sp 换成代理(不影响别处用的 sm)
        sm2.sp = _LinSP(sm.sp)
        super().__init__(sm2, **kw)
        self.mc = int(mc)
        self.pt, self.pf = float(pref[0]), float(pref[1])
        self.f_conflict = 40.0                   # 同边冲突事件的罚分(训练用; 评估不影响记账)

    # ---------------- 生命周期 ----------------
    def reset(self, window_aircraft, t0=None):
        out = super().reset(window_aircraft, t0)
        # 账本: 按 参考实现 口径记的时间/油, 真实走过的逐边区间, 停车状态
        self.ledger = {ag.id: {'t': 0.0, 'f': 0.0, 'segs': [], 'held': False, 'n_hold': 0,
                               'hold_s': 0.0, 'pending': 0.0, 'dec': [], 'wait0': 0.0} for ag in self.agents}
        self._prev_edge_pairs = set()
        return out

    def decision_agents(self):
        """同原环境; 只多一步(c): 刚出场的飞机, carry = 这一步开始时它已经该走了多久 -> 第一段按真实出发时刻起算。"""
        newly = [ag for ag in self.agents
                 if ag.status == 'waiting' and (self.t0 + self.t) >= ag.start_time]
        out = super().decision_agents()
        for ag in newly:
            ag.carry = (self.t0 + self.t) - ag.start_time
        return out

    # ---------------- ① ② 候选 ----------------
    def _mkind(self, ag, seg, turns30):
        if ag.pred is None and ag.ac_type == 'departure' and ag.n_seg == 0:
            return 'breakaway'
        if len(seg) == 1 and seg[0][0] in turns30:
            return 'turn'
        return 'straight'                        # hold_at_dest=False: 到终点那段也按 straight(同我们路由器的 env)

    def candidates(self, ag, allow_uturn=False):
        cands = []
        for e in self.sm.node_edges.get(ag.cur, []):
            other = e[2] if e[1] == ag.cur else e[1]
            if other == ag.pred and not allow_uturn:
                continue
            directed = [e[0], ag.cur, other] + list(e[3:])
            try:
                segs, turns30 = self.sm.expand(directed, pred_node=(None if allow_uturn else ag.pred),
                                               end_node=ag.dest, return_turns=True)
            except Exception:
                continue
            best, best_h = None, None                # 同原环境: 每个出向只留最朝终点的那条段
            for seg in segs:
                if not seg:
                    continue
                h = self.sm.sp_dist(seg[-1][2], ag.dest)
                if best is None or h < best_h:
                    best, best_h = seg, h
            if best is None:
                continue
            seg_end = best[-1][2]
            mk = self._mkind(ag, best, turns30)
            try:
                r = self.sm.segment_cost(best, ag.wc, 0.0, mk, (self.pt, self.pf, 0), multiCosts=self.mc)
            except Exception:
                continue
            L = self.sm.seg_length(best)
            for i in range(len(r['objSeg'])):
                if not r['validSols'][i]:
                    continue
                et = {eid: r['edgeTimes'][eid][i] for eid in r['edgeTimes'] if len(r['edgeTimes'][eid]) > i}
                if any(x[0] not in et for x in best):
                    continue
                cands.append({'seg': best, 'prof': int(r['solRange'][i]), 'end': seg_end,
                              'kind': 'hold' if seg_end == ag.dest else mk,   # 只给特征用("是否末段"), 同原特征语义
                              'mkind': mk, 'time': float(r['objSeg'][i][0]), 'fuel': float(r['objSeg'][i][1]),
                              'length': L, 'heur': best_h, 'et': et})
        if not cands and not allow_uturn and ag.pred is not None:
            return self.candidates(ag, allow_uturn=True)
        return cands

    # ---------------- 运动 + 记账 ----------------
    def apply_choice(self, aid, cand):
        ag = self.agent_by_id[aid]
        L = self.ledger[aid]
        if cand is None or cand.get('hold'):
            if cand is not None and not L['held']:
                L['wait0'] = ag.carry                # 决定停车前已经在路口待了这么久(算进这次停车)
            ag.carry = 0.0
            super().apply_choice(aid, cand)          # 卡死 / 原地停一步: 原环境的行为(记账在 step 里)
            return
        if L['held']:                                # ③ 停过车再起步: 参考实现的 breakaway(只计成本, 不推迟时刻)
            bt, bf = BREAKAWAY_TIME[ag.wc], BREAKAWAY_FUEL[ag.wc]
            L['t'] += bt
            L['f'] += bf
            L['pending'] += self.pt * bt + self.pf * bf
            L['held'] = False
        seg = cand['seg']
        carry = ag.carry
        ag.seg = seg
        ag.seg_end = str(cand['end'])
        ag.kind = cand['kind']
        ag.profile = int(cand['prof'])
        ag.entry_node = ag.cur
        ag.geom = self.sm.segment_geometry(seg, entry_node=ag.entry_node)
        chain, cum, total = ag.geom
        lin = []
        for k, x in enumerate(seg):
            t_in, t_out, v_in, v_out = cand['et'][x[0]][:4]
            lin.append((cum[k], cum[k + 1], float(t_in), float(t_out), float(v_in), float(v_out)))
        ag.curve = {'lin': lin, 'total_time': lin[-1][3]}
        ag.seg_time = max(lin[-1][3], 1e-6)
        ag.seg_len = self.sm.seg_length(seg)
        ag.seg_fuel = float(cand['fuel'])
        ag.t_on_seg = carry                          # 不截断: carry 可能超过很短的段, 下一步子步会正确结算
        ag.carry = 0.0
        ag.needs_decision = False
        ag.n_seg += 1
        s0 = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
        ag.x, ag.y = self.sm.xy_at_distance(seg, s0, geom=ag.geom)
        t_enter = self.t - carry                     # 这段真正开始的时刻(env 相对秒)
        for (c0, c1, t_in, t_out, _a, _b), x in zip(lin, seg):
            L['segs'].append((x[0], t_enter + t_in, t_enter + t_out))
        L['t'] += float(cand['time'])
        L['f'] += float(cand['fuel'])
        L['dec'].append(([x[0] for x in seg], float(cand['time']), float(cand['fuel']), int(cand['prof']),
                         lin[-1][3] - lin[0][2]))     # 最后一个: 逐边时刻的跨度(运动走的是它)

    def step(self):
        """原 SegMarlEnv.step 的运动部分照抄(段内位置改由逐边时刻插值, 见 _LinSP), 改了三处:
        停车油(③ 参考实现 怠速油)、冲突(④ 同边时段重叠, 取代 70 米)、奖励(= -(pt·Δt + pf·Δ油) 的 参考实现 记账
        + 进度塑形 + 到达奖励 - 同边冲突事件罚 - 起步惩罚)。"""
        sub_dt = config.CONFLICT_DT
        SUB = int(round(config.T / sub_dt))          # (a) 每步正好推进 T 秒
        base = {}
        for ag in self.agents:
            if ag.status != 'active':
                continue
            L = self.ledger[ag.id]
            if ag.holding:
                h = config.T + L['wait0']                # 这一步停的 T 秒 + 决定停之前已在路口等的
                L['wait0'] = 0.0
                f = IDLE_FUEL[ag.wc] * h
                ag.taxi_time += h
                ag.fuel += f
                L['t'] += h
                L['f'] += f
                L['hold_s'] += h
                if not L['held']:
                    L['n_hold'] += 1
                L['held'] = True
                ag.holding = False
                ag.needs_decision = True
                base[ag.id] = [0.0, f, h, False]
                continue
            if ag.seg is None:
                continue
            if ag.needs_decision:
                base[ag.id] = [0.0, 0.0, 0.0, False]
                continue
            d_before = self._dist_to_dest(ag)
            fuel_before = ag.fuel
            fuel_rate = ag.seg_fuel / max(ag.seg_len, 1e-9)
            s_prev = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
            moved = 0.0
            for _k in range(SUB):
                ag.t_on_seg += sub_dt
                ag.taxi_time += sub_dt
                moved += sub_dt
                if ag.t_on_seg >= ag.seg_time:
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
                        # (b) carry = 到路口的那一刻距本步结束还有多久(下一步开始时它已在路口待了这么久)
                        ag.carry = config.T - (moved - (ag.t_on_seg - ag.seg_time))
                        ag.needs_decision = True
                        ag.seg = None
                    break
                s = self.sm.sp.distance_at_time(ag.curve, ag.t_on_seg)
                ds = max(s - s_prev, 0.0)
                ag.dist += ds
                ag.fuel += fuel_rate * ds
                s_prev = s
                ag.x, ag.y = self.sm.xy_at_distance(ag.seg, s, geom=ag.geom)
            done = ag.status == 'done'
            d_after = 0.0 if done else self._dist_to_dest(ag)
            base[ag.id] = [max(d_before - d_after, 0.0), ag.fuel - fuel_before, moved, done]

        self.t += config.T
        self.step_count += 1
        for ag in self.agents:
            if ag.status == 'active':
                self._set_edge_state(ag)
        # ④ 同边冲突: 本步结束时同一条边上有两架(在边上走着的, 不含路口上停着/等决策的)
        on_edge = {}
        for ag in self.agents:
            if ag.status == 'active' and ag.seg is not None and not ag.needs_decision and ag.n_s != ag.n_f \
                    and self.sm.G.has_edge(ag.n_s, ag.n_f):
                on_edge.setdefault(self.sm.G[ag.n_s][ag.n_f]['eid'], []).append(ag.id)
        pairs = set()
        for ids in on_edge.values():
            ids = sorted(ids)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pairs.add((ids[i], ids[j]))
        new_conf = pairs - self._prev_edge_pairs
        self._prev_edge_pairs = pairs
        conf_cnt = {}
        for ai, aj in new_conf:                      # 同原环境: 只罚让行者(离终点更远的那架)
            di = self._dist_to_dest(self.agent_by_id[ai])
            dj = self._dist_to_dest(self.agent_by_id[aj])
            y = ai if (di, ai) >= (dj, aj) else aj
            conf_cnt[y] = conf_cnt.get(y, 0) + 1
            self.agent_by_id[ai].conflicts += 1
            self.agent_by_id[aj].conflicts += 1
        rewards, reward_comp = {}, {}
        for aid, (prog, fstep, dt, done) in base.items():
            L = self.ledger[aid]
            r_prog = config.K_PROGRESS * prog * config.COORD_SCALE
            r_eff = -(self.pt * dt + self.pf * fstep) - L['pending'] + (config.R_DONE if done else 0.0)
            L['pending'] = 0.0
            r_safe = -self.f_conflict * conf_cnt.get(aid, 0)
            reward_comp[aid] = [r_prog, r_eff, r_safe]
            rewards[aid] = r_prog + r_eff + r_safe
        info = {'active': sum(1 for a in self.agents if a.status == 'active'),
                'done': sum(1 for a in self.agents if a.status == 'done'),
                'stuck': sum(1 for a in self.agents if a.status == 'stuck'),
                'conflicts_this_step': len(new_conf), 'reward_comp': reward_comp}
        return rewards, info

    def results(self):
        """每架: 按 参考实现 口径的时间/油/加权成本 + 真实走过的逐边区间(和表里其余行同格式)。"""
        out = {}
        for ag in self.agents:
            L = self.ledger[ag.id]
            if ag.status == 'done':
                out[ag.id] = {'time': L['t'], 'fuel': L['f'], 'cost': self.pt * L['t'] + self.pf * L['f'],
                              'segs': L['segs'], 'n_hold': L['n_hold'], 'hold_s': L['hold_s'],
                              'n_seg': ag.n_seg}
            else:
                out[ag.id] = {'how': 'fail', 'status': ag.status, 'n_seg': ag.n_seg}
        return out


# ====================================================================== 评估
def scenario_window(sm, scenario):
    import stgt_rl_eval as S
    D = S.load_setup(sm, None, 'final', scenario=scenario, mask_dir='')
    win = [dict(a) for b in D['batches'] for a in b]
    return win, D


def run_policy(env, window, model_path, device, max_steps):
    """GAT 策略 argmax 执行(照 seg_marl_eval.run_marl_gat 的循环, 只把步数上限改成按场景长度给)。"""
    import numpy as np
    import torch
    from torch_geometric.data import Data, Batch
    from networks import GraphEncoder
    from graph_obs import GraphObsBuilder
    from seg_marl_train import agent_ctx, cand_features, hold_cand, pick_action
    from seg_marl_train_gat import ScoreHead_factory, EMB, ACT_IN

    ck = torch.load(model_path, map_location=device)
    enc = GraphEncoder().to(device)
    enc.load_state_dict(ck['encoder'])
    enc.eval()
    head = ScoreHead_factory(ACT_IN).to(device)
    head.load_state_dict(ck['actor_head'])
    head.eval()
    builder = GraphObsBuilder(env)
    node_feat, edge_index, node_idx = builder.node_feat.to(device), builder.edge_index.to(device), builder.node_idx
    holds_in_row = {}
    env.reset(window)
    steps, t0 = 0, time.time()
    while not env.all_done() and steps < max_steps:
        if steps % 1000 == 0:
            print(f'    {steps} 步  到达 {sum(a.status == "done" for a in env.agents)}/{len(env.agents)}  '
                  f'{time.time() - t0:.0f}s', flush=True)
        dec = env.decision_agents()
        if dec:
            poss = env.active_positions()
            dag = [env.agent_by_id[a] for a in dec]
            b_of = {a.id: b for b, a in enumerate(dag)}
            ef = builder.build_edge_features_per_agent(dag).to(device)
            data = [Data(x=node_feat, edge_index=edge_index, edge_attr=ef[b]) for b in range(len(dag))]
            with torch.no_grad():
                emb = enc(*(lambda bt: (bt.x, bt.edge_index, bt.edge_attr))(Batch.from_data_list(data))) \
                    .view(len(dag), builder.num_nodes, EMB)
            for aid in dec:
                ag = env.agent_by_id[aid]
                cl = list(env.candidates(ag))
                ctx = agent_ctx(ag, env, poss)
                if ag.n_seg > 0:
                    h = hold_cand(ag, ctx)
                    h['fuel'] = IDLE_FUEL[ag.wc] * config.T        # 特征里的停车油也按 参考实现
                    cl.append(h)
                if not cl:
                    env.apply_choice(aid, None)
                    continue
                num = torch.from_numpy(np.array([cand_features(c, ag, env, ctx, poss) for c in cl],
                                                dtype=np.float32)).to(device)
                er = emb[b_of[aid]]
                ci = node_idx.get(ag.cur, 0)
                ei = torch.tensor([node_idx.get(c.get('end', ag.cur), ci) for c in cl], device=device)
                feat = torch.cat([num, er[ci].unsqueeze(0).expand(len(cl), -1), er[ei]], dim=1)
                with torch.no_grad():
                    sc = head(feat).cpu().numpy()
                env.apply_choice(aid, cl[pick_action(sc, cl, ag, holds_in_row)])
        env.step()
        steps += 1
    return steps


def run_greedy(env, window, max_steps, hold_p=0.0, seed=0):
    """不需要 torch 的对照/自检控制器: 朝终点 + 按 pt·时间+pf·油 选剖面(原环境的 greedy_choice)。
    hold_p>0(只给自检用): 在路口以这个概率停一步(最多连停 3 次), 用来核对停车记账。"""
    import random as _r
    rng = _r.Random(seed)
    env.reset(window)
    visited = {ag.id: {ag.cur} for ag in env.agents}
    streak = {}
    steps = 0
    while not env.all_done() and steps < max_steps:
        for aid in env.decision_agents():
            ag = env.agent_by_id[aid]
            if hold_p > 0 and ag.n_seg > 0 and streak.get(aid, 0) < 3 and rng.random() < hold_p:
                streak[aid] = streak.get(aid, 0) + 1
                env.apply_choice(aid, {'hold': True, 'end': ag.cur, 'seg': None})
                continue
            streak[aid] = 0
            cands = env.candidates(ag)
            avail = [c for c in cands if c['end'] not in visited[aid]] or cands
            ch = env.greedy_choice(ag, avail, pref=(env.pt, env.pf))
            if ch is not None:
                visited[aid].add(ch['end'])
            env.apply_choice(aid, ch)
        env.step()
        steps += 1
    return steps


def selftest(n_batches=3, scenario='runs/dsp_1/scenario.json'):
    """同一把尺子的证明(不需要 torch):
    ① 贪心在本环境里跑一个测试场景的前几批;
    ② 每架【没停过车】的飞机: 真实轨迹时长(最后一条边出 - 第一条边进) == 记账时长;
    ③ 把它每一步选的(段, 时间, 油)原样到我们路由器的 SegmentEnv(mc=2, 空时间窗, strict_turn, hold_at_dest=False)
       的候选里找 —— 必须找得到逐位相同的那一个(= 菜单和单段计价完全一致), 走完后总时间/总油逐位相同;
    ④ 停过车的飞机: 记账 = 各段 objSeg 之和 + 停车秒数·(1+怠速油) + 每次停车一个 breakaway(照 参考实现 公式核对)。"""
    from segment_model import SegmentModel
    from segment_env import SegmentEnv
    sm = SegmentModel().enable_fast()
    win, D = scenario_window(sm, scenario)
    ids = {a['id'] for b in D['batches'][:n_batches] for a in b}
    win = [a for a in win if a['id'] in ids]
    env = SegMarlEnvM(sm, mc=2)
    horizon = max(a['start_time'] for a in win) - min(a['start_time'] for a in win) + 3600
    t0 = time.time()
    steps = run_greedy(env, win, int(horizon / config.T))
    res = env.results()
    arrived = [i for i, v in res.items() if 'cost' in v]
    print(f'  ① 贪心跑本环境: {len(arrived)}/{len(win)} 到达, {steps} 步, {time.time() - t0:.1f}s')
    senv = SegmentEnv(sm, preference=(0.5, 0.5, 0), multiCosts=2, strict_turn=True, hold_at_dest=False)
    by = {a['id']: a for a in win}
    worst, n_ok, n_chk, n_hold_ok, n_hold = 0.0, 0, 0, 0, 0
    for aid in arrived:
        v, L = res[aid], env.ledger[aid]
        if v['n_hold']:
            n_hold += 1
            wc = env.agent_by_id[aid].wc
            exp_t = sum(d[1] for d in L['dec']) + L['hold_s'] + v['n_hold'] * BREAKAWAY_TIME[wc]
            exp_f = sum(d[2] for d in L['dec']) + IDLE_FUEL[wc] * L['hold_s'] + v['n_hold'] * BREAKAWAY_FUEL[wc]
            n_hold_ok += abs(exp_t - v['time']) < 1e-6 and abs(exp_f - v['fuel']) < 1e-6
            continue
        # 运动按逐边时刻走 -> 真实跨度应 == 各段逐边跨度之和。(参考实现 自己的 objSeg 时间和逐边时刻之和每段差
        #   -0.04~+0.09 秒; 我们的路由器和 NAMOA* 也是【成本用 objSeg、占用用逐边时刻】, 同一个约定, 不是这里的误差)
        worst = max(worst, abs((v['segs'][-1][2] - v['segs'][0][1]) - sum(d[4] for d in L['dec'])))
        sm.reset_time_windows()
        senv.reset(dict(by[aid], start_time=0.0))
        ok = True
        for (eids, t, f, _prof, _span) in L['dec']:
            m = [c for c in senv.candidates() if [x[0] for x in c['seg']] == eids
                 and abs(c['time'] - t) < 1e-9 and abs(c['fuel'] - f) < 1e-9]
            if not m:
                ok = False
                break
            senv.step(m[0])
        n_chk += 1
        n_ok += ok and senv.done and abs(senv.total_time - v['time']) < 1e-6 and abs(senv.total_fuel - v['fuel']) < 1e-6
    print(f'  ② 没停车的 {n_chk} 架: 真实轨迹跨度 vs 各段逐边时刻之和 最大偏差 {worst:.2e} 秒')
    print(f'  ③ 逐段重放到我们路由器的 SegmentEnv: {n_ok}/{n_chk} 架 菜单+计价逐位相同')
    # ④ 再跑一遍会随机停车的控制器, 专门核对停车记账
    run_greedy(env, win, int(horizon / config.T), hold_p=0.2)
    res = env.results()
    for aid, v in res.items():
        if 'cost' not in v or not v['n_hold']:
            continue
        L, wc = env.ledger[aid], env.agent_by_id[aid].wc
        n_hold += 1
        exp_t = sum(d[1] for d in L['dec']) + L['hold_s'] + v['n_hold'] * BREAKAWAY_TIME[wc]
        exp_f = sum(d[2] for d in L['dec']) + IDLE_FUEL[wc] * L['hold_s'] + v['n_hold'] * BREAKAWAY_FUEL[wc]
        # 真实时间线: 跨度 = 逐边时刻之和 + 停车秒数(起步惩罚只计成本不推迟, 同 参考实现)
        span_ok = abs((v['segs'][-1][2] - v['segs'][0][1]) - sum(d[4] for d in L['dec']) - L['hold_s']) < 1e-6
        n_hold_ok += abs(exp_t - v['time']) < 1e-6 and abs(exp_f - v['fuel']) < 1e-6 and span_ok
    print(f'  ④ 随机停车那遍: 停过车的 {n_hold} 架, {n_hold_ok} 架 记账 = 段成本 + 参考实现 停车公式 且 真实跨度含停车时长')
    return n_chk > 0 and n_ok == n_chk and worst < 1e-6 and n_hold > 0 and n_hold_ok == n_hold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--model', default='')
    ap.add_argument('--scenario', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--mc', type=int, default=2)
    ap.add_argument('--preference', default='0.5,0.5')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--greedy', action='store_true', help='用贪心控制器代替策略(不花钱的对照)')
    ap.add_argument('--n_batches', type=int, default=0, help='只评估场景的前 N 批(冒烟用); 0 = 全部')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    from segment_model import SegmentModel
    pt, pf = [float(x) for x in a.preference.split(',')]
    sm = SegmentModel().enable_fast()
    win, _D = scenario_window(sm, a.scenario)
    if a.n_batches:
        keep = {x['id'] for b in _D['batches'][:a.n_batches] for x in b}
        win = [x for x in win if x['id'] in keep]
    env = SegMarlEnvM(sm, mc=a.mc, pref=(pt, pf))
    horizon = max(x['start_time'] for x in win) - min(x['start_time'] for x in win) + 3 * 3600
    max_steps = int(horizon / config.T)
    t0 = time.time()
    if a.greedy:
        steps = run_greedy(env, win, max_steps)
    else:
        import torch
        dev = torch.device(a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
        steps = run_policy(env, win, a.model, dev, max_steps)
    wall = time.time() - t0
    res = env.results()
    arr = sum(1 for v in res.values() if 'cost' in v)
    tot = sum(v['cost'] for v in res.values() if 'cost' in v)
    print(f'同步 MARL({"贪心" if a.greedy else a.model}) {a.scenario}: 到达 {arr}/{len(res)}  '
          f'加权成本 {tot:.0f}  {steps} 步  {wall:.0f}s')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump({'config': vars(a), 'aircraft': res, 'wall': wall, 'steps': steps},
              open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'已存 {a.out}')


if __name__ == '__main__':
    main()
