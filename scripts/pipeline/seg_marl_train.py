#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
段版 MARL 训练(半 MDP / options 多智能体 A2C)—— 段版重构 阶段2
=================================================================================
在 seg_marl_env.SegMarlEnv 上训一个【共享】候选打分策略(指针网络式):
  每架在路口对 candidates()(段+剖面)+ 一个"等待"动作打分 → softmax 采样/argmax。
  半 MDP: 决策只在路口发生; 两次决策之间 env 跑若干 T 步, 期间该架的每步奖励累加进
  "这次决策"的 transition(变长时段)。回合末按各自 transition 序列算折扣回报 → A2C 更新。
多架共用一张网(independent actor-critic + 共享参数, 类 IQL); 冲突靠 70m 软惩罚 + 交通/让行观测学避让。

特征(11): 段时间/油/段末到终点距离/剖面/段长/是否末段/本段能减少的到终点距离(进度)/
           是否等待动作/最近他机距离/邻近他机数/我是否该让行。

关键: 回合采集(run_marl_episode)是【torch 无关】的(靠 score_fn 回调)→ 半 MDP 记账逻辑可本地 numpy 干跑验证;
      真正的 torch 策略/更新只在远程用。

用法(远程项目根):
  python3 scripts/pipeline/seg_marl_train.py --episodes 800 --bc_epochs 15 --multi_window
本地干跑(验证半MDP记账, 无需torch):
  python3 scripts/pipeline/seg_marl_train.py --dry_run
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import aircraft_params as ap
from segment_model import SegmentModel
from seg_marl_env import SegMarlEnv

N_FEAT = 23
V_DIM = 3
SEP2 = 2.0 * config.SEPARATION_MIN


# ---------------- 特征 / 上下文(torch 无关)----------------
def agent_ctx(ag, env, poss):
    """一架的交通上下文: 到终点距离 + 最近他机(归一) + 邻近数(归一) + 是否该让行。"""
    my_d = env._dist_to_dest(ag)
    near = 1e18; count = 0; yield_flag = 0.0
    for (oid, ox, oy, od) in poss:
        if oid == ag.id:
            continue
        dd = math.hypot(ag.x - ox, ag.y - oy)
        if dd < near:
            near = dd
        if dd < SEP2:
            count += 1
            if (od, oid) < (my_d, ag.id):        # 附近有更高优先级(更近终点)他机 → 我该让
                yield_flag = 1.0
    near_norm = min(near / SEP2, 1.0) if near < 1e17 else 1.0
    return {'dist_cur': my_d, 'near': near_norm, 'count': min(count / 5.0, 1.0), 'yield': yield_flag}


def cand_perception(cand, ag, env, poss):
    """★候选方向的交通感知(让agent'看见'冲突将至→学避让/绕开): 段末路口拥挤度 + 段中点路径拥挤度。
    这就是之前缺的'感知/通信'——没有它, agent 看不见哪个方向危险, 学不出避让。"""
    if cand.get('hold') or cand.get('seg') is None:
        return [0.0, 0.0]
    ex, ey = env.sm.node_xy(cand['end'])
    mx, my = (ag.x + ex) * 0.5, (ag.y + ey) * 0.5     # 段中点近似
    R = SEP2
    conv_end = conv_mid = 0.0
    for (oid, ox, oy, od) in poss:
        if oid == ag.id:
            continue
        if math.hypot(ox - ex, oy - ey) < R:
            conv_end += 1.0
        if math.hypot(ox - mx, oy - my) < R:
            conv_mid += 1.0
    return [min(conv_end / 5.0, 1.0), min(conv_mid / 5.0, 1.0)]


def cand_features(cand, ag, env, ctx, poss):
    """段版【完整特征】(对齐边版 actor_numeric 的21维精神, 适配到段决策):
    位置/几何(自身/终点/候选段末坐标+各距离) + 速度剖面(时间/油/剖面/段长) + 机型
    + 避让(最近他机/邻近数/让行标志) + 拥堵感知(段末路口/路径中段) + HFTR下游前瞻(拥堵/迎面)。
    这套丰富感知让 agent 真能'看见'交通局势 → 才有可能学出避让/绕行, 而非退化成贪心。"""
    SC = config.COORD_SCALE
    ox, oy = env.ox, env.oy
    ax, ay = ag.x, ag.y
    dx, dy = env.sm.node_xy(ag.dest)
    heur = cand.get('heur', ctx['dist_cur'])
    if cand.get('hold') or cand.get('seg') is None:
        ex, ey = ax, ay
        perc = (0.0, 0.0); hftr = (0.0, 0.0)
    else:
        ex, ey = env.sm.node_xy(cand['end'])
        perc = cand_perception(cand, ag, env, poss)
        hftr = env.downstream_cong(cand['end'], ag.dest, poss)
    return [
        (ax - ox) * SC, (ay - oy) * SC,               # 自身位置(平移+缩放)
        (dx - ox) * SC, (dy - oy) * SC,               # 终点位置
        (ex - ox) * SC, (ey - oy) * SC,               # 候选段末位置
        heur / 5000.0,                                # 候选段末→终点最短路
        ctx['dist_cur'] / 5000.0,                     # 我→终点
        (ctx['dist_cur'] - heur) / 1000.0,            # 进度(朝终点=正)
        cand.get('length', 0.0) / 300.0,              # 段长
        cand.get('time', 0.0) / 30.0,                 # 段时间
        cand.get('fuel', 0.0) / 10.0,                 # 段油耗
        cand.get('prof', 0) / 10.0,                   # 剖面索引(大=慢=省油)
        1.0 if cand.get('kind') == 'hold' else 0.0,   # 是否末段(到终点)
        1.0 if cand.get('hold') else 0.0,             # 是否HOLD等待动作
        1.0 if ag.wc == 'heavy' else 0.0,             # 机型
        ctx['near'], ctx['count'], ctx['yield'],      # 避让: 最近他机/邻近数/让行标志
        perc[0], perc[1],                             # 拥堵感知: 段末路口/路径中段
        hftr[0], hftr[1],                             # HFTR下游前瞻: 拥堵/迎面
    ]


def value_state(ag, env, ctx):
    return [ctx['dist_cur'] / 5000.0, ag.taxi_time / 300.0, ctx['count']]


def mask_visited(scores, cand_list, ag):
    """防回环(和贪心baseline的avoid_revisit一致): 把'段末=已访问节点'的候选打分压到-inf,
    逼策略去没去过的路口 → 保证朝终点推进、不死循环。HOLD保留; 若全被屏蔽则不屏蔽(兜底)。
    scores: numpy 一维数组(原地改并返回)。"""
    visited = set(ag.route)
    allowed = [i for i, c in enumerate(cand_list)
               if c.get('hold') or c.get('end') not in visited]
    if allowed and len(allowed) < len(cand_list):
        for i in range(len(cand_list)):
            if i not in allowed:
                scores[i] = -1e9
    return scores


def pick_action(scores, cand_list, ag, holds_in_row, hold_cap=3):
    """评估用: 防回环 + 防HOLD死锁。argmax连续选HOLD超过hold_cap次就禁HOLD强制走。返回选中索引。"""
    scores = mask_visited(scores, cand_list, ag)
    if holds_in_row.get(ag.id, 0) >= hold_cap:              # 连续hold太多 → 禁hold, 逼它走
        real = False
        for i, c in enumerate(cand_list):
            if c.get('hold'):
                scores[i] = -1e9
            else:
                real = True
        if not real:                                        # 没有真实段可走(兜底): 允许hold
            for i, c in enumerate(cand_list):
                if c.get('hold'):
                    scores[i] = 0.0
    idx = int(np.argmax(scores))
    if cand_list[idx].get('hold'):
        holds_in_row[ag.id] = holds_in_row.get(ag.id, 0) + 1
    else:
        holds_in_row[ag.id] = 0
    return idx


def hold_cand(ag, ctx):
    return {'hold': True, 'kind': 'hold_action', 'end': ag.cur, 'seg': None,
            'heur': ctx['dist_cur'], 'time': config.T, 'prof': 0, 'length': 0.0,
            'fuel': ap.fuel_flow_at_thrust(ag.wc, ap.THRUST_HOLD) * config.T}


def _softmax_sample(scores):
    s = scores - scores.max()
    p = np.exp(s); p /= p.sum()
    return int(np.random.choice(len(p), p=p))


# ---------------- 半 MDP 回合采集(torch 无关)----------------
def run_marl_episode(env, window, score_fn, sample=True, max_steps=4000,
                     gamma=0.99, use_hold=True, collect=True):
    """跑一个多架回合。score_fn(feats[K,F])->scores[K]。
    返回 (txns, stats)。txns: {aid: [transition,...]}, 每 transition:
       {feats[K,F], idx, val_state[V], r(累计), done, dur(步数)}。半 MDP: r 是两次决策之间累计的。"""
    env.reset(window)
    open_txn = {}                                    # aid -> 当前未闭合 transition
    txns = {}
    steps = 0
    while not env.all_done() and steps < max_steps:
        dec = env.decision_agents()
        poss = env.active_positions() if dec else []
        for aid in dec:
            ag = env.agent_by_id[aid]
            cands = env.candidates(ag)
            ctx = agent_ctx(ag, env, poss)
            cand_list = list(cands)
            if use_hold and ag.n_seg > 0:            # 起点不给等待(先出发)
                cand_list.append(hold_cand(ag, ctx))
            if not cand_list:
                env.apply_choice(aid, None)
                if aid in open_txn:
                    txns.setdefault(aid, []).append(open_txn.pop(aid))
                continue
            feats = np.array([cand_features(c, ag, env, ctx, poss)
                              for c in cand_list], dtype=np.float32)
            scores = score_fn(feats)
            idx = _softmax_sample(scores) if sample else int(np.argmax(scores))
            if aid in open_txn:                      # 闭合上一段决策
                txns.setdefault(aid, []).append(open_txn.pop(aid))
            if collect:
                open_txn[aid] = {'feats': feats, 'idx': idx,
                                 'val_state': np.array(value_state(ag, env, ctx), dtype=np.float32),
                                 'r': 0.0, 'done': False, 'dur': 0}
            env.apply_choice(aid, cand_list[idx])
        rewards, info = env.step()
        for aid, r in rewards.items():
            if aid in open_txn:
                open_txn[aid]['r'] += r
                open_txn[aid]['dur'] += 1
        steps += 1
    for aid, tx in list(open_txn.items()):           # 闭合所有未闭合(到终点者标 done)
        tx['done'] = (env.agent_by_id[aid].status == 'done')
        txns.setdefault(aid, []).append(tx)
    arrived = sum(1 for ag in env.agents if ag.status == 'done')
    stats = {'arrived': arrived, 'total': len(env.agents),
             'stuck': sum(1 for ag in env.agents if ag.status == 'stuck'),
             'taxi': sum(ag.taxi_time for ag in env.agents if ag.status == 'done'),
             'fuel': sum(ag.fuel for ag in env.agents if ag.status == 'done'),
             'conflicts': sum(ag.conflicts for ag in env.agents) // 2,
             'steps': steps}
    return txns, stats


def compute_returns(txns, gamma=0.99):
    """每架按自己的 transition 序列算折扣回报(半 MDP: 每 transition 当一步)。写入 tx['ret']。"""
    for aid, tx_list in txns.items():
        G = 0.0
        for tx in reversed(tx_list):
            G = tx['r'] + (0.0 if tx['done'] else gamma * G)
            tx['ret'] = G


# ---------------- 数据 ----------------
def load_real_aircraft(sm):
    """从真实 HKG 航班文件取(起终点在图内且连通的), 适配成 env 需要的字段。"""
    from data_loader import load_aircraft
    raw = load_aircraft()
    out = []
    for a in raw:
        s, e = str(a['start_node']), str(a['end_node'])
        if s in sm.G and e in sm.G and s != e and sm.sp_dist(s, e) not in (0.0, float('inf')):
            out.append({'id': a['id'], 'start': s, 'end': e,
                        'weight_class': a.get('weight_class', 'medium'),
                        'type': a.get('kind', 'departure'),
                        'start_time': float(a.get('start_time', 0.0))})
    out.sort(key=lambda x: x['start_time'])
    return out


def sample_window(ac_sorted, t_lo, t_hi, duration, min_n, max_n, rng):
    """从 [t_lo,t_hi) 时段随机取一个繁忙窗(≥min_n 架), 归一化起始时刻到 0。"""
    cand_starts = [a['start_time'] for a in ac_sorted if t_lo <= a['start_time'] < t_hi]
    if not cand_starts:
        return None
    for _ in range(40):
        t0 = rng.choice(cand_starts)
        win = [a for a in ac_sorted if t0 <= a['start_time'] < t0 + duration]
        if len(win) >= min_n:
            win = win[:max_n]
            return [{**a, 'start_time': a['start_time'] - t0} for a in win]
    return None


def synth_window(sm, rng, n, min_d=300.0, max_d=2500.0):
    """无真实数据时的合成窗(连通起终点对 + 错开出发)。"""
    nodes = list(sm.G.nodes())
    out = []
    tries = 0
    while len(out) < n and tries < n * 40:
        tries += 1
        s, d = rng.choice(nodes), rng.choice(nodes)
        if s != d and min_d <= sm.sp_dist(s, d) <= max_d:
            out.append({'id': f'S{len(out)}', 'start': s, 'end': d, 'weight_class': 'medium',
                        'type': 'departure', 'start_time': float(len(out) * 15)})
    return out


# ---------------- 本地干跑(无 torch): 验证半 MDP 记账 ----------------
def dry_run():
    print('=== 段版 MARL 训练 本地干跑(numpy 随机策略, 验证半MDP记账)===')
    sm = SegmentModel()
    env = SegMarlEnv(sm)
    rng = random.Random(0); np.random.seed(0)
    window = synth_window(sm, rng, 6)
    print(f'合成窗 {len(window)} 架')

    def rand_score(feats):
        return np.random.randn(len(feats)).astype(np.float32)

    txns, stats = run_marl_episode(env, window, rand_score, sample=True, gamma=0.99)
    compute_returns(txns)
    print(f'回合: {stats["arrived"]}/{stats["total"]} 到达, 卡死{stats["stuck"]}, '
          f'冲突{stats["conflicts"]}, 步数{stats["steps"]}')
    # 记账检查
    n_tx = sum(len(v) for v in txns.values())
    feat_dims = {t['feats'].shape[1] for v in txns.values() for t in v}
    v_dims = {len(t['val_state']) for v in txns.values() for t in v}
    tot_r = sum(t['r'] for v in txns.values() for t in v)
    n_done_tx = sum(1 for v in txns.values() for t in v if t['done'])
    print(f'  transition 总数 {n_tx}(架均 {n_tx/max(len(txns),1):.1f}); 特征维 {feat_dims}(应={{{N_FEAT}}}); '
          f'value维 {v_dims}(应={{{V_DIM}}})')
    print(f'  奖励合计 {tot_r:.1f}; done-transition 数 {n_done_tx}(应=到达数 {stats["arrived"]})')
    ok = (feat_dims == {N_FEAT} and v_dims == {V_DIM} and n_done_tx == stats['arrived'] and n_tx > 0)
    # 抽一架看回报单调闭合
    for aid, v in list(txns.items())[:2]:
        rs = [round(t['r'], 1) for t in v]
        gs = [round(t.get('ret', 0), 1) for t in v]
        print(f'  {aid}: {len(v)}段决策 奖励{rs[:6]}{"..." if len(rs)>6 else ""} 回报{gs[:6]}{"..." if len(gs)>6 else ""} done末={v[-1]["done"]}')
    print('半MDP记账:', 'PASS' if ok else 'FAIL --- 记账有误')
    return ok


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--episodes', type=int, default=800)
    ap_.add_argument('--bc_epochs', type=int, default=15)
    ap_.add_argument('--multi_window', action='store_true')
    ap_.add_argument('--min_aircraft', type=int, default=30)
    ap_.add_argument('--max_aircraft', type=int, default=50)
    ap_.add_argument('--window', type=float, default=3600.0)
    ap_.add_argument('--train_frac', type=float, default=0.9)
    ap_.add_argument('--gamma', type=float, default=0.99)
    ap_.add_argument('--lr', type=float, default=1e-3, help='BC 学习率')
    ap_.add_argument('--rl_lr', type=float, default=2e-4, help='RL 学习率(比BC低, 防冲垮BC)')
    ap_.add_argument('--f_conflict', type=float, default=20.0, help='冲突事件惩罚(半MDP口径, 比边版100小)')
    ap_.add_argument('--c_prox', type=float, default=1.5, help='邻近×让行 稠密避让惩罚(让RL真学会避让, >0开启)')
    ap_.add_argument('--kl_coef', type=float, default=0.1, help='RL 时锚定BC策略的KL系数(0.1=让它能学又不崩)')
    ap_.add_argument('--ent_coef', type=float, default=0.005)
    ap_.add_argument('--bc_smooth', type=float, default=0.15,
                     help='BC标签平滑(0.15=别训到过度自信, 给RL留探索空间; 0=旧行为)')
    ap_.add_argument('--c_fuel', type=float, default=1.0, help='燃油权重(调大→RL学慢档省油=帕累托)')
    ap_.add_argument('--step_penalty', type=float, default=1.5, help='时间权重(调小→更愿意慢/等)')
    ap_.add_argument('--out', type=str, default='seg_marl_model.pth')
    ap_.add_argument('--dry_run', action='store_true')
    ap_.add_argument('--device', type=str, default='cpu',
                     help="cpu(默认)/cuda。小网络+纯python env → CPU 通常更快(GPU每次微forward同步开销大)")
    args = ap_.parse_args()

    if args.dry_run:
        dry_run(); return

    import time
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device(args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    torch.manual_seed(42); np.random.seed(42); rng = random.Random(42)
    print(f'=== 段版 MARL 训练 (device={device}) ===')

    class Policy(nn.Module):
        def __init__(self, in_dim=N_FEAT, hid=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(),
                                     nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

        def forward(self, feats):
            return self.net(feats).squeeze(-1)

    class Value(nn.Module):
        def __init__(self, in_dim=V_DIM, hid=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, 1))

        def forward(self, s):
            return self.net(s).squeeze(-1)

    class RunNorm:
        def __init__(self): self.mean = 0.0; self.var = 1.0; self.count = 1e-4
        def update(self, x):
            bm = float(x.mean()); bv = float(x.var(unbiased=False)); bn = x.numel()
            d = bm - self.mean; tot = self.count + bn
            self.mean += d * bn / tot
            self.var = (self.var * self.count + bv * bn + d * d * self.count * bn / tot) / tot
            self.count = tot
        def norm(self, x): return (x - self.mean) / (self.var ** 0.5 + 1e-8)

    sm = SegmentModel()
    env = SegMarlEnv(sm)
    env.f_conflict = args.f_conflict                 # 半MDP口径的冲突事件惩罚(见 env.step)
    env.c_prox = args.c_prox                         # 稠密避让惩罚(让RL学会贴近高优先级就避让)
    env.c_fuel = args.c_fuel                          # 燃油权重(调大→学慢档省油=帕累托)
    env.step_penalty = args.step_penalty             # 时间权重
    policy = Policy().to(device); value = Value().to(device)
    opt = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()), lr=args.lr)
    ret_norm = RunNorm()

    def score_fn(feats):
        with torch.no_grad():
            t = torch.tensor(feats, device=device)
            return policy(t).cpu().numpy()

    # 批量打分: 把多次决策的候选特征拼成一个大 batch, 一次 forward(避免逐决策 forward 的巨慢)
    def batched_scores(feats_list):
        sizes = [f.shape[0] for f in feats_list]
        big = torch.tensor(np.concatenate(feats_list, axis=0), device=device)
        return policy(big), sizes

    def grouped_logp_ent(scores, sizes, idxs):
        logps, ents, off = [], [], 0
        for k, sz in enumerate(sizes):
            ls = torch.log_softmax(scores[off:off + sz], 0)
            logps.append(ls[idxs[k]]); ents.append(-(ls.exp() * ls).sum())
            off += sz
        return torch.stack(logps), torch.stack(ents)

    def grouped_ce(scores, sizes, targets, smooth=0.0):
        """标签平滑CE: (1-smooth)·(-log p[target]) + smooth·(-均匀分布的log p)。
        smooth>0 让BC别把某候选训到概率≈1(过度自信→RL动不了), 保留探索空间。"""
        off, loss = 0, 0.0
        for k, sz in enumerate(sizes):
            ls = torch.log_softmax(scores[off:off + sz], 0)
            hard = -ls[targets[k]]
            soft = -ls.mean() if smooth > 0 else 0.0
            loss = loss + (1.0 - smooth) * hard + smooth * soft
            off += sz
        return loss / max(len(sizes), 1)

    def grouped_kl(scores_cur, scores_bc, sizes):
        """KL(当前策略 || BC策略) 按候选组求和再平均。锚定BC, 防RL崩溃。"""
        off, kl = 0, 0.0
        for sz in sizes:
            lc = torch.log_softmax(scores_cur[off:off + sz], 0)
            lb = torch.log_softmax(scores_bc[off:off + sz], 0)
            kl = kl + (lc.exp() * (lc - lb)).sum()
            off += sz
        return kl / max(len(sizes), 1)

    # ---- 数据: 真实多窗口 / 单窗口 / 合成 ----
    ac_all = load_real_aircraft(sm)
    print(f'真实可用航班 {len(ac_all)} 架' if ac_all else '无真实数据 → 用合成窗')
    if ac_all:
        times = [a['start_time'] for a in ac_all]
        t_split = np.quantile(times, args.train_frac)
        t_min, t_max = times[0], times[-1]
        print(f'时间切分: 训练池 [{t_min:.0f}, {t_split:.0f}) 前{args.train_frac*100:.0f}%; 留出 [{t_split:.0f}, {t_max:.0f})')

    def get_window():
        if ac_all:
            if args.multi_window:
                w = sample_window(ac_all, t_min, t_split, args.window,
                                  args.min_aircraft, args.max_aircraft, rng)
                if w:
                    return w
            # 单窗口: 全程最繁忙窗
            from data_loader import find_busiest_window
            _, w = find_busiest_window(ac_all, args.window)
            w = w[:args.max_aircraft]
            return [{**a, 'start_time': a['start_time'] - w[0]['start_time']} for a in w]
        return synth_window(sm, rng, args.min_aircraft)

    # ---- BC 热启动: 先攒数据集(贪心导航), 再 minibatch SGD 多步(修"只1步压不动CE") ----
    if args.bc_epochs > 0:
        n_win = max(args.bc_epochs, 3)
        print(f'BC 热启动: 从 {n_win} 个窗攒贪心数据集 → minibatch 训练...')
        X, Y = [], []
        for be in range(n_win):
            window = get_window()
            env.reset(window); steps = 0
            while not env.all_done() and steps < 4000:
                poss = env.active_positions()
                for aid in env.decision_agents():
                    ag = env.agent_by_id[aid]
                    cands = env.candidates(ag)
                    if not cands:
                        env.apply_choice(aid, None); continue
                    ctx = agent_ctx(ag, env, poss)
                    # ★把 HOLD 也放进 BC 候选(目标永远选真实段)→ 教策略"hold 概率要低",
                    #   否则 BC 没见过 hold, 其打分未校准→RL采样时乱选hold→原地打转跑满3000步。
                    cand_list = list(cands)
                    if ag.n_seg > 0:
                        cand_list.append(hold_cand(ag, ctx))
                    feats = np.array([cand_features(c, ag, env, ctx, poss)
                                      for c in cand_list], dtype=np.float32)
                    gi = min(range(len(cands)), key=lambda i: (cands[i]['heur'], cands[i]['prof']))
                    # ★只监督"走哪个方向(路由)", 不锁速度剖面: 贪心方向(seg_end)的所有剖面都算对目标,
                    #   把速度自由度交还 RL(靠燃油信号学"该快该慢")→ 复现边版"BC不锁速度头"的帕累托收益。
                    greedy_end = cands[gi]['end']
                    group = [i for i, c in enumerate(cand_list)
                             if not c.get('hold') and c.get('end') == greedy_end]
                    X.append(feats); Y.append(group if group else [gi])
                    env.apply_choice(aid, cands[gi])   # rollout仍沿贪心最快走(收集沿途状态)
                env.step(); steps += 1
        print(f'  攒到 {len(X)} 个决策点。开始 minibatch 训练...')
        n_steps = args.bc_epochs * 60 if X else 0
        bs = 256
        for it in range(n_steps):
            bidx = random.sample(range(len(X)), min(bs, len(X)))
            scores, sizes = batched_scores([X[i] for i in bidx])
            # 每步从"贪心方向组"里随机取一个剖面当目标 → 只教方向, 不锁速度
            tgts = [random.choice(Y[i]) for i in bidx]
            loss = grouped_ce(scores, sizes, tgts, smooth=args.bc_smooth)
            opt.zero_grad(); loss.backward(); opt.step()
            if (it + 1) % max(n_steps // 5, 1) == 0:
                with torch.no_grad():
                    sc, sz = batched_scores([X[i] for i in bidx])
                    off, hit = 0, 0
                    for k, s in enumerate(sz):
                        if int(torch.argmax(sc[off:off + s])) in Y[bidx[k]]:   # argmax落在贪心方向组=命中
                            hit += 1
                        off += s
                print(f'  BC step {it+1}/{n_steps}: CE {float(loss):.3f}  路由命中率 {hit/len(bidx)*100:.0f}%')

    # ---- RL 训练(半 MDP A2C + BC锚定, 低LR)----
    import copy
    bc_policy = copy.deepcopy(policy)                 # 冻结BC策略, 作KL锚
    for p in bc_policy.parameters():
        p.requires_grad_(False)
    bc_policy.eval()
    opt = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()), lr=args.rl_lr)
    print(f'RL 训练 {args.episodes} 回合 (RL_lr={args.rl_lr}, KL锚={args.kl_coef}, 冲突罚={args.f_conflict})...')
    print('  (每回合天然 ~2000 步/飞机整小时陆续出现, 打印每回合耗时)')
    hist = []
    log_every = 1 if args.episodes <= 60 else 10
    for ep in range(args.episodes):
        t_ep = time.time()
        window = get_window()
        txns, stats = run_marl_episode(env, window, score_fn, sample=True,
                                       gamma=args.gamma, use_hold=True, max_steps=2400)
        compute_returns(txns, args.gamma)
        # 批量 A2C 更新
        all_feats, all_idx, all_vs, all_ret = [], [], [], []
        for v in txns.values():
            for tx in v:
                all_feats.append(tx['feats']); all_idx.append(tx['idx'])
                all_vs.append(tx['val_state']); all_ret.append(tx['ret'])
        kl_val = 0.0
        if all_ret:
            ret = torch.tensor(all_ret, dtype=torch.float32, device=device)
            ret_norm.update(ret); ret_n = ret_norm.norm(ret)
            vs = torch.tensor(np.array(all_vs), dtype=torch.float32, device=device)
            vals = value(vs)
            adv = (ret_n - vals).detach()
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            scores, sizes = batched_scores(all_feats)          # 一次 forward(替代逐 transition)
            logp, ent = grouped_logp_ent(scores, sizes, all_idx)
            with torch.no_grad():
                big = torch.tensor(np.concatenate(all_feats, axis=0), device=device)
                bc_scores = bc_policy(big)
            kl = grouped_kl(scores, bc_scores, sizes)          # 锚定BC, 防崩溃
            a_loss = -(logp * adv).mean() - args.ent_coef * ent.mean()
            c_loss = F.smooth_l1_loss(vals, ret_n)
            loss = a_loss + c_loss + args.kl_coef * kl
            kl_val = float(kl)
            if torch.isfinite(loss):
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value.parameters()), 1.0)
                opt.step()
        hist.append(stats)
        if (ep + 1) % log_every == 0:
            recent = hist[-log_every:]
            ar = np.mean([s['arrived'] / max(s['total'], 1) for s in recent]) * 100
            cf = np.mean([s['conflicts'] for s in recent])
            tx = np.mean([s['taxi'] / max(s['arrived'], 1) for s in recent])
            fu = np.mean([s['fuel'] / max(s['arrived'], 1) for s in recent])
            print(f'ep {ep+1:4d}: 到达率 {ar:5.1f}%  冲突 {cf:4.1f}  架均滑行 {tx:5.0f}s  架均油 {fu:5.1f}kg  '
                  f'KL {kl_val:.3f}  本回合 {stats["steps"]}步/{stats["arrived"]}到/{stats["stuck"]}卡  {time.time()-t_ep:.1f}s')

    torch.save({'policy': policy.state_dict(), 'value': value.state_dict()}, args.out)
    print(f'训练完成 → {args.out}')


if __name__ == '__main__':
    main()
