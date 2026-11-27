#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gat_eval.py —— 单独评估 GAT 顺序策略(seg_rl_gat.pth), 用和 seg_marl_eval --bootstrap 完全相同的窗
=================================================================================
只算 SEQ-GAT 一条(到达/冲突/时间/油/墙钟, 均值±CI), 不重跑多方(省时), 直接对比 MLP 的 SEQ-10/20(均值 12039/6138)。
★同窗保证: 逐字复用 seg_marl_train.sample_window + 同 seed(1000+i) + 同过滤 → 与那次 12 窗 bootstrap 完全一致。
路由: 贪心-GAT 主排 + 出发时刻推迟 + 极端策略随机重启(和顺序腿同套 learned 兜底; 未接成本最优搜索兜底, 影响≈噪声)。
用法(HPC): python3 scripts/pipeline/gat_eval.py --model seg_rl_gat.pth --bootstrap 12 --after_frac 0.9 --max_aircraft 50
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from segment_model import SegmentModel
from segment_env import SegmentEnv
from segment_rl import cand_features, features_for, build_ctx, N_FEAT
from segment_rl_gat import GATSeqPolicy, build_graph_tensors
from seg_marl_train import load_real_aircraft, sample_window
from sp_baseline import _conflicts_by_overlap


def _ci(a):
    a = np.array(a, dtype=float)
    m = float(a.mean())
    if len(a) < 2:
        return m, m, m
    h = 1.96 * float(a.std(ddof=1)) / np.sqrt(len(a))
    return m, m - h, m + h


def build_path_gat(env, aircraft, policy, gt, device, stochastic=False, max_steps=120,
                   featfn=cand_features, fdim=N_FEAT, ctg=None, ctg_k=0, Hd=None,
                   ctg_calib=False, ctg_lam=0.0, ctg_hard=False):
    """贪心/采样 GAT 建一架路径(和 segment_rl_gat.run_episode_gat 同一套打分)。返回 env。

    ctg/ctg_k(可选, 默认关 -> 行为和以前【逐位一致】): 代价预测模型重排。
      策略先给出打分, 取【前 ctg_k 个】候选, 再按 Bellman 式的 g+h 挑:
          g = 这一段的加权成本(真值, 不是预测)
          h = 预测的"从段末到终点还要多少"
      ★ 为什么是重排 top-k 而不是直接全用 g+h:
        h 是在【专家路径上的状态】训出来的; 贪心走出去以后会进入分布外的状态, 那里 h 不可信
        (BC 的经典分布漂移问题)。让策略先把候选收敛到"像专家会走的那几个", h 只在其中打破平局,
        就把 h 的使用限制在它见过的分布附近。ctg_k=1 等价于完全不用 h(退回原策略)。"""
    node_feat, ei, ea, idx = gt
    env.reset(aircraft)
    with torch.no_grad():
        emb = policy.encode(node_feat, ei, ea)
    dest_i = idx.get(env.dest, 0)
    steps = 0
    holds = 0
    while not env.done and steps < max_steps:
        cur_i = idx.get(env.cur, 0)
        cands = env.candidates()
        if not cands:
            if holds < 40 and env.hold_to_next_free():
                holds += 1
                continue
            env.done = True
            env.failed = True
            break
        _ctx = build_ctx(env, cands) if fdim > N_FEAT else None
        cf = torch.tensor(np.array([featfn(c, env, _ctx) for c in cands], dtype=np.float32), device=device)
        end_i = torch.tensor([idx.get(c['end'], cur_i) for c in cands], dtype=torch.long, device=device)
        with torch.no_grad():
            scores = policy.score(cf, emb[cur_i], emb[end_i], emb[dest_i])
        if stochastic:
            a = int(torch.distributions.Categorical(logits=scores).sample().item())
        elif ctg is not None and ctg_k > 1 and len(cands) > 1 and (ctg_lam > 0 or ctg_hard):
            k = min(int(ctg_k), len(cands))
            top = torch.topk(scores, k).indices.tolist()          # 策略先筛(也是省算力)
            pt, pf = env.pref[0], env.pref[1]
            gh = [(pt * cands[i]['time'] + pf * cands[i]['fuel'])
                  + ctg.h_after(env, cands[i], Hd, calib=ctg_calib) for i in top]
            if ctg_hard:
                # 【硬替换】2026-09-09 夜跑实测: 灾难(+11%~+55%)。
                # 根因: base 重启 0 次, 加了它每窗 40-50 架里 7-13 架排不进去走随机重启。
                # 因为 BC 策略的 top-1 里编码了【可行性】(哪条路走下去还排得进时间窗),
                # 而 h 估的是"假设你能到终点还要多少", 对"这一拐会走进死胡同"毫无概念。
                # 硬替换 = 把策略学到的可行性知识整个扔掉。留这个分支只为复现那次结果。
                a = top[int(np.argmin(np.asarray(gh)))]
            else:
                # 【软混合】策略的可行性知识【始终在场】, h 只在策略近乎无所谓时才起作用。
                # 两边各自在 top-k 内做 z 标准化 -> lam 有可解释的尺度(1.0 = 等权)。
                ps = scores[top].cpu().numpy().astype(float)
                gv = np.asarray(gh, dtype=float)
                ps = (ps - ps.mean()) / max(ps.std(), 1e-6)
                gv = (gv - gv.mean()) / max(gv.std(), 1e-6)
                a = top[int(np.argmax(ps - ctg_lam * gv))]        # lam=0 时严格等于策略 argmax
        else:
            a = int(torch.argmax(scores).item())
        env.step(cands[a])
        steps += 1
    env.n_holds = holds        # 只读统计: 这一架原地等了几次(纯记账, 不参与任何决策 -> 行为逐位不变)
    return env


def roll_batch_gat(sm, env, policy, gt, device, aircraft, max_postpone=10, max_restart=12,
                   featfn=cand_features, fdim=N_FEAT, ctg=None, ctg_k=0, hd_all=None,
                   ctg_calib=False, ctg_lam=0.0, ctg_hard=False):
    """顺序滚动(GAT建路径+预留), 贪心主排+推迟+极端随机重启。返回统计(边重叠冲突口径, 同顺序腿)。"""
    sm.reset_time_windows()
    arrived = 0
    taxi = 0.0
    fuel = 0.0
    all_res = []
    postponed = 0
    restarted = 0
    t0 = time.time()
    for ac in aircraft:
        base_t = float(ac.get('start_time', 0.0))
        e = None
        how = 'fail'
        Hd = hd_all.get(str(ac['end'])) if hd_all else None     # 下界表按终点分列
        if ctg is not None:
            env.reset(dict(ac, start_time=base_t)); ctg.reset(env)   # 每架重算一次"场面繁忙度"
        for ext in range(0, max_postpone + 1):                 # 贪心-GAT 主排 + 推迟
            act = dict(ac); act['start_time'] = base_t + ext * 60.0
            e = build_path_gat(env, act, policy, gt, device, stochastic=False, featfn=featfn, fdim=fdim,
                               ctg=ctg, ctg_k=ctg_k, Hd=Hd, ctg_calib=ctg_calib,
                               ctg_lam=ctg_lam, ctg_hard=ctg_hard)
            if e.done and not e.failed:
                how = 'greedy' if ext == 0 else 'postpone'
                break
        if not (e.done and not e.failed):                       # 极端: 策略随机重启
            found = False
            for ext in range(0, max_postpone + 1):
                act = dict(ac); act['start_time'] = base_t + ext * 60.0
                for _k in range(max_restart):
                    e = build_path_gat(env, act, policy, gt, device, stochastic=True, featfn=featfn, fdim=fdim)
                    if e.done and not e.failed:
                        how = 'sample'
                        found = True
                        break
                if found:
                    break
        if e is not None and e.done and not e.failed:
            arrived += 1
            taxi += e.total_time
            fuel += e.total_fuel
            for (u, v, itv) in e.path_reservations:
                all_res.append((frozenset((u, v)), itv[0], itv[1], ac['id']))
            e.commit()
            if how == 'postpone':
                postponed += 1
            elif how == 'sample':
                restarted += 1
    return {'arrived': arrived, 'total': len(aircraft), 'taxi': taxi, 'fuel': fuel,
            'conflicts': _conflicts_by_overlap(all_res), 'elapsed': time.time() - t0,
            'postponed': postponed, 'restarted': restarted}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='seg_rl_gat.pth')
    ap.add_argument('--bootstrap', type=int, default=12)
    ap.add_argument('--after_frac', type=float, default=0.9)
    ap.add_argument('--window', type=float, default=3600.0)
    ap.add_argument('--max_aircraft', type=int, default=50)
    ap.add_argument('--preference', default='0.5,0.5')
    ap.add_argument('--seq_mlp', default='', help='给了则同窗也跑MLP顺序(seg_rl_policy_1020.pth)+SP-A, 出【配对差±CI】(消窗方差, 真判优劣)')
    ap.add_argument('--ctg', default='', help='(可选)代价预测模型 .pth, 不给则完全退回原行为')
    ap.add_argument('--ctg_k', type=int, default=3, help='策略打分前 K 个候选交给 g+h 重排; 1=不用')
    ap.add_argument('--ctg_lambda', type=float, default=0.0,
                    help='软混合权重: score = z(策略分) - lam*z(g+h)。0=严格等于不用h; 1.0=等权。'
                         '这才是"让h打破平局"的正确形式 —— 策略的可行性知识始终在场')
    ap.add_argument('--ctg_hard', action='store_true',
                    help='(只为复现)硬替换: top-k 内直接按 g+h 取最小。实测灾难, 别用')
    ap.add_argument('--ctg_calib', action='store_true',
                    help='重排时用校准后的 h(默认用未校准的 —— 排序要最准, 不要最保守)')
    ap.add_argument('--strict_cost', action='store_true',
                    help='(可选, 默认关)把段成本模型对齐我们实跑的那版 NAMOA*: '
                         '(a)拐进来>=30deg的单边段按 turn 算(恒速5.14, 不查dbase); (b)末段用 straight 而不是 hold(不减速到0)。'
                         '不开=保留历史行为(会把成本系统性算低约1.5个百分点)')
    args = ap.parse_args()
    ST, HD = args.strict_cost, (not args.strict_cost)
    pt, pf = [float(x) for x in args.preference.split(',')]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sm = SegmentModel()
    env = SegmentEnv(sm, preference=(pt, pf, 0), multiCosts=None,   # 满 10/20
                     strict_turn=ST, hold_at_dest=HD)
    gt = build_graph_tensors(sm, device)
    ckpt = torch.load(args.model, map_location=device)
    FDIM = int(ckpt.get('cand_feat', N_FEAT))
    FEATFN = features_for(FDIM)
    policy = GATSeqPolicy(emb=ckpt.get('emb', 32), cand_feat=FDIM).to(device)
    policy.load_state_dict(ckpt['policy'])
    policy.eval()
    print(f'=== GAT顺序策略 单独bootstrap评估: {args.bootstrap}窗(同seed1000+i=与多方bootstrap同窗) '
          f'权重({pt},{pf}) 剖面满10/20 device={device} '
          f'成本模型={"对齐NAMOA*(strict)" if args.strict_cost else "历史(旧)"} ===')
    print(f'  图张量: {gt[0].shape[0]}节点/{gt[1].shape[1]}有向边; 模型 {args.model}\n')

    pair = bool(args.seq_mlp) and os.path.exists(args.seq_mlp)
    if pair:
        from seg_marl_eval import run_sequential_seg
        from sp_baseline import run_sp_reserve
        print(f'  配对模式: 同窗也跑 MLP({args.seq_mlp}) + SP-A, 出配对差±CI\n')

    ac_all = load_real_aircraft(sm)
    times = [a['start_time'] for a in ac_all]
    t_lo, t_hi = times[0], float(np.quantile(times, args.after_frac))
    S = {'arr': [], 'conf': [], 'taxi': [], 'fuel': [], 'wall': []}
    # 配对差(同窗): GAT − MLP, GAT − SP-A(加权成本 pt·时间+pf·油, 以及分项)
    P = {'g_m_cost': [], 'g_s_cost': [], 'g_m_fuel': [], 'g_s_fuel': [], 'g_m_time': [], 'g_s_time': []}
    CTG_M = HD_ALL = None
    if args.ctg:
        from ctg_infer import load_ctg
        from heur import readDict
        HD_ALL = readDict('data/heur_hkg.csv')
        CTG_M = load_ctg(args.ctg, sm)
        if CTG_M is not None:
            _m = '硬替换(实测灾难)' if args.ctg_hard else f'软混合 lam={args.ctg_lambda}'
            print(f'  代价重排: top-{args.ctg_k}, {_m}, h={"校准" if args.ctg_calib else "未校准"}')

    for i in range(args.bootstrap):
        win = sample_window(ac_all, t_lo, t_hi, args.window, args.max_aircraft // 2, args.max_aircraft, random.Random(1000 + i))
        if not win:
            continue
        win = [a for a in win if a['start'] in sm.G and a['end'] in sm.G and a['start'] != a['end']]
        if len(win) < 5:
            continue
        r = roll_batch_gat(sm, env, policy, gt, device, win, featfn=FEATFN, fdim=FDIM,
                           ctg=CTG_M, ctg_k=args.ctg_k, hd_all=HD_ALL, ctg_calib=args.ctg_calib,
                           ctg_lam=args.ctg_lambda, ctg_hard=args.ctg_hard)
        S['arr'].append(r['arrived'] / max(r['total'], 1) * 100)
        S['conf'].append(r['conflicts']); S['taxi'].append(r['taxi'])
        S['fuel'].append(r['fuel']); S['wall'].append(r['elapsed'])
        line = (f"  窗{i+1:2d}/{args.bootstrap}({len(win)}架): GAT {r['arrived']}/{r['total']} 冲{r['conflicts']} "
                f"t{r['taxi']:.0f} f{r['fuel']:.0f} {r['elapsed']:.0f}s(推{r['postponed']}/重{r['restarted']})")
        if pair:
            m = run_sequential_seg(sm, win, args.seq_mlp, device, multiCosts=None,
                                   strict_turn=ST, hold_at_dest=HD)
            s = run_sp_reserve(sm, win, pref=(pt, pf), strict_turn=ST, hold_at_dest=HD)
            gc = pt * r['taxi'] + pf * r['fuel']; mc = pt * m['taxi'] + pf * m['fuel']; sc = pt * s['taxi'] + pf * s['fuel']
            P['g_m_cost'].append(gc - mc); P['g_s_cost'].append(gc - sc)
            P['g_m_time'].append(r['taxi'] - m['taxi']); P['g_s_time'].append(r['taxi'] - s['taxi'])
            P['g_m_fuel'].append(r['fuel'] - m['fuel']); P['g_s_fuel'].append(r['fuel'] - s['fuel'])
            line += f" | MLP t{m['taxi']:.0f}f{m['fuel']:.0f} | SP-A t{s['taxi']:.0f}f{s['fuel']:.0f}"
        print(line, flush=True)

    print('\n' + '=' * 84)
    a = _ci(S['arr']); c = _ci(S['conf']); t = _ci(S['taxi']); f = _ci(S['fuel']); w = _ci(S['wall'])
    print(f"SEQ-GAT {len(S['arr'])}窗 均值[95%CI]:")
    print(f"  到达率% {a[0]:5.1f}[{a[1]:.1f},{a[2]:.1f}]   冲突 {c[0]:.1f}[{c[1]:.1f},{c[2]:.1f}]")
    print(f"  时间s   {t[0]:7.0f}[{t[1]:.0f},{t[2]:.0f}]   油kg {f[0]:6.0f}[{f[1]:.0f},{f[2]:.0f}]   墙钟 {w[0]:.1f}s/批")
    if pair:
        print(f'{"-"*84}')
        print('★配对差(同窗 GAT−对手, 负=GAT更省; CI不含0=显著):')
        for lab, kt, kf, kc in [('vs MLP', 'g_m_time', 'g_m_fuel', 'g_m_cost'), ('vs SP-A', 'g_s_time', 'g_s_fuel', 'g_s_cost')]:
            dt = _ci(P[kt]); df = _ci(P[kf]); dc = _ci(P[kc])
            sig = '显著✓GAT更省' if dc[2] < 0 else ('显著✗GAT更差' if dc[1] > 0 else '不显著(含0=打平)')
            print(f'  {lab:7s}: Δ时间 {dt[0]:+7.0f}[{dt[1]:+.0f},{dt[2]:+.0f}]  Δ油 {df[0]:+6.0f}[{df[1]:+.0f},{df[2]:+.0f}]  '
                  f'Δ加权 {dc[0]:+7.0f}[{dc[1]:+.0f},{dc[2]:+.0f}] {sig}')
    print('=' * 84)
    print('读法: 配对差CI不含0且为负=GAT真比对手省(消掉了窗方差); 含0=打平(差异是噪声)。')


if __name__ == '__main__':
    main()
