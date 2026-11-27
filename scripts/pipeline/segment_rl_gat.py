#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
segment_rl_gat.py —— 顺序策略的 GAT/注意力增强版(替代 segment_rl 的小 MLP)
=================================================================================
动机(用户 2026-09-01): 把顺序腿的候选打分从小 MLP 升级成【图注意力网络(GAT)】, 让策略"看得见图结构"→
  拥堵/绕行感知更好 → 整批加权成本更低(和 MARL 那套 GraphEncoder 思路一致, 但这里是单架顺序版)。

结构(自包含, 不依赖 MARL 的 graph_obs 的 MARL 专用维度):
  - 静态图张量: 节点特征[x,y,is_gate](3维), 边特征[length/300](1维), 双向边。整张滑行道图。
  - GATSeqPolicy: 两层 GATConv(带边特征)+残差 → 每节点嵌入 emb; 每个候选(段,剖面)打分 =
       MLP([候选特征(7) ⊕ emb[当前节点] ⊕ emb[段末节点] ⊕ emb[终点]]) → 分数。
       → 策略据此在图上"注意力式"地权衡朝终点/避绕行/选剖面。
  - GATValue: [emb[当前] ⊕ emb[终点] ⊕ (到终点距离,已用时间)] → 状态价值。
  复用 segment_rl 的 cand_features / RunNorm / update / sample_aircraft / 自适应课程 / A2C。
  ★评估/部署: 需 GAT 版 roll_batch(明天模型练好后再接 seg_marl_eval; 本脚本只负责训练出 seg_rl_gat.pth)。

远程(nohup 过夜):
  nohup python3 scripts/pipeline/segment_rl_gat.py --episodes 8000 --preference 0.5,0.5 --heavy_frac 0.5 --out seg_rl_gat.pth > train_gat.log 2>&1 &
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torch_geometric.nn import GATConv

from segment_model import SegmentModel
from segment_env import SegmentEnv
from segment_rl import (cand_features, RunNorm, update, sample_aircraft, N_FEAT,
                        features_for, build_ctx, N_FEAT_EXT)


def build_graph_tensors(sm, device):
    """整张滑行道图 → (节点特征[N,3], 边索引[2,2E], 边特征[2E,1], 节点id->行号)。静态, 训练前算一次。"""
    nodes = list(sm.G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    xy = np.array([sm.node_xy(n) for n in nodes], dtype=np.float32)
    ox, oy = float(xy[:, 0].min()), float(xy[:, 1].min())
    scale = max(float(xy[:, 0].max()) - ox, float(xy[:, 1].max()) - oy, 1.0)
    feat = []
    for n in nodes:
        x, y = sm.node_xy(n)
        nd = sm.xnodes.get(n)
        is_gate = 1.0 if (nd is not None and len(nd) > 6 and str(nd[6]) == 'gate') else 0.0
        feat.append([(x - ox) / scale, (y - oy) / scale, is_gate])
    src, dst, ea = [], [], []
    for u, v in sm.G.edges():
        L = float(sm.G[u][v]['length']) / 300.0
        src += [idx[u], idx[v]]; dst += [idx[v], idx[u]]; ea += [[L], [L]]   # 双向
    node_feat = torch.tensor(feat, dtype=torch.float32, device=device)
    edge_index = torch.tensor([src, dst], dtype=torch.long, device=device)
    edge_attr = torch.tensor(ea, dtype=torch.float32, device=device)
    return node_feat, edge_index, edge_attr, idx


class GATSeqPolicy(nn.Module):
    """两层 GAT(带边特征)+残差 → 节点嵌入; 候选打分 = MLP([候选特征 ⊕ emb当前 ⊕ emb段末 ⊕ emb终点])。"""
    def __init__(self, node_in=3, edge_in=1, emb=32, heads=4, cand_feat=N_FEAT, hid=128):
        super().__init__()
        self.g1 = GATConv(node_in, emb, heads=heads, concat=False, edge_dim=edge_in, add_self_loops=False)
        self.g2 = GATConv(emb, emb, heads=heads, concat=False, edge_dim=edge_in, add_self_loops=False)
        self.proj = nn.Linear(node_in, emb)
        self.norm = nn.LayerNorm(emb)
        self.act = nn.LeakyReLU(0.1)
        self.scorer = nn.Sequential(nn.Linear(cand_feat + 3 * emb, hid), nn.ReLU(),
                                    nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def encode(self, x, ei, ea):
        h = self.act(self.norm(self.g1(x, ei, edge_attr=ea) + self.proj(x)))
        h = self.act(self.g2(h, ei, edge_attr=ea) + h)
        return h                                             # [N, emb]

    def score(self, cf, e_cur, e_end, e_dest):
        K = cf.shape[0]
        x = torch.cat([cf, e_cur.unsqueeze(0).expand(K, -1), e_end,
                       e_dest.unsqueeze(0).expand(K, -1)], dim=1)
        return self.scorer(x).squeeze(-1)                    # [K]


class GATValue(nn.Module):
    def __init__(self, emb=32, hid=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * emb + 2, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, e_cur, e_dest, s2):
        return self.net(torch.cat([e_cur, e_dest, s2], dim=-1)).squeeze(-1)


def run_episode_gat(env, aircraft, policy, value, device, gt, sample=True, max_steps=80,
                    featfn=cand_features, fdim=N_FEAT):
    """跑一架(GAT版): 每回合编码一次静态图(带grad), 每步用 emb[cur/end/dest] + 候选特征打分。"""
    node_feat, ei, ea, idx = gt
    env.reset(aircraft)
    emb = policy.encode(node_feat, ei, ea)                   # [N, emb](供actor, 带grad)
    emb_d = emb.detach()                                     # 供critic(不推encoder)
    dest_i = idx[env.dest]
    logps, values, rewards, ents = [], [], [], []
    steps = 0
    while not env.done and steps < max_steps:
        cur_i = idx[env.cur]
        s2 = torch.tensor([env.sm.sp_dist(env.cur, env.dest) / 5000.0, env.total_time / 300.0],
                          dtype=torch.float32, device=device)
        cands = env.candidates()
        if not cands:
            rewards.append(-20.0); values.append(value(emb_d[cur_i], emb_d[dest_i], s2))
            logps.append(torch.zeros((), device=device)); ents.append(torch.zeros((), device=device))
            env.done = True; env.failed = True
            break
        _ctx = build_ctx(env, cands) if fdim > N_FEAT else None
        cf = torch.tensor(np.array([featfn(c, env, _ctx) for c in cands], dtype=np.float32), device=device)
        end_i = torch.tensor([idx.get(c['end'], cur_i) for c in cands], dtype=torch.long, device=device)
        scores = policy.score(cf, emb[cur_i], emb[end_i], emb[dest_i])
        dist = torch.distributions.Categorical(logits=scores)
        a = dist.sample() if sample else torch.argmax(scores)
        v = value(emb_d[cur_i], emb_d[dest_i], s2)
        r, done = env.step(cands[int(a)])
        logps.append(dist.log_prob(a)); values.append(v); rewards.append(r); ents.append(dist.entropy())
        steps += 1
    return logps, values, rewards, ents, (env.done and not env.failed), env.total_time, env.total_fuel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=8000)
    ap.add_argument('--preference', type=str, default='0.5,0.5')
    ap.add_argument('--out', type=str, default='seg_rl_gat.pth')
    ap.add_argument('--heavy_frac', type=float, default=0.5)
    ap.add_argument('--multiCosts', type=int, default=0, help='0=满10/20; 2=mc2')
    ap.add_argument('--emb', type=int, default=32)
    # ---- 以下均为【可选】开关, 全部留空/用默认 = 和原来完全一样的从零训练 ----
    ap.add_argument('--init', type=str, default='',
                    help='(可选)从已有 checkpoint 热启动, 如 BC 模仿预热出来的 seg_rl_gat_bc.pth; 空=从零训练')
    ap.add_argument('--lr_p', type=float, default=5e-4, help='策略学习率(微调时建议 1e-4, 别把模仿学到的东西冲掉)')
    ap.add_argument('--lr_v', type=float, default=1e-3, help='价值学习率')
    ap.add_argument('--max_d0', type=float, default=1200.0,
                    help='课程起始最大距离; 微调已会走路的策略时可直接给 5000 跳过课程')
    ap.add_argument('--feat_ext', action='store_true',
                    help='(可选)候选特征从 7 维扩到 11 维, 多出【拥堵感知】4 维'
                         '(候选数/局部占用/下游占用/自身延误比)。不开=原来的 7 维。'
                         '换了维度必须从零重训, 不能 --init 老模型')
    ap.add_argument('--strict_cost', action='store_true', help='(可选, 默认关)段成本模型对齐我们实跑的那版 NAMOA*: (a)拐进来>=30deg的单边段按 turn 算(恒速5.14, 不查dbase); (b)末段用 straight 而不是 hold(不减速到0)。不开=历史行为(成本系统性偏低约1.5个百分点) 训练和评估必须用同一个!')
    args = ap.parse_args()
    pt, pf = [float(x) for x in args.preference.split(',')]
    mc = args.multiCosts if args.multiCosts > 0 else None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42); np.random.seed(42); rng = random.Random(42)
    print(f'=== GAT顺序策略训练 (device={device}, 偏好 t{pt}/f{pf}, emb{args.emb}, '
          f'剖面={"mc"+str(args.multiCosts) if args.multiCosts>0 else "满10/20"}, heavy_frac{args.heavy_frac}) ===')

    sm = SegmentModel()
    env = SegmentEnv(sm, preference=(pt, pf, 0), multiCosts=mc,
                     strict_turn=args.strict_cost, hold_at_dest=not args.strict_cost)
    gt = build_graph_tensors(sm, device)
    print(f'图张量: {gt[0].shape[0]} 节点 / {gt[1].shape[1]} 有向边')
    FDIM = N_FEAT_EXT if args.feat_ext else N_FEAT
    FEATFN = features_for(FDIM)
    print(f'  候选特征: {FDIM} 维 ({"含拥堵感知" if args.feat_ext else "原版"})')
    policy = GATSeqPolicy(emb=args.emb, cand_feat=FDIM).to(device)
    value = GATValue(emb=args.emb).to(device)
    if args.init and os.path.exists(args.init):        # (可选)热启动: BC 模仿预热 -> RL 微调
        ck = torch.load(args.init, map_location=device)
        if ck.get('emb', args.emb) != args.emb:
            args.emb = ck['emb']
            policy = GATSeqPolicy(emb=args.emb).to(device)
            value = GATValue(emb=args.emb).to(device)
            print(f'  ! 按 init 的 emb={args.emb} 重建网络')
        policy.load_state_dict(ck['policy'])
        if 'value' in ck:
            value.load_state_dict(ck['value'])
        print(f'  已从 {args.init} 热启动 (BC-then-RL); 建议配 --lr_p 1e-4 --max_d0 5000')
    elif args.init:
        print(f'  ! --init {args.init} 不存在, 退回从零训练')
    opt_p = torch.optim.Adam(policy.parameters(), lr=args.lr_p)
    opt_v = torch.optim.Adam(value.parameters(), lr=args.lr_v)
    ret_norm = RunNorm()

    arrived_hist, cost_hist = [], []
    max_d = args.max_d0
    for ep in range(args.episodes):
        sm.reset_time_windows()
        ac = sample_aircraft(sm, rng, 300.0, max_d, args.heavy_frac)
        if ac is None:
            continue
        logps, values, rewards, ents, arrived, tt, ff = run_episode_gat(
            env, ac, policy, value, device, gt, featfn=FEATFN, fdim=FDIM)
        update(logps, values, rewards, ents, opt_p, opt_v, ret_norm)
        arrived_hist.append(1 if arrived else 0)
        if arrived:
            cost_hist.append(pt * tt + pf * ff)
        if (ep + 1) % 20 == 0:
            ar = np.mean(arrived_hist[-50:]) * 100
            avg = np.mean(cost_hist[-50:]) if cost_hist else float('nan')
            print(f'ep {ep+1:4d}: 课程max_d={max_d:5.0f}m  近50到达率 {ar:5.1f}%  近50加权成本 {avg:7.1f}', flush=True)
            if ar >= 60.0 and max_d < 5000.0:
                max_d = min(max_d * 1.35, 5000.0)
                print(f'         >> 掌握了, 课程加长 max_d={max_d:.0f}m', flush=True)

    torch.save({'policy': policy.state_dict(), 'value': value.state_dict(),
                'emb': args.emb, 'cand_feat': FDIM, 'kind': 'gat_seq'}, args.out)
    print(f'\n训练完成, GAT顺序策略存 {args.out}')
    print('看到达率往100%走、加权成本往下走 = GAT策略学会了"看图结构选段+剖面"(比小MLP更强的拥堵/绕行感知)。')
    print('★下一步(明天): 给 seg_marl_eval 接 GAT版 roll_batch 评估这个模型。')


if __name__ == '__main__':
    main()
