#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第3步:用 RL 策略替代贪心 —— 学着选 (段, 速度剖面)
=================================================================================
单架顺序建路径的 RL(替代 NAMOA* 的搜索): 在每个决策点, 对 SegmentEnv.candidates() 给出的
每个候选(段+剖面)打分 → softmax 采样(训练)/argmax(评估)。奖励 = 环境算好的
−(段时间×偏好 + 段油耗×偏好) + 到达。冲突不用学(时间窗口构造上保证)。

用候选级打分的 actor-critic(轻量, 比 GAT/GCN 快, 先跑通; 之后可换 GAT/GCN)。
复用调稳的回报归一化 + 优势归一化。

在远程项目根目录跑:  python3 scripts/pipeline/segment_rl.py --episodes 400
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from segment_model import SegmentModel
from segment_env import SegmentEnv


# 候选特征已抽到 segment_rl_feat(不依赖 torch, 好让本地做重放自检); 这里原样再导出, 老调用点不用改。
from segment_rl_feat import (cand_features, cand_features_ext, build_ctx,   # noqa: F401
                             features_for, N_FEAT, N_FEAT_EXT)


class Policy(nn.Module):
    """给每个候选打一个分(共享 MLP), 再对所有候选 softmax。"""
    def __init__(self, in_dim=N_FEAT, hid=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, feats):        # feats: [K, N_FEAT] -> [K] 分数
        return self.net(feats).squeeze(-1)


class Value(nn.Module):
    """状态价值: 用 [到终点距离, 已用时间] 估计。"""
    def __init__(self, hid=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, s):            # s: [2] -> scalar
        return self.net(s).squeeze(-1)


class RunNorm:
    def __init__(self):
        self.mean = 0.0; self.var = 1.0; self.count = 1e-4

    def update(self, x):
        bm = float(x.mean()); bv = float(x.var(unbiased=False)); bn = x.numel()
        d = bm - self.mean; tot = self.count + bn
        self.mean += d * bn / tot
        self.var = (self.var * self.count + bv * bn + d * d * self.count * bn / tot) / tot
        self.count = tot

    def norm(self, x):
        return (x - self.mean) / (self.var ** 0.5 + 1e-8)


def state_vec(env, device):
    return torch.tensor([env.sm.sp_dist(env.cur, env.dest) / 5000.0, env.total_time / 300.0],
                        dtype=torch.float32, device=device)


def run_episode(env, aircraft, policy, value, device, sample=True, max_steps=80):
    """跑一架: 建路径, 返回轨迹(log_prob, value, reward)。"""
    env.reset(aircraft)
    logps, values, rewards, ents = [], [], [], []
    steps = 0
    while not env.done and steps < max_steps:
        cands = env.candidates()
        if not cands:
            rewards.append(-20.0); values.append(value(state_vec(env, device)))
            logps.append(torch.zeros((), device=device)); ents.append(torch.zeros((), device=device))
            env.done = True; env.failed = True
            break
        feats = torch.tensor(np.array([cand_features(c, env) for c in cands], dtype=np.float32), device=device)
        scores = policy(feats)
        dist = torch.distributions.Categorical(logits=scores)
        idx = dist.sample() if sample else torch.argmax(scores)
        v = value(state_vec(env, device))
        r, done = env.step(cands[int(idx)])
        logps.append(dist.log_prob(idx)); values.append(v)
        rewards.append(r); ents.append(dist.entropy())
        steps += 1
    return logps, values, rewards, ents, (env.done and not env.failed), env.total_time, env.total_fuel


def update(logps, values, rewards, ents, opt_p, opt_v, ret_norm, gamma=0.99, ent_coef=0.01):
    if not rewards:
        return
    dev = values[0].device
    G = 0.0; rets = []
    for r in reversed(rewards):
        G = r + gamma * G; rets.insert(0, G)
    ret = torch.tensor(rets, dtype=torch.float32, device=dev)
    ret_norm.update(ret); ret_n = ret_norm.norm(ret)
    val = torch.stack(values); logp = torch.stack(logps); ent = torch.stack(ents)
    adv = (ret_n - val).detach()
    if adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    a_loss = -(logp * adv).mean() - ent_coef * ent.mean()
    c_loss = F.smooth_l1_loss(val, ret_n)
    loss = a_loss + c_loss
    if not torch.isfinite(loss):
        return
    opt_p.zero_grad(); opt_v.zero_grad(); loss.backward()
    for opt in (opt_p, opt_v):
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
    opt_p.step(); opt_v.step()


def sample_aircraft(sm, rng, min_d=300.0, max_d=1500.0, heavy_frac=0.5):
    """按当前课程难度(距离范围 [min_d, max_d])随机取一对连通起终点。
    heavy_frac: 采 heavy(20剖面)的比例; 其余 medium(10剖面)。
    ★修(2026-08-31): 原来写死 medium → 策略从没见过 heavy; 评估窗多为 heavy 时泛化吃亏。
       现在按比例采 heavy, 让策略真正学到 heavy 的 20 剖面权衡。"""
    nodes = list(sm.G.nodes())
    wc = 'heavy' if rng.random() < heavy_frac else 'medium'
    for _ in range(120):
        s, d = rng.choice(nodes), rng.choice(nodes)
        if s != d:
            dd = sm.sp_dist(s, d)
            if min_d <= dd <= max_d:
                return {'id': 'a', 'start': s, 'end': d, 'weight_class': wc,
                        'type': 'departure', 'start_time': 0.0}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=1000)
    ap.add_argument('--preference', type=str, default='0.5,0.5')
    ap.add_argument('--out', type=str, default='seg_rl_policy.pth')
    ap.add_argument('--multiCosts', type=int, default=0,
                    help='0=按机型用满dbase(medium10/heavy20, 忠实参考实现, B用); 2=mc2(和NAMOA* mc2干净对比A用)。训练与评估的mc必须一致!')
    ap.add_argument('--heavy_frac', type=float, default=0.5,
                    help='训练时采 heavy(20剖面)的比例; 其余 medium。原版=0(全medium, 从没学heavy); 留出窗多heavy故建议0.5~0.6')
    args = ap.parse_args()
    pt, pf = [float(x) for x in args.preference.split(',')]
    mc = args.multiCosts if args.multiCosts > 0 else None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42); np.random.seed(42); rng = random.Random(42)
    print(f'=== 第3步: 单架路径 RL 训练 (device={device}, 偏好 t{pt}/f{pf}, 剖面={"mc"+str(args.multiCosts) if args.multiCosts>0 else "满10/20"}) ===')

    sm = SegmentModel()
    env = SegmentEnv(sm, preference=(pt, pf, 0), multiCosts=mc)
    policy = Policy().to(device); value = Value().to(device)
    opt_p = torch.optim.Adam(policy.parameters(), lr=1e-3)
    opt_v = torch.optim.Adam(value.parameters(), lr=1e-3)
    ret_norm = RunNorm()

    arrived_hist, cost_hist = [], []
    max_d = 1200.0                        # 课程起点: 先训短程(RL能撞到终点、学得会)
    for ep in range(args.episodes):
        sm.reset_time_windows()          # 单架训练: 每回合清空时间窗(先学导航+选剖面)
        ac = sample_aircraft(sm, rng, 300.0, max_d, args.heavy_frac)
        if ac is None:
            continue
        logps, values, rewards, ents, arrived, tt, ff = run_episode(env, ac, policy, value, device)
        update(logps, values, rewards, ents, opt_p, opt_v, ret_norm)
        arrived_hist.append(1 if arrived else 0)
        if arrived:
            cost_hist.append(pt * tt + pf * ff)
        if (ep + 1) % 20 == 0:
            ar = np.mean(arrived_hist[-50:]) * 100
            avg_cost = np.mean(cost_hist[-50:]) if cost_hist else float('nan')
            print(f'ep {ep+1:4d}: 课程max_d={max_d:5.0f}m  近50到达率 {ar:5.1f}%  近50到达者平均加权成本 {avg_cost:7.1f}')
            # 自适应课程: 当前难度掌握了(到达率高)就加长, 逐步逼近全图规模
            if ar >= 60.0 and max_d < 5000.0:
                max_d = min(max_d * 1.35, 5000.0)
                print(f'         >> 掌握了, 课程加长到 max_d={max_d:.0f}m')

    torch.save({'policy': policy.state_dict(), 'value': value.state_dict()}, args.out)
    print(f'\n训练完成, 模型存 {args.out}')
    print('看到达率往100%走、加权成本往下走 = RL 学会了"导航到终点 + 选省成本的段和剖面"(替代NAMOA*搜索)。')


if __name__ == '__main__':
    main()
