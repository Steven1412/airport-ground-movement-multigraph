#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
段版 MARL 训练【完全同步边版】—— GAT图注意力编码器 + CTDE中心化critic + GAE + 23维完整特征
=================================================================================
和 seg_marl_train.py(轻量MLP版)的区别: 这里把边版(marl_train.py + networks.py + graph_obs.py)
的【全套机制】搬到段版 env 上, 只差"边→段 + 真实曲线", 其余一模一样:
  - 图观测: 复用 graph_obs.GraphObsBuilder(节点特征3维 + 每架边特征28维=最近4架×7)。
  - 编码器: 复用 networks.GraphEncoder(残差GAT[3→256,heads=4,edge_dim=28] + GCN[256→8])。
  - 候选打分: [23维完整数值特征] + [当前节点GAT嵌入8] + [候选段末节点GAT嵌入8] = 39 → 打分头。
  - CTDE: critic 输入再拼 global_state_features(8) → 全局value基线。
  - GAE: 广义优势估计(半MDP口径, 每次决策一个transition)。
  - BC: 在线训 编码器+打分头 模仿贪心路由(只教方向, 速度放开)。RL阶段冻结编码器、训头(省显存)。

需要: pip install torch_geometric
用法(远程项目根):
  python3 scripts/pipeline/seg_marl_train_gat.py --episodes 300 --bc_epochs 12 --multi_window --c_fuel 1 --f_conflict 40 --c_prox 3
"""
import argparse
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import aircraft_params as ap
from segment_model import SegmentModel
from seg_marl_env import SegMarlEnv
from seg_marl_train import (N_FEAT, agent_ctx, cand_features, hold_cand,
                            load_real_aircraft, sample_window, synth_window)

EMB = config.GCN_OUT                      # GAT/GCN 输出的节点嵌入维度(=8)
GLOBAL = getattr(config, 'GLOBAL_FEAT_DIM', 8)
ACT_IN = N_FEAT + 2 * EMB                 # 打分头输入: 23 + 8(当前节点) + 8(候选段末) = 39
CRIT_IN = N_FEAT + 2 * EMB + GLOBAL       # critic头输入: 39 + 8全局 = 47

try:
    import torch.nn as _nn

    class ScoreHead(_nn.Module):
        """候选/价值打分头(MLP)。模块级, 训练和评估复用同一结构。输出 [.] (已 squeeze)。"""
        def __init__(self, in_dim, hid=64):
            super().__init__()
            self.net = _nn.Sequential(_nn.Linear(in_dim, hid), _nn.LeakyReLU(0.1),
                                      _nn.Linear(hid, hid), _nn.LeakyReLU(0.1), _nn.Linear(hid, 1))

        def forward(self, x):
            return self.net(x).squeeze(-1)
except ImportError:
    ScoreHead = None


def ScoreHead_factory(in_dim, hid=64):
    return ScoreHead(in_dim, hid)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--episodes', type=int, default=300)
    ap_.add_argument('--bc_epochs', type=int, default=12)
    ap_.add_argument('--bc_smooth', type=float, default=0.05)
    ap_.add_argument('--multi_window', action='store_true')
    ap_.add_argument('--min_aircraft', type=int, default=40)
    ap_.add_argument('--max_aircraft', type=int, default=50)
    ap_.add_argument('--window', type=float, default=3600.0)
    ap_.add_argument('--train_frac', type=float, default=0.9)
    ap_.add_argument('--gamma', type=float, default=0.99)
    ap_.add_argument('--gae_lambda', type=float, default=0.95)
    ap_.add_argument('--lr', type=float, default=1e-3)
    ap_.add_argument('--rl_lr', type=float, default=3e-4)
    ap_.add_argument('--ent_coef', type=float, default=0.01)
    ap_.add_argument('--kl_coef', type=float, default=0.05,
                     help='RL锚定BC策略的KL(防长训漂移崩溃; 0=不锚)')
    ap_.add_argument('--c_fuel', type=float, default=1.0)
    ap_.add_argument('--step_penalty', type=float, default=1.5)
    ap_.add_argument('--f_conflict', type=float, default=40.0)
    ap_.add_argument('--c_prox', type=float, default=3.0)
    ap_.add_argument('--train_encoder_rl', action='store_true',
                     help='RL阶段也训编码器(更慢更吃显存; 默认BC训完冻结, 只训头)')
    ap_.add_argument('--device', type=str, default='cuda')
    ap_.add_argument('--out', type=str, default='seg_marl_gat.pth')
    ap_.add_argument('--max_steps', type=int, default=2600)
    ap_.add_argument('--ref_env', action='store_true',
                     help='(2026-09-25, 8 算法表第 8 行)用 marl_t8.SegMarlEnvM: 菜单=参考实现 mc 选的剖面、段类型同我们的路由器、'
                          '停车按 参考实现 怠速油+起步惩罚、冲突=同边时段重叠、奖励=-(0.5时间+0.5油)。不给 = 原环境(行为逐位不变)')
    ap_.add_argument('--mc', type=int, default=2, help='--ref_env 的每段剖面数')
    ap_.add_argument('--preference', default='0.5,0.5',
                     help='(可选, 2026-10-20) --ref_env 的(时间, 油)权重; 不给 = 0.5,0.5(原行为逐位不变)')
    ap_.add_argument('--hold_cap', type=int, default=0,
                     help='(09-26)训练时连续停车最多几次, 之后这一步不给"等待"选项(同评估 pick_action 的 hold_cap=3)。'
                          '0 = 不限(原行为)。★09-25 grid-32 实测: 不限时策略学会"一有冲突风险就停、一直停", '
                          '第 160~180 回合到达率跌到 44~48%%、KL 2.6~2.9, 每回合跑满步数上限')
    ap_.add_argument('--val_every', type=int, default=0,
                     help='(09-26)每 N 回合在【训练期里】固定的几个窗上 argmax 验证一次, 只存验证最好的模型到 --out,'
                          ' 最后一回合的另存 <out>.final.pth。0 = 不验证、只存最后一回合(原行为)')
    ap_.add_argument('--val_n', type=int, default=2, help='验证窗个数(训练期内固定抽, 不碰测试期)')
    ap_.add_argument('--no_revisit', action='store_true',
                     help='(09-26)训练时也不许走回头路(段末 = 已去过的路口的候选删掉, 全删光就不删), 同评估的 mask_visited。'
                          '不给 = 原行为。★grid-32 曲线: 第 30~50 回合 KL 0.27->2.0 开始崩, 到达率跌到 44~50%%、冲突反而很低'
                          ' = 飞机靠原地停/兜圈子躲冲突')
    ap_.add_argument('--stop_arr', type=float, default=0.0,
                     help='(09-26)连续两次验证到达率低于这个值就提前停训(已存的最好模型不受影响)。0 = 不停(原行为)')
    ap_.add_argument('--train_until', type=float, default=0.0,
                     help='训练窗只从这个时刻(绝对秒)之前抽 —— 时间切分: 训练用之前、测试用之后。'
                          '0 = 原来的按 --train_frac 分位数切')
    args = ap_.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from networks import GraphEncoder, PYG_OK
    from graph_obs import GraphObsBuilder
    if not PYG_OK:
        sys.exit('需要 torch_geometric: pip install torch_geometric')

    device = torch.device(args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    torch.manual_seed(42); np.random.seed(42); rng = random.Random(42)
    print(f'=== 段版 MARL【GAT+CTDE+GAE 完全同步边版】(device={device}) ===')
    print(f'    打分头输入 {ACT_IN} (=23特征+8当前+8段末); critic输入 {CRIT_IN} (+8全局)')

    encoder = GraphEncoder().to(device)      # 复用边版 残差GAT+GCN(和边版逐字节同一个类)
    actor_head = ScoreHead(ACT_IN).to(device)
    critic_head = ScoreHead(CRIT_IN).to(device)

    sm = SegmentModel()
    if args.ref_env:
        from marl_t8 import SegMarlEnvM, IDLE_FUEL
        env = SegMarlEnvM(sm, mc=args.mc, pref=tuple(float(x) for x in args.preference.split(',')))
        if args.preference != '0.5,0.5':
            print(f'    ★权重(时间, 油) = {args.preference}(下面那行的 0.5/0.5 以这里为准)')
        print(f'    ★同口径环境(marl_t8.SegMarlEnvM): mc={args.mc}, 参考实现 停车计价, 同边冲突, 奖励 -(0.5时间+0.5油)')

        def _hold(ag, ctx):                      # 等待动作的特征里, 停车油也按 参考实现 怠速油
            return dict(hold_cand(ag, ctx), fuel=IDLE_FUEL[ag.wc] * config.T)
    else:
        env = SegMarlEnv(sm)
        _hold = hold_cand
    env.f_conflict = args.f_conflict; env.c_prox = args.c_prox
    env.c_fuel = args.c_fuel; env.step_penalty = args.step_penalty
    builder = GraphObsBuilder(env)           # 静态节点特征+edge_index(段版env已暴露 nodes/edges)
    node_feat = builder.node_feat.to(device)
    edge_index = builder.edge_index.to(device)
    node_idx = builder.node_idx

    # ---- 数据 ----
    ac_all = load_real_aircraft(sm)
    print(f'真实可用航班 {len(ac_all)} 架' if ac_all else '无真实数据 → 合成窗')
    if ac_all:
        times = [a['start_time'] for a in ac_all]
        t_split = float(np.quantile(times, args.train_frac)); t_min = times[0]
        if args.train_until > 0:                # 时间切分: 训练窗只从测试期之前抽
            if not args.multi_window:
                sys.exit('--train_until 必须配 --multi_window(否则会退回全量数据里最繁忙的窗, 可能落在测试期)')
            # 窗口起点 < 截止 - 窗长 -> 整个窗(起点 + 1 小时)都在截止之前, 一架测试期的飞机都不会混进来
            t_split = float(args.train_until) - args.window
            print(f'    训练窗只从 {sum(t < t_split for t in times)} 架(出发 < {t_split:.0f})里抽 —— 测试期之后的数据不碰')

    def get_window():
        if ac_all:
            if args.multi_window:
                w = sample_window(ac_all, t_min, t_split, args.window,
                                  args.min_aircraft, args.max_aircraft, rng)
                if w:
                    return w
                if args.train_until > 0:        # 不许退回全量数据里的最繁忙窗(可能落在测试期), 多抽几次
                    for _ in range(50):
                        w = sample_window(ac_all, t_min, t_split, args.window,
                                          args.min_aircraft, args.max_aircraft, rng)
                        if w:
                            return w
                    sys.exit('训练期里抽不到满足 --min_aircraft 的窗')
            from data_loader import find_busiest_window
            _, w = find_busiest_window(ac_all, args.window)
            w = w[:args.max_aircraft]
            return [{**a, 'start_time': a['start_time'] - w[0]['start_time']} for a in w]
        return synth_window(sm, rng, args.min_aircraft)

    def encode(agents, grad):
        """给一批 agent 各建图 → GAT编码 → [B, N, EMB]。grad=False 时 no_grad(省显存)。"""
        ef = builder.build_edge_features_per_agent(agents).to(device)
        data = [Data(x=node_feat, edge_index=edge_index, edge_attr=ef[b]) for b in range(len(agents))]
        from torch_geometric.data import Batch
        batch = Batch.from_data_list(data)
        ctx = torch.no_grad() if not grad else torch.enable_grad()
        with ctx:
            emb = encoder(batch.x, batch.edge_index, batch.edge_attr)   # [B*N, EMB]
        return emb.view(len(agents), builder.num_nodes, EMB)

    def cand_matrix(cand_list, ag, env_, ctx_dict, poss, emb_row):
        """一架的所有候选 → [K, ACT_IN] (23数值 + 当前节点嵌入 + 候选段末嵌入)。"""
        num = np.array([cand_features(c, ag, env_, ctx_dict, poss) for c in cand_list], dtype=np.float32)
        num_t = torch.from_numpy(num).to(device)
        cur_i = node_idx.get(ag.cur, 0)
        end_i = [node_idx.get(c.get('end', ag.cur), cur_i) for c in cand_list]
        emb_cur = emb_row[cur_i].unsqueeze(0).expand(len(cand_list), -1)
        emb_end = emb_row[torch.tensor(end_i, device=device)]
        return torch.cat([num_t, emb_cur, emb_end], dim=1), num_t, emb_cur[0], emb_end

    # ============ BC 热启动(在线训 编码器+打分头, 模仿贪心路由) ============
    opt_bc = torch.optim.Adam(list(encoder.parameters()) + list(actor_head.parameters()), lr=args.lr)
    if args.bc_epochs > 0:
        print(f'BC 热启动(在线, 训GAT编码器+打分头): {args.bc_epochs} 个窗...')
        for be in range(args.bc_epochs):
            window = get_window(); env.reset(window); steps = 0
            loss_acc = 0.0; nb = 0; hit = 0; tot = 0
            while not env.all_done() and steps < args.max_steps:
                dec = env.decision_agents()
                if dec:
                    poss = env.active_positions()
                    dec_agents = [env.agent_by_id[aid] for aid in dec]
                    b_of = {a.id: b for b, a in enumerate(dec_agents)}
                    emb_a = encode(dec_agents, grad=True)
                    batch_loss = 0.0; nloss = 0
                    for aid in dec:
                        ag = env.agent_by_id[aid]
                        cands = env.candidates(ag)
                        if not cands:
                            env.apply_choice(aid, None); continue
                        ctx = agent_ctx(ag, env, poss)
                        cand_list = list(cands)
                        if ag.n_seg > 0:
                            cand_list.append(_hold(ag, ctx))
                        feat, _, _, _ = cand_matrix(cand_list, ag, env, ctx, poss, emb_a[b_of[aid]])
                        logits = actor_head(feat)
                        gi = min(range(len(cands)), key=lambda i: (cands[i]['heur'], cands[i]['prof']))
                        greedy_end = cands[gi]['end']
                        group = [i for i, c in enumerate(cand_list)
                                 if not c.get('hold') and c.get('end') == greedy_end] or [gi]
                        tgt = random.choice(group)
                        ls = torch.log_softmax(logits, 0)
                        sm_ = args.bc_smooth
                        batch_loss = batch_loss + (1 - sm_) * (-ls[tgt]) + sm_ * (-ls.mean())
                        nloss += 1
                        hit += (int(torch.argmax(logits)) in group); tot += 1
                        env.apply_choice(aid, cands[gi])
                    if nloss > 0:
                        opt_bc.zero_grad(); (batch_loss / nloss).backward()
                        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(actor_head.parameters()), 1.0)
                        opt_bc.step()
                        loss_acc += float(batch_loss / nloss); nb += 1
                env.step(); steps += 1
            print(f'  BC窗 {be+1}/{args.bc_epochs}: 平均CE {loss_acc/max(nb,1):.3f}  路由命中率 {hit/max(tot,1)*100:.0f}%', flush=True)

    # ============ RL(半MDP A2C + GAE + CTDE), 默认冻结编码器只训头 ============
    import copy
    bc_head = copy.deepcopy(actor_head)              # 冻结BC打分头, 作KL锚(防长训漂移崩溃)
    for p in bc_head.parameters():
        p.requires_grad_(False)
    bc_head.eval()
    if not args.train_encoder_rl:
        for p in encoder.parameters():
            p.requires_grad_(False)
        encoder.eval()
    rl_params = list(actor_head.parameters()) + list(critic_head.parameters())
    if args.train_encoder_rl:
        rl_params += list(encoder.parameters())
    opt = torch.optim.Adam(rl_params, lr=args.rl_lr)

    class RunNorm:
        def __init__(self): self.mean = 0.0; self.var = 1.0; self.count = 1e-4
        def update(self, x):
            bm = float(x.mean()); bv = float(x.var(unbiased=False)); bn = x.numel()
            d = bm - self.mean; tot = self.count + bn
            self.mean += d * bn / tot
            self.var = (self.var * self.count + bv * bn + d * d * self.count * bn / tot) / tot
            self.count = tot
        def norm(self, x): return (x - self.mean) / (self.var ** 0.5 + 1e-8)
    ret_norm = RunNorm()

    import time
    print(f'RL 训练 {args.episodes} 回合 (GAE λ={args.gae_lambda}, CTDE, '
          f'{"训编码器" if args.train_encoder_rl else "冻结编码器"}, 冲突罚={args.f_conflict})...')
    best = {'score': None, 'ep': 0, 'arr': 0.0, 'conf': 0, 'cost': 0.0}
    n_bad = 0
    val_wins = []
    if args.val_every > 0:
        assert args.ref_env and ac_all, '--val_every 需要 --ref_env 和真实数据(验证按同口径记账)'
        _vr = random.Random(12345)                   # 固定验证窗: 训练期内抽, 和训练窗用不同的随机源
        while len(val_wins) < args.val_n:
            _w = sample_window(ac_all, t_min, t_split, args.window, args.min_aircraft, args.max_aircraft, _vr)
            if _w:
                val_wins.append(_w)
        print(f'    验证窗 {len(val_wins)} 个(训练期内固定): {[len(w) for w in val_wins]} 架')

    def validate():
        """argmax + 防回环 + 最多连停 3 次(和 marl_t8 评估同一套执行规则), 按 参考实现 口径记账。"""
        from seg_marl_train import pick_action
        tot_ac = tot_arr = tot_conf = 0
        tot_cost = 0.0
        for w in val_wins:
            env.reset(w)
            h_in_row, st = {}, 0
            while not env.all_done() and st < args.max_steps:
                dec = env.decision_agents()
                if dec:
                    poss = env.active_positions()
                    dag = [env.agent_by_id[a] for a in dec]
                    b_of = {a.id: b for b, a in enumerate(dag)}
                    emb_a = encode(dag, grad=False)
                    for aid in dec:
                        ag = env.agent_by_id[aid]
                        cl = list(env.candidates(ag))
                        ctx = agent_ctx(ag, env, poss)
                        if ag.n_seg > 0:
                            cl.append(_hold(ag, ctx))
                        if not cl:
                            env.apply_choice(aid, None)
                            continue
                        feat, _n, _c, _e = cand_matrix(cl, ag, env, ctx, poss, emb_a[b_of[aid]])
                        with torch.no_grad():
                            sc = actor_head(feat).cpu().numpy()
                        env.apply_choice(aid, cl[pick_action(sc, cl, ag, h_in_row)])
                env.step()
                st += 1
            res = env.results()
            tot_ac += len(res)
            tot_arr += sum(1 for v in res.values() if 'cost' in v)
            tot_cost += sum(v['cost'] for v in res.values() if 'cost' in v)
            tot_conf += sum(a.conflicts for a in env.agents) // 2
        arr = tot_arr / max(tot_ac, 1)
        # 到达率压倒一切(没到的飞机没有成本, 成本不可比); 同到达率下比 成本 + 冲突罚(和训练奖励同权重)
        return {'arr': arr, 'conf': tot_conf, 'cost': tot_cost,
                'score': arr * 1e9 - (tot_cost + args.f_conflict * tot_conf)}

    hist = []
    for ep in range(args.episodes):
        t_ep = time.time()
        window = get_window(); env.reset(window)
        # 每架的决策transition序列: {logp, ent, value, r, done, next_value}
        open_txn = {}; txns = defaultdict(list)
        steps = 0
        hir = {}                                     # 每架连续停车次数(--hold_cap 用)
        while not env.all_done() and steps < args.max_steps:
            dec = env.decision_agents()
            if dec:
                poss = env.active_positions()
                dec_agents = [env.agent_by_id[aid] for aid in dec]
                b_of = {a.id: b for b, a in enumerate(dec_agents)}
                grad_enc = args.train_encoder_rl
                emb_a = encode(dec_agents, grad=grad_enc)
                gfeat = torch.tensor(env.global_state_features(), dtype=torch.float32, device=device)
                for aid in dec:
                    ag = env.agent_by_id[aid]
                    cands = env.candidates(ag)
                    ctx = agent_ctx(ag, env, poss)
                    cand_list = list(cands)
                    if args.no_revisit:                     # 同评估: 不走回头路(全被删光就不删)
                        _vis = set(ag.route)
                        cand_list = [c for c in cand_list if c.get('end') not in _vis] or cand_list
                    if ag.n_seg > 0 and (args.hold_cap <= 0 or hir.get(aid, 0) < args.hold_cap):
                        cand_list.append(_hold(ag, ctx))
                    if not cand_list:
                        env.apply_choice(aid, None)
                        if aid in open_txn:
                            txns[aid].append(open_txn.pop(aid))
                        continue
                    emb_row = emb_a[b_of[aid]]
                    feat, num_t, emb_cur, emb_end = cand_matrix(cand_list, ag, env, ctx, poss, emb_row)
                    logits = actor_head(feat)
                    dist = torch.distributions.Categorical(logits=logits)
                    idx = dist.sample()
                    # KL 锚定BC头(防漂移崩溃)
                    with torch.no_grad():
                        bc_logits = bc_head(feat)
                    ls_c = torch.log_softmax(logits, 0); ls_b = torch.log_softmax(bc_logits, 0)
                    kl = (ls_c.exp() * (ls_c - ls_b)).sum()
                    # critic: 选中候选的 [39] + 全局8
                    cfeat = torch.cat([feat[idx], gfeat])
                    value = critic_head(cfeat.unsqueeze(0))[0]
                    if aid in open_txn:                     # 闭合上一段: 补 next_value
                        open_txn[aid]['next_value'] = value.detach()
                        txns[aid].append(open_txn.pop(aid))
                    open_txn[aid] = {'logp': dist.log_prob(idx), 'ent': dist.entropy(),
                                     'value': value, 'r': 0.0, 'done': False, 'next_value': 0.0, 'kl': kl}
                    _ch = cand_list[int(idx.item())]
                    hir[aid] = hir.get(aid, 0) + 1 if _ch.get('hold') else 0
                    env.apply_choice(aid, _ch)
            rewards, info = env.step(); steps += 1
            for aid, r in rewards.items():
                if aid in open_txn:
                    open_txn[aid]['r'] += r
        for aid, tx in list(open_txn.items()):
            tx['done'] = (env.agent_by_id[aid].status == 'done')
            txns[aid].append(tx)

        # ---- GAE + 回报, 汇总所有transition批量更新 ----
        kl_val = 0.0
        all_logp, all_ent, all_val, all_adv, all_ret, all_kl = [], [], [], [], [], []
        for aid, seq in txns.items():
            adv = 0.0
            for t in reversed(seq):
                nv = 0.0 if t['done'] else float(t['next_value'])
                delta = t['r'] + args.gamma * nv - float(t['value'])
                adv = delta + args.gamma * args.gae_lambda * (0.0 if t['done'] else adv)
                t['adv'] = adv; t['ret'] = adv + float(t['value'])
            for t in seq:
                all_logp.append(t['logp']); all_ent.append(t['ent']); all_val.append(t['value'])
                all_adv.append(t['adv']); all_ret.append(t['ret'])
                if 'kl' in t:
                    all_kl.append(t['kl'])
        if all_logp:
            adv_t = torch.tensor(all_adv, dtype=torch.float32, device=device)
            ret_t = torch.tensor(all_ret, dtype=torch.float32, device=device)
            ret_norm.update(ret_t); ret_n = ret_norm.norm(ret_t)
            if adv_t.numel() > 1:
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)
            logp = torch.stack(all_logp); ent = torch.stack(all_ent); val = torch.stack(all_val)
            a_loss = -(logp * adv_t).mean() - args.ent_coef * ent.mean()
            c_loss = F.smooth_l1_loss(val, ret_n)
            kl_term = torch.stack(all_kl).mean() if all_kl else torch.zeros((), device=device)
            kl_val = float(kl_term)
            loss = a_loss + c_loss + args.kl_coef * kl_term
            if torch.isfinite(loss):
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(rl_params, 1.0)
                opt.step()
        arrived = sum(1 for a in env.agents if a.status == 'done')
        hist.append({'arrived': arrived, 'total': len(env.agents),
                     'conflicts': sum(a.conflicts for a in env.agents) // 2,
                     'taxi': sum(a.taxi_time for a in env.agents if a.status == 'done'),
                     'fuel': sum(a.fuel for a in env.agents if a.status == 'done'), 'steps': steps})
        if args.val_every > 0 and ((ep + 1) % args.val_every == 0 or ep + 1 == args.episodes):
            vs = validate()
            if best['score'] is None or vs['score'] > best['score']:
                best.update(vs, ep=ep + 1)
                torch.save({'encoder': encoder.state_dict(), 'actor_head': actor_head.state_dict(),
                            'critic_head': critic_head.state_dict(), 'val': vs, 'ep': ep + 1}, args.out)
            print(f'  [验证 ep {ep + 1}] 到达 {vs["arr"] * 100:.1f}%  同边冲突 {vs["conf"]}  加权成本 {vs["cost"]:.0f}'
                  f'  -> 目前最好 ep {best["ep"]}(到达 {best["arr"] * 100:.1f}%)', flush=True)
            n_bad = n_bad + 1 if (args.stop_arr > 0 and vs['arr'] < args.stop_arr) else 0
            if n_bad >= 2:
                print(f'  ★连续两次验证到达率 < {args.stop_arr:.0%} -> 训练在崩, 提前停(已存的是 ep {best["ep"]} 的最好模型)',
                      flush=True)
                break
        le = 1 if args.episodes <= 60 else 10
        if (ep + 1) % le == 0:
            r = hist[-le:]
            arr = np.mean([s['arrived'] / max(s['total'], 1) for s in r]) * 100
            cf = np.mean([s['conflicts'] for s in r])
            tx = np.mean([s['taxi'] / max(s['arrived'], 1) for s in r])
            fu = np.mean([s['fuel'] / max(s['arrived'], 1) for s in r])
            print(f'ep {ep+1:4d}: 到达率 {arr:5.1f}%  冲突 {cf:4.1f}  架均滑行 {tx:5.0f}s  架均油 {fu:5.1f}kg  '
                  f'KL {kl_val:.3f}  {hist[-1]["steps"]}步  用时 {time.time()-t_ep:.1f}s', flush=True)

    if args.val_every > 0:
        _fin = os.path.splitext(args.out)[0] + '.final.pth'
        torch.save({'encoder': encoder.state_dict(), 'actor_head': actor_head.state_dict(),
                    'critic_head': critic_head.state_dict()}, _fin)
        print(f'训练完成 → {args.out} = 验证最好的 ep {best["ep"]}(到达 {best["arr"] * 100:.1f}%, '
              f'冲突 {best["conf"]}, 成本 {best["cost"]:.0f}); 最后一回合另存 {_fin}')
        return
    torch.save({'encoder': encoder.state_dict(), 'actor_head': actor_head.state_dict(),
                'critic_head': critic_head.state_dict()}, args.out)
    print(f'训练完成 → {args.out}')


if __name__ == '__main__':
    main()
