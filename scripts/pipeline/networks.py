#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Actor / Critic 网络 —— 严格照 Yang et al. (Energy 2026) 附录B。
用 PyTorch Geometric 实现带边特征的残差GAT + GCN, 批处理所有agent的图(方案C, 严格1:1)。

结构(附录B):
  actor:  残差GAT(node_in=3, edge_in=28, out=256, heads=4) -> GCN(256->8)
          -> 每个候选下一节点过 Linear(48->48->6) [6 = 1节点选择logit + 5速度logit]
  critic: 同样GAT/GCN, 但 Linear(30->48->6)

批处理(方案C): 每个agent一张图, 拓扑相同、边特征按各自agent排序不同 -> 用PyG Batch堆成一个大图
一次前向, 严格等价于"每agent各跑一次", 只是GPU高效并行。

⚠️ 论文未完全给出的重构点(已标注):
  - GAT的256是"总输出"(=GCN输入), 故 heads=4 时每头64, concat=256。
  - "残差GAT": 输入3维->输出256维, 用线性投影做残差连接。
  - actor linear 的48维输入 = agent自身状态 + 候选节点GCN嵌入(8) + 若干启发式距离/几何, 具体
    组合论文未列, 这里按语义构造并注明(见 build_action_features)。critic 的30维同理。
需要: pip install torch_geometric
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

try:
    from torch_geometric.nn import GATConv, GCNConv
    from torch_geometric.data import Data, Batch
    PYG_OK = True
except ImportError:
    PYG_OK = False


class GraphEncoder(nn.Module):
    """残差GAT(带边特征) + GCN。输入图, 输出每节点8维嵌入。"""
    def __init__(self, node_in=config.GAT_NODE_IN, edge_in=config.GAT_EDGE_IN,
                 gat_out=config.GAT_OUT, heads=config.GAT_HEADS, gcn_out=config.GCN_OUT):
        super().__init__()
        assert gat_out % heads == 0, 'GAT总输出需能被heads整除(每头=256/4=64)'
        per_head = gat_out // heads
        self.gat = GATConv(node_in, per_head, heads=heads, concat=True,
                           edge_dim=edge_in, add_self_loops=False)
        self.res_proj = nn.Linear(node_in, gat_out)   # 残差投影 3->256
        self.gat_norm = nn.LayerNorm(gat_out)
        self.gcn = GCNConv(gat_out, gcn_out, add_self_loops=True)
        self.act = nn.LeakyReLU(config.LEAKY_RELU_SLOPE)

    def forward(self, x, edge_index, edge_attr):
        h = self.gat(x, edge_index, edge_attr=edge_attr)      # [num_nodes, 256]
        h = self.gat_norm(h + self.res_proj(x))               # 残差
        h = self.act(h)
        h = self.gcn(h, edge_index)                           # [num_nodes, 8]
        h = self.act(h)
        return h


class ActorHead(nn.Module):
    """每个候选下一节点 -> Linear(48->48->6)。6 = [节点选择logit(1), 速度logit(5)]。"""
    def __init__(self, in_dim=config.ACTOR_LIN_IN, hid=config.ACTOR_LIN_HID, out=config.ACTOR_LIN_OUT):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, out)
        self.act = nn.LeakyReLU(config.LEAKY_RELU_SLOPE)

    def forward(self, cand_feats):
        # cand_feats: [num_candidates, 48]
        h = self.act(self.fc1(cand_feats))
        return self.fc2(h)   # [num_candidates, 6]


class CriticHead(nn.Module):
    """critic linear(30->48->6)。评估动作价值。"""
    def __init__(self, in_dim=config.CRITIC_LIN_IN, hid=config.CRITIC_LIN_HID, out=config.CRITIC_LIN_OUT):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, out)
        self.act = nn.LeakyReLU(config.LEAKY_RELU_SLOPE)

    def forward(self, feats):
        h = self.act(self.fc1(feats))
        return self.fc2(h)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = GraphEncoder()
        self.head = ActorHead()

    def encode_batch(self, data_list):
        """批处理C: data_list 是每个agent一张 PyG Data(x, edge_index, edge_attr)。
        返回 每个agent的节点嵌入 list, 每个 [num_nodes, 8]。"""
        batch = Batch.from_data_list(data_list)
        emb = self.encoder(batch.x, batch.edge_index, batch.edge_attr)  # [B*N, 8]
        # 拆回每个agent
        n = data_list[0].num_nodes
        return emb.view(len(data_list), n, -1)   # [B, N, 8]


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = GraphEncoder()
        self.head = CriticHead()

    def encode_batch(self, data_list):
        batch = Batch.from_data_list(data_list)
        emb = self.encoder(batch.x, batch.edge_index, batch.edge_attr)
        n = data_list[0].num_nodes
        return emb.view(len(data_list), n, -1)


# ---- 构造 actor 每个候选节点的48维输入 (语义重构, 见文件头说明) ----
def build_actor_candidate_features(agent, cand_node, env, node_emb_row, node_idx):
    """给一架飞机 + 一个候选下一节点, 构造48维特征。
    node_emb_row: 该agent图的节点嵌入 [N, 8]。node_idx: node_id->行号。"""
    SC = config.COORD_SCALE
    dest = agent.dest
    n_f = agent.n_f
    emb_cand = node_emb_row[node_idx[cand_node]]           # 8
    emb_nf = node_emb_row[node_idx[n_f]] if n_f in node_idx else torch.zeros_like(emb_cand)  # 8
    cx, cy = env.pos[cand_node]
    dx, dy = env.pos[dest]
    feats = [
        (agent.x - env.ox) * SC, (agent.y - env.oy) * SC, agent.s,   # 自身位置(平移+缩放)+速度 (3)
        env.edge_len(agent.n_s, n_f) * SC if env.G.has_edge(agent.n_s, n_f) else 0.0,  # 当前边长
        agent.d_f * SC,                                    # 到前向节点剩余
        (dx - env.ox) * SC, (dy - env.oy) * SC,            # 终点坐标 (2)
        env.sp_dist(n_f, dest) * SC,                       # n_f到终点最短路(启发式)
        (cx - env.ox) * SC, (cy - env.oy) * SC,            # 候选节点坐标 (2)
        env.edge_len(n_f, cand_node) * SC if env.G.has_edge(n_f, cand_node) else 0.0,  # n_f->候选边长
        env.sp_dist(cand_node, dest) * SC,                 # D_A*: 候选到终点最短路
        1.0 if agent.wc == 'heavy' else 0.0,               # 机型p
    ]
    feats = torch.tensor(feats, dtype=torch.float32, device=node_emb_row.device)
    vec = torch.cat([feats, emb_nf, emb_cand])             # 14 + 8 + 8 = 30
    # 补齐到48 (语义重构: 论文未列48维精确组成, 用0补齐)
    if vec.numel() < config.ACTOR_LIN_IN:
        vec = F.pad(vec, (0, config.ACTOR_LIN_IN - vec.numel()))
    return vec[:config.ACTOR_LIN_IN]


if __name__ == '__main__':
    import random
    from env import TaxiingEnv
    from data_loader import load_aircraft, find_busiest_window
    from graph_obs import GraphObsBuilder

    if not PYG_OK:
        sys.exit('未安装 torch_geometric, 请先: pip install torch_geometric')

    random.seed(0); torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== networks 自检 (device={device}) ===')

    env = TaxiingEnv()
    ac = load_aircraft()
    _, busy = find_busiest_window(ac, duration_sec=1800.0)
    env.reset(busy[:40])
    builder = GraphObsBuilder(env)
    # 跑几步让飞机上路
    for _ in range(150):
        acts = {}
        for ag in env.active_agents():
            nbrs = env.neighbors_for_choice(ag.n_f, ag.n_s)
            acts[ag.id] = (random.choice(nbrs) if nbrs else None, random.choice(config.ACC_SET))
        env.step(acts)

    actor = Actor().to(device)
    critic = Critic().to(device)
    nparams = sum(p.numel() for p in actor.parameters()) + sum(p.numel() for p in critic.parameters())
    print(f'总参数量(actor+critic): {nparams:,}')

    # 方案C: 每个active agent一张图(边特征按各自排序). 这里先都用同一份边特征做形状验证,
    # (真正训练时每agent的边特征会各自构建; 自检只验证前向能跑通+显存)
    nf, ei, efeat = builder.build()
    nf, ei, efeat = nf.to(device), ei.to(device), efeat.to(device)
    active = env.active_agents()
    B = min(len(active), 25)
    data_list = [Data(x=nf, edge_index=ei, edge_attr=efeat) for _ in range(B)]

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    emb = actor.encode_batch(data_list)        # [B, N, 8]
    print(f'批处理 {B} 个agent图, actor节点嵌入形状: {emb.shape} (应为 [{B}, 1309, 8])')

    # 给第一个agent的候选节点算动作logits
    node_idx = builder.node_idx
    ag0 = active[0]
    cands = env.neighbors_for_choice(ag0.n_f, ag0.n_s)[:config.MAX_NEXT_NODES]
    if cands:
        cf = torch.stack([build_actor_candidate_features(ag0, c, env, emb[0], node_idx) for c in cands])
        out = actor.head(cf)                   # [num_cand, 6]
        print(f'agent {ag0.id} 有 {len(cands)} 个候选下一节点, 动作logits形状: {out.shape} (应为 [{len(cands)}, 6])')
        node_logits = out[:, 0]                # 节点选择
        speed_logits = out[:, 1:]              # 5档速度
        print(f'  节点选择概率: {F.softmax(node_logits, 0).tolist()}')
        print(f'  选中节点的速度概率: {F.softmax(speed_logits[0], 0).tolist()}')

    if device.type == 'cuda':
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f'\n>>> GPU显存峰值: {peak:.1f} MB (批处理{B}个agent前向; 训练时含反向+Adam会更高, 但仍是GB级)')
    print('networks 自检完成。')
