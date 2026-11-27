#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 env 的当前状态转成 GAT 网络输入 —— 严格照论文 第5.1节 的特征定义。
节点特征(dim=3): (X_m, Y_m, tp)  tp: gate=1, 其余(intersection/runway)=0
边特征(dim=28): 每条边上"最近4架飞机" × 7维 [x, y, d_s, d_f, s, td, p]
    d_s=到边起点距离, d_f=到边终点距离, s=速度, td=方向(该向为1), p=机型(宽体1/窄体0)
    空位padding(论文给定): (0, 0, 2000, 2000, 16, 0, 0)
坐标统一 ×1/100 缩放(附录B)。

忠实性说明: 论文说边特征取"离该agent最近的4架"。为让每步只跑一次GAT(否则50个agent各跑一次
在1309节点图上不可行), 这里对每条边取"在该边上的飞机, 按到边起点的距离排序的前4架"(共享图,
不按具体agent), agent自身信息在后续linear网络里单独喂(Eq14的14维状态)。这是为可行性做的
文档化选择, 不影响节点/边特征的语义。
"""
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

PAD = (0.0, 0.0, 2000.0, 2000.0, 16.0, 0.0, 0.0)   # 论文给定的空位padding
SC = config.COORD_SCALE


def node_type_code(t):
    return 1.0 if t == 'gate' else 0.0


class GraphObsBuilder:
    """预构建静态图结构(节点索引、edge_index), 每步只更新边特征。"""
    def __init__(self, env):
        self.env = env
        self.node_ids = list(env.nodes.keys())
        self.node_idx = {nid: i for i, nid in enumerate(self.node_ids)}
        self.num_nodes = len(self.node_ids)

        # 静态节点特征 [N, 3]
        nf = np.zeros((self.num_nodes, 3), dtype=np.float32)
        for nid, i in self.node_idx.items():
            nd = env.nodes[nid]
            # 先平移到原点再缩放(见 env.ox/oy)
            nf[i] = [(nd['x'] - env.ox) * SC, (nd['y'] - env.oy) * SC, node_type_code(nd['type'])]
        self.node_feat = torch.from_numpy(nf)

        # 有向 edge_index (无向边拆成两向), 记录每个有向边的 (u, v, edge_key)
        self.dir_edges = []   # [(u_id, v_id)]
        ei = []
        for e in env.edges:
            u, v = e['u'], e['v']
            if u in self.node_idx and v in self.node_idx:
                iu, iv = self.node_idx[u], self.node_idx[v]
                ei.append([iu, iv]); self.dir_edges.append((u, v))
                ei.append([iv, iu]); self.dir_edges.append((v, u))
        self.edge_index = torch.tensor(ei, dtype=torch.long).t().contiguous()  # [2, E]
        self.num_dir_edges = len(self.dir_edges)

    def build_edge_features(self):
        """每步调用: 根据当前 active agents 的位置, 填每条有向边的28维特征。"""
        # 先把每架飞机归到它当前所在的无向边 (n_s, n_f)
        on_edge = {}   # frozenset({u,v}) -> list of agents
        for ag in self.env.active_agents():
            key = frozenset((ag.n_s, ag.n_f))
            on_edge.setdefault(key, []).append(ag)

        ef = np.tile(np.array(PAD, dtype=np.float32), 4)      # 默认全padding [28]
        ef = np.tile(ef, (self.num_dir_edges, 1))             # [E, 28]

        for e_i, (u, v) in enumerate(self.dir_edges):
            key = frozenset((u, v))
            ags = on_edge.get(key)
            if not ags:
                continue
            L = self.env.edge_len(u, v)
            feats = []
            for ag in ags:
                # d_f 是到 ag.n_f 的剩余距离; 对有向边 u->v:
                #   若 v==ag.n_f: 到v(终点)的距离= d_f, 到u(起点)的距离= L - d_f, 该向td=1
                #   若 u==ag.n_f: 方向相反
                if v == ag.n_f:
                    d_f = ag.d_f; d_s = L - ag.d_f; td = 1.0
                else:
                    d_f = L - ag.d_f; d_s = ag.d_f; td = 0.0
                p = 1.0 if ag.wc == 'heavy' else 0.0
                feats.append((d_s, [(ag.x - self.env.ox) * SC, (ag.y - self.env.oy) * SC,
                                    d_s * SC, d_f * SC, ag.s, td, p]))
            # 按到起点距离排序取前4 (共享排序, 见文件头说明)
            feats.sort(key=lambda x: x[0])
            row = []
            for _, f in feats[:4]:
                row.extend(f)
            while len(row) < 28:
                row.extend(PAD)
            ef[e_i] = np.array(row[:28], dtype=np.float32)

        return torch.from_numpy(ef)

    def build(self):
        """返回 (node_feat[N,3], edge_index[2,E], edge_feat[E,28]) —— 共享排序(方案A/自检用)。"""
        return self.node_feat, self.edge_index, self.build_edge_features()

    def build_edge_features_per_agent(self, agents):
        """方案C(严格1:1): 对每个 agent, 每条边上的飞机按【到该agent的距离】排序取最近4架。
        返回 [B, E, 28] (B=len(agents))。语义严格按论文'离该agent最近的4架'。"""
        import numpy as _np
        # 每条无向边上的飞机(算一次)
        on_edge = {}
        for ag in self.env.active_agents():
            on_edge.setdefault(frozenset((ag.n_s, ag.n_f)), []).append(ag)

        B = len(agents)
        base = _np.tile(_np.array(PAD, dtype=_np.float32), 4)          # [28]
        out = _np.tile(base, (B, self.num_dir_edges, 1))               # [B, E, 28]

        # 只处理"有飞机"的有向边
        for e_i, (u, v) in enumerate(self.dir_edges):
            ags = on_edge.get(frozenset((u, v)))
            if not ags:
                continue
            L = self.env.edge_len(u, v)
            # 预算每架飞机在该有向边下的7维特征(与agent无关的部分)
            per_ac = []
            for ac in ags:
                if v == ac.n_f:
                    d_f = ac.d_f; d_s = L - ac.d_f; td = 1.0
                else:
                    d_f = L - ac.d_f; d_s = ac.d_f; td = 0.0
                p = 1.0 if ac.wc == 'heavy' else 0.0
                feat = [(ac.x - self.env.ox) * SC, (ac.y - self.env.oy) * SC,
                        d_s * SC, d_f * SC, ac.s, td, p]
                per_ac.append((ac.x, ac.y, feat))
            # 对每个 agent, 按到该agent距离排序取前4
            for b, agent in enumerate(agents):
                ax, ay = agent.x, agent.y
                order = sorted(per_ac, key=lambda t: (t[0]-ax)**2 + (t[1]-ay)**2)
                row = []
                for _, _, f in order[:4]:
                    row.extend(f)
                while len(row) < 28:
                    row.extend(PAD)
                out[b, e_i] = _np.array(row[:28], dtype=_np.float32)
        return torch.from_numpy(out)


if __name__ == '__main__':
    import random
    from env import TaxiingEnv
    from data_loader import load_aircraft, find_busiest_window
    random.seed(0)
    print('=== graph_obs 自检 ===')
    env = TaxiingEnv()
    ac = load_aircraft()
    _, busy = find_busiest_window(ac, duration_sec=1800.0)
    env.reset(busy[:40])
    builder = GraphObsBuilder(env)
    print(f'节点数: {builder.num_nodes}, 有向边数: {builder.num_dir_edges}')
    print(f'节点特征形状: {builder.node_feat.shape} (应为 [1309, 3])')
    print(f'edge_index形状: {builder.edge_index.shape} (应为 [2, 有向边数])')

    # 跑几步让飞机上路, 再看边特征
    for _ in range(150):
        acts = {}
        for ag in env.active_agents():
            nbrs = env.neighbors_for_choice(ag.n_f, ag.n_s)
            acts[ag.id] = (random.choice(nbrs) if nbrs else None, random.choice(config.ACC_SET))
        env.step(acts)
    nf, ei, efeat = builder.build()
    print(f'边特征形状: {efeat.shape} (应为 [有向边数, 28])')
    nonpad = (efeat[:, 4] != 2000.0).sum().item()   # d_s列!=2000 说明有真实飞机
    print(f'有飞机的有向边数(边特征非padding): {nonpad}, 当前active: {len(env.active_agents())}')
    # 打印一条有飞机的边的特征
    for i in range(builder.num_dir_edges):
        if efeat[i, 4] != 2000.0:
            print(f'边{builder.dir_edges[i]} 首架飞机特征[x,y,d_s,d_f,s,td,p]: '
                  f'{[round(v,2) for v in efeat[i,:7].tolist()]}')
            break
    print('graph_obs 自检完成。')
