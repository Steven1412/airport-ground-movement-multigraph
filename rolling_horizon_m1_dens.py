#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STGT多批次调度 - Rolling Horizon完整版  【方法一 · 密度场景版: 批次来自 density_insert.py 的 scenario.json】
在 rolling_horizon_m1_pref.py(已校验)的基础上再改三处, 其余不动:
  a) 每批的飞机 / .acr 行 / STGT 未来飞机特征 取自场景文件(原机 == 数据集样本原样; 复制品 = 原机平移 120 秒)
  b) 复制品(整数编号)在 aircraft_info_map 里补一条, 内容照抄原机(否则会被当成未知航班)
  c) 批数 = 场景里的批数(1.2 倍 24 批, 1.3 倍 26 批); 文件名里的'样本号'换成批次序号
自检: --scenario runs/dens_1/scenario.json(1.0 倍)必须和 runs/m1_w05_mc1 逐架相同
=================================================================================
忠实度: 逐字复制自 rolling_horizon_singleobj_timepref_rerun.py(07-18 重跑版, 其结果与 06-03 方法一 200/200 相同),
只改了四处, 其余一个字没动:
  1) kqpptw_comp_scheduling 的 multiCosts / preference 改成命令行参数(原来写死 mc=1, [1,0,0])
  2) 本脚本自己写的文件(.acr / 各版缩减图 / 路径 pkl / 成本 json,csv)全部写进 runs/<tag>/,
     不覆盖仓库根目录里方法三正在用的那批缩减图
  3) 记录每批 NAMOA* 调度用时 + 每批总用时(含 STGT 预测和建图)
  4) 结尾多写一个 summary.json 和一行 M1_RESULT
仍写在仓库根目录的只有 scheduling.py 自己写的临时文件 snapshot_all_aircrafts_roll.csv(原脚本每批都会删了重写)。
用法:  python rolling_horizon_m1_pref.py --mc 2 --pref 0.5,0.5 --tag m1_w05_mc2
"""

import os
import sys
import pickle
import json
import pandas as pd
import networkx as nx
import time
import torch
import numpy as np
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from datetime import datetime
import argparse as _ap
_p = _ap.ArgumentParser()
_p.add_argument('--mc', type=int, required=True)
_p.add_argument('--pref', default='0.5,0.5')
_p.add_argument('--tag', required=True)
_p.add_argument('--n_batches', type=int, default=0, help='只跑前 N 批; 0 = 场景里全部批次')
_p.add_argument('--scenario', required=True, help='density_insert.py 生成的 runs/dens_X/scenario.json')
_p.add_argument('--fix_adjust', action='store_true', help='(可选)运行时把 scheduling.adjustTimeWindows 换成处理部分重叠的补全版(不改文件)')
_p.add_argument('--fix_lock', action='store_true', help='(可选)跨批锁定: 锁之前所有批(不只上一批)、两个方向都锁、60 米冲突边也锁')
_p.add_argument('--fast_select', action='store_true',
                help='(可选, 11-02)参照搜索每轮选标签换成等价的 O(n log n) 写法(namoa_fastsel.py; 计划逐位相同, 运行时替换, mo_astar.py 未改)')
_p.add_argument('--record_search', action='store_true',
                help='(可选, 11-02)summary.json 另记 参考实现 自己的逐架搜索用时(runTimes 之和, 不含每批建图)')
_LBL_META = None                      # [标签] 飞机机型/原始时刻表, 第一次用时才加载
_p.add_argument('--dump_labels', default='',
                help='(可选)把每一批 NAMOA* 的精确解导成模仿学习标签, 存进这个目录。'
                     '标签是在【部署时的结构】下采的: 场景 -> 密度 -> 每10架一批 -> 带跨批占用。'
                     '不影响任何原有输出和计时。')
_p.add_argument('--seconds', action='store_true',
                help='(推荐)按 参考实现 框架的单位【秒】喂调度器: .acr 用整数秒, STGT 背景快照也换成秒。'
                     '不给 = 原来的毫秒(调度器把秒的滑行时长加到毫秒时刻上, 飞机之间几乎不相互影响)')
_p.add_argument('--start_sample', type=int, default=3000,
                help='(2026-09-25 修)初始 50 帧 STGT 历史取自数据集第几个样本 = 场景时段块的第一个样本号'
                     '(density_insert.py --first)。不给 = 3000(原行为)。★原来写死 3000: 块 400/1600/2800 和'
                     '训练块的前 5 批, STGT 看的是 01-20 上午的历史, 飞机却在别的日子 -> 前 5 批缩减图预测失真')
_p.add_argument('--full_graph', action='store_true',
                help='(2026-09-25, 8 算法表第 1 行)不用 STGT, 每批直接在完整图上跑 NAMOA*; '
                     '其余(10 架一批、跨批锁定、计时、输出)和方法一完全相同 -> 第 1、2 行只差"用不用缩减图"')
_p.add_argument('--legacy_no_roll', action='store_true',
                help='复现 09-16~09-25 的旧行为: roll.csv 找不到 -> STGT 历史不滚动(一直用初始 50 帧)。'
                     '只用于和旧结果逐位对比; 正常不要给')
_p.add_argument('--stgt_tag', default='',
                help='(2026-09-27, 可选)用按偏好重训的 STGT, 如 w500 = best_stgt_sandi_3666_w500.pth, '
                     '初始历史/背景同换成该偏好的数据。不给 = 部署模型(原行为)')
_A = _p.parse_args()
SCEN = json.load(open(_A.scenario, encoding='utf-8'))
MC = _A.mc
PT, PF = [float(x) for x in _A.pref.split(',')]
OUT = os.path.join('runs', _A.tag)
os.makedirs(OUT, exist_ok=True)


def P(fn):
    return os.path.join(OUT, fn)


print(f'[方法一重跑] mc={MC}  偏好=({PT},{PF},0)  输出目录={OUT}   (原脚本是 mc=1, 偏好 [1,0,0])')
print(f'[单位] 喂调度器的时刻: {"秒(参考实现 框架的单位)" if _A.seconds else "毫秒(原数据文件的单位, 飞机之间几乎不相互影响)"}')

print("="*100)
print("STGT多批次调度 - Rolling Horizon完整版")
print("="*100)

TOTAL_START_TIME = time.time()

# ============================================
# 配置参数
# ============================================

NUM_BATCHES = _A.n_batches or len(SCEN['batches'])   # [密度] 默认 = 场景里全部批次
AIRCRAFT_PER_BATCH = 10
START_SAMPLE = _A.start_sample      # [修] 原来写死 3000

BATCH_CONFIG = [(k, len(b)) for k, b in enumerate(SCEN['batches'])][:NUM_BATCHES]   # [密度] (批次序号, 架数)

print(f"\n配置:")
print(f"  批次数: {len(BATCH_CONFIG)}")
print(f"  每批飞机数: {AIRCRAFT_PER_BATCH}")
print(f"  总飞机数: {sum([b[1] for b in BATCH_CONFIG])} 架")

# ============================================
# 文件路径配置
# ============================================

MODEL_PATH = 'best_stgt_sandi_3666_sequential.pth'
DATASET_PATH = 'sandi_graph_dataset_3666.pt'
SPLIT_INFO_PATH = 'dataset_split_info_sequential.json'
AIRCRAFT_PATHS_FILE = 'sandi_aircraft_paths_3666.json'
NODE_TO_IDX_FILE = 'sandi_node_to_idx_FULL.json'
FULL_GRAPH_FILE = 'data/HKG_allFlights_GM.txt'
AIRCRAFT_DATA_FILE = 'HKG_Aircraft_ICAO_Fixed_Time.txt'
SNAPSHOT_FIXED_CSV = 'snapshot_all_aircrafts_FIXED.csv'
SANDI_CSV = 'hkg_sandi_complete_with_icao.csv'
ROLL_CSV = P('snapshot_all_aircrafts_roll.csv')   # [并行安全] 原来写在仓库根 -> 多个进程会互相覆盖
#   这是本脚本自己在批次之间传递 STGT 历史快照的临时文件, 单进程跑时改路径不影响结果;
#   并行跑训练场景时必须每个 tag 一份, 否则各批的历史输入会串台(已咬过一次: 12 个跑挂 2 个, 其余可疑)。

THRESHOLD = 0.3
MAX_NEIGHBORS_PER_NODE = 2
# [偏好 STGT](2026-09-27, 可选) --stgt_tag w500: 换成按该偏好重训的 STGT(stgt_train_pref.py 训的),
#   初始 50 帧历史(数据集样本)和初始背景(逐边 CSV)也换成该偏好下排出的(stgt_pref.py build 的产物), 和训练时的输入同分布。
#   编码词表只取自未来飞机特征, 各偏好数据集是从原数据集照搬的 -> 编码不变。不给 = 部署模型 + 原数据(原行为逐位不变)。
#   closed_loop_stgt.py 切片 exec 这一段, 它的 _A 里没有这个字段 -> 用 getattr。
_STGT_TAG = getattr(_A, 'stgt_tag', '')
if _STGT_TAG:
    MODEL_PATH = f'best_stgt_sandi_3666_{_STGT_TAG}.pth'
    DATASET_PATH = f'sandi_graph_dataset_3666_{_STGT_TAG}.pt'
    SNAPSHOT_FIXED_CSV = f'runs/stgtp_{_STGT_TAG}_edges.csv'
    for _f in (MODEL_PATH, DATASET_PATH, SNAPSHOT_FIXED_CSV):
        assert os.path.exists(_f), f'--stgt_tag {_STGT_TAG}: 缺 {_f}'
    print(f'[偏好 STGT] 模型 {MODEL_PATH} / 初始历史 {DATASET_PATH} / 初始背景 {SNAPSHOT_FIXED_CSV}')

# ============================================
# 定义NodeActivationDataset类
# ============================================

print(f"\n定义数据集类...")

class NodeActivationDataset(Dataset):
    def __init__(self, samples, node_to_idx):
        self.samples = samples
        self.node_to_idx = node_to_idx
        self.num_nodes = len(node_to_idx)
        self._build_vocabularies()
    
    def _build_vocabularies(self):
        all_flight_numbers = set()
        all_aircraft_types = set()
        
        for sample in self.samples:
            for feat in sample['future_aircraft']:
                flight_number = feat.get('flight_number', '')
                aircraft_type = feat.get('aircraft_type_code', '')
                if flight_number and str(flight_number).strip():
                    all_flight_numbers.add(str(flight_number))
                if aircraft_type and str(aircraft_type).strip():
                    all_aircraft_types.add(str(aircraft_type))
        
        self.flight_number_to_idx = {fn: i+1 for i, fn in enumerate(sorted(all_flight_numbers))}
        self.aircraft_type_to_idx = {at: i+1 for i, at in enumerate(sorted(all_aircraft_types))}
        self.flight_number_to_idx['UNKNOWN'] = 0
        self.flight_number_to_idx[''] = 0
        self.aircraft_type_to_idx['UNKNOWN'] = 0
        self.aircraft_type_to_idx[''] = 0
    
    def _encode_snapshot(self, snapshot_data):
        node_states = snapshot_data['node_states']
        features = np.zeros((self.num_nodes, 6), dtype=np.float32)
        
        for node_str, state in node_states.items():
            if node_str not in self.node_to_idx:
                continue
            node_idx = self.node_to_idx[node_str]
            occupancy_type = state[0]
            flight_number = str(state[1]) if state[1] else ''
            aircraft_type = str(state[2]) if state[2] else ''
            start_node = str(state[3]) if state[3] else ''
            end_node = str(state[4]) if state[4] else ''
            speed = state[5]
            
            if occupancy_type == 'N':
                features[node_idx, 0] = 0.0
            elif occupancy_type == 'A':
                features[node_idx, 0] = 1.0
            elif occupancy_type == 'D':
                features[node_idx, 0] = 2.0
            
            features[node_idx, 1] = self.flight_number_to_idx.get(flight_number, 0) / max(len(self.flight_number_to_idx), 1)
            features[node_idx, 2] = self.aircraft_type_to_idx.get(aircraft_type, 0) / max(len(self.aircraft_type_to_idx), 1)
            
            if occupancy_type != 'N' and start_node in self.node_to_idx:
                features[node_idx, 3] = self.node_to_idx[start_node] / self.num_nodes
            else:
                features[node_idx, 3] = 0.0
            if occupancy_type != 'N' and end_node in self.node_to_idx:
                features[node_idx, 4] = self.node_to_idx[end_node] / self.num_nodes
            else:
                features[node_idx, 4] = 0.0
            
            features[node_idx, 5] = speed / 100.0 if speed else 0.0
        
        return features
    
    def _encode_future_aircraft(self, future_aircraft_list):
        features = []
        for feat in future_aircraft_list:
            flight_number = str(feat.get('flight_number', ''))
            aircraft_type = str(feat.get('aircraft_type_code', ''))
            encoded = [
                feat['type'],
                feat['start_node_idx'],
                feat['end_node_idx'],
                feat['relative_time'],
                self.flight_number_to_idx.get(flight_number, 0) / max(len(self.flight_number_to_idx), 1),
                self.aircraft_type_to_idx.get(aircraft_type, 0) / max(len(self.aircraft_type_to_idx), 1)
            ]
            features.append(encoded)
        return np.array(features, dtype=np.float32)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        history_features = []
        for _, snapshot_data in sample['history_snapshots']:
            features = self._encode_snapshot(snapshot_data)
            history_features.append(features)
        history_tensor = torch.FloatTensor(np.stack(history_features))
        future_aircraft_array = self._encode_future_aircraft(sample['future_aircraft'])
        future_aircraft_tensor = torch.FloatTensor(future_aircraft_array)
        activation_labels = torch.FloatTensor(sample['activation_labels'])
        return {
            'history': history_tensor,
            'future_aircraft': future_aircraft_tensor,
            'activation_labels': activation_labels,
            'aircraft_ids': sample['future_aircraft_ids']
        }

print(f"✓ 数据集类定义完成")

# ============================================
# 定义STGT模型
# ============================================

print(f"\n定义STGT模型...")

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim).float()
        pe.require_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class STGTLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.spatial_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
    
    def forward(self, x):
        batch_size, seq_len, num_nodes, hidden_dim = x.shape
        x_temporal = x.permute(0, 2, 1, 3).contiguous()
        x_temporal = x_temporal.view(batch_size * num_nodes, seq_len, hidden_dim)
        attn_out, _ = self.temporal_attn(x_temporal, x_temporal, x_temporal)
        x_temporal = self.norm1(x_temporal + attn_out)
        x_temporal = x_temporal.view(batch_size, num_nodes, seq_len, hidden_dim)
        x = x_temporal.permute(0, 2, 1, 3).contiguous()
        x_spatial = x.view(batch_size * seq_len, num_nodes, hidden_dim)
        attn_out, _ = self.spatial_attn(x_spatial, x_spatial, x_spatial)
        x_spatial = self.norm2(x_spatial + attn_out)
        x = x_spatial.view(batch_size, seq_len, num_nodes, hidden_dim)
        x_ffn = self.ffn(x)
        x = self.norm3(x + x_ffn)
        return x

class STGT_NodeActivation_Multi(nn.Module):
    def __init__(self, num_nodes, node_features=6, aircraft_features=6,
                 hidden_dim=32, num_heads=2, num_layers=1, dropout=0.3):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(node_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )
        self.pos_encoding = PositionalEncoding(hidden_dim, max_len=200)
        self.stgt_layers = nn.ModuleList([
            STGTLayer(hidden_dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.aircraft_encoder = nn.Sequential(
            nn.Linear(aircraft_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.aircraft_aggregator = nn.LSTM(
            input_size=hidden_dim, hidden_size=hidden_dim,
            num_layers=1, batch_first=True
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        self.activation_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_nodes)
        )
    
    def encode_history(self, history_graphs):
        batch_size, seq_len, num_nodes, node_features = history_graphs.shape
        x = history_graphs.view(batch_size * seq_len * num_nodes, node_features)
        x = self.node_encoder(x)
        x = x.view(batch_size, seq_len, num_nodes, self.hidden_dim)
        x_temporal = x.permute(0, 2, 1, 3).contiguous()
        x_temporal = x_temporal.view(batch_size * num_nodes, seq_len, self.hidden_dim)
        x_pos = self.pos_encoding(x_temporal)
        x = x_pos.view(batch_size, num_nodes, seq_len, self.hidden_dim)
        x = x.permute(0, 2, 1, 3).contiguous()
        for stgt_layer in self.stgt_layers:
            x = stgt_layer(x)
        context = x[:, -1, :, :].mean(dim=1)
        return context
    
    def forward(self, history_graphs, aircraft_info):
        batch_size = history_graphs.size(0)
        history_repr = self.encode_history(history_graphs)
        num_aircraft = aircraft_info.size(1)
        aircraft_flat = aircraft_info.view(batch_size * num_aircraft, -1)
        aircraft_emb = self.aircraft_encoder(aircraft_flat)
        aircraft_emb = aircraft_emb.view(batch_size, num_aircraft, self.hidden_dim)
        _, (h_n, _) = self.aircraft_aggregator(aircraft_emb)
        aircraft_repr = h_n.squeeze(0)
        combined = torch.cat([history_repr, aircraft_repr], dim=1)
        fused = self.fusion(combined)
        logits = self.activation_predictor(fused)
        return logits

print(f"✓ STGT模型定义完成")

# ============================================
# 加载模型和全局数据
# ============================================

print(f"\n加载模型和全局数据...")

dataset = torch.load(DATASET_PATH, weights_only=False)
print(f"✓ 数据集: {len(dataset)} 个图")

with open(SPLIT_INFO_PATH, 'r') as f:
    split_info = json.load(f)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ 使用设备: {device}")

sample_data = dataset[0]
in_channels = sample_data['history'].shape[-1]

model = STGT_NodeActivation_Multi(
    num_nodes=dataset.num_nodes,
    node_features=in_channels,
    aircraft_features=6,
    hidden_dim=32,
    num_heads=2,
    num_layers=1,
    dropout=0.3
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
model = model.to(device)
model.eval()
print(f"✓ 模型已加载")

with open(AIRCRAFT_PATHS_FILE, 'r') as f:
    aircraft_paths = json.load(f)

with open(NODE_TO_IDX_FILE, 'r') as f:
    node_to_idx = json.load(f)

idx_to_node = {v: k for k, v in node_to_idx.items()}
print(f"✓ 飞机路径和节点映射已加载")

# ============================================
# Rolling Horizon 初始化
# ============================================

print(f"\n初始化Rolling Horizon...")

df_original = pd.read_csv(SNAPSHOT_FIXED_CSV)
df_sandi = pd.read_csv(SANDI_CSV)

aircraft_info_map = {}
for _, row in df_sandi.iterrows():
    aircraft_info_map[int(row['aircraft_id'])] = {
        'flight_number': row['flight_number'],
        'aircraft_type': row['aircraft_type']
    }
# [密度] 复制品补一条, 照抄原机
_n_dup_info = 0
for _b in SCEN['batches']:
    for _a in _b:
        if _a['is_dup'] and int(_a['orig_id']) in aircraft_info_map:
            aircraft_info_map[int(_a['id'])] = aircraft_info_map[int(_a['orig_id'])]
            _n_dup_info += 1
print(f'[密度] 场景 {_A.scenario}: {sum(len(b) for b in SCEN["batches"])} 架 / {len(SCEN["batches"])} 批, '
      f'复制品 {SCEN["n_dup"]} 架(补了航班信息 {_n_dup_info} 条)')

# [修] 起始样本和场景对不上 = 初始历史来自别的时段(原来写死 3000 时, 其它时段块全中招) -> 大声报
_first_orig = [a['id'] for a in SCEN['batches'][0] if not a['is_dup']]
_fut0 = set(str(x) for x in dataset.samples[START_SAMPLE]['future_aircraft_ids'])
if not _first_orig or _first_orig[0] not in _fut0:      # 只查最早那架原机(减密会让第一批混进下一个样本的飞机)
    print(f'★★警告: 场景第一批的原机 {_first_orig[:3]}... 不在样本 {START_SAMPLE} 的未来飞机里 -> '
          f'初始 STGT 历史来自别的时段! 应给 --start_sample <该时段块的 --first>')

# 初始50帧历史（用原始格式）
current_history_snapshots = list(dataset.samples[START_SAMPLE]['history_snapshots'])

# 初始50架飞机ID
initial_50_ids = set(int(aid_str) for aid_str, _ in current_history_snapshots)

# 初始背景CSV
df_background = df_original[df_original['aircraft_id'].isin(initial_50_ids)].copy()
if _A.seconds:
    # [单位] 背景快照(snapshot_all_aircrafts_FIXED.csv)是【统一的毫秒】(每架跨度 ~41 万单位 = ~410 秒, 已核实),
    # 所以直接 /1000 就是秒。不换的话, 背景(1.48e12)和新排的飞机(1.48e9, 秒)对不上。
    for _c in ('edge_t_start', 'edge_t_end'):
        df_background[_c] = df_background[_c] / 1000.0
    print(f'[单位] 背景快照换成秒: {df_background["aircraft_id"].nunique()} 架, '
          f'edge_t_start 范围 {df_background["edge_t_start"].min():.0f} ~ {df_background["edge_t_start"].max():.0f}')

print(f"  ✓ 初始历史: {len(current_history_snapshots)} 帧")
print(f"  ✓ 背景飞机: {len(initial_50_ids)} 架")
print(f"  ✓ 背景CSV行数: {len(df_background)}")

# ============================================
# 读取完整图
# ============================================

def parse_graph_with_runway(filename):
    nodes = {}
    edges = []
    runway_nodes = set()
    with open(filename, 'r') as f:
        lines = f.readlines()
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Nodes' in line:
                current = 'nodes'
            elif 'Edges' in line:
                current = 'edges'
            else:
                current = None
            continue
        if current == 'nodes' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) > 1 and parts[1]:
                node_id = parts[1]
                node_type = parts[3] if len(parts) > 3 else ''
                nodes[node_id] = {'type': node_type}
                if 'runway' in node_type.lower() or 'rwy' in node_type.lower():
                    runway_nodes.add(node_id)
        elif current == 'edges' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) >= 6 and parts[1]:
                edges.append({
                    'id': parts[1],
                    'from': parts[2],
                    'to': parts[3],
                    'weight': float(parts[5]) if parts[5] else 1.0
                })
    return nodes, edges, runway_nodes

full_nodes, full_edges, runway_nodes = parse_graph_with_runway(FULL_GRAPH_FILE)

G_full = nx.Graph()
for edge in full_edges:
    G_full.add_edge(edge['from'], edge['to'], weight=edge['weight'], edge_id=edge['id'])

print(f"✓ 完整图: {len(full_nodes)} 节点, {len(full_edges)} 边")

# 读取飞机数据
with open(AIRCRAFT_DATA_FILE, 'r') as f:
    lines = f.readlines()

aircraft_header = []
aircraft_data = {}
in_data = False

for line in lines:
    if not in_data:
        aircraft_header.append(line)
        if line.startswith('%FIELDS%'):
            in_data = True
        continue
    if line.startswith(';'):
        parts = line.strip().split(';')
        if len(parts) > 1 and parts[1]:
            aircraft_data[parts[1]] = line

print(f"✓ 飞机数据已加载")

# 导入scheduling模块
sys.path.append('.')
from scheduling import kqpptw_comp_scheduling

def _adjust_fixed(timeWindows, edgeTime):
    """[修] 参考实现 scheduling.adjustTimeWindows 的补全版: 原版只处理"被占时段完全落在空闲窗内"(第 55 行),
    部分重叠的两个分支被注释掉(第 61~66 行) -> 部分重叠时锁定被悄悄丢掉。这里补上; 最后照原版删掉 <=1 秒的窗
    (原版边遍历边删会跳元素, 这里不跳)。"""
    out = []
    a, b = edgeTime[0], edgeTime[1]
    for w in timeWindows:
        lo, hi = w[0], w[1]
        if b <= lo or a >= hi:
            out.append(w)
            continue
        if lo < a:
            out.append([lo, a])
        if b < hi:
            out.append([b, hi])
    return [w for w in out if (w[1] - w[0]) > 1]
if _A.fix_adjust:
    import scheduling as _sch
    _sch.adjustTimeWindows = _adjust_fixed
if _A.fast_select:      # [11-02] 可选: 等价快选择, 不给开关时不导入、行为逐位不变
    import scheduling as _sch_fs
    import namoa_fastsel as _nfs
    _nfs.install(_sch_fs)
    print('[修] scheduling.adjustTimeWindows 已换成处理部分重叠的补全版(运行时替换, 文件未改)')
from gm_parse import gm_parser, gm_parser2
from database import readDbase
from heur import readDict
from conflicting_edges import readConflictingEdges

print(f"\n加载数据库...")
dbases = {
    'medium': {
        'straight': readDbase('data/dbase_pek_medium.txt'),
        'breakaway': readDbase('data/dbase_hkg_breakaway_medium.txt'),
        'hold': readDbase('data/dbase_hkg2_hold_medium.txt')
    },
    'heavy': {
        'straight': readDbase('data/dbase_pek_heavy.txt'),
        'breakaway': readDbase('data/dbase_hkg_breakaway_heavy.txt'),
        'hold': readDbase('data/dbase_hkg_hold_heavy.txt')
    }
}

heurDict = readDict('data/heur_hkg.csv')
conflictingEdges = readConflictingEdges('data/hkg_conflicting_edges_post.txt')
print(f"✓ 数据库、启发式、冲突边已加载")

# ============================================
# 图处理辅助函数
# ============================================

print(f"\n定义图处理辅助函数...")

def generate_reduced_graph(activated_nodes_set, original_file, output_file):
    with open(original_file, 'r') as f:
        lines = f.readlines()
    sections = {'before': [], 'nodes_header': [], 'nodes': [], 'edges_header': [], 'edges': []}
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Nodes' in line:
                current = 'nodes'
                sections['nodes_header'].append(line)
            elif 'Edges' in line:
                current = 'edges'
                sections['edges_header'].append(line)
            elif 'Routes' in line or 'Aircraft' in line:
                break
            else:
                current = 'before'
                sections['before'].append(line)
            continue
        if current == 'before':
            sections['before'].append(line)
        elif current == 'nodes':
            if line.startswith(';'):
                parts = line.strip().split(';')
                if len(parts) > 1 and parts[1] and parts[1] in activated_nodes_set:
                    sections['nodes'].append(line)
            else:
                sections['nodes_header'].append(line)
        elif current == 'edges':
            if line.startswith(';'):
                parts = line.strip().split(';')
                if len(parts) >= 4 and parts[1]:
                    if parts[2] in activated_nodes_set and parts[3] in activated_nodes_set:
                        sections['edges'].append(line)
            else:
                sections['edges_header'].append(line)
    with open(output_file, 'w') as f:
        for section in ['before', 'nodes_header', 'nodes', 'edges_header', 'edges']:
            for line in sections[section]:
                f.write(line)
    return {'nodes': len(sections['nodes']), 'edges': len(sections['edges'])}

def ensure_connectivity(input_file, output_file, aircraft_info, G_full, runway_nodes):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    connected_nodes = set()
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Nodes' in line:
                current = 'nodes'
            elif 'Edges' in line:
                current = 'edges'
            else:
                current = None
            continue
        if current == 'nodes' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) > 1 and parts[1]:
                connected_nodes.add(parts[1])
    added_nodes = set()
    added_edges = []
    for ac in aircraft_info:
        start = str(ac['start_node'])
        end = str(ac['end_node'])
        if start not in connected_nodes:
            connected_nodes.add(start)
            added_nodes.add(start)
        if end not in connected_nodes:
            connected_nodes.add(end)
            added_nodes.add(end)
        G_temp = G_full.copy()
        runway_to_exclude = runway_nodes - {start, end}
        G_temp.remove_nodes_from(runway_to_exclude)
        try:
            path = nx.shortest_path(G_temp, start, end, weight='weight')
            for node in path:
                if node not in connected_nodes:
                    connected_nodes.add(node)
                    added_nodes.add(node)
            for i in range(len(path) - 1):
                fn, tn = path[i], path[i+1]
                if G_full.has_edge(fn, tn):
                    edge_data = G_full[fn][tn]
                    added_edges.append({
                        'from': fn, 'to': tn,
                        'id': edge_data.get('edge_id', f'{fn}_{tn}'),
                        'weight': edge_data['weight']
                    })
        except:
            print(f"  ⚠️ 无法连接: {ac['id']} ({start}→{end})")
    print(f"  添加节点: {len(added_nodes)}, 添加边: {len(added_edges)}")
    generate_reduced_graph(connected_nodes, FULL_GRAPH_FILE, output_file)
    return connected_nodes, len(added_nodes), len(added_edges)

def enhance_with_loops(input_file, output_file, G_full):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    connected_nodes = set()
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Nodes' in line:
                current = 'nodes'
            else:
                current = None
            continue
        if current == 'nodes' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) > 1 and parts[1]:
                connected_nodes.add(parts[1])
    G_current = nx.Graph()
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Edges' in line:
                current = 'edges'
            else:
                current = None
            continue
        if current == 'edges' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) >= 4:
                G_current.add_edge(parts[2], parts[3])
    degree_dict = dict(G_current.degree())
    low_degree_nodes = [n for n in connected_nodes if degree_dict.get(n, 0) <= 2]
    added_nodes = set()
    for node in low_degree_nodes:
        if node not in G_full:
            continue
        full_neighbors = set(G_full.neighbors(node))
        current_neighbors = set(G_current.neighbors(node)) if node in G_current else set()
        potential = list(full_neighbors - current_neighbors)
        for neighbor in potential[:MAX_NEIGHBORS_PER_NODE]:
            if neighbor not in connected_nodes:
                connected_nodes.add(neighbor)
                added_nodes.add(neighbor)
    generate_reduced_graph(connected_nodes, FULL_GRAPH_FILE, output_file)
    return connected_nodes, len(added_nodes)

def fix_missing_edges(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    nodes_in_graph = set()
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Nodes' in line:
                current = 'nodes'
            else:
                current = None
            continue
        if current == 'nodes' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) > 1 and parts[1]:
                nodes_in_graph.add(parts[1])
    generate_reduced_graph(nodes_in_graph, FULL_GRAPH_FILE, output_file)

def clean_graph(input_file, output_file, critical_nodes):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    current_nodes = set()
    edges = []
    current = None
    for line in lines:
        if '%SECTION%' in line:
            if 'Nodes' in line:
                current = 'nodes'
            elif 'Edges' in line:
                current = 'edges'
            else:
                current = None
            continue
        if current == 'nodes' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) > 1 and parts[1]:
                current_nodes.add(parts[1])
        elif current == 'edges' and line.startswith(';'):
            parts = line.strip().split(';')
            if len(parts) >= 4:
                edges.append((parts[2], parts[3]))
    G = nx.Graph()
    G.add_edges_from(edges)
    components = list(nx.connected_components(G))
    components_to_remove = [comp for comp in components if not any(n in critical_nodes for n in comp)]
    for comp in components_to_remove:
        current_nodes -= comp
    iteration = 0
    while True:
        iteration += 1
        G = nx.Graph()
        for fn, tn in edges:
            if fn in current_nodes and tn in current_nodes:
                G.add_edge(fn, tn)
        degree_dict = dict(G.degree())
        isolated = [n for n in current_nodes if degree_dict.get(n, 0) == 0]
        hanging = [n for n in current_nodes if degree_dict.get(n, 0) == 1 and n not in critical_nodes]
        if not isolated and not hanging:
            break
        current_nodes -= (set(isolated) | set(hanging))
        if iteration > 1000:
            break
    generate_reduced_graph(current_nodes, FULL_GRAPH_FILE, output_file)
    return current_nodes

def adjustTimeWindows(timeWindows, edgeTime):
    newTimeWindows = []
    for tw in timeWindows:
        tw_start, tw_end = tw[0], tw[1]
        edge_start, edge_end = edgeTime[0], edgeTime[1]
        if tw_end < edge_start or tw_start > edge_end:
            newTimeWindows.append([tw_start, tw_end])
        else:
            if tw_start < edge_start:
                newTimeWindows.append([tw_start, edge_start])
            if tw_end > edge_end:
                newTimeWindows.append([edge_end, tw_end])
    return newTimeWindows if newTimeWindows else [[0.0, 0.0]]

# ============================================
# Rolling Horizon 快照生成函数
# ============================================

def generate_new_snapshots(df_combined, batch_aircraft_ids, aircraft_info_map):
    """从合并CSV生成新的10帧快照"""
    
    batch_ids_int = [int(aid) for aid in batch_aircraft_ids]
    
    all_nodes = set(
        df_combined['edge_from_node'].dropna().astype(int).astype(str)
    ) | set(
        df_combined['edge_to_node'].dropna().astype(int).astype(str)
    )
    
    aircraft_ranges = df_combined.groupby('aircraft_id').agg({
        'edge_t_start': 'min',
        'edge_t_end': 'max'
    }).reset_index()
    
    new_snapshots = []
    
    for aircraft_id in batch_ids_int:
        rows = df_combined[df_combined['aircraft_id'] == aircraft_id]
        if len(rows) == 0:
            print(f"  ⚠️ 飞机{aircraft_id}在CSV中未找到，跳过")
            continue
        
        t_snapshot = rows['edge_t_start'].min()
        node_states = {node: ['N', '', '', '', '', 0] for node in all_nodes}
        
        active_ids = aircraft_ranges[
            (aircraft_ranges['edge_t_start'] <= t_snapshot) &
            (aircraft_ranges['edge_t_end'] > t_snapshot)
        ]['aircraft_id'].tolist()
        
        assigned_aircraft = []
        conflicts = 0
        
        for active_id in active_ids:
            edges_df = df_combined[
                (df_combined['aircraft_id'] == active_id) &
                (df_combined['edge_t_start'] <= t_snapshot) &
                (df_combined['edge_t_end'] > t_snapshot)
            ]
            if len(edges_df) == 0:
                continue
            
            row = edges_df.iloc[0]
            
            if active_id in aircraft_info_map:
                flight_number = aircraft_info_map[active_id]['flight_number']
                acft_type = aircraft_info_map[active_id]['aircraft_type']
            else:
                flight_number = f"FLIGHT_{active_id}"
                acft_type = "UNKNOWN"
            
            edge_duration = row['edge_t_end'] - row['edge_t_start']
            progress = (t_snapshot - row['edge_t_start']) / edge_duration if edge_duration > 0 else 0.5
            
            from_node = str(int(row['edge_from_node'])) if pd.notna(row['edge_from_node']) else None
            to_node = str(int(row['edge_to_node'])) if pd.notna(row['edge_to_node']) else None
            
            preferred = to_node if progress >= 0.5 else from_node
            fallback = from_node if progress >= 0.5 else to_node
            
            assigned_node = None
            for candidate in [preferred, fallback]:
                if candidate and candidate in node_states and node_states[candidate][0] == 'N':
                    assigned_node = candidate
                    break
            
            if assigned_node is None:
                conflicts += 1
                continue
            
            node_states[assigned_node] = [
                'A' if row['aircraft_type'] == 'arrival' else 'D',
                flight_number,
                acft_type,
                str(int(row['start_node'])) if pd.notna(row['start_node']) else '',
                str(int(row['end_node'])) if pd.notna(row['end_node']) else '',
                int(row['edge_avg_speed'] * 3.6) if pd.notna(row['edge_avg_speed']) else 0
            ]
            assigned_aircraft.append(str(active_id))
        
        snapshot = (
            str(aircraft_id),
            {
                'timestamp': float(t_snapshot),
                'readable_time': datetime.fromtimestamp(t_snapshot/1000).strftime('%Y-%m-%d %H:%M:%S'),
                'aircraft_info': {
                    'id': str(aircraft_id),
                    'flight_number': aircraft_info_map.get(aircraft_id, {}).get('flight_number', f'FLIGHT_{aircraft_id}'),
                    'aircraft_type': aircraft_info_map.get(aircraft_id, {}).get('aircraft_type', 'UNKNOWN'),
                },
                'node_states': node_states,
                'num_active_flights': len(assigned_aircraft),
                'conflicts': conflicts,
                'active_aircraft_ids': assigned_aircraft
            }
        )
        new_snapshots.append((t_snapshot, snapshot))
    
    # 按时间排序
    new_snapshots.sort(key=lambda x: x[0])
    return [s[1] for s in new_snapshots]

print(f"✓ 辅助函数定义完成")

# ============================================
# 主循环
# ============================================

SCHED_T, BATCH_T = [], []      # [重跑] 每批 NAMOA* 调度用时 / 每批总用时
SEARCH_T = []                  # [11-02 --record_search] 每批 参考实现 逐架搜索用时之和(不含建图)
SEARCH_AC = []                 # [11-03 --record_search] 逐架搜索用时(参考实现的 runTimes 原样; 看单架超过 10 s 的比例)
all_paths = {}
previous_batch_paths = None
batch_info = []
batch_aircraft_mapping = {}

for batch_idx, (sample_idx, num_aircraft) in enumerate(BATCH_CONFIG):
    
    print("\n" + "="*100)
    print(f"Batch {batch_idx}: 样本{sample_idx}, {num_aircraft}架飞机")
    print("="*100)
    
    batch_start_time = time.time()
    
    # ============================================
    # Step 1: STGT预测（用滚动历史）
    # ============================================
    
    print(f"\n[{batch_idx}.1] STGT预测（使用滚动历史）...")
    
    # [密度] 这一批的飞机取自场景文件(原机 == 数据集样本原样, 复制品 = 原机平移 120 秒)
    SB = SCEN['batches'][batch_idx]
    aircraft_ids = [a['id'] for a in SB]
    _orig_of = {a['id']: a['orig_id'] for a in SB}
    
    test_aircraft_info = []
    for aid in aircraft_ids:
        if _orig_of[aid] in aircraft_paths:
            ap = aircraft_paths[_orig_of[aid]]
            test_aircraft_info.append({
                'id': aid,
                'flight_number': ap['flight_number'],
                'type': ap['type'],
                'start_node': ap['path'][0],
                'end_node': ap['path'][-1]
            })
    
    print(f"  ✓ 测试飞机: {len(test_aircraft_info)} 架")
    
    # 生成.acr文件
    acr_file = P(f'test_{num_aircraft}_aircraft_testset_{sample_idx}.acr')
    with open(acr_file, 'w') as f:
        for line in aircraft_header:
            f.write(line)
        for a in SB:                                   # [密度] 原机 = 原行; 复制品 = 换编号 + 时刻平移后的行
            f.write(a['acr_line_s'] if _A.seconds else a['acr_line'])   # [单位] 秒 = 参考实现 框架的单位
    print(f"  ✓ .acr文件已保存: {acr_file}")
    
    # ← 关键改动：用滚动历史编码，不用预制的history tensor
    history_features = []
    for _, snapshot_data in current_history_snapshots:
        features = dataset._encode_snapshot(snapshot_data)
        history_features.append(features)
    
    history = torch.FloatTensor(np.stack(history_features)).unsqueeze(0).to(device)
    future_aircraft = torch.FloatTensor(dataset._encode_future_aircraft([a['future_feat'] for a in SB])).unsqueeze(0).to(device)   # [密度]
    
    print(f"  ✓ 滚动历史: {len(current_history_snapshots)} 帧, 张量形状: {history.shape}")
    
    with torch.no_grad():
        logits = model(history, future_aircraft)
        pred_probs = torch.sigmoid(logits).cpu().numpy().flatten()
    
    predicted_activated = pred_probs >= THRESHOLD
    
    # 强制添加起终点
    critical_node_ids = set()
    for ac in test_aircraft_info:
        critical_node_ids.add(str(ac['start_node']))
        critical_node_ids.add(str(ac['end_node']))
    
    critical_node_indices = set()
    for node_id in critical_node_ids:
        if node_id in node_to_idx:
            critical_node_indices.add(node_to_idx[node_id])
    
    predicted_node_indices_set = set(np.where(predicted_activated)[0]) | critical_node_indices
    predicted_node_indices = np.array(list(predicted_node_indices_set))
    
    print(f"  ✓ 预测节点: {len(predicted_node_indices)}")
    
    # ============================================
    # Step 2-6: 生成最终预测图
    # ============================================
    
    print(f"\n[{batch_idx}.2-6] 生成最终预测图...")
    
    predicted_node_ids = set(idx_to_node[idx] for idx in predicted_node_indices if idx in idx_to_node)
    predicted_graph_file = P(f'HKG_predicted_testset_{sample_idx}.txt')
    generate_reduced_graph(predicted_node_ids, FULL_GRAPH_FILE, predicted_graph_file)
    
    connected_file = P(f'HKG_predicted_testset_{sample_idx}_connected.txt')
    nodes_connected, added_n, added_e = ensure_connectivity(
        predicted_graph_file, connected_file, test_aircraft_info, G_full, runway_nodes)
    print(f"  ✓ 添加节点: {added_n}, 添加边: {added_e}")
    
    enhanced_file = P(f'HKG_predicted_testset_{sample_idx}_enhanced.txt')
    nodes_enhanced, added_e = enhance_with_loops(connected_file, enhanced_file, G_full)
    
    fixed_file = P(f'HKG_predicted_testset_{sample_idx}_fixed.txt')
    fix_missing_edges(enhanced_file, fixed_file)
    
    critical_nodes = set()
    for ac in test_aircraft_info:
        critical_nodes.add(str(ac['start_node']))
        critical_nodes.add(str(ac['end_node']))
    
    final_file = P(f'HKG_predicted_testset_{sample_idx}_final.txt')
    nodes_final = clean_graph(fixed_file, final_file, critical_nodes)
    
    print(f"  ✓ 最终图: {final_file} ({len(nodes_final)} 节点)")
    if _A.full_graph:
        # [完整图] 换成完整图 = 我们的 SegmentModel 用的同一份(HKG_allFlights_GM.txt 的全部边 + 23 条跑道边 100xx,
        #   和 fullgraph_m1_dens.py 一致)。上面的 STGT 预测照跑但不用(只多 ~0.1 秒, 不计入调度用时)。
        final_file = 'data/HKG_network_post.txt'
        print(f"  ✓ [完整图] 本批改用 {final_file}")
    
    # ============================================
    # Step 7: 加载最终图
    # ============================================
    
    print(f"\n[{batch_idx}.7] 加载最终图...")
    
    _, nodes, edges_raw = gm_parser(final_file, 'data/PEK5_angles.txt')
    edges = [e for e in edges_raw if len(e) == 8]
    xedges = {e[0]: e for e in edges}
    
    _, _, _, aircrafts = gm_parser2(acr_file, '')
    
    print(f"  ✓ 图: {len(nodes)} 节点, {len(edges)} 边")
    print(f"  ✓ 飞机: {len(aircrafts)} 架")
    
    # ============================================
    # Step 8: 时间窗口锁定
    # ============================================
    
    if batch_idx == 0 or previous_batch_paths is None:
        locked_time_windows = None
        print(f"\n[{batch_idx}.8] 第一个批次，无需锁定时间窗口")
    else:
        print(f"\n[{batch_idx}.8] 计算锁定的时间窗口...")
        locked_time_windows = {}
        _src = all_paths if _A.fix_lock else previous_batch_paths     # [修锁] 之前所有批, 不只上一批

        def _lock(_eid, _t):
            if _eid not in xedges:
                return
            _e = xedges[_eid]
            for _key in (((_e[1], _e[2]), (_e[2], _e[1])) if _A.fix_lock else ((_e[1], _e[2]),)):   # [修锁] 两个方向
                if _key not in locked_time_windows:
                    locked_time_windows[_key] = [[0.0, float('inf')]]
                locked_time_windows[_key] = adjustTimeWindows(locked_time_windows[_key], _t)
        for aircraft_id, path in _src.items():
            _own = {_x for _sg in path for _x in _sg[2]['et']}
            for segment in path:
                edgeTimes = segment[2]['et']
                for edge_id, times in edgeTimes.items():
                    edgeTime = times[0][:2]
                    _lock(edge_id, edgeTime)
                    if _A.fix_lock:                    # [修锁] 60 米冲突边也锁(同 参考实现: 自己路线上的边不锁)
                        for _e2, _d in conflictingEdges.get(edge_id, {}).items():
                            if _d <= 60 and _e2 not in _own:
                                _lock(_e2, edgeTime)
        print(f"  ✓ 锁定了Batch {batch_idx-1}的时间窗口，影响 {len(locked_time_windows)} 条边")
    
    # ============================================
    # Step 9: 调度
    # ============================================
    
    print(f"\n[{batch_idx}.9] 调度...")
    
    # 清空上一批次的roll csv（如果存在）
    if os.path.exists(ROLL_CSV):
        os.remove(ROLL_CSV)
        print(f"  ✓ 清空上一批次的{ROLL_CSV}")
    
    schedule_start_time = time.time()

    # [修 2026-09-25] scheduling.py(不能改)把 roll.csv 写到【当前目录】的 snapshot_all_aircrafts_roll.csv;
    #   09-16 的"并行安全"改动只把本脚本读的路径改成 runs/<tag>/, 写的一方没跟着变 -> 从那以后
    #   每批都"未找到 roll.csv, 跳过历史更新", STGT 历史【从来没滚过】(一直是初始 50 帧)。
    #   修法: 只在调度调用期间切到 runs/<tag>/(调度函数里唯一的文件读写就是这个 csv, 已核实),
    #   csv 就落在 ROLL_CSV 上 -> 历史照原脚本滚动; 并行时各进程各写各的目录, 仍然安全。
    _cwd0 = os.getcwd()
    if not _A.legacy_no_roll:
        os.chdir(OUT)
    try:
        selectedPaths, returnCosts, runTimes, numSols = kqpptw_comp_scheduling(
            name=f'batch{batch_idx}_sample{sample_idx}',
            nodes=nodes,
            edges=edges,
            aircrafts=aircrafts,
            dbases=dbases,
            heurDict=heurDict,
            conflictingEdges=conflictingEdges,
            multiCosts=MC,
            preference=[PT, PF, 0],
            evenSelection=False,
            rwyEdges={},
            rwyExits={},
            costsOnly=False,
            path_edges=[],
            route_to_follow=[],
            prebuilt_G=None,
            locked_time_windows=locked_time_windows
        )
    finally:
        os.chdir(_cwd0)

    schedule_time = time.time() - schedule_start_time
    SCHED_T.append(schedule_time)
    if _A.record_search:
        SEARCH_T.append(sum(float(_x) for _x in runTimes))
        SEARCH_AC.extend(float(_x) for _x in runTimes)

    if _A.dump_labels:      # [标签] 按部署结构导 BC 标签: 这一批是在"前面所有批次已占用"的真实状态下排的
        import sys as _sys
        _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts', 'pipeline'))
        from namoa_mc2_batch import dump_labels as _dl

        class _Shim:
            multiCosts = MC
            after_frac = 0.0
            window = 0
            n = len(aircrafts)
            bootstrap_win = -1
            held_out = False
        if _LBL_META is None:
            from data_loader import load_aircraft as _la      # 和我们 env 用的是同一个来源 -> 标签和重放口径一致
            _LBL_META = {str(x['id']): {'start_time': float(x.get('start_time', 0.0)),
                                        'weight_class': x.get('weight_class', 'medium')}
                         for x in _la()}
            # [修 09-25] 复制品(编号 9000000+)在原始数据里查不到 -> 原来默认 medium, 重型机的复制品在重放时被当成
            #   中型(dbase 剖面不同 -> 专家选的剖面在候选里对不上)。改成照抄原机的机型; 出发时刻用复制品自己的。
            for _b in SCEN['batches']:
                for _a in _b:
                    if _a['is_dup'] and _a['orig_id'] in _LBL_META:
                        _LBL_META[_a['id']] = dict(_LBL_META[_a['orig_id']], start_time=_a['t_ms'] / 1000.0)
        _meta = _LBL_META
        os.makedirs(_A.dump_labels, exist_ok=True)
        _n = _dl(os.path.join(_A.dump_labels, f'labels_b{batch_idx}.json'),
                 f'{_A.tag}_b{batch_idx}', _Shim(), [PT, PF, 0], aircrafts, selectedPaths, _meta)
        print(f"  ✓ [标签] 第 {batch_idx} 批导出 {_n} 个决策点")
    
    print(f"\n✓ Batch {batch_idx} 调度完成！")
    print(f"  成功调度: {len(selectedPaths)} 架飞机")
    print(f"  调度用时: {schedule_time:.2f}秒")
    
    # ============================================
    # Step 10: 保存路径
    # ============================================
    
    batch_paths = {}
    for i, aircraft in enumerate(aircrafts):
        aircraft_id = str(aircraft[0])
        if i < len(selectedPaths):
            batch_paths[aircraft_id] = selectedPaths[i]
            all_paths[aircraft_id] = selectedPaths[i]
            batch_aircraft_mapping[aircraft_id] = batch_idx
    
    batch_pkl_file = P(f'batch{batch_idx}_sample{sample_idx}_paths.pkl')
    with open(batch_pkl_file, 'wb') as f:
        pickle.dump(batch_paths, f)
    print(f"  ✓ 路径已保存: {batch_pkl_file}")
    
    previous_batch_paths = batch_paths
    
    # ============================================
    # Step 11: Rolling Horizon 更新历史
    # ============================================
    
    print(f"\n[{batch_idx}.11] 更新Rolling Horizon历史...")
    
    if os.path.exists(ROLL_CSV):
        df_batch = pd.read_csv(ROLL_CSV)
        print(f"  ✓ 当前批次CSV: {len(df_batch)} 行, {df_batch['aircraft_id'].nunique()} 架飞机")
        
        # 合并背景+当前批次
        df_combined = pd.concat([df_background, df_batch], ignore_index=True)
        
        # 生成新的10帧快照
        new_snapshots = generate_new_snapshots(
            df_combined,
            aircraft_ids,
            aircraft_info_map
        )
        print(f"  ✓ 新快照: {len(new_snapshots)} 帧")
        
        # 记录即将滑出的10架飞机ID
        oldest_10_ids = set(int(aid_str) for aid_str, _ in current_history_snapshots[:10])
        
        # 更新滚动历史：删前10帧，加新10帧
        current_history_snapshots = current_history_snapshots[10:] + new_snapshots
        print(f"  ✓ 滚动历史更新: {len(current_history_snapshots)} 帧")
        
        # 更新背景：删掉最早10架，加入当前批次
        df_background = pd.concat([
            df_background[~df_background['aircraft_id'].isin(oldest_10_ids)],
            df_batch
        ], ignore_index=True)
        print(f"  ✓ 背景更新: {df_background['aircraft_id'].nunique()} 架飞机")
        
    else:
        print(f"  ⚠️ 未找到{ROLL_CSV}，跳过历史更新")
    
    # 记录批次信息
    batch_info.append({
        'batch_idx': batch_idx,
        'sample_idx': sample_idx,
        'num_aircraft': len(batch_paths),
        'total_time': sum([c[0] for c in returnCosts]),
        'total_fuel': sum([c[1] for c in returnCosts]),
        'avg_time': schedule_time / len(selectedPaths) if selectedPaths else 0,
        'locked_edges': len(locked_time_windows) if locked_time_windows else 0
    })
    
    batch_elapsed = time.time() - batch_start_time
    BATCH_T.append(batch_elapsed)
    print(f"\n  批次总用时: {batch_elapsed:.2f}秒 ({batch_elapsed/60:.2f}分钟)")

# ============================================
# 验证：检查批次间冲突
# ============================================

print("\n" + "="*100)
print("最终验证：检查批次间冲突")
print("="*100)

def extract_occupancy_by_batch(paths, batch_mapping):
    occupancy_by_batch = {}
    for aircraft_id, path in paths.items():
        batch_idx = batch_mapping.get(aircraft_id, -1)
        for segment in path:
            edgeTimes = segment[2]['et']
            for edge_id, times in edgeTimes.items():
                t_start = int(times[0][0])
                t_end = int(times[0][1])
                for t in range(t_start, t_end + 1):
                    key = (edge_id, t)
                    if key not in occupancy_by_batch:
                        occupancy_by_batch[key] = {}
                    if batch_idx not in occupancy_by_batch[key]:
                        occupancy_by_batch[key][batch_idx] = []
                    occupancy_by_batch[key][batch_idx].append(aircraft_id)
    return occupancy_by_batch

occupancy_by_batch = extract_occupancy_by_batch(all_paths, batch_aircraft_mapping)
print(f"  ✓ 总时空占用点: {len(occupancy_by_batch)}")

total_conflicts = 0
conflict_details = []

for key, batch_dict in occupancy_by_batch.items():
    if len(batch_dict) > 1:
        total_conflicts += 1
        if len(conflict_details) < 10:
            conflict_info = {
                'edge_id': key[0],
                'time': key[1],
                'batches': {f'batch{b}': a for b, a in batch_dict.items()}
            }
            conflict_details.append(conflict_info)

if total_conflicts == 0:
    print(f"\n🎉 验证通过！所有批次之间无冲突！")
else:
    print(f"\n⚠️ 发现 {total_conflicts} 个批次间冲突")
    for i, c in enumerate(conflict_details, 1):
        print(f"  {i}. 边{c['edge_id']}, 时间{c['time']}: {c['batches']}")

# ============================================
# 保存最终结果
# ============================================

print("\n" + "="*100)
print("保存最终结果")
print("="*100)

with open(P('all_batches_paths.pkl'), 'wb') as f:
    pickle.dump(all_paths, f)
print(f"✓ 所有路径已保存: all_batches_paths_rolling_singleobj_timepref_rerun.pkl ({len(all_paths)}架飞机)")

aircraft_costs = {}
for aircraft_id, path in all_paths.items():
    total_time = sum([seg[2]['obj'][0] for seg in path])
    total_fuel = sum([seg[2]['obj'][1] for seg in path])
    batch_idx = batch_aircraft_mapping.get(aircraft_id, -1)
    aircraft_costs[aircraft_id] = {
        'batch': f'batch{batch_idx}' if batch_idx != -1 else 'unknown',
        'time': total_time,
        'fuel': total_fuel
    }

with open(P('all_aircraft_costs.json'), 'w', encoding='utf-8') as f:
    json.dump(aircraft_costs, f, indent=2, ensure_ascii=False)
print(f"✓ JSON已保存: all_aircraft_costs_rolling_singleobj_timepref_rerun.json")

import csv
with open(P('all_aircraft_costs.csv'), 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['aircraft_id', 'batch', 'time_seconds', 'fuel_kg'])
    for aircraft_id, cost in aircraft_costs.items():
        writer.writerow([aircraft_id, cost['batch'], cost['time'], cost['fuel']])
print(f"✓ CSV已保存: all_aircraft_costs_rolling_singleobj_timepref_rerun.csv")

# ============================================
# 最终统计
# ============================================

TOTAL_TIME = time.time() - TOTAL_START_TIME

print("\n" + "="*100)
print("最终统计")
print("="*100)

print(f"\n批次信息:")
for info in batch_info:
    print(f"  Batch {info['batch_idx']} (样本{info['sample_idx']}):")
    print(f"    飞机: {info['num_aircraft']} 架")
    print(f"    锁定边: {info['locked_edges']} 条")
    print(f"    总滑行时间: {info['total_time']:.2f}s")
    print(f"    总燃油: {info['total_fuel']:.2f}kg")
    print(f"    平均调度时间: {info['avg_time']:.2f}s/架")

print(f"\n总计:")
print(f"  批次数: {len(BATCH_CONFIG)}")
print(f"  总飞机: {len(all_paths)} 架")
print(f"  冲突数: {total_conflicts} {'✅' if total_conflicts == 0 else '⚠️'}")
print(f"  ⏱️ 总用时: {TOTAL_TIME:.2f}秒 ({TOTAL_TIME/60:.2f}分钟)")

print("\n" + "="*100)
print("完成！")
print("="*100)

# ============================================
# [重跑] 机器可读汇总
# ============================================
_tt = sum(v['time'] for v in aircraft_costs.values())
_ff = sum(v['fuel'] for v in aircraft_costs.values())
_n = len(aircraft_costs)
_summ = {'mc': MC, 'pref': [PT, PF], 'tag': _A.tag, 'n': _n, 'time': _tt, 'fuel': _ff,
         'weighted_own_pref': PT * _tt + PF * _ff, 'w05': 0.5 * _tt + 0.5 * _ff, 'conflicts': total_conflicts,
         'sched_s': sum(SCHED_T), 'sched_per_ac': sum(SCHED_T) / max(_n, 1),
         'pipeline_s': sum(BATCH_T), 'pipeline_per_ac': sum(BATCH_T) / max(_n, 1),
         'total_s': TOTAL_TIME, 'sched_per_batch': SCHED_T, 'batch_s': BATCH_T}
if _A.record_search:     # [11-02] 只在给了开关时多写这几项, 不给时 summary.json 逐字节不变
    _summ.update({'fast_select': bool(_A.fast_select), 'search_s': sum(SEARCH_T),
                  'search_per_ac': sum(SEARCH_T) / max(_n, 1), 'search_per_batch': SEARCH_T,
                  'search_per_aircraft': SEARCH_AC})
with open(P('summary.json'), 'w', encoding='utf-8') as f:
    json.dump(_summ, f, indent=1, ensure_ascii=False)
print(f"M1_RESULT tag={_A.tag} mc={MC} pref={PT},{PF} n={_n} time={_tt:.1f} fuel={_ff:.1f} "
      f"w05={0.5 * _tt + 0.5 * _ff:.1f} conflicts={total_conflicts} "
      f"sched_ms_per_ac={sum(SCHED_T) / max(_n, 1) * 1000:.0f} pipeline_ms_per_ac={sum(BATCH_T) / max(_n, 1) * 1000:.0f}")
