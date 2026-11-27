#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载 —— 读 HKG 滑行道图(节点坐标/类型, 边长) 和 航班(起终点/时间/机型)。
GM格式:
  Nodes:  ;id;x;y;lat;lon;name;type;
  Edges:  ;id;from;to;directed;length;spec;traversal_time;name;
航班(.acr):
  ;id;arrival/departure;start_node;end_node;[start_time..];[end_time..];...;weight_class;...
坐标为投影米制; 直接用于GAT特征/距离/转弯角度计算。

独立运行可自检:  python data_loader.py
"""
import math
import os
import sys

import networkx as nx
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from aircraft_params import type_to_weight_class


def load_graph(graph_file=config.GRAPH_FILE):
    """返回: nodes {id:{'x','y','type'}}, edges [{'id','u','v','length'}], nx无向图G"""
    nodes = {}
    edges = []
    section = None
    with open(graph_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if '%SECTION%1%;Nodes;' in line:
                section = 'nodes'; continue
            if '%SECTION%1%;Edges;' in line:
                section = 'edges'; continue
            if '%' in line or not line.startswith(';'):
                continue
            parts = line.rstrip('\n').split(';')
            # parts[0]='' (行首;), 之后是字段
            if section == 'nodes':
                # ;id;x;y;lat;lon;name;type;
                if len(parts) >= 8 and parts[1]:
                    nodes[parts[1]] = {
                        'x': float(parts[2]) if parts[2] else 0.0,
                        'y': float(parts[3]) if parts[3] else 0.0,
                        'type': parts[7] if parts[7] else 'intermediate',
                    }
            elif section == 'edges':
                # ;id;from;to;directed;length;spec;traversal_time;name;
                if len(parts) >= 6 and parts[1]:
                    edges.append({
                        'id': parts[1], 'u': parts[2], 'v': parts[3],
                        'length': float(parts[5]) if parts[5] else 0.0,
                    })

    G = nx.Graph()
    for nid, nd in nodes.items():
        G.add_node(nid, x=nd['x'], y=nd['y'], type=nd['type'])
    for e in edges:
        if e['u'] in nodes and e['v'] in nodes:
            G.add_edge(e['u'], e['v'], id=e['id'], length=e['length'])
    return nodes, edges, G


def edge_angle(nodes, a, b, c):
    """节点 a->b->c 在 b 处的【滑行道夹角】(度), 跟论文约定一致:
    两条滑行道段(a-b 和 b-c)相交所成的角, 直行≈180°, 急转弯→小角度。
    论文: 夹角<150° 算转弯(需减速); 等价于行进方向偏转≥30°。
    计算: 行进方向偏转 deflection = angle(b->a? ) ... 用 (进入方向 vs 离开方向) 的偏转,
          滑行道夹角 = 180° - 偏转。"""
    ax, ay = nodes[a]['x'], nodes[a]['y']
    bx, by = nodes[b]['x'], nodes[b]['y']
    cx, cy = nodes[c]['x'], nodes[c]['y']
    v1 = (bx - ax, by - ay)   # 进入b的行进方向
    v2 = (cx - bx, cy - by)   # 离开b的行进方向
    n1 = math.hypot(*v1); n2 = math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 180.0
    cosang = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cosang = max(-1.0, min(1.0, cosang))
    deflection = math.degrees(math.acos(cosang))   # 0=直行, 180=掉头
    return 180.0 - deflection                       # 滑行道夹角: 180=直行, 小=急转弯


def load_aircraft(acr_file=config.AIRCRAFT_DATA_FILE, sandy_csv=config.SANDY_CSV):
    """返回航班列表 [{'id','kind','start_node','end_node','start_time'(s),'weight_class'}]。
    机型: 优先用 Sandy CSV 的 aircraft_type 判 medium/heavy; 否则默认 medium。"""
    # 机型/尾流类别映射表(从已处理的 with_icao CSV)。
    # 直接用你映射好的 wake_category 列(H=heavy, M=medium), 跟你之前的处理完全一致,
    # 不再自己按机型前缀推(更准)。同时留 aircraft_type 备查。
    type_map = {}      # aid -> aircraft_type (如 B772)
    wake_map = {}      # aid -> wake_category (H/M/L)
    if os.path.exists(sandy_csv):
        try:
            df = pd.read_csv(sandy_csv)
            for _, row in df.iterrows():
                aid = str(row['aircraft_id'])
                type_map[aid] = str(row.get('aircraft_type', ''))
                wake_map[aid] = str(row.get('wake_category', '')).strip().upper()
        except Exception:
            pass

    aircraft = []
    in_data = False
    with open(acr_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('%FIELDS%'):
                in_data = True; continue
            if not in_data or not line.startswith(';'):
                continue
            parts = line.rstrip('\n').split(';')
            if len(parts) < 7 or not parts[1]:
                continue
            aid = parts[1]
            kind = parts[2]                     # arrival / departure
            start_node = parts[3]
            end_node = parts[4]
            # parts[5] = [start_time,...] 毫秒; 取第一个 /1000 → 秒
            st_field = parts[5].strip('[]')
            try:
                start_time = float(st_field.split(',')[0]) / 1000.0
            except Exception:
                start_time = 0.0
            # 机型/重量类别: 优先用你映射好的 wake_category (H->heavy, M->medium)
            ac_type = type_map.get(aid, '')
            wake = wake_map.get(aid, '')
            if wake == 'H':
                wc = 'heavy'
            elif wake == 'M':
                wc = 'medium'
            elif wake in ('L', 'J'):   # light/super, 论文只有medium/heavy; light归medium(论文不含light)
                wc = 'medium'
            else:
                wc = _icao_to_weight_class(ac_type)   # CSV没匹配上时才退回前缀推断
            aircraft.append({
                'id': aid, 'kind': kind,
                'start_node': start_node, 'end_node': end_node,
                'start_time': start_time, 'weight_class': wc,
                'aircraft_type': ac_type,
            })
    return aircraft


# ICAO机型 → 尾流/重量类别(medium/heavy)。宽体归heavy, 其余medium。
_HEAVY_PREFIXES = ('B74', 'B77', 'B78', 'A33', 'A34', 'A35', 'A38', 'B76', 'MD11', 'IL96', 'A30')


def _icao_to_weight_class(ac_type):
    s = str(ac_type).strip().upper()
    if any(s.startswith(p) for p in _HEAVY_PREFIXES):
        return 'heavy'
    if not s:
        return 'medium'
    return 'medium'


def select_time_window(aircraft, start_sec=None, duration_sec=3600.0, max_count=None):
    """选一个时间窗内的航班(对齐论文'1小时~50架'的规模)。
    start_sec=None 则从最早航班开始; duration_sec 默认1小时; max_count 可再限数量。"""
    acs = sorted(aircraft, key=lambda a: a['start_time'])
    if not acs:
        return []
    t0 = start_sec if start_sec is not None else acs[0]['start_time']
    window = [a for a in acs if t0 <= a['start_time'] < t0 + duration_sec]
    if max_count:
        window = window[:max_count]
    return window


def find_busiest_window(aircraft, duration_sec=3600.0):
    """找航班最密集的一个时间窗(滑窗), 返回 (t_start, 该窗内航班列表)。
    对齐论文: 挑一个繁忙小时(~50架), 而不是数据最早那个稀疏的小时。"""
    acs = sorted(aircraft, key=lambda a: a['start_time'])
    n = len(acs)
    if n == 0:
        return None, []
    times = [a['start_time'] for a in acs]
    best_i, best_count = 0, 0
    j = 0
    for i in range(n):
        if j < i:
            j = i
        while j < n and times[j] < times[i] + duration_sec:
            j += 1
        cnt = j - i
        if cnt > best_count:
            best_count = cnt
            best_i = i
    t0 = times[best_i]
    window = [a for a in acs if t0 <= a['start_time'] < t0 + duration_sec]
    return t0, window


if __name__ == '__main__':
    print('=== 自检: 加载HKG图 ===')
    nodes, edges, G = load_graph()
    print(f'节点: {len(nodes)}, 边: {len(edges)}, 连通分量: {nx.number_connected_components(G)}')
    sample = list(nodes.items())[0]
    print(f'节点样例: {sample}')
    # 坐标范围
    xs = [n["x"] for n in nodes.values()]; ys = [n["y"] for n in nodes.values()]
    print(f'x范围[{min(xs):.0f},{max(xs):.0f}]  y范围[{min(ys):.0f},{max(ys):.0f}]')
    types = {}
    for n in nodes.values():
        types[n['type']] = types.get(n['type'], 0) + 1
    print(f'节点类型分布: {types}')

    print('\n=== 自检: 加载航班 ===')
    ac = load_aircraft()
    print(f'总航班: {len(ac)}')
    if ac:
        print(f'航班样例: {ac[0]}')
        wc = {}
        for a in ac:
            wc[a['weight_class']] = wc.get(a['weight_class'], 0) + 1
        print(f'机型分布: {wc}')
        win0 = select_time_window(ac, duration_sec=3600.0)
        print(f'首个1小时窗内航班数: {len(win0)} (数据最早那小时, 可能很稀疏)')
        t0, busy = find_busiest_window(ac, duration_sec=3600.0)
        import datetime as _dt
        print(f'最繁忙1小时窗: 起点 {_dt.datetime.fromtimestamp(t0, _dt.timezone.utc)} UTC, '
              f'共 {len(busy)} 架 (论文规模~50架, 训练就用这种繁忙窗)')
        # 半小时窗看看
        _, busy30 = find_busiest_window(ac, duration_sec=1800.0)
        print(f'最繁忙30分钟窗: {len(busy30)} 架')

    print('\n=== 自检: 转弯角度样例 ===')
    # 找一个度数>=2的节点算个转弯角
    for nid in nodes:
        nbrs = list(G.neighbors(nid))
        if len(nbrs) >= 2:
            ang = edge_angle(nodes, nbrs[0], nid, nbrs[1])
            print(f'节点{nid}: {nbrs[0]}->{nid}->{nbrs[1]} 夹角={ang:.1f}° '
                  f'({"转弯需减速" if ang < config.TURN_ANGLE_THRESHOLD_DEG else "近似直行"})')
            break
    print('\n数据加载自检完成。')
