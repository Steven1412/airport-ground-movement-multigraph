#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第1步:段构造 + 段级速度剖面评估器(严格版地基)
=================================================================================
【严格,不简化】直接复用 参考实现的段构造代码(landmarks_kqpptw.expandSegments_kqpptw):
  - 相邻边偏离角 < 30° → 合并进同一 segment(直行);>= 30° → 转弯,段结束。
  - 一个 segment = 两个转弯之间的一整条直行边序列。
然后按【整段总长】查 dbase 速度剖面(和 参考实现 一致,不再按单边长查)。

这一步只验证地基:段构造对不对、段级10个速度剖面(时间-油耗权衡)拿得对不对。
后续第2步的 RL 环境会用这里的 SegmentModel。

在远程项目根目录跑(landmarks_kqpptw/gm_parse/data 都在那):
  python3 scripts/pipeline/segment_model.py
"""
import contextlib
import io
import os
import sys

# 项目根目录(参考实现的代码在那)加进 path
_ROOT = os.getcwd()
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx
from gm_parse import gm_parser
from landmarks_kqpptw import buildEdgeSuccessors, expandSegments_kqpptw
from database_seg import calculateEdgeTimes   # 段版专用副本(修了初速0 breakaway的sqrt负判别式崩溃); 原版database.py留给NAMOA*
from speed_profiles import SpeedProfiles

# dbase 路径(跟 union 管线一致)
DBASE_FILES = {
    'medium': {'straight': 'data/dbase_pek_medium.txt',
               'breakaway': 'data/dbase_hkg_breakaway_medium.txt',
               'hold': 'data/dbase_hkg2_hold_medium.txt'},
    'heavy': {'straight': 'data/dbase_pek_heavy.txt',
              'breakaway': 'data/dbase_hkg_breakaway_heavy.txt',
              'hold': 'data/dbase_hkg_hold_heavy.txt'},
}


class SegmentModel:
    """封装 参考实现的段构造 + 段级速度剖面。
    - expand(starting_edge, pred_node): 复用 参考实现的 expandSegments_kqpptw, 返回从该边出发到下一转弯为止的段(可能多条)。
    - seg_length(segment): 段总长(各边长之和)。
    - seg_profiles(segment, weight_class, seg_type): 该段的10个速度剖面 [(时间,油耗),...](按整段长查dbase)。"""

    def __init__(self, graph_file='data/HKG_network_post.txt', angles_file='data/PEK5_angles.txt'):
        _, self.nodes, edges = gm_parser(graph_file, angles_file)
        # 跟 参考实现 一致: 去掉 runway 边
        self.edges = [e for e in edges if len(e) >= 6 and e[5] != 'runway']
        self.edgeSuccessors = buildEdgeSuccessors(self.edges)
        self.xedges = {e[0]: e for e in self.edges}
        self.xnodes = {n[0]: n for n in self.nodes}
        self.sp = SpeedProfiles(DBASE_FILES)
        # 时间窗口图 G(每条边一个空闲窗列表 tw): 给 参考实现的 calculateEdgeTimes 做时序+时间窗口校验用
        self.G = nx.Graph()
        for e in self.edges:
            self.G.add_edge(e[1], e[2], tw=[[0.0, 1e18]], length=float(e[4]), eid=e[0])
        # 节点 -> 关联边(导航用)
        self.node_edges = {}
        for e in self.edges:
            self.node_edges.setdefault(e[1], []).append(e)
            self.node_edges.setdefault(e[2], []).append(e)
        self._sp_cache = {}
        # ≤60m 冲突边(对齐 参考实现 NAMOA*: 占一条边时连带预留 ≤60m 的交叉/汇聚邻边)。eid -> set(≤60m 冲突边 eid)
        self.conf60 = {}
        try:
            from conflicting_edges import readConflictingEdges
            ce = readConflictingEdges('data/hkg_conflicting_edges_post.txt')
            for eid, d in ce.items():
                self.conf60[eid] = {e2 for e2, dist in d.items() if dist <= 60.0}
        except Exception as ex:
            print(f'[segment_model] 冲突边未加载({ex}) → 单智能体退回纯边独占')

    def sp_dist(self, src, dst):
        """src->dst 最短路长度(按边长), 给导航/启发用。缓存。"""
        if self._sp_src is not None:
            return self._sp_dist_by_source(src, dst)
        key = (src, dst)
        if key not in self._sp_cache:
            try:
                self._sp_cache[key] = nx.shortest_path_length(self.G, src, dst, weight='length')
            except Exception:
                self._sp_cache[key] = float('inf')
        return self._sp_cache[key]

    def sp_path(self, src, dst):
        """src->dst 的最短路【节点序列】(按边长), 缓存。给拥堵感知特征前瞻用。"""
        key = ('P', src, dst)
        if key not in self._sp_cache:
            try:
                self._sp_cache[key] = nx.shortest_path(self.G, src, dst, weight='length')
            except Exception:
                self._sp_cache[key] = []
        return self._sp_cache[key]

    def reset_time_windows(self):
        """把所有边的空闲窗恢复到 [0, ∞](排新一批飞机前调用)。"""
        for u, v in self.G.edges():
            self.G[u][v]['tw'] = [[0.0, 1e18]]

    def segment_cost(self, segment, weight_class, start_time, kind='straight',
                     preference=(0.5, 0.5, 0), multiCosts=None):
        """严格复用 参考实现的 calculateEdgeTimes 算这段各速度剖面的 (时间,油耗) + 每边时序 + 时间窗口可行性。
        kind: 'breakaway'(出发首段)/'hold'(末段到终点)/'turn'(转弯)/'straight'(其余)。
        multiCosts=None(默认): 按机型用满 dbase 的剖面数(medium 10 / heavy 20, =参考实现 论文 p=10/p=20 canonical);
                    传具体整数(如2)则只取那么多(和 NAMOA* --multiCosts 同 mc 做干净对比时用)。
        返回 {objSeg:[[t,fuel,emis],...], validSols:[bool,...], edgeTimes:{边id:[[t进,t出,v进,v出],...]}, solRange:[...]}。"""
        segLen = self.seg_length(segment)
        if kind == 'breakaway':
            initial_v, seg_type, end_v, dbtype = 0.0, 1, 5.14, 'breakaway'
        elif kind == 'turn':
            initial_v, seg_type, end_v, dbtype = 5.14, 2, 5.14, 'turn'
        elif kind == 'hold':
            initial_v, seg_type, end_v, dbtype = 5.14, 3, 0.0, 'hold'
        else:
            initial_v, seg_type, end_v, dbtype = 5.14, 1, 5.14, 'straight'
        dbEntry = self.sp.raw_dbentry(segLen, weight_class, dbtype)
        if multiCosts is None:                          # 按机型用满 dbase(medium10/heavy20), 忠实 参考实现
            multiCosts = max(1, len(dbEntry) // 10)
        desc = [0, initial_v, end_v, segLen, seg_type, 0]     # [_, 初速, 末速, 段长, 段类型码, _]
        calc = self.fast_edges if self.fast_edges is not None else calculateEdgeTimes
        with contextlib.redirect_stdout(io.StringIO()):        # 屏蔽 参考实现 database.py 里的 HOLD DEBUG 刷屏
            objSeg, pop, extrapop, validSols, edgeTimes, solRange = calc(
                start_time, desc, dbEntry, weight_class, segment, self.G,
                multiCosts, list(preference), False, [], True)
        return {'objSeg': objSeg, 'validSols': validSols, 'edgeTimes': edgeTimes, 'solRange': solRange}

    # ---------------- (可选, 默认关) 提速, 结果逐位相同。不调用 enable_fast() = 行为逐位不变 ----------------
    fast_edges = None
    _sp_src = None

    def enable_fast(self):
        """两处提速, 都由 test_fast_edges.py 逐位验证:
        1) 速度剖面计算加缓存(fast_edge_times.py)
        2) sp_dist 改成【每个起点跑一次完整 Dijkstra】存下到所有点的距离。
           原来是每一对 (起点,终点) 各跑一次"到终点就停"的 Dijkstra(networkx 的 dijkstra_path_length)。
           两者从同一个起点出发、按同样的顺序弹堆, 终点被弹出时写下的距离是同一个浮点数 —— 逐位相同。
           注意【不能】反过来从终点跑(无向图距离相等, 但浮点加法顺序不同, 末位会变)。"""
        from fast_edge_times import EdgeTimeCache
        self.fast_edges = EdgeTimeCache(self.G, calculateEdgeTimes)
        self._sp_src = {}
        return self

    def _sp_dist_by_source(self, src, dst):
        d = self._sp_src.get(src)
        if d is None:
            try:
                d = nx.single_source_dijkstra_path_length(self.G, src, weight='length')
            except Exception:
                d = {}
            self._sp_src[src] = d
        if src == dst and src in self.G:
            return 0                     # 同 networkx dijkstra_path_length: source == target 直接返回 int 0
        return d.get(dst, float('inf'))

    def expand(self, starting_edge, pred_node=None, end_node=None, return_turns=False):
        """从一条起始边扩出段(直行到下一转弯)。返回段列表, 每段是边序列。
        return_turns=True 时额外返回 参考实现的 turns30: 【从前驱节点拐进来 >=30deg】的那条起始边的 id,
        它就是 参考实现 判 turn 段的唯一依据(mo_astar: `len(segment)==1 and segment[0][0] in turns30`)。
        默认 False = 和原来完全一样的返回值, 老调用点一行不用改。"""
        segs, turns = expandSegments_kqpptw(
            starting_edge, self.nodes, self.edges, pred_node, self.edgeSuccessors, end_node=end_node)
        return (segs, turns) if return_turns else segs

    def seg_length(self, segment):
        """段总长 = 各边长之和。"""
        return sum(float(e[4]) for e in segment)

    def seg_profiles(self, segment, weight_class='medium', seg_type='straight'):
        """该段的速度剖面 [(时间, 油耗), ...], 按【整段总长】查 dbase(严格, 跟 参考实现 一致)。"""
        L = self.seg_length(segment)
        return self.sp.options(L, weight_class, seg_type)

    # ==================== 几何: 段内距离 -> (x,y) ====================
    # 段版冲突检测要"任意时刻的 (x,y)": 由真实曲线得"沿段已走距离 s"(见 speed_profiles),
    # 再由本段几何把 s 映射到平面坐标。图中每条边是两节点间的直线段, 故沿边按距离线性插值即精确。

    def node_xy(self, node_id):
        """节点平面坐标 (x, y)。"""
        n = self.xnodes.get(node_id)
        if n is None:
            return (0.0, 0.0)
        return (float(n[1]), float(n[2]))

    @staticmethod
    def segment_node_chain(edges, entry_node=None):
        """把段(边序列)按遍历方向解析成节点链 [n0, n1, ..., nk]。
        用"相邻边共享节点"稳健定向(不依赖边本身的 start/end 朝向)。"""
        if not edges:
            return []
        if len(edges) == 1:
            a, b = edges[0][1], edges[0][2]
            return [b, a] if entry_node == b else [a, b]
        e0, e1 = edges[0], edges[1]
        n1 = {e1[1], e1[2]}
        if edges[0][2] in n1 and edges[0][1] not in n1:
            chain = [e0[1], e0[2]]
        elif edges[0][1] in n1 and edges[0][2] not in n1:
            chain = [e0[2], e0[1]]
        else:
            chain = [e0[1], e0[2]]          # 退化(重边/自环): 用原朝向
        for e in edges[1:]:
            cur = chain[-1]
            if e[1] == cur:
                nxt = e[2]
            elif e[2] == cur:
                nxt = e[1]
            else:
                nxt = e[2]                   # 断链兜底
            chain.append(nxt)
        return chain

    def segment_geometry(self, segment, entry_node=None):
        """返回 (节点链, 累计长度[cum], 总长)。cum[k]=前 k 条边长之和, cum[0]=0。"""
        chain = self.segment_node_chain(segment, entry_node)
        cum = [0.0]
        for e in segment:
            cum.append(cum[-1] + float(e[4]))
        return chain, cum, cum[-1]

    def xy_at_distance(self, segment, s, entry_node=None, geom=None):
        """段内沿遍历方向已走距离 s(米) -> 平面坐标 (x, y)。
        geom 可传入 (chain,cum,total) 复用(热路径避免重复解析)。"""
        chain, cum, total = geom if geom is not None else self.segment_geometry(segment, entry_node)
        if s <= 0.0:
            return self.node_xy(chain[0])
        if s >= total:
            return self.node_xy(chain[-1])
        # 定位落在第 k 条边
        k = 0
        while k < len(segment) and cum[k + 1] < s:
            k += 1
        seg_len = cum[k + 1] - cum[k]
        frac = (s - cum[k]) / seg_len if seg_len > 1e-9 else 0.0
        x0, y0 = self.node_xy(chain[k])
        x1, y1 = self.node_xy(chain[k + 1])
        return (x0 + frac * (x1 - x0), y0 + frac * (y1 - y0))


# ------------------- 自检 / 对拍 -------------------
if __name__ == '__main__':
    print('=== 第1步自检: 段构造 + 段级速度剖面(严格复用 参考实现) ===')
    sm = SegmentModel()
    print(f'图: {len(sm.nodes)} 节点, {len(sm.edges)} 边(去runway后)')

    # 挑几条起始边, 扩成段, 看是不是"多边合并的直行段", 并列出段级10个速度剖面
    sample_edges = sm.edges[:60]
    shown = 0
    for e in sample_edges:
        try:
            segs = sm.expand(list(e), pred_node=None)
        except Exception as ex:
            continue
        for seg in segs:
            if len(seg) < 2:      # 只看"多条边合并"的段, 更能验证"<30°合并"逻辑
                continue
            L = sm.seg_length(seg)
            edge_ids = [s[0] for s in seg]
            node_seq = [seg[0][1]] + [s[2] for s in seg]
            print(f'\n段: 边{edge_ids}  节点链{node_seq}  {len(seg)}条边合并, 总长{L:.1f}m')
            profs = sm.seg_profiles(seg, 'medium', 'straight')
            print(f'  该段10个速度剖面(时间s, 油耗kg) —— 这就是多图的并列边:')
            for i, (t, fu) in enumerate(profs):
                tag = '← 最快' if i == 0 else ('← 最省油' if i == len(profs) - 1 else '')
                print(f'    profile {i}: {t:7.2f}s  {fu:7.3f}kg  {tag}')
            shown += 1
            if shown >= 3:
                break
        if shown >= 3:
            break

    if shown == 0:
        print('⚠️ 没扩出多边段 —— 可能起始边选得不巧或段都是单边, 换更多起始边再看。')
    else:
        print('\n✓ 段构造 + 段级剖面 OK。')

    # ---- 第2步地基对拍: 复用 参考实现的 calculateEdgeTimes 算段时序 + 时间窗口 ----
    print('\n=== 段成本评估器对拍(复用 calculateEdgeTimes) ===')
    test_seg = None
    for e in sm.edges[:60]:
        for seg in sm.expand(list(e), pred_node=None):
            if len(seg) >= 2:
                test_seg = seg; break
        if test_seg:
            break
    if test_seg:
        L = sm.seg_length(test_seg)
        print(f'测试段: 边{[s[0] for s in test_seg]}, 总长{L:.1f}m, straight, medium, 起始时刻0')
        try:
            r = sm.segment_cost(test_seg, 'medium', 0.0, kind='straight')
            print(f'  返回剖面数: {len(r["objSeg"])}, 可行(时间窗口)标志: {r["validSols"]}')
            for i, obj in enumerate(r['objSeg'][:3]):
                print(f'  剖面{i}: 时间{obj[0]:.2f}s 油耗{obj[1]:.3f}kg  可行={r["validSols"][i]}')
            # 打印第一条边的时序(进/出时刻)验证 edgeTimes 合理
            e0 = test_seg[0][0]
            if e0 in r['edgeTimes'] and r['edgeTimes'][e0]:
                et = r['edgeTimes'][e0][0]
                print(f'  边{e0} 第0剖面时序 [t进,t出,v进,v出]: {[round(x,2) for x in et]}')
            print('  ✓ calculateEdgeTimes 调通: 拿到各剖面(时间,油耗)+每边时序+时间窗口可行性。')
            print('  → 第2步 RL 环境可用它: 选(段,剖面)、按 edgeTimes 校验/预留时间窗口、构造上零冲突。')
        except Exception as ex:
            import traceback
            print(f'  ⚠️ segment_cost 报错(接口要调): {ex}')
            traceback.print_exc()
    else:
        print('  没找到测试段。')
