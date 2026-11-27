# -*- coding: utf-8 -*-
r"""
teacher2_check.py —— (2026-10-03) 验证"两步老师"能否代替 NAMOA* 在高 mc 下当老师
    python scripts/pipeline/teacher2_check.py --cells 3000_1,3000_1.3,3400_1.3 --mcs 2,3,4,6,10 --nbp 2
    python scripts/pipeline/teacher2_check.py --prefix smoke_ --cells 3000_1 --mcs 2,3 --nbp 1     # 本地冒烟

两步老师 = ①路线(边序列)取 NAMOA* mc=2 的解(mc=10 时 NAMOA* 跑不动, mc=2 跑得动; 实测路线几乎不随 mc 变)
          ②在这条固定边序列上做精确 DP, 同时选"在哪些路口结束一段"和"每段用前 k 条剖面里的哪一条"。
DP: 状态 = (沿路线走到第几条边, 到达时刻); 转移 = 与路线吻合的任一段 × 任一剖面; 每段时序/等待/成本全用 参考实现的
    calculateEdgeTimes(经 SegmentModel.segment_cost, 和 NAMOA* 同一个函数); 标签按 (时间, 油) 做 Pareto 剪枝(和 NAMOA* 同一支配规则;
    不能按加权成本剪: 慢一点省油的那条可能在后面免一次停车); 按 FCFS 逐架提交预留(SegmentEnv.commit, 含 ≤60 m 冲突边)。
    固定路线下 DP 是精确的(标签没触顶时)。

对每格、每个 mc=k 比三样(都是逐架串行、各自的前车预留):
  REF = NAMOA* mc=k 真解(run_mcprobe.sh 的 runs/<prefix>mcp_mc<k>_<块>_<密度>; 超时没跑完的只取已排完的那些批)
  OWN = DP(mc=k) 在 REF 自己的路线上 -> 应逐架复现 REF(检验 DP + 环境与 参考实现 对齐)
  TWO = DP(mc=k) 在 NAMOA* mc=2 的路线上 = 两步老师 -> 与 REF 的差 = "路线固定"的损失
不改任何已有文件; 只读 mcprobe 的产物。
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stgt_rl_eval as S                               # noqa: E402  (导入时 chdir 到仓库根)
import table8 as T8                                    # noqa: E402
from segment_model import SegmentModel                 # noqa: E402

LAM = (0.5, 0.5)
CAP = 400


def load_ref(d):
    """NAMOA* 产物 -> ({id: (time, fuel)}, {id: [边号...按进入时刻]})。没跑完的取已存的 batch*_paths.pkl。"""
    paths = {}
    pk = f'{d}/all_batches_paths.pkl'
    if os.path.exists(pk):
        paths = pickle.load(open(pk, 'rb'))
    else:
        for f in sorted(glob.glob(f'{d}/batch*_sample*_paths.pkl')):
            paths.update(pickle.load(open(f, 'rb')))
    cost, route = {}, {}
    for aid, path in paths.items():
        ets = sorted(((float(t[0][0]), str(eid)) for seg in path for eid, t in seg[2]['et'].items()))
        route[str(aid)] = [e for _, e in ets]
        c = path[-1][2]['c'] if path else None                     # 段上的 'c' 是累计 (时间, 油)
        if c is not None:
            cost[str(aid)] = (float(c[0]), float(c[1]))
    j = f'{d}/all_aircraft_costs.json'
    if os.path.exists(j):                                          # 有正式成本就用正式的(并核对累计值)
        for aid, v in json.load(open(j, encoding='utf-8')).items():
            cost[str(aid)] = (float(v['time']), float(v['fuel']))
    return cost, route


class Teacher2:
    def __init__(self, scen, nbp):
        self.sm0 = SegmentModel().enable_fast()        # 空图: 只用来列出"与路线吻合的段"(段的切法与时间无关)
        self.sm = SegmentModel().enable_fast()         # 带预留的图
        D = S.load_setup(self.sm, nbp, 'final', scenario=scen, mask_dir='')
        self.order = [ac for b in D['batches'] for ac in sorted(b, key=lambda x: x['start_time'])]

    def route_graph(self, ac, eids):
        env = S.MaskedSegmentEnv(self.sm0, preference=(LAM[0], LAM[1], 0), multiCosts=1, strict_turn=True, hold_at_dest=False)
        env.reset(ac)
        nodes = [env.cur]
        for e in eids:
            x = self.sm0.xedges.get(e) or self.sm0.xedges.get(int(e))
            u, v = str(x[1]), str(x[2])
            nodes.append(v if u == nodes[-1] else u)
        trans, todo, seen = {}, [0], {0}
        while todo:
            p = todo.pop()
            env.reset(ac)
            if p > 0:
                env.cur, env.pred, env.n_seg = nodes[p], nodes[p - 1], 1
            out = []
            for c in env.candidates():
                se = [str(e[0]) for e in c['seg']]
                if c['prof'] == 0 and se == eids[p:p + len(se)]:
                    q = p + len(se)
                    out.append((c['seg'], c['kind'], q))
                    if q not in seen and q < len(eids):
                        seen.add(q)
                        todo.append(q)
            trans[p] = out
        return trans

    def dp(self, ac, trans, n, t0, k):
        wc = ac.get('weight_class', 'medium')
        L = {0: [(t0, 0.0, 0.0, [])]}          # 标签 (时刻, 加权成本, 累计油, 历史)
        capped = False
        for p in range(n):
            if p not in L or p not in trans:
                continue
            # ★支配规则和 NAMOA* 一样按 (时间, 油) 两个目标: 早到且省油才剪。不能按 (时刻, 加权成本) 剪 ——
            #   10-03 实测: 第一段"慢 1.7 s 省 1.5 kg"那条按加权成本被剪掉, 而它后面正好免一次停车, NAMOA* 选的就是它。
            par, best = [], float('inf')
            for x in sorted(L.pop(p), key=lambda x: (x[0], x[2])):
                if x[2] < best - 1e-9:
                    par.append(x)
                    best = x[2]
            if len(par) > CAP:
                capped = True
                par = sorted(par, key=lambda x: x[1])[:CAP]
            for (seg, kind, q) in trans[p]:
                for (t, c, fu, hist) in par:
                    r = self.sm.segment_cost(seg, wc, t, kind, (LAM[0], LAM[1], 0), multiCosts=k)
                    for i, ok in enumerate(r['validSols']):
                        if ok:
                            tt, ff = float(r['objSeg'][i][0]), float(r['objSeg'][i][1])
                            L.setdefault(q, []).append((t + tt, c + LAM[0] * tt + LAM[1] * ff, fu + ff, hist + [(p, q, i)]))
        if n not in L:
            return None, capped
        return min(L[n], key=lambda x: x[1]), capped

    def commit(self, ac, eids, hist, t0, k):
        env = S.MaskedSegmentEnv(self.sm, preference=(LAM[0], LAM[1], 0), multiCosts=k, strict_turn=True, hold_at_dest=False)
        env.reset(dict(ac, start_time=t0))
        for (p, q, i) in hist:
            want = eids[p:q]
            hit = next((c for c in env.candidates() if [str(e[0]) for e in c['seg']] == want and c['prof'] == i), None)
            if hit is None:
                return None
            env.step(hit)
        env.commit()
        return env

    # ---------------- (10-03, 可选) 快速版: 结果应与上面三件逐架相同(dp_post.py --fast 前已对拍), 只是不算用不上的东西 ----------------
    def route_graph_fast(self, ac, eids):
        """同 route_graph, 但只沿路线的下一条边展开(与路线吻合的段必以 eids[p] 开头), 不算候选成本、不算到终点最短路。
        段类型判定照 SegmentEnv._kind(strict_turn=True, hold_at_dest=False): 出发离位 breakaway / 拐进来 >=30deg 的单边段 turn / 其余 straight。"""
        sm = self.sm0
        dest = str(ac['end'])
        nodes = [str(ac['start'])]
        for e in eids:
            x = sm.xedges.get(e) or sm.xedges.get(int(e))
            u, v = str(x[1]), str(x[2])
            nodes.append(v if u == nodes[-1] else u)
        dep = ac.get('type') == 'departure'
        trans, todo, seen = {}, [0], {0}
        while todo:
            p = todo.pop()
            cur, pred, nxt = nodes[p], (nodes[p - 1] if p > 0 else None), nodes[p + 1]
            out = []
            for e in sm.node_edges.get(cur, []):
                other = e[2] if e[1] == cur else e[1]
                if other != nxt or other == pred:
                    continue
                directed = [e[0], cur, other] + list(e[3:])
                if not hasattr(self, '_xc'):
                    self._xc = {}                  # 段展开只取决于拓扑 (边, 方向, 来路, 终点) -> 跨飞机缓存
                xk = (e[0], cur, other, pred, dest)
                if xk not in self._xc:
                    try:
                        self._xc[xk] = sm.expand(directed, pred_node=pred, end_node=dest, return_turns=True)
                    except Exception:
                        self._xc[xk] = None
                if self._xc[xk] is None:
                    continue
                segs, turns30 = self._xc[xk]
                for seg in segs:
                    if not seg:
                        continue
                    se = [str(x[0]) for x in seg]
                    if se != eids[p:p + len(se)]:
                        continue
                    if pred is None and dep:
                        kind = 'breakaway'
                    elif len(seg) == 1 and seg[0][0] in turns30:
                        kind = 'turn'
                    else:
                        kind = 'straight'
                    q = p + len(se)
                    out.append((seg, kind, q))
                    if q not in seen and q < len(eids):
                        seen.add(q)
                        todo.append(q)
            trans[p] = out
        return trans

    def dp_fast(self, ac, trans, eids, t0, k):
        """同 dp(按 (时间, 油) Pareto), 外加一条精确剪枝: 位置 p 之后路线上所有边在时刻 F_p 之后全空闲 ->
        到达时刻 >= F_p 的标签后面的走法完全相同(只是平移), 其中只需留当前加权成本最低的一个。
        另照 SegmentEnv.candidates 加"每条边 [进, 出] 整段落在空闲窗内"的显式校验。"""
        wc = ac.get('weight_class', 'medium')
        G = self.sm.G
        n = len(eids)
        last = []
        for e in eids:
            x = self.sm.xedges.get(e) or self.sm.xedges.get(int(e))
            tw = G[x[1]][x[2]]['tw'] if G.has_edge(x[1], x[2]) else [[0.0, 1e18]]
            last.append(min((a for (a, b) in tw if b >= 1e17), default=float('inf')))   # 最后那个"一直空闲到无穷"的窗的起点
        F = [0.0] * (n + 1)
        for p in range(n - 1, -1, -1):
            F[p] = max(last[p], F[p + 1])
        # 段在 [t, t+D] 全空闲时, calculateEdgeTimes 的结果与起始时刻无关(只是平移) -> 每个转移只算一次"空闲版"的 (时间, 油), 之后直接复用。
        #   D = 空闲版里最慢那条剖面走完这段的时间 + 1 s 余量; 是否全空闲用二分查每条边的空闲窗(本架 DP 期间时间窗不变)。
        import bisect
        wins = {}

        def free_over(seg, a, b):
            for ee in seg:
                key = (ee[1], ee[2])
                if key not in wins:
                    tw = G[ee[1]][ee[2]]['tw'] if G.has_edge(ee[1], ee[2]) else [[0.0, 1e18]]
                    wins[key] = ([w[0] for w in tw], tw)
                st, tw = wins[key]
                j = bisect.bisect_right(st, a) - 1
                if j < 0 or tw[j][1] < b:
                    return False
            return True
        free_res = {}
        # 收紧的"后面全空闲"判据(仍精确): 飞机最早也要 t + (lbE[j] - E[p]) 才能进第 j 条边(空图最快用时作下界, 三角不等式),
        #   所以只要每条后面的边 j 的"最后一次被占用结束时刻" last[j] <= t + lbE[j] - E[p], 后面就不会碰到任何占用 ->
        #   F'_p = max_{j>=p}(last[j] - lbE[j]) + E[p] <= 原来的 F_p。
        inf = float('inf')
        E = [inf] * (n + 1)
        E[0] = 0.0
        lbE = [inf] * n
        for p in range(n):
            if E[p] == inf or p not in trans:
                continue
            for (seg, kind, q) in trans[p]:
                tk = (p, q)
                if tk not in free_res:
                    # 空闲版只取决于 (段的有向边, 段类型, 机型, 剖面数, 权重), 与哪架飞机无关 -> 跨飞机缓存
                    if not hasattr(self, '_fc'):
                        self._fc = {}
                    ck = (tuple((e[0], e[1], e[2]) for e in seg), kind, wc, k, LAM)
                    if ck not in self._fc:
                        r0 = self.sm0.segment_cost(seg, wc, 0.0, kind, (LAM[0], LAM[1], 0), multiCosts=k)   # 空图上算 = 全空闲版
                        objs = [(i, float(r0['objSeg'][i][0]), float(r0['objSeg'][i][1])) for i, ok in enumerate(r0['validSols']) if ok]
                        ent = {}
                        for ee in seg:
                            et = r0['edgeTimes'].get(ee[0])
                            if et:
                                ent[ee[0]] = min(float(et[i][0]) for (i, _t, _f) in objs if len(et) > i) if objs else 0.0
                        self._fc[ck] = (objs, max((o[1] for o in objs), default=0.0) + 1.0, ent,
                                        min((o[1] for o in objs), default=inf))
                    free_res[tk] = self._fc[ck]
                objs0, _D, ent, tmin = free_res[tk]
                E[q] = min(E[q], E[p] + tmin)
                for j in range(p, q):
                    off = ent.get(seg[j - p][0], 0.0)
                    lbE[j] = min(lbE[j], E[p] + off)
        G2 = [last[j] - lbE[j] if lbE[j] < inf else (inf if last[j] > -inf else -inf) for j in range(n)]
        Fs = [-inf] * (n + 1)
        for p in range(n - 1, -1, -1):
            Fs[p] = max(G2[p], Fs[p + 1])
        F = [min(F[p], Fs[p] + E[p]) if E[p] < inf else F[p] for p in range(n)] + [F[n]]
        L = {0: [(t0, 0.0, 0.0, None)]}          # 历史用链式 (上一个, (p, q, i)), 不再每步复制整条
        capped = False
        for p in range(n):
            if p not in L or p not in trans:
                continue
            par, best = [], float('inf')
            for x in sorted(L.pop(p), key=lambda x: (x[0], x[2])):
                if x[2] < best - 1e-9:
                    par.append(x)
                    best = x[2]
            late = [x for x in par if x[0] >= F[p]]
            if len(late) > 1:
                par = [x for x in par if x[0] < F[p]] + [min(late, key=lambda x: x[1])]
            if len(par) > CAP:
                capped = True
                par = sorted(par, key=lambda x: x[1])[:CAP]
            for (seg, kind, q) in trans[p]:
                objs0, D = free_res[(p, q)][0], free_res[(p, q)][1]     # 上面的前向扫描已为每个可达位置的转移算好
                for (t, c, fu, hist) in par:
                    if free_over(seg, t, t + D):
                        objs = objs0
                    else:
                        r = self.sm.segment_cost(seg, wc, t, kind, (LAM[0], LAM[1], 0), multiCosts=k)
                        objs = [(i, float(r['objSeg'][i][0]), float(r['objSeg'][i][1])) for i, ok in enumerate(r['validSols']) if ok]
                    lst = L.setdefault(q, [])
                    for (i, tt, ff) in objs:
                        lst.append((t + tt, c + LAM[0] * tt + LAM[1] * ff, fu + ff, (hist, (p, q, i))))
        if n not in L:
            return None, capped
        b = min(L[n], key=lambda x: x[1])
        h, hl = b[3], []
        while h is not None:
            hl.append(h[1])
            h = h[0]
        return (b[0], b[1], b[2], hl[::-1]), capped

    def commit_fast(self, ac, trans, hist, t0, k):
        """同 commit, 但直接按选中的 (段, 剖面) 算时刻并提交, 不重新生成全部候选去匹配。"""
        wc = ac.get('weight_class', 'medium')
        seg_of = {(p, q): (seg, kind) for p, lst in trans.items() for (seg, kind, q) in lst}
        env = S.MaskedSegmentEnv(self.sm, preference=(LAM[0], LAM[1], 0), multiCosts=k, strict_turn=True, hold_at_dest=False)
        env.reset(dict(ac, start_time=t0))
        t, res, tt_tot, ff_tot = t0, [], 0.0, 0.0
        G = self.sm.G
        for (p, q, i) in hist:
            seg, kind = seg_of[(p, q)]
            r = self.sm.segment_cost(seg, wc, t, kind, (LAM[0], LAM[1], 0), multiCosts=k)
            if not r['validSols'][i]:
                return None
            for e in seg:
                et = r['edgeTimes'].get(e[0])
                if et is not None and len(et) > i:
                    # 同 SegmentEnv.candidates 的显式校验: [进, 出] 必须整段落在某个空闲窗内(原版 commit 靠 candidates 做这一道)
                    if G.has_edge(e[1], e[2]) and not any(a <= et[i][0] and et[i][1] <= b for (a, b) in G[e[1]][e[2]]['tw']):
                        return None
                    res.append((e[1], e[2], [et[i][0], et[i][1]]))
            tt, ff = float(r['objSeg'][i][0]), float(r['objSeg'][i][1])
            t += tt
            tt_tot += tt
            ff_tot += ff
        env.path_reservations = res
        env.total_time, env.total_fuel, env.time = tt_tot, ff_tot, t
        env.commit()
        return env

    def run(self, routes, k, upto=None):
        """按 FCFS 逐架; routes: {id: 边序列}。upto: 只排到这些飞机为止(参照没跑完时的前缀)。-> {id: (time, fuel, 推迟次数, 剖面名次>=3 的段数, 段数)}"""
        out, info = {}, {'dp_s': 0.0, 'capped': 0, 'noroute': 0, 'fail': 0}
        for ac in self.order:
            i = str(ac['id'])
            if upto is not None and i not in upto:
                break
            eids = routes.get(i)
            if not eids:
                info['noroute'] += 1
                break                                   # 前缀断了: 后面的飞机上下文对不上, 停
            trans = self.route_graph(ac, eids)
            t0 = float(ac['start_time'])
            best = None
            for ext in range(11):
                s0 = time.time()
                best, capped = self.dp(ac, trans, len(eids), t0 + 60.0 * ext, k)
                info['dp_s'] += time.time() - s0
                if best is not None:
                    break
            if best is None:
                info['fail'] += 1
                break
            info['capped'] += int(capped)
            env = self.commit(ac, eids, best[3], t0 + 60.0 * ext, k)
            if env is None:
                info['fail'] += 1
                break
            out[i] = (env.total_time, env.total_fuel, ext, sum(1 for x in best[3] if x[2] >= 2), len(best[3]))
        return out, info


def w(tf):
    return LAM[0] * tf[0] + LAM[1] * tf[1]


HDR = (f'  {"格":<10}{"mc":>4}{"比的架数":>8}{"NAMOA*":>11}{"DP@自己路线":>13}{"逐架同":>8}{"两步老师":>11}{"vs NAMOA*":>11}'
       f'{"两步=NAMOA*":>12}{"用第3名后":>10}{"DP ms/架":>10}')


def one(prefix, c, k, nbp):
    """一格一个 mc -> 记录 {row, pairs} 或 None。"""
    b, f = c.split('_')
    d = f'runs/{prefix}mcp_mc{k}_{b}_{f}'
    if not os.path.isdir(d):
        print(f'  {c:<10}{k:>4}  缺 {d}')
        return None
    ref, rk = load_ref(d)
    if not ref:
        print(f'  {c:<10}{k:>4}  {d} 里还没有排完的飞机')
        return None
    _c2, r2 = load_ref(f'runs/{prefix}mcp_mc2_{b}_{f}')
    scen = T8.scen_path(b, f)
    own, i_own = Teacher2(scen, nbp).run(rk, k, upto=set(ref))
    two, i_two = Teacher2(scen, nbp).run(r2, k, upto=set(ref))
    ids = [i for i in own if i in two and i in ref]
    bm = T8.batch_of(b, f)[0]
    row = {'cell': c, 'mc': k, 'n': len(ids), 'n_ref': len(ref),
           'rank3': sum(two[i][3] for i in ids), 'nseg': sum(two[i][4] for i in ids),
           'dp_ms': 1000 * i_two['dp_s'] / max(len(two), 1), 'capped': i_own['capped'] + i_two['capped'],
           'fail': f"{i_own['fail']}/{i_two['fail']}"}
    pairs = [[c, i, w(ref[i]), w(two[i][:2]), w(own[i][:2]), int(bm.get(i, 0))] for i in ids]
    return {'row': row, 'pairs': pairs}


def show(recs):
    print(HDR)
    allp = {}
    for r in recs:
        row, P = r['row'], r['pairs']
        R = sum(x[2] for x in P)
        W = sum(x[3] for x in P)
        O = sum(x[4] for x in P)
        so = sum(1 for x in P if abs(x[4] - x[2]) < 0.05)
        st = sum(1 for x in P if abs(x[3] - x[2]) < 0.05)
        n = len(P)
        print(f'  {row["cell"]:<10}{row["mc"]:>4}{n:>8}{R:>11.1f}{O:>13.1f}{so:>5}/{n:<3}{W:>11.1f}{100 * (W / R - 1) if R else 0:>+10.2f}%'
              f'{st:>8}/{n:<3}{100 * row["rank3"] / max(row["nseg"], 1):>9.1f}%{row["dp_ms"]:>10.0f}'
              + (f'  (NAMOA* 只排完 {row["n_ref"]} 架)' if row['n'] < row['n_ref'] else '')
              + (f'  (标签触顶 {row["capped"]} 架)' if row['capped'] else '')
              + (f'  (DP 失败 自己路线/两步 {row["fail"]})' if row['fail'] != '0/0' else ''))
        for x in P:
            allp.setdefault(row['mc'], []).append(x)
    print()
    print('  合并各格(按批 bootstrap 95% CI; 负 = 两步老师比 NAMOA* 便宜):')
    for k, P in sorted(allp.items()):
        bmap = {}
        for x in P:
            bmap.setdefault((x[0], x[5]), len(bmap))
        d0 = {(x[0], x[1]): {'cost': x[2], 'batch': bmap[(x[0], x[5])], 'len': 1.0, 'sp': 1.0} for x in P}
        d1 = {(x[0], x[1]): {'cost': x[3], 'batch': bmap[(x[0], x[5])], 'len': 1.0, 'sp': 1.0} for x in P}
        s_, _r = T8.paired(d0, d1)
        print(f'    mc={k}: {len(P)} 架, 两步老师逐架等于 NAMOA* 的 {sum(1 for x in P if abs(x[3] - x[2]) < 0.05)} 架;  两步老师 vs NAMOA* {s_}')


def main():
    global CAP
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', default='3000_1,3000_1.3,3400_1.3')
    ap.add_argument('--mcs', default='2,3,4,6,10')
    ap.add_argument('--nbp', type=int, default=2)
    ap.add_argument('--cap', type=int, default=CAP, help='每个段边界最多留多少个 Pareto 标签(触顶会在表里标出)')
    ap.add_argument('--out', default='', help='把本次结果存成 json(给 --merge 用)')
    ap.add_argument('--merge', default='', help='逗号分隔的若干 --out 文件: 只合并出表, 不重算')
    a = ap.parse_args()
    CAP = a.cap
    if a.merge:
        recs = []
        for f in a.merge.split(','):
            if os.path.exists(f):
                recs += json.load(open(f, encoding='utf-8'))
            else:
                print(f'  [缺] {f}')
        print(f'=== 两步老师验证(合并 {len(recs)} 份) ===')
        show(sorted(recs, key=lambda r: (r['row']['mc'], r['row']['cell'])))
        return
    mcs = [int(x) for x in a.mcs.split(',')]
    print(f'=== 两步老师验证: 格 {a.cells}, mc {mcs}, 每格前 {a.nbp} 批, 标签上限 {CAP}; 成本 = 0.5·时间 + 0.5·油 ===')
    recs = [r for c in a.cells.split(',') for k in mcs for r in [one(a.prefix, c, k, a.nbp)] if r]
    show(recs)
    if a.out:
        json.dump(recs, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)


if __name__ == '__main__':
    main()
