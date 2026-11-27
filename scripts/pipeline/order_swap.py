# -*- coding: utf-8 -*-
r"""
order_swap.py —— 排序层第三版: 学习式提名 + 真评估器验证(每批一次对调)
=================================================================================
为什么是这个形状(2026-09-16 实测, 三个密度全量):
  · 每批【只做一次最好的对调】就能拿到 100 次爬山天花板的 95%/55%/70%(-0.78/-1.10/-1.09%)
    -> 不需要搜全排列, 是个"找出那一对"的问题。
  · 变便宜的对只占 8~13%, 集中在 7~16 个批次 -> 值得先排个序再试。
  · 前两版失败的根因: 模型弱的时候【直接照它的顺序排】会把结果弄差(实测 +0.8~1.7%)。
    这里改成【模型只提名, 真评估器拍板】: 只有真的变便宜才采纳 -> 数学上不可能比 FCFS 差。
特征全部来自【这一批按 FCFS 排完之后的真实路线】(排本来就要排, 不额外花钱):
  两架飞机的路线有没有公共边(含 <=60 米冲突边)、挨得多近、各自绕了多少、各自比自由流慢了多少。
开销: 每批多 K 次批评估(K=2~3)。评估一次 ~= 重排这一批。
"""
import numpy as np

N_SF = 18         # 每一对的特征维数


def occ_of(sm, segs):
    """一架飞机占住的边(含 <=60 米冲突边) -> {边号: (最早进入, 最晚离开)}; 口径和 commit() 一致。"""
    occ = {}
    for (eid, t0, t1) in segs:
        if eid is None:
            continue
        for e in (eid,) + tuple(sm.conf60.get(eid, ())):
            p = occ.get(e)
            occ[e] = (t0, t1) if p is None else (min(p[0], t0), max(p[1], t1))
    return occ


def pair_feats_realized(sm, per, order_ids, batch_by_id):
    """(n, n, N_SF); [x][y] 描述"把位置 x 和位置 y 这两架对调"这件事(对称填法)。"""
    n = len(order_ids)
    segs = {i: per.get(i, {}).get('segs', []) for i in order_ids}
    occ = {i: occ_of(sm, segs[i]) for i in order_ids}
    used = {i: {e for (e, _a, _b) in segs[i] if e is not None} for i in order_ids}
    tm = {i: per.get(i, {}).get('time', 0.0) for i in order_ids}
    st = {i: per.get(i, {}).get('start_used', 0.0) for i in order_ids}
    sp = {i: max(sm.sp_dist(batch_by_id[i]['start'], batch_by_id[i]['end']), 1.0) for i in order_ids}
    free = {i: sp[i] / 5.14 for i in order_ids}
    slow = {i: (tm[i] - free[i]) / 60.0 for i in order_ids}       # 比自由流慢了几分钟
    hv = {i: 1.0 if batch_by_id[i]['weight_class'] == 'heavy' else 0.0 for i in order_ids}
    how = {i: per.get(i, {}).get('how', '') for i in order_ids}
    tot_c = sum(per.get(i, {}).get('cost', 0.0) for i in order_ids) or 1.0
    # 每架和同批其他人的"公共边"总量 —— 越大越处在要道上
    cen = {}
    for i in order_ids:
        cen[i] = sum(len(used[j] & set(occ[i])) for j in order_ids if j != i) / 10.0
    X = np.zeros((n, n, N_SF), dtype=np.float32)
    for x in range(n):
        for y in range(n):
            if x == y:
                continue
            i, j = order_ids[x], order_ids[y]
            share = used[j] & set(occ[i])                          # j 要走、而 i 占着的边
            gap = 1e9
            for e in share:
                a0, a1 = occ[i][e]
                for (e2, t0, _t1) in segs[j]:
                    if e2 == e:
                        gap = min(gap, abs(t0 - a1))               # j 进这条边 和 i 离开 差多少秒
            gap = 600.0 if gap > 1e8 else gap
            share2 = used[i] & set(occ[j])                          # 反过来: i 要走、而 j 占着的边
            gap2 = 1e9
            for e in share2:
                a0, a1 = occ[j][e]
                for (e2, t0, _t1) in segs[i]:
                    if e2 == e:
                        gap2 = min(gap2, abs(t0 - a1))
            gap2 = 600.0 if gap2 > 1e8 else min(gap2, 600.0)
            X[x, y] = (len(share) / 10.0,                          # 0 公共边数
                       1.0 if share else 0.0,                      # 1 有没有公共边(57~66% 的对根本没有)
                       min(gap, 600.0) / 60.0,                     # 2 挨得多近(分钟, 越小越紧)
                       1.0 if gap < 30.0 else 0.0,                 # 3 贴得很紧(30 秒内)
                       (y - x) / max(n - 1, 1),                    # 4 位置差
                       (st[j] - st[i]) / 300.0,                    # 5 出发时刻差
                       slow[i],                                    # 6 i 比自由流慢多少
                       slow[j],                                    # 7 j 比自由流慢多少
                       slow[i] - slow[j],                          # 8 谁更委屈
                       (tm[i] / max(free[i], 1.0)) - 1.0,          # 9 i 的拖慢比例
                       (tm[j] / max(free[j], 1.0)) - 1.0,          # 10 j 的拖慢比例
                       hv[i] - hv[j],                              # 11 机型差
                       x / max(n - 1, 1),                          # 12 前面那架在批内的位置
                       gap2 / 60.0,                                # 13 反方向的间隔(j 占着、i 要进)
                       (gap - gap2) / 60.0,                        # 14 两个方向的间隔差(非对称性)
                       cen[i] - cen[j],                            # 15 谁更处在要道上
                       (1.0 if how[i] in ('postpone', 'relax', 'sample') else 0.0)
                       - (1.0 if how[j] in ('postpone', 'relax', 'sample') else 0.0),   # 16 谁排得更勉强
                       (per.get(i, {}).get('cost', 0.0) - per.get(j, {}).get('cost', 0.0)) / tot_c)  # 17 成本差
    return X


def rank_pairs(X, model=None, return_scores=False):
    """返回候选对 [(x, y), ...], 按"值得一试"从高到低。model=None 时用不花钱的启发式。"""
    n = X.shape[0]
    cand = [(x, y) for x in range(n) for y in range(x + 1, n)]
    if model is None:
        # 启发式: 有公共边 且 挨得紧 且 后面那架被拖得厉害 -> 先试
        def key(p):
            x, y = p
            f = X[x, y]
            return -(f[1] * (2.0 - min(f[2], 2.0)) + f[10] + f[7] * 0.5)
        o = sorted(cand, key=key)
        return (o, np.array([key(p) for p in o])) if return_scores else o
    import torch
    # model 可以是一个模型, 也可以是一串模型(集成)。单个模型的训练方差比效应本身还大
    # (两个数据几乎相同的模型, 在同一测试集上的收益 -1.13% vs -1.89%), 所以默认用集成压方差。
    ms = model if isinstance(model, (list, tuple)) else [model]
    F = torch.from_numpy(np.stack([X[x, y] for (x, y) in cand]))
    with torch.no_grad():
        vs = []
        for m in ms:
            z = m(F).numpy().ravel()
            vs.append((z - z.mean()) / (z.std() + 1e-9))   # 各自标准化再平均(输出尺度是任意的)
        v = np.mean(vs, axis=0)
    o = np.argsort(v)                                              # 预测 Δ成本 越小(越省)越先试
    return ([cand[i] for i in o], v[o]) if return_scores else [cand[i] for i in o]
