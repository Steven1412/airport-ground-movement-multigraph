#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
segment_rl_feat.py —— 顺序腿的候选特征(【不依赖 torch】, 本地可自检)
=================================================================================
两套:
  cand_features      7 维 —— 原来的, 一个字没改, 老 checkpoint 全部照常工作
  cand_features_ext 11 维 —— 7 维 + 【拥堵感知】4 维

★ 为什么要加拥堵感知(2026-09-08 有实测证据, 不是拍脑袋):
  原来的 7 维特征 + GAT 的静态图输入([x,y,是否登机口] / [边长])里, 【一个字都没有关于"现在堵不堵"】。
  也就是说网络【根本分不清自己是在空机场还是在 50 架挤 10 分钟的早高峰】。
  实测后果: 把稀疏+密集专家数据混起来训(9902 条, 数据翻倍), 结果
      真实密度 8991 -> 9016(打平)   10分钟密度 10409 -> 10495(反而略差)
  —— 让网络在【两个它无法区分的场景】里做出不同行为, 它只能学个折中, 两边都不讨好。
  同期另一条证据: bc500 段命中练到 98.1%(比 bc200 的 96.2% 高), 成本反而没变好。
  两次都指向同一件事: **加数据/加训练量都没用, 因为它能看到的东西没变。**

新增的 4 维(都是现成能算的, 无需重跑任何数据):
  7  候选数 / 20    —— 最直接的拥堵代理: 堵的时候能选的少
  8  局部繁忙度      —— 当前节点的邻边, 在 [t-60s, t+60s] 里被占了多大比例
  9  下游繁忙度      —— 沿"这个候选之后的最短路"前瞻 L 段的平均繁忙度
                       (同步 MARL 的 seg_marl_env.downstream_cong 是同一个思路)
  10 全局繁忙度      —— 全图抽样边在 [t-60s, t+60s] 的平均繁忙度
                       ★ 这一维是【场面识别器】: 直接告诉网络"现在是空机场还是早高峰"

  ⚠ 一个踩过的坑: 最初写成"某一瞬间这条边占没占", 结果三个密度下全是 0 ——
    因为每条边一次只被占 ~20 秒, 任一时刻大概率空着。必须测【一个时间窗内被占的比例】。
"""

N_FEAT = 7           # 原版
N_FEAT_EXT = 11      # 加了拥堵感知

V_REF = 9.0          # 参考滑行速度(m/s), 只用来把距离换成粗略时间, 不影响成本计算
LOOKAHEAD = 6        # 下游前瞻几段


def cand_features(cand, env, ctx=None):
    """候选(段,剖面)的特征向量。都做了粗归一化。(ctx 忽略, 保持和老代码完全一致)"""
    dist_cur = env.sm.sp_dist(env.cur, env.dest)
    return [
        cand['time'] / 30.0,                       # 段时间
        cand['fuel'] / 10.0,                       # 段油耗
        cand['heur'] / 5000.0,                     # 段末到终点距离
        cand['prof'] / 10.0,                       # 剖面索引(越大越省油越慢)
        env.sm.seg_length(cand['seg']) / 300.0,    # 段长
        1.0 if cand['kind'] == 'hold' else 0.0,    # 是否末段
        (dist_cur - cand['heur']) / 1000.0,        # 这段能让"到终点距离"减少多少(朝终点=正)
    ]


# ------------------------------------------------------------------ 拥堵感知
WIN_HALF = 60.0      # 繁忙度的观测半窗(秒)
N_PROBE = 48         # 全局繁忙度抽多少条边
BUSY_SCALE = 10.0    # 繁忙度实测在 0.005~0.08, 而其他特征在 0.1~3 量级;
                     # 不放大的话 ReLU 网络会几乎忽略它们


def _busy(sm, u, v, t, half=WIN_HALF):
    """[t-half, t+half] 这段时间里, 这条边被占了多大比例(0~1)。
    tw 是【空闲】区间列表, 所以 1 - 空闲占比 = 繁忙度。"""
    if not sm.G.has_edge(u, v):
        return 0.0
    lo, hi = t - half, t + half
    span = hi - lo
    free = 0.0
    for (a, b) in sm.G[u][v]['tw']:
        free += max(0.0, min(b, hi) - max(a, lo))
    return max(0.0, min(1.0, 1.0 - free / span))


def _probe_edges(sm):
    """全局繁忙度用的固定抽样边(整个进程只挑一次, 保证特征稳定可复现)。"""
    if not hasattr(sm, '_probe_edges'):
        import random as _r
        es = list(sm.G.edges())
        _r.Random(20260908).shuffle(es)
        sm._probe_edges = es[:N_PROBE]
    return sm._probe_edges


def _downstream_busy(sm, node, dest, t, L=LOOKAHEAD):
    """沿 node->dest 的最短路前瞻 L 段的平均繁忙度(时间按参考速度往后推)。"""
    path = sm.sp_path(node, dest)
    if len(path) < 2:
        return 0.0
    tot = n = 0.0
    tt = t
    for u, v in list(zip(path[:-1], path[1:]))[:L]:
        if not sm.G.has_edge(u, v):
            break
        tot += _busy(sm, u, v, tt)
        n += 1
        tt += float(sm.G[u][v]['length']) / V_REF
    return tot / max(n, 1)


def build_ctx(env, cands):
    """每个决策点算【一次】的拥堵上下文, 所有候选共用 —— 避免每个候选重复算。"""
    sm = env.sm
    t = env.time
    inc = sm.node_edges.get(env.cur, [])
    loc = sum(_busy(sm, e[1], e[2], t) for e in inc) / max(len(inc), 1)
    pe = _probe_edges(sm)
    glob = sum(_busy(sm, u, v, t) for (u, v) in pe) / max(len(pe), 1)
    return {'n': len(cands), 'loc': loc, 'glob': glob, 't': t}


def cand_features_ext(cand, env, ctx=None):
    """7 维原特征 + 4 维拥堵感知。ctx 由 build_ctx 提供(不给就现算, 慢但结果一样)。"""
    if ctx is None:
        ctx = build_ctx(env, [cand])
    base = cand_features(cand, env)
    ds = _downstream_busy(env.sm, cand['end'], env.dest, ctx['t'] + cand['time'])
    return base + [
        min(ctx['n'], 40) / 20.0,      # 候选数(拥堵代理)
        ctx['loc'] * BUSY_SCALE,       # 局部繁忙度
        ds * BUSY_SCALE,               # 下游繁忙度
        ctx['glob'] * BUSY_SCALE,      # 全局繁忙度  <- 场面识别器
    ]


N_FEAT_PREF = N_FEAT_EXT + 2     # 11 维 + 偏好权重(时间, 油) = 偏好条件化模型


def pref_featfn(featfn, pref):
    """把权重向量 (w时间, w油) 接到候选特征末尾 —— 这就是"偏好条件化"的全部实现。

    ★为什么这样做而不改网络: GATSeqPolicy 的打分层输入维度由 cand_feat 决定, 多两维它自己就适配了,
      模型代码一行不用动, checkpoint 里的 cand_feat=13 也能让加载方自动认出来。
      文献里管这个叫 preference-conditioned policy pi(a|s,w)(PMOCO / BC(P) 那一路)。
    ★接在【末尾】是有意的: mask_aware_featfn 要改第 I_NCAND=7 维(候选数), 往后加不会打乱它。
    """
    w = (float(pref[0]), float(pref[1]))

    def f(cand, env, ctx=None):
        return featfn(cand, env, ctx) + [w[0], w[1]]
    return f


def features_for(dim):
    """按特征维度返回对应的特征函数(checkpoint 里存了 cand_feat 就用它选)。
    注意: 13 维(偏好条件化)在这里仍返回 11 维的函数 —— 那两维权重由 pref_featfn 在外面包一层加上,
    因为它依赖运行时给定的权重, 不是候选本身的属性。"""
    return cand_features_ext if int(dim) >= N_FEAT_EXT else cand_features
