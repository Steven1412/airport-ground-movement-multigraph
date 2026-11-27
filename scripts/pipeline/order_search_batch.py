# -*- coding: utf-8 -*-
r"""
order_search_batch.py —— 排序层的天花板: 在 STGT 每批 10 架之内搜最优排序(方法三口径)
=================================================================================
    python3 scripts/pipeline/order_search_batch.py --scenario runs/dens_1/scenario.json \
        --mask_dir runs/m1fix_1_mc1 --model ext_a9.pth --budget 80 --out runs/ord_batch/d1.json

做什么: 方法一/方法二/方法三现在批内都是先来先服务(FCFS)。这里逐批搜索这 10 架的【排序】
        (只改谁先被排, 不改任何飞机的起飞时刻 —— 起飞时刻是硬约束), 看最多能便宜多少。
怎么搜: 每批从 FCFS 出发爬山(随机交换两架 / 随机取一架插到别处), 只有这一批的加权成本变便宜才接受;
        预算用完后, 用找到的最好顺序【真正提交】, 再排下一批(滚动, 和实际运行一致)。
公平性: 每次试排之前都把完整图的时间窗存快照、试完还原; 并固定随机种子 -> 同一个顺序每次结果一样。
        排不进的飞机记大额罚分(这一批不会选这种顺序)。
产出: 每批 FCFS 成本 / 搜到的最好成本 / 改善; 全局合计; 以及最好顺序(可作为学习式排序器的标签)。
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stgt_rl_eval as S                                       # noqa: E402  (导入时 chdir 到仓库根)


class PrefRulePolicy:
    """不学习的候选打分规则, 用来量【天花板】: 在给定菜单下, 对偏好响应最大能有多强。

    和 GATSeqPolicy 同样的接口(encode / score), 所以能直接插进 build_path_gat, 一行流程都不用改。
    打分 = -(pt x 段时间 + pf x 段油耗) + K_PROGRESS x 朝终点前进量, 全部从候选特征里读:
        第 0 维 = 段时间/30    第 1 维 = 段油耗/10    第 6 维 = 朝终点前进量/1000
    ★ K_PROGRESS 取自 segment_env.py 的 RL 奖励(0.2), 不另拍数 ——
      否则天花板就成了超参数的函数, 说明不了问题。
    """
    K_PROGRESS = 0.2          # 同 segment_env.K_PROGRESS

    def __init__(self, pt, pf):
        self.pt, self.pf = float(pt), float(pf)

    def encode(self, x, ei, ea):
        return x[:, :1] * 0.0          # 规则不用图嵌入; 返回对的形状即可

    def score(self, cf, e_cur, e_end, e_dest):
        t = cf[:, 0] * 30.0
        f = cf[:, 1] * 10.0
        prog = cf[:, 6] * 1000.0
        return -(self.pt * t + self.pf * f) + self.K_PROGRESS * prog

    def eval(self):
        return self

    def to(self, dev):
        return self

from segment_model import SegmentModel                         # noqa: E402
from segment_rl_gat import GATSeqPolicy, build_graph_tensors   # noqa: E402
from segment_rl_feat import features_for, N_FEAT, N_FEAT_PREF, pref_featfn   # noqa: E402

PENALTY = 1e6            # 一架排不进的罚分


def _seed(v=0):
    """每次试排前把随机源摆回同一个状态 -> 同一个顺序永远得到同一个结果(否则搜索在追噪声)。"""
    random.seed(v); np.random.seed(v); torch.manual_seed(v)


_LEARNED = [None, None, {}]        # [打分器, 当前批的缩减图, 最短路缓存]
_SWAPM = [None]                    # 给对调打分的模型(可选; 不给就用启发式)
_PROP = [None]                     # (可选, 10-28 B 线) 整批顺序代理模型: (b1_model, order_swap, 网络)
_REUSE = [0, 0]                    # 增量评估: [复用的架次, 重排的架次]
_FINAL_BO = [None]                 # 精修阶段用的治长尾规则
_SWAPRNG = [None]                  # (可选, 2026-10-20) --swap_rand: 随机对调对照的随机源


def _foot(sm, res):
    """一架飞机占住的【(边号, 起, 止)】列表(自己走的 + <=60 米冲突边), 口径和 commit() 完全一致。
    带时间 —— 只比边的集合是不够的: 足迹含冲突边, 集合很大, 两架用同一条边但差几分钟其实互不影响。"""
    own = {sm.G[u][v].get('eid') for (u, v, _i) in res if sm.G.has_edge(u, v)}
    out = []
    for (u, v, itv) in res:
        if not sm.G.has_edge(u, v):
            continue
        eid = sm.G[u][v].get('eid')
        out.append((eid, float(itv[0]), float(itv[1])))
        for e2 in sm.conf60.get(eid, ()):
            if e2 not in own:
                out.append((e2, float(itv[0]), float(itv[1])))
    return out


def _foot_of(sm, r):
    """取(并缓存)一架飞机的足迹。"""
    f = r.get('_foot')
    if f is None:
        f = _foot(sm, r['res'])
        r['_foot'] = f
    return f


def _add_dirty(dirty, foot):
    for (e, a, b) in foot:
        dirty.setdefault(e, []).append((a, b))


def _hits(dirty, foot):
    """这架的足迹, 和已经变动过的时段有没有真的撞上(同一条边 且 时间重叠)。"""
    for (e, a, b) in foot:
        for (c, d) in dirty.get(e, ()):
            if b > c and d > a:
                return True
    return False


def _undo(sm, log):
    """把一架飞机的 commit 撤销(按记录的逆序还原被改过的边)。"""
    for (u, v, tw) in reversed(log):
        sm.G[u][v]['tw'] = tw


def _free(tw, a, b):
    """时段 [a,b] 是不是整段落在某个空闲窗里。tw 是按起点排好序的, 起点超过 a 就可以停。"""
    for w in tw:
        if w[0] > a:
            return False
        if b <= w[1]:
            return True
    return False


def _can_replay(sm, foot):
    """这条已经算好的路线, 现在还排得进去吗? 直接扫缓存好的足迹(自己的边 + <=60 米冲突边, 带时段)。
    这是复用的【充要条件】: 成立就说明这条路线在当前占用下依然合法、时刻分毫不差, 不用重排。
    正确性由这个检查保证, 不依赖任何"谁影响谁"的推理(那种推理试过, 会漏 —— 见 _replay 里的断言)。"""
    G, xe = sm.G, sm.xedges
    for (eid, a, b) in foot:
        e = xe.get(eid)
        if e is None or not G.has_edge(e[1], e[2]):
            continue
        if not _free(G[e[1]][e[2]]['tw'], a, b):
            return False
    return True


def _replay(sm, res):
    """把一条已经算好的路线原样预留回去(和 commit 同一口径)。用于"这架没受影响, 不必重排"。
    每条边都断言"这个时段确实还空着" —— 这是增量评估的安全底线: 复用的路线必须真的排得进去,
    否则就会产生冲突。足迹和 dirty 不相交时这个断言必然成立, 断言在这里是防实现写错。"""
    from segment_env import adjustTimeWindows
    own = {sm.G[u][v].get('eid') for (u, v, _i) in res if sm.G.has_edge(u, v)}
    log = []
    for (u, v, interval) in res:
        if not sm.G.has_edge(u, v):
            continue
        _tw = sm.G[u][v]['tw']
        assert any(w[0] <= interval[0] and interval[1] <= w[1] for w in _tw),             f'复用的路线排不进去了: 边 {u}-{v} 时段 {interval} 不在空闲窗 {_tw[:3]} 内'
        log.append((u, v, sm.G[u][v]['tw']))
        sm.G[u][v]['tw'] = adjustTimeWindows(sm.G[u][v]['tw'], interval)
        for e2 in sm.conf60.get(sm.G[u][v].get('eid'), ()):
            if e2 in own:
                continue
            x = sm.xedges.get(e2)
            if x and sm.G.has_edge(x[1], x[2]):
                log.append((x[1], x[2], sm.G[x[1]][x[2]]['tw']))
                sm.G[x[1]][x[2]]['tw'] = adjustTimeWindows(sm.G[x[1]][x[2]]['tw'], interval)
    return log


def sched_one(env, ac, policy, gt, dev, featfn, fdim, args, pt, pf):
    """排一架并提交, 顺便把撤销日志和占用足迹带回来。"""
    sm = env.sm
    env.undo_log = []
    e, how, relaxed = S.route_one(env, policy, gt, dev, ac, featfn, fdim, args.max_postpone,
                                  args.max_restart, best_of=args.best_of, bo_flag=args.bo_flag_fn,
                                  pref=(pt, pf))
    if e is None:
        env.undo_log = None
        return None, [], [], PENALTY
    res = [(u, v, itv) for (u, v, itv) in e.path_reservations]
    e.commit()
    log = env.undo_log
    env.undo_log = None
    r = {'time': e.total_time, 'fuel': e.total_fuel, 'cost': pt * e.total_time + pf * e.total_fuel,
         'how': how, 'relaxed': relaxed, 'start_used': e.ac['start_time'], 'res': res,
         'eids': [sm.G[u][v]['eid'] for (u, v, _i) in res if sm.G.has_edge(u, v)],
         'segs': [(sm.G[u][v]['eid'], float(itv[0]), float(itv[1]))
                  for (u, v, itv) in res if sm.G.has_edge(u, v)]}
    r['_foot'] = _foot(sm, res)
    return r, log, r['_foot'], r['cost']


def sched_batch_logged(env, order, policy, gt, dev, featfn, fdim, args, pt, pf):
    """按顺序排一批, 逐架留下撤销日志和足迹(给增量评估用)。返回 (总成本, per, logs, foots)。"""
    tot, per, logs, foots = 0.0, {}, [], []
    for ac in order:
        r, log, f, c = sched_one(env, ac, policy, gt, dev, featfn, fdim, args, pt, pf)
        tot += c
        per[ac['id']] = r if r is not None else {'how': 'fail'}
        logs.append(log)
        foots.append(f)
    return tot, per, logs, foots


def sched_swap_incremental(env, order, per, logs, foots, x, y, policy, gt, dev, featfn, fdim, args, pt, pf):
    """把位置 x 和 y 对调后【增量】重排: 只回退到 x, 之后逐架判断"受不受影响"。
    不受影响(足迹和已变动的边不相交)的飞机直接把原路线预留回去 —— 它看到的边时间窗和原来一模一样,
    所以那条路线仍然可行、时刻分毫不差。实测平均只有 1 架旁观者会受影响, 能省约 70% 的重排。
    返回 (总成本, 新 per, 新 logs, 新 foots, 新顺序); 调用方负责先备份、用完还原。"""
    sm = env.sm
    n = len(order)
    for q in range(n - 1, x - 1, -1):                    # 回退到位置 x 之前
        _undo(sm, logs[q])
    new_order = list(order)
    new_order[x], new_order[y] = new_order[y], new_order[x]
    tot = sum(per[a['id']].get('cost', PENALTY) for a in order[:x])
    nper = {a['id']: per[a['id']] for a in order[:x]}
    nlogs, nfoots = list(logs[:x]), list(foots[:x])
    dirty = {}
    for q in range(x, n):
        ac = new_order[q]
        old = per.get(ac['id'])
        oldf = _foot_of(sm, old) if (old and 'res' in old) else None
        if q > x and oldf is not None and _can_replay(sm, oldf):
            _REUSE[0] += 1
            nlogs.append(_replay(sm, old['res']))       # 没撞上 -> 原路线仍然可行, 时刻分毫不差
            nfoots.append(oldf)
            nper[ac['id']] = old
            tot += old['cost']
        else:
            _REUSE[1] += 1
            r, log, f, c = sched_one(env, ac, policy, gt, dev, featfn, fdim, args, pt, pf)
            if oldf is not None:
                _add_dirty(dirty, oldf)                 # 旧路线撤了 -> 那些时段变空了
            _add_dirty(dirty, f)                        # 新路线占了 -> 那些时段变满了
            nlogs.append(log)
            nfoots.append(f)
            nper[ac['id']] = r if r is not None else {'how': 'fail'}
            tot += c
    return tot, nper, nlogs, nfoots, new_order


def order_by_blocking(env, batch, route_fn, model=None):
    """第二版排序: 先给每架跑一条自由路线, 算出"谁挡谁、挡多久"(非对称), 再贪心排。
    每一步从剩下的飞机里挑"把它排下去, 对剩下所有人造成的总等待最小"的那架; 打平按 FCFS。
    model=None 就是纯规则(不花钱的对照); 给了模型则用模型对这些量打分。"""
    import numpy as _np
    import order_feat2 as F2
    b = sorted(batch, key=lambda a: a['start_time'])
    ids = [a['id'] for a in b]
    routes = F2.freeflow_routes(env, None, None, None, b, None, None, snap, restore, route_fn)
    X = F2.pair_feats(env.sm, routes, ids)
    if model is not None:
        with torch.no_grad():
            S = model(torch.from_numpy(X.reshape(-1, X.shape[-1]))).numpy().reshape(len(ids), len(ids))
    else:
        S = X[:, :, 2]      # 纯规则: 用差值 (i挡j - j挡i)。两两交换论证: i 该在前 <=> i 挡 j 比 j 挡 i 少。
        #   只用 X[:,:,0]("i 挡别人多少")是错的 —— 那样爱挡人的全被推到最后, 反过来被所有人挡(实测 +4%)。
    left, out = list(range(len(ids))), []
    while left:
        cost = [sum(S[i][j] for j in left if j != i) for i in left]
        k = int(_np.argmin(cost))               # argmin 打平取第一个 = FCFS 里更早的那架
        out.append(left.pop(k))
    return [b[i] for i in out]



def order_by_rule(batch, rule, sm, rng):
    """批内起始顺序。这些都是【不花钱的基线】—— 学出来的排序器必须打得赢它们才值得留。
    一律先按出发时刻排稳定序, 再按规则排, 所以规则内部打平时退化成 FCFS。"""
    b = sorted(batch, key=lambda a: a['start_time'])
    if rule == 'fcfs':
        return b
    if rule == 'rand':
        return rng.sample(b, len(b))
    if rule == 'learn':                            # 学出来的排序器(order_learn.py), 打分从高到低
        import order_learn as OL
        return OL.order_with(_LEARNED[0], sm, b, _LEARNED[1], _LEARNED[2])
    d = {a['id']: sm.sp_dist(a['start'], a['end']) for a in b}
    key = {'spt': lambda a: d[a['id']],
           'lpt': lambda a: -d[a['id']],
           'heavy': lambda a: 0 if a['weight_class'] == 'heavy' else 1,
           'light': lambda a: 1 if a['weight_class'] == 'heavy' else 0}.get(rule)
    assert key is not None, f'不认识的规则: {rule}'
    return sorted(b, key=key)                      # Python 的 sorted 是稳定的 -> 打平按 FCFS


def snap(sm):
    # 存引用不拷贝: adjustTimeWindows 每次返回新列表、从不原地改 -> 旧列表对象永远有效。
    # (全仓库对 ['tw'] 只有读和整体赋值, 没有 append/下标赋值 —— 已 grep 核对)
    return [(u, v, d['tw']) for u, v, d in sm.G.edges(data=True)]


def restore(sm, s):
    for (u, v, tw) in s:
        sm.G[u][v]['tw'] = tw


def sched_batch(env, order, policy, gt, dev, featfn, fdim, args, pt, pf, commit=True):
    """按给定顺序排这一批; 返回 (加权成本, 每架结果)。commit=False 时只算不留痕(调用方负责快照还原)。"""
    tot = 0.0
    per = {}
    for ac in order:
        e, how, relaxed = S.route_one(env, policy, gt, dev, ac, featfn, fdim, args.max_postpone,
                                      args.max_restart, best_of=args.best_of, bo_flag=args.bo_flag_fn,
                                      pref=(pt, pf))
        if e is None:
            tot += PENALTY
            per[ac['id']] = {'how': 'fail'}
            continue
        c = pt * e.total_time + pf * e.total_fuel
        tot += c
        per[ac['id']] = {'time': e.total_time, 'fuel': e.total_fuel, 'cost': c, 'how': how,
                         'relaxed': relaxed, 'start_used': e.ac['start_time'],
                         'eids': [env.sm.G[u][v]['eid'] for (u, v, _i) in e.path_reservations
                                  if env.sm.G.has_edge(u, v)],
                         # 逐条边的(边号, 进入, 离开) —— 排序层要靠它看"谁挨着谁", 排完就有, 不额外花钱
                         'segs': [(env.sm.G[u][v]['eid'], float(itv[0]), float(itv[1]))
                                  for (u, v, itv) in e.path_reservations if env.sm.G.has_edge(u, v)]}
        e.commit()
    return tot, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenario', required=True)
    ap.add_argument('--mask_dir', default='',
                    help='方法一预先滚出来的缩减图目录(开环, 原来的做法)。给了 --closed_loop 或 --full_graph 时不用')
    ap.add_argument('--closed_loop', action='store_true',
                    help='(2026-09-25)闭环: 每批用【本方法自己排出的路线】滚动 STGT 历史、当场预测缩减图 '
                         '(closed_loop_stgt.py, STGT 部分逐字取自方法一)。需 --start_sample')
    ap.add_argument('--start_sample', type=int, default=-1,
                    help='闭环: 初始 50 帧历史取自数据集第几个样本 = 该时段块的 --first(3000/400/1600/2800)')
    ap.add_argument('--full_graph', action='store_true',
                    help='(2026-09-25, 8 算法表第 3 行)不用缩减图, 直接在完整图上排(掩码恒为空)')
    ap.add_argument('--stgt_tag', default='',
                    help='(2026-09-27, 可选, 配 --closed_loop)用按偏好重训的 STGT(如 w500), 初始历史/背景同换成该偏好的; '
                         '不给 = 部署模型(原行为)。同方法一 --stgt_tag')
    ap.add_argument('--model', default='ext_a9.pth')
    ap.add_argument('--budget', type=int, default=80, help='每批试排多少个顺序(含 FCFS)')
    ap.add_argument('--order_model', default='', help='学出来的排序器 .pth(配 --rule learn)')
    ap.add_argument('--rule', default='fcfs',
                    help='批内起始顺序(不搜索时就是最终顺序): fcfs=按出发时刻 | spt/lpt=最短路短/长的先排 | '
                         'heavy/light=重型先/中型先 | learn=学出来的打分器 | block=谁挡谁(不用学) | learn2=学在谁挡谁上面。--budget 1 时就是纯规则基线(不花钱的对照)')
    ap.add_argument('--restarts', type=int, default=2)
    ap.add_argument('--mc', type=int, default=1)
    ap.add_argument('--best_of', type=int, default=8)
    ap.add_argument('--bo_flag', default='detour:1.10')
    ap.add_argument('--preference', default='0.5,0.5')
    ap.add_argument('--cand_rule', default='',
                    help='(可选, 量天花板用)不用网络, 改用规则挑候选: pref = 直接按真实加权成本 + 前进量打分。'
                         '它对偏好的响应是【最大化】的, 所以扫出的前沿 = 任何策略在该菜单下的上界。'
                         '配 --env_preference 0.5,0.5 用: 量"中性菜单最多能拉出多宽的前沿"。'
                         '不给 = 用网络(默认行为, 逐位不变)。')
    ap.add_argument('--env_preference', default='',
                    help='(可选, 消融用)【环境】的偏好, 只管每段保留哪几个速度剖面(mc 截断)。'
                         '不给 = 和 --preference 相同(默认行为, 逐位不变)。'
                         '给了就和喂给网络的权重【解耦】: 候选集按这个偏好截, 网络看到的权重仍是 --preference。'
                         '设成 0.5,0.5 可以让候选集对偏好中立, 从而单独量出"学出来的条件化"能产生多大取舍 ——'
                         '2026-09-21 实测前沿的 81%% 来自环境截剖面, 不解耦就分不清是谁的功劳。'
                         '报告的成本始终按 --preference 算, 不受这个开关影响。')
    ap.add_argument('--n_batches', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--swapk', type=int, default=0,
                    help='提名+验证模式: 每批按特征给 45 对排序, 用真评估器试前 K 对, 只采纳真变便宜的。'
                         '每批多 K 次批评估。0 = 关(默认行为不变)')
    ap.add_argument('--swap_rounds', type=int, default=1, help='采纳一次之后再来几轮')
    ap.add_argument('--final_bo', default='',
                    help='选定顺序之后, 用更狠的治长尾(如 detour:1.05)【只重排一次】做精修。'
                         '搜索阶段照旧用便宜的 --bo_flag —— 候选评估不需要精修过的长尾, '
                         '那样每次候选都付一遍代价, 白花。只有更便宜才采纳。')
    ap.add_argument('--inc', action='store_true',
                    help='增量评估: 对调之后只重排【真受影响】的飞机(足迹和已变动的边相交的), '
                         '其余原样把路线预留回去。实测旁观者平均只有 1 架受影响 -> 省约 70%%。')
    ap.add_argument('--verify_inc', action='store_true',
                    help='自检: 每次增量评估都和"全排一遍"对比成本(慢很多, 只在验证时开)')
    ap.add_argument('--verify_commit', action='store_true',
                    help='自检: 把"快照还原"和"重排一遍"对比, 确认逐位一致(慢一倍, 只在验证时开)')
    ap.add_argument('--trust', type=int, default=0,
                    help='【完全信模型, 不验证】一次性把模型排在最前的 N 个对调(位置互不重叠)全应用上去, '
                         '然后只排一遍。总共就 2 遍(FCFS 那遍 + 重排那遍), 和 K=1 一轮一样贵, '
                         '区别只是【不检查到底有没有变便宜】。用来回答"为什么不能一次给出顺序"。')
    ap.add_argument('--busy_gate', type=float, default=0.0,
                    help='拥堵门控(照 Wang et al. 2021 §4.3 的"高峰时段"思路): 这一批按 FCFS 排完后, '
                         '平均同时在滑行的架数低于这个阈值就整批跳过, 一次额外评估都不花。'
                         '实测阈值 2.7 时跳过最空的约 30%% 批次, 保住 75~87%% 的可省机会。'
                         '(原文是 15 分钟一个槽算槽内平均滑行架数; 我们的槽就是一个批次)')
    ap.add_argument('--swap_gate', type=float, default=0.0,
                    help='省评估用: 模型预测这批最省的一对也省不到这个比例(如 0.002 = 0.2%%)就整批跳过, '
                         '一次评估都不花。实测只有 35~60%% 的批次存在能省的对调, 跳过其余的能省一半开销。')
    ap.add_argument('--swap_rule', default='',
                    help='(可选, 2026-10-24, 大模型设计启发式)给对调打分的【规则文件】(定义 swap_score(f, lam), '
                         '见 llmh_rules.py), 代替 --swap_model 的网络; 两者只能给一个。不给 = 原行为')
    ap.add_argument('--swap_model', default='',
                    help='给对调打分的模型(不给就用不花钱的启发式); 逗号分隔多个 = 集成, 压训练方差')
    ap.add_argument('--swaps', action='store_true',
                    help='造【因果干净】的排序标签: 每批把 FCFS 顺序里每一对对调一次真跑, 记真实 Δ成本, '
                         '然后照 FCFS 提交。45 次评估/批。'
                         '爬山搜索存下来的那种标签有 36%% 是混淆噪声(两架其实互不影响, '
                         '差异由同一顺序里别的对造成) —— 对调实验没有这个问题, 互不影响的对自然得 0。')
    ap.add_argument('--dump_evals', action='store_true',
                    help='把每批【试过的所有顺序和它们的成本】都存下来(第3步学排序器的训练信号比"只存最好那个"丰富得多)')
    ap.add_argument('--swap_rand', type=int, default=0,
                    help='(可选, 2026-10-20, 消融对照) >0 = 种子: 不用模型排对调的先后, 随机挑; '
                         '没变便宜也继续抽, 直到用满 swap_rounds x swapk 次评估(不少于学出来的排序层)。0 = 关(原行为)')
    ap.add_argument('--swap_rand_stop', action='store_true',
                    help='(可选, 2026-10-21, 消融对照) 配 --swap_rand: 随机挑对调, 但停止规则和学出来的排序层相同'
                         '(一轮没变便宜就停) —— 只换"提议者", 别的全同。不给 = 原行为')
    ap.add_argument('--swap_cont', action='store_true',
                    help='(可选, 2026-10-21, 消融对照) 学出来的排序同预算: 一轮没变便宜不停, 换排名里下一个'
                         '【当前顺序下还没试过】的对, 直到用满 swap_rounds x swapk 次评估(和 --swap_rand 同预算)。不给 = 原行为')
    ap.add_argument('--batch_times', action='store_true',
                    help='(可选, 2026-10-20) 在输出的每批记录里加 sec = 这一批的用时(计时用); 不给 = 原输出')
    ap.add_argument('--fast_ours', action='store_true',
                    help='(可选, 2026-11-03) fast_ours.py: 段枚举缓存 + 图编码缓存 + 一架之内按(节点,前驱,时刻)缓存候选/打分;'
                         ' 同输入同输出, 结果逐位相同; 不给 = 原行为')
    ap.add_argument('--order_proposer', default='',
                    help='(可选, 10-28 B 线)整批顺序代理模型 .pth(b1_model.PrecNet): 每批在先到先服务计划上提出 '
                         '--propose_k 个完整顺序, 逐个精确评估, 只在更便宜时采纳; 不给 = 原行为')
    ap.add_argument('--propose_k', type=int, default=4, help='--order_proposer 每批提几个顺序')
    ap.add_argument('--out', default='runs/ord_batch/out.json')
    args = ap.parse_args()
    args.max_postpone, args.max_restart = 10, 12
    pt, pf = [float(x) for x in args.preference.split(',')]
    dev = torch.device('cpu')

    sm = SegmentModel().enable_fast()
    D = S.load_setup(sm, args.n_batches, 'final', scenario=args.scenario, mask_dir=args.mask_dir)
    ck = torch.load(args.model, map_location=dev, weights_only=False)
    fdim = int(ck.get('cand_feat', N_FEAT))
    pol = GATSeqPolicy(emb=ck.get('emb', 32), cand_feat=fdim)
    pol.load_state_dict(ck['policy'])
    pol.eval()
    if args.cand_rule == 'pref':          # 量天花板: 规则代替网络, 但特征维度仍按 checkpoint 走
        pol = PrefRulePolicy(pt, pf)
        print(f'  ★天花板模式: 候选由规则挑(按真实加权成本 {pt},{pf} + 前进量), 完全不用网络')
    elif args.cand_rule:
        raise SystemExit(f'--cand_rule 只支持 pref, 收到 {args.cand_rule!r}')
    if args.fast_ours:                    # (可选, 11-03) 只去掉重复计算, 不给开关时不导入
        import fast_ours as _FO
        print(f'  ★--fast_ours: {_FO.install(S, pol)}')
    gt = build_graph_tensors(sm, dev)
    featfn = S.mask_aware_featfn(features_for(fdim), fdim, 'masked')
    if fdim >= N_FEAT_PREF:          # 偏好条件化模型: 把本次的权重接到候选特征末尾
        featfn = pref_featfn(featfn, (pt, pf))
        print(f'  偏好条件化模型(候选特征 {fdim} 维): 本次权重 ({pt}, {pf})')
    ept, epf = ([float(x) for x in args.env_preference.split(',')]
                if args.env_preference else (pt, pf))       # 不给就是原行为
    if args.env_preference:
        print(f'  ★消融: 环境偏好 ({ept}, {epf}) 和网络看到的权重 ({pt}, {pf}) 【已解耦】'
              f' —— 候选集不再泄漏偏好, 成本仍按 ({pt}, {pf}) 算')
    env = S.MaskedSegmentEnv(sm, preference=(ept, epf, 0), multiCosts=args.mc,
                             strict_turn=True, hold_at_dest=False)
    env.prefilter = True
    if args.best_of and args.bo_flag.startswith('rule:'):     # (可选, 10-24) 提名器换成规则文件: rule:<文件>:<阈值>
        import llmh_rules as _LR
        args.bo_flag_fn = _LR.make_nom_flag(args.bo_flag, sm, (pt, pf))
        print(f'  提名器用规则 {args.bo_flag}')
    else:
        args.bo_flag_fn = S.make_bo_flag(args.bo_flag, sm, (pt, pf)) if args.best_of else None
    assert not (args.swap_rand and args.swap_gate > 0), '--swap_rand 和 --swap_gate 不能同时用'
    assert not (args.swap_cont and (args.swap_rand or args.swap_gate > 0)), '--swap_cont 只配学出来的排序'
    assert not (args.swap_rand_stop and not args.swap_rand), '--swap_rand_stop 要配 --swap_rand'
    _SWAPRNG[0] = random.Random(args.swap_rand) if args.swap_rand else None
    if args.final_bo:
        _FINAL_BO[0] = S.make_bo_flag(args.final_bo, sm, (pt, pf))
        print(f'  精修: 选定顺序后用 {args.final_bo} 再排一次(只更便宜才采纳)')
    if args.swap_model:
        import order_swap as _OS
        _nets = []
        for _mp in args.swap_model.split(','):            # 逗号分隔 = 集成(压训练方差)
            _sk = torch.load(_mp.strip(), map_location=dev, weights_only=False)
            _net = torch.nn.Sequential(torch.nn.Linear(_sk.get('n_sf', _OS.N_SF), 48), torch.nn.ReLU(),
                                       torch.nn.Linear(48, 48), torch.nn.ReLU(), torch.nn.Linear(48, 1))
            _net.load_state_dict(_sk['net'])
            _net.eval()
            _nets.append(_net)
        _SWAPM[0] = _nets if len(_nets) > 1 else _nets[0]
        print(f'  对调提名用模型 {args.swap_model}' + (f'  (集成 {len(_nets)} 个)' if len(_nets) > 1 else ''))
    if args.swap_rule:                                  # (可选, 10-24) 排序层换成规则文件
        assert not args.swap_model, '--swap_rule 和 --swap_model 只能给一个'
        import llmh_rules as _LR
        _SWAPM[0] = _LR.SwapRuleNet(_LR.load_rule(args.swap_rule, 'swap'), pt)
        print(f'  对调提名用规则 {args.swap_rule}(λ = {pt})')
    if args.order_proposer:                             # (可选, 10-28) B 线整批顺序代理模型
        assert not (args.swapk or args.swaps), '--order_proposer 不能和 --swapk / --swaps 同时用'
        import b1_model as _BM
        import order_swap as _OSP
        _PROP[0] = (_BM, _OSP, _BM.load(args.order_proposer))
        print(f'  整批顺序代理模型 {args.order_proposer}: 每批提 {args.propose_k} 个顺序')
    if args.rule in ('learn', 'learn2'):
        import order_learn as OL
        _ck = torch.load(args.order_model, map_location=dev, weights_only=False)
        _m = OL.Scorer(n_in=_ck.get('n_of', OL.N_OF))
        _m.load_state_dict(_ck['scorer'])
        _m.eval()
        _LEARNED[0] = _m
        print(f'  批内顺序来自学出来的排序器 {args.order_model} '
              f'(训练用了 {_ck.get("n_batches", "?")} 批 / {_ck.get("n_pairs", "?")} 对)')
    print(f'排序天花板搜索: {args.scenario}  缩减图 {args.mask_dir}  每批预算 {args.budget} 次  '
          f'起始顺序 {args.rule}  方法三口径(mc={args.mc}, 治长尾 K={args.best_of} {args.bo_flag})')

    assert not (args.closed_loop and args.full_graph), '--closed_loop 和 --full_graph 只能二选一'
    assert not (args.stgt_tag and not args.closed_loop), '--stgt_tag 只在 --closed_loop 下有用'
    assert not ((args.closed_loop or args.full_graph) and args.mask_dir), \
        '给了 --closed_loop/--full_graph 就不该再给 --mask_dir(否则不知道用哪份缩减图)'
    roller = None
    if args.closed_loop:
        assert args.start_sample >= 0, '闭环必须给 --start_sample(该时段块的 --first)'
        from closed_loop_stgt import STGTRoller, routes_to_rows
        _cl_dir = os.path.splitext(args.out)[0] + '_cl'
        roller = STGTRoller(args.scenario, args.start_sample, _cl_dir,
                            **({'stgt_tag': args.stgt_tag} if args.stgt_tag else {}))
        D['masks'] = [None] * len(D['batches'])
        print(f'  ★闭环: 每批用本方法自己的路线滚动 STGT 历史(起始样本 {args.start_sample}), 缩减图写 {_cl_dir}')
        if args.stgt_tag:
            _ns = roller.ns
            print(f'  ★按偏好 STGT [{args.stgt_tag}]: 模型 {_ns["MODEL_PATH"]} / 初始历史 {_ns["DATASET_PATH"]} / '
                  f'初始背景 {_ns["SNAPSHOT_FIXED_CSV"]}')
    elif args.full_graph:
        D['masks'] = [None] * len(D['batches'])
        print('  ★完整图: 不用缩减图')
    assert D['masks'] is not None, '方法三口径必须有缩减图(--mask_dir / --closed_loop / --full_graph)'
    env.n_masked = env.n_seen = env.bo_flagged = env.bo_improved = 0
    sm.reset_time_windows()
    rng = random.Random(args.seed)   # 搜索自己的随机源(和 _seed 分开, 不受重置影响)
    rows, all_per, best_orders, evals, swaps = [], {}, {}, {}, {}
    gated = 0                      # 被 --swap_gate 整批跳过的批次数
    _incd = []                     # --verify_inc: 增量评估 vs 全排 的相对差
    t0 = time.time()
    for k, batch in enumerate(D['batches']):
        _tb = time.time()
        if roller is not None:
            # 闭环: 先把上一批【最终提交的】路线回灌进 STGT 历史, 再预测这一批的缩减图。
            #   放在循环开头是因为上面每条分支最后都已 all_per.update(本批结果), 不用改任何一条分支。
            if k > 0:
                roller.feed_back(k - 1, routes_to_rows(D['batches'][k - 1], all_per, D['t0'], sm))
            D['masks'][k] = roller.predict_mask(k)
        env.edge_mask = D['masks'][k]
        _LEARNED[1] = D['masks'][k]                       # 学出来的排序器要看这一批的缩减图
        if args.rule in ('block', 'learn2'):
            def _rf(_ac, _e=env):                             # 自由路线: 不治长尾、不放开掩码之外的花样
                return S.route_one(_e, pol, gt, dev, _ac, featfn, fdim, 2, 4, best_of=0, pref=(pt, pf))
            base = order_by_blocking(env, batch, _rf, _LEARNED[0] if args.rule == 'learn2' else None)
        else:
            base = order_by_rule(batch, args.rule, sm, rng)   # 起始顺序(默认 FCFS)
        st = snap(sm)
        _seed()
        if args.swapk and args.inc:
            # 增量模式直接用带日志的版本排这一遍 —— 【不能】先 sched_batch 再排一遍(白排一次, 占 21% 时间)
            c_fcfs, _p, logs, foots = sched_batch_logged(env, base, pol, gt, dev, featfn, fdim, args, pt, pf)
            _p_post = snap(sm)
        else:
            c_fcfs, _p = sched_batch(env, base, pol, gt, dev, featfn, fdim, args, pt, pf)
            _p_post = snap(sm) if args.swapk else None    # 记住 FCFS 排完的状态, 省掉一遍重排
            restore(sm, st)
        if _PROP[0] is not None:             # (可选, 10-28 B 线) 整批顺序代理模型: 提 K 个完整顺序 -> 精确评估 -> 更便宜才采纳
            _BM, _OSP, _pnet = _PROP[0]
            _ids0 = [a['id'] for a in base]
            _X0 = _OSP.pair_feats_realized(sm, _p, _ids0, {a['id']: a for a in base})
            best, c_best, n_eval = list(base), c_fcfs, 1
            for _o in _BM.propose(_BM.scores_np(_pnet, _X0, pt), args.propose_k):
                cand = [base[_q] for _q in _o]
                _seed()
                c, _ = sched_batch(env, cand, pol, gt, dev, featfn, fdim, args, pt, pf)
                restore(sm, st)
                n_eval += 1
                if c < c_best - 1e-9:
                    best, c_best = cand, c
            _seed()
            c_fin, per = sched_batch(env, best, pol, gt, dev, featfn, fdim, args, pt, pf)
            assert abs(c_fin - c_best) < 1e-6, f'重放代理模型选中的顺序对不上: {c_fin} vs {c_best}'
            all_per.update(per)
            best_orders[k] = [a['id'] for a in best]
            rows.append({'batch': k, 'fcfs': c_fcfs, 'best': c_best, 'evals': n_eval,
                         'moved': sum(1 for i, a in enumerate(best) if a['id'] != base[i]['id'])})
            print(f'  批 {k + 1:2d}/{len(D["batches"])}: FCFS {c_fcfs:8.1f} -> 代理 {c_best:8.1f} '
                  f'({(c_best - c_fcfs) / c_fcfs * 100:+6.2f}%)  换位 {rows[-1]["moved"]}/{len(base)} 架  '
                  f'{n_eval} 次评估  {time.time() - t0:.0f}s', flush=True)
            continue
        if args.swaps:                       # 对调实验模式: 不搜索, 只量每一对的真实影响
            sw = {}
            for x in range(len(base)):
                for y in range(x + 1, len(base)):
                    cand = list(base)
                    cand[x], cand[y] = cand[y], cand[x]
                    _seed()
                    c, _ = sched_batch(env, cand, pol, gt, dev, featfn, fdim, args, pt, pf)
                    restore(sm, st)
                    sw[f'{base[x]["id"]}|{base[y]["id"]}'] = (c - c_fcfs) / c_fcfs
            swaps[k] = sw
            _seed()
            c_fin, per = sched_batch(env, base, pol, gt, dev, featfn, fdim, args, pt, pf)
            assert abs(c_fin - c_fcfs) < 1e-6, f'重放 FCFS 对不上: {c_fin} vs {c_fcfs}'
            all_per.update(per)
            best_orders[k] = [a['id'] for a in base]
            nz = sum(1 for v in sw.values() if abs(v) > 1e-12)
            rows.append({'batch': k, 'fcfs': c_fcfs, 'best': c_fcfs, 'evals': len(sw) + 1, 'moved': 0})
            print(f'  批 {k + 1:2d}/{len(D["batches"])}: FCFS {c_fcfs:8.1f}  对调了 {len(sw)} 对, '
                  f'其中真有影响 {nz} 对, 最省 {min(sw.values())*100:+.2f}%  {time.time() - t0:.0f}s', flush=True)
            continue
        if args.swapk:
            # 【提名 + 验证】特征来自刚排完的真实路线(不额外花钱); 模型只负责把 45 对排个序,
            # 真评估器试前 K 对, 只有真的变便宜才采纳 -> 数学上不可能比 FCFS 差。
            import order_swap as OS
            by_id = {a['id']: a for a in batch}
            cur, c_cur, n_eval, tried, per_cur = list(base), c_fcfs, 1, [], _p
            if args.busy_gate > 0:      # 拥堵门控: 太空的批次不值得动
                _sp = [(v['start_used'], v['start_used'] + v['time'])
                       for v in _p.values() if 'time' in v]
                if _sp:
                    _span = max(e for _s, e in _sp) - min(s2 for s2, _e in _sp)
                    _busy = sum(e - s2 for s2, e in _sp) / max(_span, 1.0)
                    if _busy < args.busy_gate:
                        gated += 1
                        restore(sm, _p_post)   # 回到 FCFS 排完的状态
                        all_per.update(per_cur)
                        best_orders[k] = [a['id'] for a in cur]
                        rows.append({'batch': k, 'fcfs': c_fcfs, 'best': c_fcfs,
                                     'evals': 1, 'moved': 0, 'busy': _busy})
                        print(f'  批 {k + 1:2d}/{len(D["batches"])}: FCFS {c_fcfs:8.1f}  '
                              f'平均同时滑行 {_busy:.2f} 架 < {args.busy_gate} -> 整批跳过  '
                              f'{time.time() - t0:.0f}s', flush=True)
                        continue
            if args.trust:
                X0 = OS.pair_feats_realized(sm, _p, [a['id'] for a in base], by_id)
                used, cand2 = set(), list(base)
                for (x, y) in OS.rank_pairs(X0, _SWAPM[0]):
                    if len(used) >= 2 * args.trust:
                        break
                    if x in used or y in used:
                        continue
                    used |= {x, y}
                    cand2[x], cand2[y] = cand2[y], cand2[x]
                restore(sm, st)
                _seed()
                c_cur, per_cur = sched_batch(env, cand2, pol, gt, dev, featfn, fdim, args, pt, pf)
                post = snap(sm)
                cur, n_eval = cand2, 2
                tried = [0] if used else []
                all_per.update(per_cur)
                best_orders[k] = [a['id'] for a in cur]
                rows.append({'batch': k, 'fcfs': c_fcfs, 'best': c_cur, 'evals': n_eval,
                             'moved': sum(1 for i2, a in enumerate(cur) if a['id'] != base[i2]['id'])})
                print(f'  批 {k + 1:2d}/{len(D["batches"])}: FCFS {c_fcfs:8.1f} -> {c_cur:8.1f} '
                      f'({(c_cur - c_fcfs) / c_fcfs * 100:+6.2f}%)  照模型直接换 {len(used)//2} 对(不验证)  '
                      f'{time.time() - t0:.0f}s', flush=True)
                continue
            post = snap(sm) if args.inc else _p_post
            st_base = post
            _tried = set()                             # (可选 --swap_cont) 当前顺序下已试过的对(按飞机 id)
            for _rd in range(args.swap_rounds):
                ids_cur = [a['id'] for a in cur]
                X = OS.pair_feats_realized(sm, per_cur, ids_cur, by_id)
                took, took_lg, took_ft = None, None, None
                ranked = OS.rank_pairs(X, _SWAPM[0], return_scores=args.swap_gate > 0)
                if _SWAPRNG[0] is not None:            # (可选) 随机对调对照: 不看模型, 随机排先后
                    _n = len(ids_cur)
                    ranked = _SWAPRNG[0].sample([(x, y) for x in range(_n) for y in range(x + 1, _n)],
                                                _n * (_n - 1) // 2)
                if args.swap_gate > 0:
                    ranked, sc = ranked
                    if _rd == 0 and (len(sc) == 0 or float(min(sc)) > -args.swap_gate):
                        gated += 1                       # 模型说这批没戏 -> 一次评估都不花
                        break
                if args.swap_cont:                     # (可选) 跳过当前顺序下已经试过的对
                    ranked = [p for p in ranked if (ids_cur[p[0]], ids_cur[p[1]]) not in _tried]
                for (x, y) in ranked[:args.swapk]:
                    if args.inc:
                        restore(sm, st_base)
                        _seed()
                        c, pp, lg, ft, od = sched_swap_incremental(
                            env, cur, per_cur, logs, foots, x, y,
                            pol, gt, dev, featfn, fdim, args, pt, pf)
                        post_c = snap(sm)
                        if args.verify_inc:   # 自检: 和"全排一遍"比(不要求相等 —— 复用旧路线
                            restore(sm, st)   # 得到的是另一个合法方案; 这里看差多少、是不是更贵)
                            _seed()
                            c2, _ = sched_batch(env, od, pol, gt, dev, featfn, fdim, args, pt, pf)
                            _incd.append((c - c2) / max(c2, 1))
                            restore(sm, post_c)
                    else:
                        cand = list(cur)
                        cand[x], cand[y] = cand[y], cand[x]
                        restore(sm, st)
                        _seed()
                        c, pp = sched_batch(env, cand, pol, gt, dev, featfn, fdim, args, pt, pf)
                        post_c = snap(sm)
                        od, lg, ft = cand, None, None
                    n_eval += 1
                    if args.swap_cont:
                        _tried.add((ids_cur[x], ids_cur[y]))
                    if c < c_cur - 1e-9:
                        took, c_cur, per_cur = od, c, pp
                        post = post_c
                        took_lg, took_ft = lg, ft
                        # 【不能】在这里就更新 logs/foots: 本轮后面的候选仍然是从 cur 出发、
                        # 从 st_base 回退的, 日志必须和 cur 对应。提前更新会让回退错位 -> 真的排出过冲突。
                if took is None:
                    if _SWAPRNG[0] is not None and not args.swap_rand_stop and _rd + 1 < args.swap_rounds:
                        continue                       # 随机对照: 没变便宜也接着抽, 评估次数用满
                    if args.swap_cont and _rd + 1 < args.swap_rounds:
                        continue                       # (可选) 学出来的排序同预算: 接着试下一个没试过的
                    break
                cur = took
                _tried = set()                         # 顺序变了, 已试过的重新计
                st_base = post
                if args.inc:
                    logs, foots = took_lg, took_ft     # 和 cur 一起更新, 保持对应
                tried.append(_rd)
            if args.inc and tried:
                # 增量评估只用来【给候选排序】: 它复用旧路线, 得到的是另一个合法方案, 和标准路径不完全同义。
                # 选定顺序之后用标准路径重排一次作为真正提交的结果 —— 这样提交出来的东西和
                # 已验证 0 冲突的非增量路径语义完全一致; 只有真比 FCFS 便宜才采纳。
                restore(sm, st)
                _seed()
                c_true, per_true = sched_batch(env, cur, pol, gt, dev, featfn, fdim, args, pt, pf)
                n_eval += 1
                if c_true < c_fcfs - 1e-9:
                    c_cur, per_cur, post = c_true, per_true, snap(sm)
                else:
                    cur, c_cur, per_cur, post = list(base), c_fcfs, _p, _p_post
            if args.final_bo:                 # 精修: 只对最终顺序做一次, 更便宜才要
                _save = args.bo_flag_fn
                args.bo_flag_fn = _FINAL_BO[0]
                restore(sm, st)
                _seed()
                c_pol, per_pol = sched_batch(env, cur, pol, gt, dev, featfn, fdim, args, pt, pf)
                post_pol = snap(sm)
                args.bo_flag_fn = _save
                n_eval += 1
                if c_pol < c_cur - 1e-9:
                    c_cur, per_cur, post = c_pol, per_pol, post_pol
            restore(sm, post)                 # 直接回到"胜出顺序排完"的状态, 不重排
            if args.verify_commit:            # (可选)自检: 重排一遍看是不是真的一样
                _chk = snap(sm)
                restore(sm, st)
                _seed()
                c_fin, _pv = sched_batch(env, cur, pol, gt, dev, featfn, fdim, args, pt, pf)
                assert abs(c_fin - c_cur) < 1e-6, f'重放选中的顺序对不上: {c_fin} vs {c_cur}'
                _now = snap(sm)
                assert all(a[2] == b[2] for a, b in zip(_now, _chk)), '快照还原出来的占用和重排的不一致'
                restore(sm, _chk)
            per = per_cur
            all_per.update(per)
            best_orders[k] = [a['id'] for a in cur]
            rows.append({'batch': k, 'fcfs': c_fcfs, 'best': c_cur, 'evals': n_eval,
                         'moved': sum(1 for i2, a in enumerate(cur) if a['id'] != base[i2]['id'])})
            if args.batch_times:
                rows[-1]['sec'] = time.time() - _tb
            print(f'  批 {k + 1:2d}/{len(D["batches"])}: FCFS {c_fcfs:8.1f} -> {c_cur:8.1f} '
                  f'({(c_cur - c_fcfs) / c_fcfs * 100:+6.2f}%)  采纳 {len(tried)} 次对调  '
                  f'{n_eval} 次评估  {time.time() - t0:.0f}s', flush=True)
            continue
        best, c_best, n_eval = list(base), c_fcfs, 1
        ev = [([a['id'] for a in base], c_fcfs)] if args.dump_evals else None
        for r in range(args.restarts if args.budget > 1 else 0):   # --budget 1 = 纯规则基线, 不搜索
            cur = list(best) if r == 0 else rng.sample(list(base), len(base))
            if r > 0:
                _seed()
                c_cur, _ = sched_batch(env, cur, pol, gt, dev, featfn, fdim, args, pt, pf)
                restore(sm, st)
                n_eval += 1
                if ev is not None:
                    ev.append(([a['id'] for a in cur], c_cur))
            else:
                c_cur = c_best
            while n_eval < args.budget * (r + 1) // args.restarts:
                cand = list(cur)
                if rng.random() < 0.5:                                # 交换两架
                    i, j = rng.sample(range(len(cand)), 2)
                    cand[i], cand[j] = cand[j], cand[i]
                else:                                                 # 取一架插到别处
                    i = rng.randrange(len(cand))
                    x = cand.pop(i)
                    cand.insert(rng.randrange(len(cand) + 1), x)
                _seed()
                c, _ = sched_batch(env, cand, pol, gt, dev, featfn, fdim, args, pt, pf)
                restore(sm, st)
                n_eval += 1
                if ev is not None:
                    ev.append(([a['id'] for a in cand], c))
                if c < c_cur - 1e-9:
                    cur, c_cur = cand, c
                    if c < c_best - 1e-9:
                        best, c_best = list(cand), c
        _seed()                                                       # 用最好的顺序真正提交
        c_fin, per = sched_batch(env, best, pol, gt, dev, featfn, fdim, args, pt, pf)
        assert abs(c_fin - c_best) < 1e-6, f'重放最好顺序对不上: {c_fin} vs {c_best}'
        all_per.update(per)
        best_orders[k] = [a['id'] for a in best]
        if ev is not None:
            evals[k] = ev
        rows.append({'batch': k, 'fcfs': c_fcfs, 'best': c_best, 'evals': n_eval,
                     'moved': sum(1 for i, a in enumerate(best) if a['id'] != base[i]['id'])})
        print(f'  批 {k + 1:2d}/{len(D["batches"])}: FCFS {c_fcfs:8.1f} -> 最好 {c_best:8.1f} '
              f'({(c_best - c_fcfs) / c_fcfs * 100:+6.2f}%)  换位 {rows[-1]["moved"]}/{len(base)} 架  '
              f'{n_eval} 次评估  {time.time() - t0:.0f}s', flush=True)
    wall = time.time() - t0
    stgt_s = 0.0
    if roller is not None:        # STGT 预测 + 建缩减图的时间单列(在 wall 里, 报"排序部分"时扣掉, 和开环口径一致)
        stgt_s = roller.t_pred
        wall -= stgt_s
        print(f'  闭环 STGT: {roller.n_pred} 批, 预测+建图共 {stgt_s:.1f} 秒 = '
              f'{stgt_s * 1000 / max(sum(len(b) for b in D["batches"]), 1):.0f} 毫秒/架(另计, 不含在下面的排序耗时里)')
    f_tot = sum(r['fcfs'] for r in rows)
    b_tot = sum(r['best'] for r in rows)
    if _REUSE[0] or _REUSE[1]:
        print(f'增量评估: 复用 {_REUSE[0]} 架次 / 重排 {_REUSE[1]} 架次 '
              f'(复用率 {_REUSE[0]/max(_REUSE[0]+_REUSE[1],1)*100:.0f}%)')
    if _incd:
        import statistics as _stx
        print(f'增量评估自检: {len(_incd)} 次, 相对全排 中位 {_stx.median(_incd)*100:+.3f}% '
              f'最大偏贵 {max(_incd)*100:+.2f}% 最大偏便宜 {min(_incd)*100:+.2f}%')
    if args.swapk:
        _ev = sum(r['evals'] for r in rows) / max(len(rows), 1)
        print(f'提名+验证: 平均每批 {_ev:.2f} 次批评估(含 FCFS 那次); '
              f'被判定没戏而整批跳过 {gated}/{len(rows)} 批')
    _nac = sum(len(b) for b in D['batches']) or 1
    print()
    print(f'合计: FCFS {f_tot:.0f} -> 排序后 {b_tot:.0f}  ({(b_tot - f_tot) / f_tot * 100:+.2f}%)   '
          f'搜索总耗时 {wall:.1f} 秒 = {wall * 1000 / _nac:.1f} 毫秒/架(仅排序部分, 不含 STGT)')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump({'config': {k: v for k, v in vars(args).items()
                          if k != 'bo_flag_fn' and not (k == 'fast_ours' and not v)}, 'batches': rows,   # 开关关着时输出同原来
               'best_orders': best_orders, 'aircraft': all_per, 'evals': evals, 'swaps': swaps,
               'total_fcfs': f_tot, 'total_best': b_tot, 'wall': wall,
               **({'stgt_s': stgt_s, 'mask_sizes': [len(m) for m in D['masks']]} if roller is not None else {})},
              open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print(f'已存 {args.out}')


if __name__ == '__main__':
    main()
