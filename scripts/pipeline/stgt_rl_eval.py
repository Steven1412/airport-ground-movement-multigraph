# -*- coding: utf-8 -*-
r"""
stgt_rl_eval.py —— 把顺序多智能体 RL 嵌进 STGT 滚动流程(方法二 vs 方法三)
=================================================================================
    python3 scripts/pipeline/stgt_rl_eval.py --model sweep/ext_a9.pth --strict_cost

★ 这一步只做 3x3 表最左一列(原密度 1.0x),而且【不需要跑 STGT】:
  STGT 当年为这 200 架预测的 20 张缩减图(HKG_predicted_testset_{3000..3190}_final.txt)
  和 20 批飞机(test_10_aircraft_testset_{3000..3190}.acr)都在仓库里, 直接复用。
  已核实: 20 批 -> 200 架, 和方法一的 all_aircraft_costs_rolling.json 一架不差、批次归属全对。
  已核实: 仓库里的缩减图是 07-18 重跑(rolling_horizon_singleobj_timepref_rerun.py)生成的;
          那次重跑的逐架结果和 06-03 的方法一 200/200 完全相同, 缩减图和 git 里旧版的 Jaccard 均值 0.993
          (最低 0.975) —— 就是方法一当年用的那批图。
  已核实: 缩减图 14413 条边行, 边 ID 和两端点与 SegmentModel 的完整图【全部一致】(0 条对不上)。

  方法二  我们的 RL, 完整图(不加掩码)
  方法三  我们的 RL + STGT 缩减图当动作掩码
  两者只差一个掩码 —— 同一批飞机、同样分批、同一个模型 —— 所以一比就能看出缩减图带来了什么。

★ 核心设计: 占用和掩码放在两个不同的层
  占用层  时间窗存在【完整图】sm.G 上, 200 架开始前清零一次, 之后只加不减
  动作层  每批一张缩减图, 只决定"这批飞机能走哪些边", 不管占用
  => 不同批次的缩减图各不相同, 也【不会冲突】:
     第 1 批用了边 E, 若 E 不在第 2 批的缩减图里 -> 第 2 批根本走不了 E;
     若 E 在 -> 第 2 批检查的是完整图的时间窗, 看得见第 1 批的占用, 自动避开。
  => 这比方法一更稳: 方法一每批从缩减图【重建一张新图】, 占用随之丢失, 要靠 locked_time_windows
     手动搬, 而且只搬上一批(previous_batch_paths = batch_paths)。我们的占用一直在同一张图上。

★ 掩码按【边 ID】做, 不按节点: 缩减图的边 ID 和完整图是同一套编号(已核实),
  这样和方法一当时交给 NAMOA* 的那张图【完全一样】—— 连"两个保留节点之间被删掉的边"也一致。

★ 不改任何现有文件: 用 SegmentEnv 的子类在候选生成之后过滤。已有结果全部不受影响。

排不进时的兜底, 按顺序(全程都是学出来的路由器, 不违反"不许用最短路兜底"):
  1) 带掩码贪心, 推迟出发 60s 重试(最多 10 次)
  2) 【放开掩码】在完整图上贪心 + 推迟    <- 只有方法三有, 记次数: 缩减图对 RL 太紧的直接证据
  3) 策略随机重启

口径: 时间燃油 1:1(和我们所有结果一致)。方法一的现成结果是【只看时间、mc=1】跑的,
      所以这里只拿它的【时间】那一项做参考, 不能和我们的加权成本直接比。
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
ROOT = None
_d = HERE
for _ in range(4):
    _d = os.path.dirname(_d)
    if os.path.exists(os.path.join(_d, 'data', 'heur_hkg.csv')):
        ROOT = _d
        break
if ROOT is None:
    print('找不到 data/heur_hkg.csv, 无法运行')
    sys.exit(1)
os.chdir(ROOT)
sys.path.insert(0, HERE)

from segment_model import SegmentModel                         # noqa: E402
from segment_env import SegmentEnv                             # noqa: E402
from segment_rl_gat import GATSeqPolicy, build_graph_tensors   # noqa: E402
from segment_rl_feat import features_for, N_FEAT_PREF, pref_featfn, N_FEAT, N_FEAT_EXT   # noqa: E402
from gat_eval import build_path_gat                            # noqa: E402
from sp_baseline import _conflicts_by_overlap                  # noqa: E402

SAMPLES = [3000 + 10 * k for k in range(20)]


# ============================================================ 数据
def read_batch_acr(sample):
    """test_10_aircraft_testset_{sample}.acr -> 这一批 10 架 [{id, kind, start, end, start_time(s)}]。
    这就是方法一当年排的那 10 架, 起终点和时刻逐字取自这里。"""
    out = []
    fn = f'test_10_aircraft_testset_{sample}.acr'
    for line in open(fn, encoding='utf-8', errors='ignore'):
        if not line.startswith(';'):
            continue
        p = line.rstrip('\n').split(';')
        if len(p) < 6 or not p[1].strip().isdigit():
            continue
        out.append({'id': p[1].strip(), 'kind': p[2].strip(), 'start': p[3].strip(), 'end': p[4].strip(),
                    'start_time': float(p[5].strip('[]').split(',')[0]) / 1000.0})
    return out


def read_allowed_edges(sample, suffix, folder=''):
    """缩减图 -> 允许走的边 ID 集合(字符串)。和完整图同一套边编号。folder='' = 仓库根目录(原来的行为)。"""
    fn = f'HKG_predicted_testset_{sample}_{suffix}.txt' if suffix else f'HKG_predicted_testset_{sample}.txt'
    fn = os.path.join(folder, fn) if folder else fn
    s = open(fn, encoding='utf-8', errors='ignore').read()
    tag = '%SECTION%1%;Edges;'
    if tag not in s:
        raise ValueError(f'{fn} 里没有 Edges 段')
    body = s.split(tag)[1].split('%SECTION%')[0]
    out = set()
    for line in body.splitlines():
        if line.startswith(';') and not line.startswith(';%'):
            p = line.strip(';').split(';')
            if p and p[0].strip():
                out.add(p[0].strip())
    return out


def _scenario_batch(batch):
    """密度场景(density_insert.py)里的一批 -> 和 read_batch_acr 一样的格式。复制品带 orig_id。"""
    out = []
    for a in batch:
        if 'acr_line_s' in a:          # 整数秒版本(和喂 参考实现 调度器的完全同一个数, 两边出发时刻一致)
            p = a['acr_line_s'].rstrip('\n').split(';')
            t = float(p[5].strip('[]').split(',')[0])
        else:
            p = a['acr_line'].rstrip('\n').split(';')
            t = float(p[5].strip('[]').split(',')[0]) / 1000.0
        out.append({'id': a['id'], 'orig_id': a['orig_id'], 'kind': p[2].strip(), 'start': p[3].strip(),
                    'end': p[4].strip(), 'start_time': t})
    return out


def load_setup(sm, n_batches=20, suffix='final', scenario=None, mask_dir=''):
    """飞机 + 缩减图。起终点/时刻取自方法一当年那 20 个 .acr; 机型(重/中)取自训练用的 loader(同口径)。
    返回 {batches, masks, missing, disagree, uncovered}; 时刻已换成相对秒(保留所有间隔)。
    scenario(可选): density_insert.py 的 scenario.json 路径 -> 批次取自场景(复制品的机型照抄原机),
                    缩减图从 mask_dir 读(方法一在这个密度下跑出来的, 文件名里的号 = 批次序号)。"""
    from seg_marl_train import load_real_aircraft
    ref = {str(a['id']): a for a in load_real_aircraft(sm)}
    if scenario:
        SC = json.load(open(scenario, encoding='utf-8'))
        raw_batches = [_scenario_batch(b) for b in SC['batches']][:n_batches or None]
        samples = list(range(len(raw_batches)))
    else:
        samples = SAMPLES[:n_batches]
        raw_batches = [read_batch_acr(s) for s in samples]
    batches, missing, disagree = [], [], 0
    for s, rb in zip(samples, raw_batches):
        b = []
        for a in rb:
            if 'orig_id' in a and a['orig_id'] != a['id']:          # 复制品: 机型/比对都按原机
                r0 = ref.get(a['orig_id'])
                r = None if r0 is None else dict(r0, start_time=a['start_time'])
            else:
                r = ref.get(a['id'])
            if r is None or a['start'] not in sm.G or a['end'] not in sm.G:
                missing.append(a['id'])
                continue
            if (r['start'], r['end'], r['type']) != (a['start'], a['end'], a['kind']) or \
                    abs(r['start_time'] - a['start_time']) > 1e-3:
                disagree += 1
            b.append({'id': a['id'], 'start': a['start'], 'end': a['end'],
                      'weight_class': r['weight_class'], 'type': a['kind'],
                      'start_time': a['start_time']})
        batches.append(b)
    t0 = min(a['start_time'] for b in batches for a in b)
    for b in batches:
        for a in b:
            a['start_time'] -= t0
    if scenario and not mask_dir:
        masks = None                    # 密度场景下只跑方法二(不用缩减图)时不读; 方法三在 main 里强制要 --mask_dir
    else:
        masks = [read_allowed_edges(s, suffix, mask_dir if scenario else '') for s in samples]
    # 起终点覆盖: 起点/终点连一条边都不在本批缩减图里的, 方法三必然要放开掩码
    uncovered = None if masks is None else 0
    for k, b in enumerate(batches if masks is not None else []):
        for a in b:
            for node in (a['start'], a['end']):
                if not any(str(e[0]) in masks[k] for e in sm.node_edges.get(node, [])):
                    uncovered += 1
    return {'batches': batches, 'masks': masks, 'missing': missing,
            'disagree': disagree, 'uncovered': uncovered,
            't0': t0}          # 相对秒的零点(绝对秒); 闭环回灌 STGT 历史时要加回去(closed_loop_stgt.routes_to_rows)


# ============================================================ 掩码环境
class MaskedSegmentEnv(SegmentEnv):
    """候选生成之后, 把"段里有任何一条边不在缩减图里"的候选删掉。
    edge_mask = None 时行为和 SegmentEnv 逐位相同(本脚本的方法二就走这条)。
    时间窗检查照旧读 self.sm.G —— 完整图, 所以看得见所有已排飞机的占用。"""

    edge_mask = None
    n_masked = 0          # 统计: 被掩掉的候选数
    n_seen = 0
    n_unmasked = 0        # 本决策点掩码前的可行候选数(给拥堵特征用, 见 mask_aware_featfn)
    prefilter = False     # (可选, 默认关) 先按缩减图过滤段、再算剖面 —— 候选列表逐位相同, 只是不算被掩掉的那些

    def candidates(self):
        if self.prefilter and self.edge_mask is not None:
            return self._candidates_prefiltered()
        cs = super().candidates()
        self.n_unmasked = len(cs)
        if self.edge_mask is None:
            return cs
        m = self.edge_mask
        out = []
        for c in cs:
            if all(str(e[0]) in m for e in c['seg']):
                out.append(c)
        self.n_seen += len(cs)
        self.n_masked += len(cs) - len(out)
        return out

    def _candidates_prefiltered(self):
        """段扩展出来之后、算速度剖面之前, 就把含缩减图外边的段扔掉。
        做法: 这一次调用期间给 sm.expand 套一层过滤, 然后照常调父类 candidates()。
        父类代码一行不复制(免得两份代码漂移); segment_cost/expand 都是纯函数, 所以
        得到的候选 == "先全算再过滤"的候选(同内容同顺序), test_stgt_rl.py 逐位验证。
        代价: 数不出"掩码前候选数"(n_unmasked 只能填掩码后的数) —— 11 维模型要配 --n_feat masked
        (消融已测: 两种数对结果没有显著影响, +0.18% CI[-0.02,+0.56])。"""
        sm, m = self.sm, self.edge_mask
        real = type(sm).expand

        def filtered(starting_edge, pred_node=None, end_node=None, return_turns=False):
            if str(starting_edge[0]) not in m:
                return ([], ()) if return_turns else []
            r = real(sm, starting_edge, pred_node=pred_node, end_node=end_node, return_turns=return_turns)
            segs, turns = (r if return_turns else (r, None))
            keep = [sg for sg in segs if all(str(e[0]) in m for e in sg)]
            return (keep, turns) if return_turns else keep

        sm.expand = filtered
        try:
            cs = super().candidates()
        finally:
            del sm.expand                  # 恢复成类方法
        self.n_unmasked = len(cs)
        return cs

    def hold_to_next_free(self):
        """没候选时原地等。有掩码时【只等掩码内的边】—— 否则会去等一条本来就不许走的边, 白等 40 轮。
        无掩码时直接调父类(逐位相同)。逻辑逐行照 SegmentEnv.hold_to_next_free, 只多一个掩码判断。"""
        if self.edge_mask is None:
            return super().hold_to_next_free()
        best = None
        for e in self.sm.node_edges.get(self.cur, []):
            if str(e[0]) not in self.edge_mask:
                continue
            other = e[2] if e[1] == self.cur else e[1]
            if other == self.pred or not self.sm.G.has_edge(e[1], e[2]):
                continue
            for (a, b) in self.sm.G[e[1]][e[2]]['tw']:
                if a > self.time and (best is None or a < best):
                    best = a
        if best is None:
            return False
        self.total_time += best - self.time
        self.time = best
        return True


I_NCAND = N_FEAT          # 11 维拥堵特征里"候选数"那一维的位置(紧跟 7 维原特征)
assert N_FEAT == 7, '拥堵特征布局变了, I_NCAND 要跟着改'


def mask_aware_featfn(featfn, fdim, mode='full'):
    """11 维模型的第 8 维是"时间窗可行的候选数", 训练时它是【拥堵】的代理。
    掩码会删掉约七成候选 -> 不处理的话, 策略会误以为场面极度拥堵(其实只是动作集变小了)。
      mode='full'   (默认) 这一维用【掩码前】的候选数 = 真实交通; 掩码只限制能选哪个
      mode='masked' 不处理(用掩码后的数), 留作消融
    7 维模型没有这一维, 原样返回。无掩码时两种 mode 逐位相同。"""
    if int(fdim) < N_FEAT_EXT or mode != 'full':
        return featfn

    def f(cand, env, ctx=None):
        v = featfn(cand, env, ctx)
        if getattr(env, 'edge_mask', None) is not None:
            v[I_NCAND] = min(env.n_unmasked, 40) / 20.0     # 同 cand_features_ext 的归一化
        return v
    return f


# ============================================================ 排一架
def route_one(env, policy, gt, dev, ac, featfn, fdim, max_postpone, max_restart,
              best_of=0, bo_flag=None, pref=(0.5, 0.5)):
    """返回 (env, how, relaxed)。how ∈ greedy/bestof/postpone/relax/sample/fail
    best_of=0(默认)时行为和原来逐位相同; >0 时见 _best_of。"""
    base_t = float(ac['start_time'])
    for ext in range(max_postpone + 1):                     # 1) 带掩码贪心 + 推迟
        act = dict(ac, start_time=base_t + ext * 60.0)
        e = build_path_gat(env, act, policy, gt, dev, stochastic=False, featfn=featfn, fdim=fdim)
        if e.done and not e.failed:
            if ext == 0 and best_of > 0 and (bo_flag is None or bo_flag(e, ac)):
                return _best_of(env, policy, gt, dev, act, featfn, fdim, best_of, pref)
            return e, ('greedy' if ext == 0 else 'postpone'), False
    saved = env.edge_mask
    if saved is not None:                                   # 2) 放开掩码(只方法三)
        env.edge_mask = None
        try:
            for ext in range(max_postpone + 1):
                act = dict(ac, start_time=base_t + ext * 60.0)
                e = build_path_gat(env, act, policy, gt, dev, stochastic=False, featfn=featfn, fdim=fdim)
                if e.done and not e.failed:
                    return e, 'relax', True
        finally:
            env.edge_mask = saved
    env.edge_mask = None                                    # 3) 随机重启(完整图)
    try:
        for ext in range(max_postpone + 1):
            act = dict(ac, start_time=base_t + ext * 60.0)
            for _ in range(max_restart):
                e = build_path_gat(env, act, policy, gt, dev, stochastic=True, featfn=featfn, fdim=fdim)
                if e.done and not e.failed:
                    return e, 'sample', saved is not None
    finally:
        env.edge_mask = saved
    return None, 'fail', False


# ============================================================ 治长尾: 多采样挑最便宜(可选, 默认关)
_SNAP = ('path_reservations', 'total_time', 'total_fuel', 'route', 'done', 'failed', 'ac', 'cur', 'dest',
         'pred', 'time', 'n_seg', 'wc')


def _snap(env):
    return {k: (list(getattr(env, k)) if isinstance(getattr(env, k), list) else getattr(env, k)) for k in _SNAP}


def _restore(env, s):
    for k, v in s.items():
        setattr(env, k, v)


def _best_of(env, policy, gt, dev, act, featfn, fdim, K, pref):
    """贪心那条已经排出来了(env 里就是它)。在【同一出发时刻、同一张缩减图】上让策略随机采样 K 条,
    只有更便宜才换; 否则保留贪心那条。全程是学出来的策略, 不用最短路兜底; 也【不】用推迟出发
    (推迟在我们的成本里不计, 拿它换便宜路线等于钻空子, 对 NAMOA* 不公平)。"""
    pt, pf = pref
    env.bo_flagged = getattr(env, 'bo_flagged', 0) + 1
    best = _snap(env)
    bc = pt * env.total_time + pf * env.total_fuel
    improved = False
    for _ in range(K):
        e = build_path_gat(env, act, policy, gt, dev, stochastic=True, featfn=featfn, fdim=fdim)
        if e.done and not e.failed:
            c = pt * e.total_time + pf * e.total_fuel
            if c < bc - 1e-9:
                best, bc, improved = _snap(e), c, True
    _restore(env, best)
    if improved:
        env.bo_improved = getattr(env, 'bo_improved', 0) + 1
    return env, ('bestof' if improved else 'greedy'), False


# ---- 提名器的特征: 贪心排完【就能免费算出来】的量(唯一实现, bo_nominate/训练/部署都从这里取) ----
NOM_FEATS = ['detour', 'holds', 'slow', 'nseg', 'heavy', 'splen', 'cost_per_m']
FREE_SPEED = 5.14        # 参考实现的巡航滑行速度(m/s), 只用来估自由流时间做个尺度


def nom_feats(sm, e, ac, pref=(0.5, 0.5)):
    """贪心排完这一架之后立刻能算出来的特征(只读, 不改任何状态)。返回 dict, 键即 NOM_FEATS。"""
    pt, pf = pref
    L = sum(float(sm.G[u][v]['length']) for (u, v, _i) in e.path_reservations if sm.G.has_edge(u, v))
    sp = max(float(sm.sp_dist(ac['start'], ac['end'])), 1.0)
    c = pt * e.total_time + pf * e.total_fuel
    return {
        'detour': L / sp,                                  # 路线长度/最短路
        'holds': float(getattr(e, 'n_holds', 0)),          # 原地等待次数
        'slow': e.total_time / max(sp / FREE_SPEED, 1e-6),  # 实际时间/自由流时间估计
        'nseg': float(e.n_seg),
        'heavy': 1.0 if ac.get('weight_class') == 'heavy' else 0.0,
        'splen': sp,
        'cost_per_m': c / sp,
    }


def make_bo_flag(spec, sm, pref, heur=None):
    """标记哪些飞机要多采样。
    spec: 'all' | 'detour:X'(路长/最短路 >= X) | 'lb:X'(加权成本/理论下限 >= X)
        | 'nom:<模型.pth>:<阈值>'(学出来的提名器打分 >= 阈值)

    ★为什么要有 nom(2026-09-18 实测): 验证时段 1.3x 上, 全体重采样能省 1.21%, 但
      detour:1.10 只抓到 0.02% —— 因为【原地停车等待不会让路线变长】, 被拥堵拖住的飞机
      绕路比是 1.00, 直接被筛掉, 而那正是换条路线最可能救回来的一类。
      同时实测收益极度集中: 前 10% 的飞机贡献 98% 的总收益 -> 认出这 10% 就能用 1.8 倍算力
      拿到几乎全部收益, 而不是 5.4 倍。"""
    if spec in (None, '', 'all'):
        return None
    if spec == 'none':
        # 谁都不提名。配 --final_bo 用: 排序层【搜索阶段】不花重采样预算(否则每评估一个候选顺序
        # 都要对被提名的飞机重采样 K 条, 把排序层开销乘 1.9 倍 —— 实测 1.3x 上 220ms/架 -> 467ms/架,
        # 直接从"比 NAMOA* 快 1.39 倍"变成"慢 53%"), 只在【选定顺序后的最后一遍】用提名器。
        return lambda e, ac: False
    kind = spec.split(':')[0]
    pt, pf = pref

    def route_len(e):
        return sum(float(sm.G[u][v]['length']) for (u, v, _i) in e.path_reservations if sm.G.has_edge(u, v))
    if kind == 'nom':
        _, mp, thr = spec.split(':')
        thr = float(thr)
        ck = torch.load(mp, map_location='cpu', weights_only=False)
        assert list(ck['feats']) == NOM_FEATS, f'提名器的特征和当前 NOM_FEATS 对不上: {ck["feats"]}'
        net = torch.nn.Sequential(torch.nn.Linear(len(NOM_FEATS), 32), torch.nn.ReLU(),
                                  torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        net.load_state_dict(ck['net'])
        net.eval()
        mu = np.array(ck['mu'], dtype=np.float32)
        sd = np.array(ck['sd'], dtype=np.float32)

        def f(e, ac):
            v = nom_feats(sm, e, ac, (pt, pf))
            x = (np.array([v[k] for k in NOM_FEATS], dtype=np.float32) - mu) / sd
            with torch.no_grad():
                return float(net(torch.from_numpy(x))) >= thr
        return f
    if kind == 'rand':
        # (可选, 2026-10-20, 消融对照) 'rand:p[:种子]': 每次给一架排完路线, 以概率 p 提名它多采样(固定种子)。
        # 用来回答"学出来的提名器是否比随便挑好": p 取学出来的提名器的提名比例(阈值按 20% 标定)。
        _pr = float(spec.split(':')[1])
        _rr = random.Random(int(spec.split(':')[2]) if spec.count(':') >= 2 else 0)
        return lambda e, ac: _rr.random() < _pr
    x = float(spec.split(':')[1])
    if kind == 'detour':
        return lambda e, ac: route_len(e) >= x * max(sm.sp_dist(ac['start'], ac['end']), 1e-9)
    if kind == 'lb':
        def f(e, ac):
            lb = (heur or {}).get(ac['end'], {}).get(ac['start'])
            if not lb:
                return True                          # 没下限就当可疑
            return (pt * e.total_time + pf * e.total_fuel) >= x * (pt * lb[0] + pf * lb[1])
        return f
    raise ValueError(f'不认识的 --bo_flag {spec}')


# ============================================================ 跑一个方法
def run_method(name, sm, env, policy, gt, dev, featfn, fdim, batches, masks, args):
    pt, pf = [float(x) for x in args.preference.split(',')]
    sm.reset_time_windows()                 # ★ 只在 200 架开始前清一次, 批与批之间【不清】
    env.n_masked = env.n_seen = 0
    env.bo_flagged = env.bo_improved = 0
    best_of = int(getattr(args, 'best_of', 0) or 0)
    bo_flag = getattr(args, 'bo_flag_fn', None)
    res_all, per_ac, per_batch = [], {}, []
    t_run = time.time()
    for k, batch in enumerate(batches):
        env.edge_mask = masks[k] if masks is not None else None
        tb = time.time()
        for ac in sorted(batch, key=lambda a: a['start_time']):   # 批内 FCFS
            e, how, relaxed = route_one(env, policy, gt, dev, ac, featfn, fdim,
                                        args.max_postpone, args.max_restart,
                                        best_of=best_of, bo_flag=bo_flag, pref=(pt, pf))
            if e is None:
                per_ac[ac['id']] = {'batch': k, 'how': 'fail'}
                continue
            for (u, v, itv) in e.path_reservations:
                res_all.append((frozenset((u, v)), itv[0], itv[1], ac['id']))
            per_ac[ac['id']] = {'batch': k, 'time': e.total_time, 'fuel': e.total_fuel,
                                'cost': pt * e.total_time + pf * e.total_fuel,
                                'how': how, 'relaxed': relaxed,
                                'depart': e.path_reservations[0][2][0] if e.path_reservations else None,
                                'start_used': e.ac['start_time'],     # 实际用的出发时刻(推迟过就会比原始的晚)
                                'eids': [sm.G[u][v]['eid'] for (u, v, _i) in e.path_reservations
                                         if sm.G.has_edge(u, v)],
                                'len': sum(float(sm.G[u][v]['length']) for (u, v, _i) in e.path_reservations
                                           if sm.G.has_edge(u, v)),
                                'sp': sm.sp_dist(ac['start'], ac['end'])}
            e.commit()                      # 占用写进【完整图】
        wb = time.time() - tb
        per_batch.append({'batch': k, 'wall': wb})
        bk = [per_ac[a['id']] for a in batch]
        hw = {}
        for v in bk:
            hw[v['how']] = hw.get(v['how'], 0) + 1
        print(f'  批 {k + 1:2d}/{len(batches)}: 到达 {sum(v["how"] != "fail" for v in bk)}/{len(bk)}  '
              f'{hw}  {wb:.0f}s', flush=True)
    wall = time.time() - t_run
    ok = [v for v in per_ac.values() if v['how'] != 'fail']
    summ = {
        'method': name,
        'arrived': len(ok), 'total': len(per_ac),
        'taxi': sum(v['time'] for v in ok), 'fuel': sum(v['fuel'] for v in ok),
        'cost': sum(v['cost'] for v in ok),
        'conflicts': _conflicts_by_overlap(res_all),
        'n_relax': sum(1 for v in ok if v['relaxed']),
        'how': {h: sum(1 for v in per_ac.values() if v['how'] == h)
                for h in ('greedy', 'bestof', 'postpone', 'relax', 'sample', 'fail')},
        'bo_flagged': env.bo_flagged, 'bo_improved': env.bo_improved,
        'wall': wall, 'wall_per_ac': wall / max(len(per_ac), 1),
        'mask_drop_rate': (env.n_masked / env.n_seen) if env.n_seen else 0.0,
    }
    return summ, per_ac, per_batch


# ============================================================ 配对比较
NOISE = 0.3      # 评估器噪声约 0.3%, 以内不算数


def paired_compare(a2, a3, common, n_batches, n_boot=2000, seed=0):
    """方法三 vs 方法二。整体差 = 同一批飞机的加权成本总和之差(%)。
    CI 按【批】重抽样: 同一批里的飞机共享占用, 彼此不独立, 批才是合理的重抽样单位。"""
    c2 = np.array([a2[i]['cost'] for i in common])
    c3 = np.array([a3[i]['cost'] for i in common])
    bk = np.array([a2[i]['batch'] for i in common])
    tot = (c3.sum() - c2.sum()) / c2.sum() * 100
    s2 = np.array([c2[bk == k].sum() for k in range(n_batches)])
    s3 = np.array([c3[bk == k].sum() for k in range(n_batches)])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ix = rng.integers(0, n_batches, n_batches)
        if s2[ix].sum() > 0:
            boots.append((s3[ix].sum() - s2[ix].sum()) / s2[ix].sum() * 100)
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (tot, tot)
    if hi < 0 and abs(tot) > NOISE:
        verdict = '显著变好(CI 全在 0 以下, 且超过 0.3% 噪声)'
    elif lo > 0 and abs(tot) > NOISE:
        verdict = '显著变差(CI 全在 0 以上, 且超过 0.3% 噪声)'
    else:
        verdict = '不显著(CI 含 0 或在 0.3% 噪声以内)'
    d = c3 - c2
    rel = d / np.maximum(c2, 1e-9) * 100
    # 长尾: 方法二里绕路最多的 10%(路长/最短路)
    det = [(a2[i]['len'] / a2[i]['sp'] if a2[i].get('sp') else 1.0, i) for i in common]
    det.sort(reverse=True)
    tail = [i for _r, i in det[:max(1, len(common) // 10)]]
    t2 = sum(a2[i]['cost'] for i in tail)
    t3 = sum(a3[i]['cost'] for i in tail)
    return {'tot': float(tot), 'ci': [lo, hi], 'verdict': verdict,
            'better': int((d < -1e-6).sum()), 'tie': int((abs(d) <= 1e-6).sum()), 'worse': int((d > 1e-6).sum()),
            'med': float(np.median(rel)), 'best': float(rel.min()), 'worst': float(rel.max()),
            'tail_n': len(tail), 'tail_detour': [det[len(tail) - 1][0], det[0][0]],
            'tail_better': sum(1 for i in tail if a3[i]['cost'] < a2[i]['cost'] - 1e-6),
            'tail_tot': (t3 - t2) / t2 * 100 if t2 else 0.0}


# ============================================================ 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='GAT 路由器 .pth')
    ap.add_argument('--methods', default='2,3', help='2=完整图, 3=STGT掩码; 逗号分隔')
    ap.add_argument('--graph_suffix', default='final',
                    help='用哪个版本的缩减图: final/fixed/enhanced/connected, 空=原始预测')
    ap.add_argument('--preference', default='0.5,0.5')
    ap.add_argument('--strict_cost', action='store_true')
    ap.add_argument('--max_postpone', type=int, default=10)
    ap.add_argument('--max_restart', type=int, default=12)
    ap.add_argument('--n_batches', type=int, default=None, help='只跑前 N 批(本地测试可调小); 不给 = 全部')
    ap.add_argument('--scenario', default='',
                    help='(可选)密度场景 runs/dens_X/scenario.json(density_insert.py 生成); 不给 = 原来那 20 批')
    ap.add_argument('--mask_dir', default='',
                    help='配合 --scenario: 方法一在这个密度下跑出来的缩减图目录(如 runs/m1dens_1.2_mc1)')
    ap.add_argument('--mc', type=int, default=None,
                    help='(可选)每段只取加权成本最低的 mc 个速度剖面(同 NAMOA* 的 multiCosts)。'
                         '默认不给 = 全部 10/20 个(训练时的设置)。会改变结果, 要和默认配对比较')
    ap.add_argument('--best_of', type=int, default=0,
                    help='(可选, 默认 0=关)治长尾: 被标记的飞机在同一出发时刻让策略再随机采样 K 条, 更便宜才换')
    ap.add_argument('--bo_flag', default='all',
                    help="哪些飞机做多采样: all | detour:X(路长/最短路>=X) | lb:X(加权成本/参考实现 理论下限>=X)")
    ap.add_argument('--prefilter', action='store_true',
                    help='(可选, 默认关, 只影响方法三)先按缩减图过滤段再算剖面: 候选和默认逐位相同, 只是不算被掩掉的那些。'
                         '代价是数不出掩码前候选数, 所以 11 维模型自动按 --n_feat masked 处理')
    ap.add_argument('--fast', action='store_true',
                    help='(可选, 默认关)速度剖面计算加缓存, 结果逐位相同(test_fast_edges.py 验证), 只是更快')
    ap.add_argument('--n_feat', default='full', choices=['full', 'masked'],
                    help='(只影响 11 维模型的方法三)候选数特征用掩码前(full, 默认, =真实拥堵)'
                         '还是掩码后(masked, 消融)的数')
    ap.add_argument('--out', default='stgt_rl_results.json')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    pt, pf = [float(x) for x in args.preference.split(',')]
    ST = args.strict_cost
    dev = torch.device('cpu')

    print('=' * 72)
    print('方法二 vs 方法三: 顺序 RL 嵌进 STGT 滚动流程 · 原密度 1.0x')
    print('=' * 72)

    sm = SegmentModel()
    if args.fast:
        sm.enable_fast()
    if args.scenario:
        print(f'  密度场景: {args.scenario}   缩减图目录: {args.mask_dir or "(未给!)"}')
        if '3' in args.methods and not args.mask_dir:
            print('!! 方法三需要 --mask_dir(方法一在这个密度下产出的缩减图)')
            sys.exit(1)
    D = load_setup(sm, args.n_batches, args.graph_suffix, scenario=args.scenario or None, mask_dir=args.mask_dir)
    batches, masks, uncovered = D['batches'], D['masks'], D['uncovered']
    print(f'  .acr 与训练 loader 的起终点/类型/时刻不一致: {D["disagree"]} 架  (应为 0)')
    n_ac = sum(len(b) for b in batches)
    ms = D['missing']
    print(f'  飞机: {n_ac} 架 / {len(batches)} 批' + (f'   (图外/缺数据跳过 {len(ms)} 架: {ms[:5]})' if ms else ''))
    span = max(a['start_time'] for b in batches for a in b)
    print(f'  时间跨度: {span/60:.1f} 分钟')
    if masks is None:
        print('  缩减图: (没读 —— 密度场景下只跑方法二, 不需要)')
    else:
        print(f'  缩减图: 每批 {min(len(m) for m in masks)}~{max(len(m) for m in masks)} 条边 '
              f'(完整图 {sm.G.number_of_edges()} 条), 版本 = _{args.graph_suffix}')
        print(f'  起终点覆盖: {uncovered} 个起/终点在其批次缩减图里一条边都没有'
              + ('  (0 = 连通性保证生效)' if uncovered == 0 else '  <- 这些架方法三一定会放开掩码'))

    # ---- 模型 ----
    if args.prefilter and args.n_feat != 'masked':
        args.n_feat = 'masked'             # 先过滤就数不出掩码前的候选数(见 _candidates_prefiltered)
    ck = torch.load(args.model, map_location=dev, weights_only=False)
    fdim = int(ck.get('cand_feat', N_FEAT))
    featfn = mask_aware_featfn(features_for(fdim), fdim, args.n_feat)
    if fdim >= N_FEAT_PREF:          # 偏好条件化模型: 把本次的权重接到候选特征末尾
        featfn = pref_featfn(featfn, (pt, pf))
        print(f'  偏好条件化模型(候选特征 {fdim} 维): 本次权重 ({pt}, {pf})')
    policy = GATSeqPolicy(emb=ck.get('emb', 32), cand_feat=fdim).to(dev)
    policy.load_state_dict(ck['policy'])
    policy.eval()
    gt = build_graph_tensors(sm, dev)
    env = MaskedSegmentEnv(sm, preference=(pt, pf, 0), multiCosts=args.mc,
                           strict_turn=ST, hold_at_dest=not ST)
    env.prefilter = bool(args.prefilter)
    print(f'  路由器: {args.model}  (特征 {fdim} 维)   成本模型: {"对齐 NAMOA*(strict)" if ST else "历史"}')
    print(f'  每段剖面数: {"全部(medium 10 / heavy 20, 训练时的设置)" if args.mc is None else f"只取加权成本最低的 {args.mc} 个(同 NAMOA* mc={args.mc})"}')
    if fdim >= N_FEAT_EXT:
        print(f'  候选数特征: {"掩码前(真实拥堵)" if args.n_feat == "full" else "掩码后(消融)"}')
    print(f'  偏好: 时间 {pt} / 燃油 {pf}')
    print(f'  速度剖面缓存: {"开(结果逐位相同, 只是更快)" if args.fast else "关"}')
    heur = None
    if args.best_of and args.bo_flag.startswith('lb'):
        from heur import readDict
        heur = readDict('data/heur_hkg.csv')
    args.bo_flag_fn = make_bo_flag(args.bo_flag, sm, (pt, pf), heur) if args.best_of else None
    print(f'  治长尾(多采样): {f"开 K={args.best_of}, 标记规则={args.bo_flag}(同一出发时刻, 不用推迟)" if args.best_of else "关"}')

    # ---- 跑 ----
    out = {'config': vars(args), 'n_aircraft': n_ac, 'uncovered_endpoints': uncovered,
           'methods': {}}
    for m in [x.strip() for x in args.methods.split(',') if x.strip()]:
        name = {'2': '方法二 · 完整图', '3': '方法三 · STGT 掩码'}[m]
        print(f'\n--- {name} ---')
        summ, per_ac, per_batch = run_method(name, sm, env, policy, gt, dev, featfn, fdim,
                                             batches, masks if m == '3' else None, args)
        out['methods'][m] = {'summary': summ, 'aircraft': per_ac, 'batches': per_batch}
        print(f'  到达 {summ["arrived"]}/{summ["total"]}   冲突 {summ["conflicts"]}   '
              f'加权 {summ["cost"]:.0f}   时间 {summ["taxi"]:.0f}s   油 {summ["fuel"]:.0f}kg')
        print(f'  墙钟 {summ["wall"]:.1f}s ({summ["wall_per_ac"]*1000:.0f} ms/架)   '
              f'排法 {summ["how"]}')
        if args.best_of:
            print(f'  治长尾: 标记 {summ["bo_flagged"]} 架做多采样, 其中 {summ["bo_improved"]} 架换到了更便宜的路线')
        if m == '3':
            drop = ('(先过滤模式: 被掩的段根本没算, 不统计)' if args.prefilter
                    else f'{summ["mask_drop_rate"]*100:.1f}%')
            print(f'  放开掩码 {summ["n_relax"]} 架   候选被掩掉 {drop}')

    # ---- 配对比较 ----
    print('\n' + '=' * 72)
    print('配对比较')
    print('=' * 72)
    M = out['methods']
    if not ('2' in M and '3' in M):
        print('  (这次只跑了一个方法, 不做配对; 拿主跑的 JSON 比)')
    else:
        a2, a3 = M['2']['aircraft'], M['3']['aircraft']
        common = [i for i in a2 if i in a3 and a2[i]['how'] != 'fail' and a3[i]['how'] != 'fail']
        if not common:
            print('  两个方法没有共同排进的飞机, 无法配对')
        else:
            pc = paired_compare(a2, a3, common, len(batches))
            out['paired'] = pc
            print(f'  方法三 vs 方法二(同 {len(common)} 架配对; 置信区间按【批】重抽样 2000 次):')
            print(f'    ★ 整体加权成本 {pc["tot"]:+.2f}%  95%CI [{pc["ci"][0]:+.2f}, {pc["ci"][1]:+.2f}]  '
                  f'-> {pc["verdict"]}')
            print(f'    逐架: 变好 {pc["better"]} / 持平 {pc["tie"]} / 变差 {pc["worse"]}   '
                  f'差距中位 {pc["med"]:+.2f}%  最好 {pc["best"]:+.2f}%  最差 {pc["worst"]:+.2f}%')
            if pc['tail_n']:
                print(f'    ★ 长尾检验: 方法二里绕路最多的 {pc["tail_n"]} 架(路长/最短路 最高, '
                      f'{pc["tail_detour"][0]:.2f}~{pc["tail_detour"][1]:.2f} 倍)')
                print(f'      到方法三里 {pc["tail_better"]} 架变便宜, 这几架合计成本 {pc["tail_tot"]:+.2f}%')
                print(f'      (多数变便宜 = 缩减图确实把"策略乱绕"截掉了 —— 这是方法三的核心假设)')
        s2, s3 = M['2']['summary'], M['3']['summary']
        print(f'  速度: 方法二 {s2["wall_per_ac"]*1000:.0f} ms/架  ->  方法三 {s3["wall_per_ac"]*1000:.0f} ms/架')

    # 方法一只能比时间(它当年是只看时间、mc=1 跑的)
    if os.path.exists('all_aircraft_costs_rolling.json') and not args.scenario:   # 那份是 1.0 倍的, 密度场景下不比
        m1 = json.load(open('all_aircraft_costs_rolling.json'))
        for m in M:
            aa = M[m]['aircraft']
            common = [i for i in aa if i in m1 and aa[i]['how'] != 'fail']
            if not common:
                continue
            t_ours = sum(aa[i]['time'] for i in common)
            t_m1 = sum(m1[i]['time'] for i in common)
            print(f'  [仅参考] {M[m]["summary"]["method"]} 的滑行时间 vs 方法一: '
                  f'{(t_ours - t_m1) / t_m1 * 100:+.2f}%  '
                  f'(方法一只优化时间、mc=1; 我们时间燃油各半 —— 目标不同, 不能当结论)')

    json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print(f'\n已存 {args.out}')
    print('\n怎么读:')
    print('  · 冲突必须是 0 —— 不是 0 说明"占用在完整图、掩码在缩减图"这套设计有漏洞')
    print('  · 方法三 vs 方法二 的整体成本 + CI: 负且显著 = 缩减图有帮助; 0.3% 以内不算数')
    print('  · 放开掩码的架数: 多 = 缩减图对 RL 太紧; 这本身是个有价值的发现')
    print('  · 长尾检验(方法二里绕路最多的那 10%): 多数变便宜 = 掩码确实截掉了乱绕(核心假设)')


if __name__ == '__main__':
    main()
