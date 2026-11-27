# -*- coding: utf-8 -*-
r"""
dp_post.py —— (2026-10-03) 部署时的 DP 后处理: 路由器(mc=2 训的, 不动)定路线 -> 在这条路线上用精确 DP 重选"分段 + 速度剖面"(mc=k)
    python scripts/pipeline/dp_post.py --src runs/tl11_ord/m2/R3_ind_w500_ew500_3000_1.json --scenario runs/dsp_1/scenario.json \
        --mc 10 --out runs/dpost/R3_dp10_3000_1.json

输入 = order_search_batch.py 的评估结果(第 3 行 / 3c 行都行): 每架的路线(eids)、实际出发时刻(start_used)、每批的处理顺序(best_orders)。
做法 = 按【同样的批次、同样的批内顺序、同样的出发时刻、同样的路线】逐架重排, 每架只换"在哪些路口结束一段 + 每段用前 k 条剖面里的哪一条",
       由 Teacher2.dp 精确求(按 (时间, 油) Pareto, 与 NAMOA* 同一支配规则; 36 上验证: 同一路线来源下约 93% 逐架 = NAMOA*, 合计从不更贵)。
       时序/等待/成本全用 参考实现的 calculateEdgeTimes; 提交预留用 SegmentEnv.commit(含 ≤60 m 冲突边) -> 后面的飞机看到的是 DP 之后的占用。
       每格从空时间窗开始(同 order_search_batch: load_setup 后 reset_time_windows)。这条路线在新局面下排不进 -> 推迟 60 s 再试(≤10 次), 仍不行记失败。
网络打分只用在"选路线"(由输入给出); DP 不看网络, 直接比实际成本 0.5·时间 + 0.5·油(--pref)。
输出格式同 order_search_batch(aircraft{time,fuel,cost,start_used,eids,segs}), 另记 dp_s(DP 秒) / router_wall(原评估秒)。不改任何已有文件。
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import teacher2_check as TC                            # noqa: E402  (经 stgt_rl_eval 导入时 chdir 到仓库根)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='order_search_batch.py 的评估结果 json')
    ap.add_argument('--scenario', required=True)
    ap.add_argument('--mc', type=int, default=10, help='DP 用的剖面数; 0 = 参考实现 标准(中型 10 / 重型 20)')
    ap.add_argument('--pref', default='0.5,0.5')
    ap.add_argument('--cap', type=int, default=2000)
    ap.add_argument('--n_batches', type=int, default=0)
    ap.add_argument('--fast', action='store_true', help='(可选, 默认关) 用 Teacher2 的快速版(结果应逐架相同, 见 teacher2_check.py)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--record_dp_times', action='store_true',
                    help='(可选, 2026-11-03) 输出里另记逐架 DP 用时 dp_per_aircraft(看每批延迟); 不给 = 原输出')
    ap.add_argument('--fast_ours', action='store_true',
                    help='(可选, 2026-11-03) fast_ours.py 里与策略无关的提速(段枚举缓存等); 结果逐位相同; 不给 = 原行为')
    a = ap.parse_args()
    if a.fast_ours:
        import fast_ours as _FO
        print(f'  ★--fast_ours: {_FO.install_static()}')
    TC.LAM = tuple(float(x) for x in a.pref.split(','))
    TC.CAP = a.cap
    K = a.mc or None
    src = json.load(open(a.src, encoding='utf-8'))
    A = src['aircraft']
    T = TC.Teacher2(a.scenario, a.n_batches or None)
    T.sm.reset_time_windows()                          # 同 order_search_batch: 每格从空时间窗开始
    by_id = {str(ac['id']): ac for ac in T.order}
    D = TC.S.load_setup(TC.SegmentModel(), a.n_batches or None, 'final', scenario=a.scenario, mask_dir='')
    bo = src.get('best_orders') or {}
    order = []
    for k, b in enumerate(D['batches']):
        ids = [str(x) for x in bo.get(str(k), [])] or [str(ac['id']) for ac in sorted(b, key=lambda x: x['start_time'])]
        order += [i for i in ids if i in by_id]
    out, info = {}, {'dp_s': 0.0, 'fail': 0, 'capped': 0, 'postpone': 0, 'noroute': 0, 'rank3': 0, 'segs': 0}
    dp_ac = {}                                         # (可选 --record_dp_times) 逐架 DP 用时
    G = T.sm.G
    for i in order:
        if i not in A or not A[i].get('eids'):
            info['noroute'] += 1                       # 原评估就没排出来的: 跳过(不占位)
            continue
        ac = by_id[i]
        eids = [str(e) for e in A[i]['eids']]
        t0 = float(A[i].get('start_used', ac['start_time']))
        best = None
        s0 = time.time()
        trans = T.route_graph_fast(ac, eids) if a.fast else T.route_graph(ac, eids)
        for ext in range(11):
            if a.fast:
                best, capped = T.dp_fast(ac, trans, eids, t0 + 60.0 * ext, K)
            else:
                best, capped = T.dp(ac, trans, len(eids), t0 + 60.0 * ext, K)
            if best is not None:
                break
        if best is None:
            env = None
        elif a.fast:
            env = T.commit_fast(ac, trans, best[3], t0 + 60.0 * ext, K)
        else:
            env = T.commit(ac, eids, best[3], t0 + 60.0 * ext, K)
        info['dp_s'] += time.time() - s0
        if a.record_dp_times:
            dp_ac[i] = time.time() - s0
        if env is None:
            info['fail'] += 1
            continue
        info['capped'] += int(capped)
        info['postpone'] += ext
        info['rank3'] += sum(1 for x in best[3] if x[2] >= 2)
        info['segs'] += len(best[3])
        segs = [(str(G[u][v]['eid']), float(itv[0]), float(itv[1])) for (u, v, itv) in env.path_reservations if G.has_edge(u, v)]
        out[i] = {'time': float(env.total_time), 'fuel': float(env.total_fuel),
                  'cost': TC.LAM[0] * env.total_time + TC.LAM[1] * env.total_fuel,
                  'start_used': t0 + 60.0 * ext, 'how': 'dp', 'eids': eids, 'segs': segs}
    n = max(len(out), 1)
    old = sum(A[i]['cost'] for i in out)
    new = sum(v['cost'] for v in out.values())
    print(f'{os.path.basename(a.src)} + DP(mc={a.mc or "标准"}): {len(out)}/{len(order)} 架(失败 {info["fail"]}, 原来就缺 {info["noroute"]}), '
          f'额外推迟 {info["postpone"]} 次; 成本 {old:.1f} -> {new:.1f} ({100 * (new / max(old, 1e-9) - 1):+.2f}%); '
          f'用第 3 名以后剖面的段 {100 * info["rank3"] / max(info["segs"], 1):.1f}%; 标签触顶 {info["capped"]} 架; '
          f'DP {1000 * info["dp_s"] / n:.0f} ms/架(原评估 {1000 * float(src.get("wall", 0)) / max(len(A), 1):.0f} ms/架)')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    rw = float(src.get('wall', 0)) * len(out) / max(len(A), 1)     # 原评估耗时按本次处理的架数折算(只跑前几批时不虚高)
    cfg = {k: v for k, v in vars(a).items() if not (k in ('fast_ours', 'record_dp_times') and not v)}   # 开关关着时输出逐字节同原来
    res = {'config': cfg, 'aircraft': out, 'wall': rw + info['dp_s'], 'dp_s': info['dp_s'], 'router_wall': rw, 'info': info}
    if a.record_dp_times:
        res['dp_per_aircraft'] = dp_ac
    json.dump(res, open(a.out, 'w', encoding='utf-8'))


if __name__ == '__main__':
    main()
