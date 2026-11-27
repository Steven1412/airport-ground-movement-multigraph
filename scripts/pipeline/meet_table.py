# -*- coding: utf-8 -*-
r"""
meet_table.py —— (2026-10-21) 组会前补的三张小表(只读: 不改任何已有文件, 不跑任何新实验, 只读 exp2 已有的输出)
    python scripts/pipeline/meet_table.py --cells 2884_0.8,...,3400_1.3
① 迁移表换成最好配置 R+N+O+DP10(组会定的"消融选最好配置, 迁移部分用它"; exp2 表里迁移用的是不加 DP 的 R+N+O)
② 训练代价换成可比口径: 每种方式【总共】训了多少轮 —— 链式方式要算上起点那个从零训的网络
③ 推迟出发: 我们的方法每架是怎么排进去的(greedy/bestof/postpone/sample/...), 推迟了几架、合计几分钟
   (DP 不改路线、顺序和出发时刻, 所以 +DP 和不加 DP 一样)
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp2_table as E2                                # noqa: E402  (导入时经 stgt_rl_eval chdir 到仓库根)

W5 = E2.W5
TG = E2.TG


def part1(P, cells, bms, ws, dp):
    print(f'=== ① 迁移学习, 最好配置 R+N+O+DP{dp} vs 完整图 NAMOA* mc=2, {len(ws)} 个权重'
          f'(负 = 比 NAMOA* 便宜; p = 配对置换检验(总差), 同一方式各权重 Holm 校正) ===')
    refs = {v: E2.ref_of(P, v, cells) for v in ws}
    res, pts, miss = {}, {}, []
    for nm, sch in E2.SCHEMES:
        for v in ws:
            d, _c, _ok, _w, n = E2.gather(E2.tl_path(P, sch, v, dp), cells)
            if n < len(cells):
                miss.append(f'{nm} λ={v / 1000:.1f} 只有 {n}/{len(cells)} 格')
            ref = refs[v]
            res[(sch, v)] = W5.compare(ref, d, v / 1000.0, bms) if (ref and d) else None
            ks = set(ref) & set(d)
            if ks:
                pts.setdefault(sch, []).append((sum(d[k][0] for k in ks), sum(d[k][1] for k in ks)))
    for v in ws:
        if refs[v]:
            pts.setdefault('namoa', []).append((sum(x[0] for x in refs[v].values()), sum(x[1] for x in refs[v].values())))
    adj = {sch: W5.holm({v: res[(sch, v)]['p_perm'] for v in ws if res.get((sch, v))}) for _n, sch in E2.SCHEMES}
    print(f'    {"λ":>4}' + ''.join(f'{nm:>14}' for nm, _ in E2.SCHEMES) + '   (差值%, * = Holm 后 p<0.05)')
    for v in ws:
        line = f'    {v / 1000:>4.1f}'
        for _nm, sch in E2.SCHEMES:
            r = res.get((sch, v))
            cell = f'{r["tot"]:+6.2f}%{"*" if adj[sch].get(v, 1.0) < 0.05 else " "}' if r else '缺'
            line += f'{cell:>14}'
        print(line)
    for nm, sch in E2.SCHEMES:
        sig = [(res[(sch, v)]['tot'], adj[sch][v]) for v in ws if res.get((sch, v))]
        if sig:
            print(f'    {nm}: {len(sig)} 个权重, 平均 {np.mean([t for t, _p in sig]):+.2f}%; Holm 后显著更便宜 '
                  f'{sum(1 for t, p in sig if p < 0.05 and t < 0)} / 显著更贵 {sum(1 for t, p in sig if p < 0.05 and t > 0)}')
    if 'namoa' in pts:
        allp = [p for k in pts for p in pts[k]]
        mx = (max(p[0] for p in allp), max(p[1] for p in allp))
        mn = (min(p[0] for p in allp), min(p[1] for p in allp))
        nz = lambda p: ((p[0] - mn[0]) / max(mx[0] - mn[0], 1e-9), (p[1] - mn[1]) / max(mx[1] - mn[1], 1e-9))   # noqa: E731
        F = {k: [nz(p) for p in v] for k, v in pts.items()}
        print(f'    {len(ws)} 点前沿(各权重的总时间 / 总油, 统一归一化, 参考点 (1.1, 1.1)):')
        print(f'      {"":12}{"超体积":>8}{"C(它, NAMOA*)":>16}{"C(NAMOA*, 它)":>16}{"点数":>6}')
        for nm, sch in [('NAMOA*', 'namoa')] + E2.SCHEMES:
            if sch in F:
                print(f'      {nm:12}{E2.hv2(F[sch], (1.1, 1.1)):>8.3f}{E2.cmetric(F[sch], F["namoa"]):>16.2f}'
                      f'{E2.cmetric(F["namoa"], F[sch]):>16.2f}{len(F[sch]):>6}')
    for m in miss:
        print(f'    [缺] {m}')


def part2(P, ws):
    print('\n=== ② 训练代价(总轮数; 链式方式算上起点那个从零训的网络; 从零训那次没记墙钟时间, 所以统一按轮数比) ===')
    ind = {}
    for v in ws:
        fs = glob.glob(f'runs/{P}fgrt_logs/train_full_{TG(v)}.log')
        if fs:
            ind[v] = sum(1 for line in open(fs[0], encoding='utf-8', errors='replace') if re.search(r'ep\s+\d+/\d+:', line))
    print('    从零训, 每个权重的轮数: ' + '  '.join(f'{v / 1000:.1f}:{ind.get(v, "缺")}' for v in ws))
    tt = {}
    tf = f'runs/{P}exp2_tl/times.tsv'
    if os.path.exists(tf):
        for line in open(tf, encoding='utf-8'):
            p = line.split()
            if len(p) >= 4:
                tt.setdefault(p[0], []).append((p[1], int(p[2]), float(p[3])))
    tot = sum(ind.values())
    i0, i1 = ind.get(0), ind.get(1000)
    if not tot or i0 is None or i1 is None or 'up' not in tt or 'dn' not in tt:
        print(f'    缺数据(从零训日志 {len(ind)}/{len(ws)} 个, 链 {sorted(tt)}), 不出这张表')
        return
    up = sum(x[1] for x in tt['up'])
    dn = sum(x[1] for x in tt['dn'])
    up4 = [x for x in tt['up'] if int(x[0][1:]) <= 400]
    dn5 = [x for x in tt['dn'] if int(x[0][1:]) >= 500]
    bi = i0 + i1 + sum(x[1] for x in up4) + sum(x[1] for x in dn5)
    pct = lambda n: f'{n / tot * 100:.0f}%'                              # noqa: E731
    print(f"    从零训    : {len(ind)} 个网络各自从零训, 共 {tot} 轮 (100%)")
    print(f'    0→1       : 起点 λ=0 从零 {i0} 轮 + 往上迁移 {len(tt["up"])} 步 {up} 轮 = {i0 + up} 轮 ({pct(i0 + up)})')
    print(f'    1→0       : 起点 λ=1 从零 {i1} 轮 + 往下迁移 {len(tt["dn"])} 步 {dn} 轮 = {i1 + dn} 轮 ({pct(i1 + dn)})')
    print(f'    两头往中间: 两个起点 {i0}+{i1} 轮 + 0→0.4 {sum(x[1] for x in up4)} 轮 + 1→0.5 {sum(x[1] for x in dn5)} 轮 = '
          f'{bi} 轮 ({pct(bi)}); 两条链可同时跑')
    print(f'    迁移步实际用时: 0→1 {sum(x[2] for x in tt["up"]) / 3600:.1f} 小时, 1→0 {sum(x[2] for x in tt["dn"]) / 3600:.1f} 小时'
          f'(平均每步 {np.mean([x[2] for x in tt["up"] + tt["dn"]]) / 60:.1f} 分钟)')


def part3(P, cells, ws):
    print('\n=== ③ 推迟出发(我们的方法; DP 不改出发时刻, 所以 +DP 也是这些数) ===')
    import stgt_rl_eval as S
    orig = {}                                   # (b, f, id) -> 原始出发时刻(相对秒; 和 load_setup 同一个解析函数, 再减场景最早)
    for (b, f) in cells:
        sc = json.load(open(E2.T8.scen_path(b, f), encoding='utf-8'))
        ts = {str(a['id']): float(a['start_time']) for bt in sc['batches'] for a in S._scenario_batch(bt)}
        t0 = min(ts.values())
        for i, t in ts.items():
            orig[(b, f, i)] = t - t0
    for v in ws:
        T = TG(v)
        for nm, pat in (('只用路由器 R', f'runs/{P}fgrt_full_ord/R3_{T}_{{b}}_{{f}}.json'),
                        ('R+N+O', f'runs/{P}fgrt_full_ord/R3cNS_{T}_{{b}}_{{f}}.json')):
            how, dly, bad, n = collections.Counter(), [], 0, 0
            for (b, f) in cells:
                p = pat.format(b=b, f=f)
                if not os.path.exists(p):
                    continue
                n += 1
                for i, a in json.load(open(p, encoding='utf-8'))['aircraft'].items():
                    how[a.get('how', '?')] += 1
                    if 'start_used' in a and (b, f, str(i)) in orig:
                        d = float(a['start_used']) - orig[(b, f, str(i))]
                        if a.get('how') in ('greedy', 'bestof') and abs(d) > 1e-3:
                            bad += 1                     # 自检: 一次排进的不该有推迟
                        if d > 1e-3:
                            dly.append(d)
            if not n:
                print(f'    λ={v / 1000:.1f} {nm:12} 缺')
                continue
            hs = '  '.join(f'{h} {how[h]}' for h in ('greedy', 'bestof', 'postpone', 'relax', 'sample', 'fail', '?') if how[h])
            print(f'    λ={v / 1000:.1f} {nm:12} 共 {sum(how.values())} 架: {hs} | 推迟了 {len(dly)} 架, 合计 {sum(dly) / 60:.0f} 分钟, '
                  f'最多 {max(dly, default=0) / 60:.0f} 分钟' + (f'  [自检没过: {bad} 架一次排进却有推迟]' if bad else '')
                  + (f'  [只有 {n}/{len(cells)} 格]' if n < len(cells) else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='')
    ap.add_argument('--cells', required=True)
    ap.add_argument('--ws11', default=','.join(str(v) for v in range(0, 1001, 100)))
    ap.add_argument('--ws3', default='0,500,1000')
    ap.add_argument('--dp', default='10')
    a = ap.parse_args()
    P = a.prefix
    cells = [tuple(c.split('_')) for c in a.cells.split(',')]
    bms = E2.bms_of(cells)
    ws11 = [int(x) for x in a.ws11.split(',')]
    part1(P, cells, bms, ws11, a.dp)
    part2(P, ws11)
    part3(P, cells, [int(x) for x in a.ws3.split(',')])


if __name__ == '__main__':
    main()
