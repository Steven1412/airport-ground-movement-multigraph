# -*- coding: utf-8 -*-
r"""
table8.py —— 2026-09-25 组会定的 8 算法 × 3 密度表(全部 mc=2, 权重 0.5/0.5), 4 个时段块合并
=================================================================================
    python scripts/pipeline/table8.py            # 读 run_table8.sh 的产物
    python scripts/pipeline/table8.py --prefix smoke_

行(算法):
  1 完整图 NAMOA*                     runs/{P}t8fg_{块}_{密度}/            (rolling_horizon_m1_dens.py --full_graph)
  2 STGT + NAMOA*                     runs/{P}t8m1_{块}_{密度}/            (方法一, 历史已修成真滚动)
  3 模仿学习 · 完整图                  runs/{P}t8ord/R3_{块}_{密度}.json    (order_search_batch.py --full_graph)
  3a/3b/3c 完整图 + 提名器 / + 排序层 / + 两者   R3a/R3b/R3c(09-26 补; 和 5/6/7 一一对应, 只差用不用 STGT)
  4 STGT + 模仿学习(路由器)           runs/{P}t8ord/R4_...                 (--closed_loop, 以下同)
  5 + 提名器                          R5
  6 + 排序层                          R6
  7 + 提名器 + 排序层                 R7
  8 同步 MARL                         runs/{P}t8marl/{块}_{密度}.json      (marl_t8.py; 有了就读, 没有就标"未跑")
  8g 同步贪心(不学习的对照)            runs/{P}t8marl_greedy/...            (marl_t8.py --greedy; MARL 必须赢过它才算学到东西)

口径(和以前一致):
  · 只认【加权成本 0.5×时间 + 0.5×油耗】的配对差 + 95% CI; CI 按【批】bootstrap(同批飞机共享占用, 不独立),
    4 个时段块的批全局重新编号后一起重抽样; 0.3% 以内不算数。
  · 批号取自场景文件(同一个场景, 所有算法的批划分一样; 排序层只改批内顺序, 不改谁在哪批)。
  · 冲突: 所有行同一个定义 —— 同一条边、不同飞机、通过时段真重叠(>1e-6 秒)。每个场景单独数(各块时刻零点不同)。
  · 耗时: "调度 ms/架" 只算排飞机(1/2 行 = NAMOA* 调用; 3~7 行 = 路由器 + 提名/排序, 不含 STGT);
    STGT(预测 + 建缩减图 + 回灌历史)单列。两边口径相同。
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stgt_rl_eval as S                                       # noqa: E402  (导入时 chdir 到仓库根)

BLOCKS = ['2884', '3000', '3200', '3400']          # 09-25: 全在 STGT 测试期(样本 2884~3605), 训练块全在它之前
FACS = ['0.8', '1', '1.3']
ROWS = [('1', '完整图 NAMOA*'), ('2', 'STGT + NAMOA*'), ('3', '模仿学习·完整图'),
        ('3a', '  完整图 + 提名器'), ('3b', '  完整图 + 排序层'), ('3c', '  完整图 + 提名器 + 排序层'),
        ('4', 'STGT + 模仿学习'), ('5', '  + 提名器'), ('6', '  + 排序层'),
        ('7', '  + 提名器 + 排序层'), ('8', '同步 MARL'), ('8g', '  同步贪心(不学习的对照)')]


TAG_ROWS = ('2', '4', '5', '6', '7')               # 09-27 --stgt_tags: 这几行换成按偏好重训的 STGT 各再跑一遍


def tag_rows(tags):
    """--stgt_tags w500,w1000 -> 追加的行: ('2@w500', 'STGT + NAMOA* [w500]') ..."""
    names = dict(ROWS)
    return [(f'{r}@{t}', f'{names[r].rstrip()} [{t}]') for t in tags for r in TAG_ROWS]


def paired(ref, dat):
    """同 main() 里的 cmp: 只在两边都有飞机的批上按批 bootstrap。-> (文字, 结果) 或 ('缺参照', None)。"""
    com = sorted(set(ref) & set(dat))
    if not com:
        return '缺参照', None
    used = sorted({ref[i]['batch'] for i in com})
    remap = {bb: j for j, bb in enumerate(used)}
    ra = {i: dict(ref[i], batch=remap[ref[i]['batch']]) for i in com}
    rb = {i: dict(dat[i], batch=remap[ref[i]['batch']]) for i in com}
    res = S.paired_compare(ra, rb, com, len(used))
    tag = '*' if res['verdict'].startswith('显著') else ' '
    return f'{res["tot"]:+6.2f}% [{res["ci"][0]:+.2f},{res["ci"][1]:+.2f}]{tag}', res


def scen_path(b, f):
    return f'runs/dsp_{f}/scenario.json' if b == '3000' else f'runs/tsp_{b}_{f}/scenario.json'


def batch_of(b, f):
    sc = json.load(open(scen_path(b, f), encoding='utf-8'))
    return {a['id']: k for k, bt in enumerate(sc['batches']) for a in bt}, len(sc['batches'])


def conflicts(intervals):
    """intervals: [(飞机, 边号, 进, 出)] -> 同边不同飞机时段真重叠的对数。"""
    by = {}
    for (ac, e, a, b) in intervals:
        by.setdefault(str(e), []).append((float(a), float(b), ac))
    n = 0
    for lst in by.values():
        lst.sort()
        for i in range(len(lst)):
            a1, b1, ac1 = lst[i]
            for j in range(i + 1, len(lst)):
                a2, b2, ac2 = lst[j]
                if a2 >= b1 - 1e-6:
                    break
                if ac1 != ac2 and min(b1, b2) - max(a1, a2) > 1e-6:
                    n += 1
    return n


def load_row(row, b, f, P):
    """-> ({id: {cost,time,fuel}}, 冲突数, 调度秒, STGT秒, 架数) 或 None(没产物)。
    '2@w500' 这种 = 第 2 行换成按偏好重训的 STGT(run_stgtw.sh 的产物: runs/t8m1_w500_*, runs/t8ord/R4_w500_*)。"""
    stag = ''
    if '@' in row:
        row, stag = row.split('@')
        stag = stag + '_'
    if row in ('1', '2'):
        d = f'runs/{P}{"t8fg" if row == "1" else "t8m1"}_{stag}{b}_{f}'
        if not os.path.exists(f'{d}/summary.json'):
            return None
        sm = json.load(open(f'{d}/summary.json', encoding='utf-8'))
        ac = json.load(open(f'{d}/all_aircraft_costs.json', encoding='utf-8'))
        per = {str(i): {'time': v['time'], 'fuel': v['fuel'], 'cost': 0.5 * v['time'] + 0.5 * v['fuel']}
               for i, v in ac.items()}
        itv = []
        pk = f'{d}/all_batches_paths.pkl'
        if os.path.exists(pk):
            for aid, path in pickle.load(open(pk, 'rb')).items():
                for seg in path:
                    for eid, t in seg[2]['et'].items():
                        itv.append((str(aid), eid, t[0][0], t[0][1]))
        stgt = 0.0 if row == '1' else sm['pipeline_s'] - sm['sched_s']
        return per, (conflicts(itv) if itv else None), sm['sched_s'], stgt, sm['n']
    if row in ('8', '8g'):
        p = f'runs/{P}{"t8marl" if row == "8" else "t8marl_greedy"}/{b}_{f}.json'
        if not os.path.exists(p):
            return None
        d = json.load(open(p, encoding='utf-8'))
        per = {i: v for i, v in d['aircraft'].items() if 'cost' in v}
        itv = [(i, e, a, bb) for i, v in per.items() for (e, a, bb) in v.get('segs', [])]
        return per, conflicts(itv), d['wall'], 0.0, len(d['aircraft'])
    p = f'runs/{P}t8ord/R{row}_{stag}{b}_{f}.json'
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))
    per = {i: v for i, v in d['aircraft'].items() if 'cost' in v}
    itv = [(i, e, a, bb) for i, v in per.items() for (e, a, bb) in v.get('segs', [])]
    return per, conflicts(itv), d['wall'], d.get('stgt_s', 0.0), len(d['aircraft'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='', help='smoke_ = 冒烟产物')
    ap.add_argument('--blocks', default=','.join(BLOCKS))
    ap.add_argument('--facs', default=','.join(FACS))
    ap.add_argument('--stgt_tags', default='',
                    help='(09-27, 可选)如 w500,w1000: 第 2/4~7 行换成按偏好重训的 STGT 的结果另列, '
                         '并和部署 STGT 的同一行配对比。不给 = 原表(输出逐位不变)')
    ap.add_argument('--use_tag', default='',
                    help='(09-27, 可选)如 w500: 出【整张】表, 但第 2/4~7 行(用 STGT 的)换成该 STGT 的结果 = 权重 0.5/0.5 '
                         '配 0.5 偏好 STGT 的真实部署表; 其余行(1/3/3a~3c/8/8g 不用 STGT)不变。存 runs/t8_table_<tag>.json')
    a = ap.parse_args()
    P = a.prefix
    blocks, facs = a.blocks.split(','), a.facs.split(',')
    tags = [t for t in a.stgt_tags.split(',') if t]
    assert not (tags and a.use_tag), '--stgt_tags 和 --use_tag 二选一'
    ROWS_ = ROWS + tag_rows(tags)
    out = {}
    print('=== 8 算法 × 3 密度(mc=2, 0.5/0.5), 4 个时段块合并; 配对差按【批】bootstrap 95% CI ===')
    if a.use_tag:
        print(f'    ★第 2、4~7 行用按偏好重训的 STGT [{a.use_tag}](替换部署 STGT); 其余行不用 STGT, 不变')
    print('    负号 = 比参照便宜。0.3% 以内不算数。冲突 = 同边不同飞机时段真重叠(每个场景单独数后相加)。\n')
    for f in facs:
        data = {r: {} for r, _ in ROWS_}          # 行 -> {全局id: {cost, batch}}
        meta = {r: {'conf': 0, 'conf_ok': True, 'sched': 0.0, 'stgt': 0.0, 'n': 0, 'arr': 0, 'blocks': []}
                for r, _ in ROWS_}
        nb_tot = 0
        for b in blocks:
            if not os.path.exists(scen_path(b, f)):
                continue
            bmap, nb = batch_of(b, f)
            for r, _ in ROWS_:
                x = load_row(f'{r}@{a.use_tag}' if a.use_tag and r in TAG_ROWS else r, b, f, P)
                if x is None:
                    continue
                per, nconf, sched, stgt, n = x
                for i, v in per.items():
                    if i in bmap:
                        data[r][f'{b}:{i}'] = {'cost': float(v['cost']), 'batch': nb_tot + bmap[i],
                                               'len': 1.0, 'sp': 1.0}
                m = meta[r]
                m['conf'] += nconf or 0
                m['conf_ok'] &= nconf is not None
                m['sched'] += sched
                m['stgt'] += stgt
                m['n'] += n
                m['arr'] += len(per)
                m['blocks'].append(b)
            nb_tot += nb
        print(f'--- 密度 {f}x  (场景共 {nb_tot} 批; 配对只用两边都有数据的批) ---')
        print(f'  {"算法":<20}{"到达":>9}{"冲突":>6}  {"对 STGT+NAMOA*":>26}  {"对完整图 NAMOA*":>26}'
              f'{"调度ms/架":>10}{"提速":>7}{"STGT ms/架":>11}')
        ref2, ref1 = data['2'], data['1']
        ms2 = meta['2']['sched'] / meta['2']['n'] * 1000 if meta['2']['n'] else 0
        out[f] = {}
        for r, name in ROWS_:
            m = meta[r]
            if not m['n']:
                print(f'  {r} {name:<18}  未跑')
                continue

            def cmp(ref, _r=r):
                com = sorted(set(ref) & set(data[_r]))
                if not com:
                    return '缺参照', None
                # 只在【两边都有飞机的批】上 bootstrap: 批号重新压成 0..n-1。
                #   (冒烟只跑前 2 批 / 某块超时缺数据时, 不压缩会把空批当成 0 成本抽进来, CI 失真)
                used = sorted({ref[i]['batch'] for i in com})
                remap = {bb: j for j, bb in enumerate(used)}
                ra = {i: dict(ref[i], batch=remap[ref[i]['batch']]) for i in com}
                rb = {i: dict(data[_r][i], batch=remap[ref[i]['batch']]) for i in com}
                res = S.paired_compare(ra, rb, com, len(used))
                tag = '*' if res['verdict'].startswith('显著') else ' '
                return f'{res["tot"]:+6.2f}% [{res["ci"][0]:+.2f},{res["ci"][1]:+.2f}]{tag}', res
            s2, r2 = cmp(ref2) if r != '2' else ('—(参照)', None)
            s1, r1 = cmp(ref1) if r != '1' else ('—(参照)', None)
            ms = m['sched'] / m['n'] * 1000
            sp = f'{ms2 / ms:.1f}x' if ms and ms2 and r != '2' else '—'
            st = f'{m["stgt"] / m["n"] * 1000:.0f}' if m['stgt'] else '—'
            cf = str(m['conf']) if m['conf_ok'] else '?'
            part = '' if len(m['blocks']) == len(blocks) else f'  (只有块 {",".join(m["blocks"])})'
            print(f'  {r} {name:<18}{m["arr"]:>5}/{m["n"]:<4}{cf:>5}  {s2:>26}  {s1:>26}{ms:>10.0f}{sp:>7}{st:>11}{part}')
            out[f][r] = {'name': name, 'arrived': m['arr'], 'n': m['n'], 'conflicts': m['conf'] if m['conf_ok'] else None,
                         'vs_stgt_namoa': r2 and {k: r2[k] for k in ('tot', 'ci', 'verdict')},
                         'vs_full_namoa': r1 and {k: r1[k] for k in ('tot', 'ci', 'verdict')},
                         'sched_ms': ms, 'stgt_ms': m['stgt'] / m['n'] * 1000, 'blocks': m['blocks']}
        print('  (* = 显著: CI 不含 0 且超过 0.3% 噪声)\n')
        for t in tags:                            # 09-27 --stgt_tags: 同一算法, 只换 STGT
            print(f'  -- 换成按偏好重训的 STGT [{t}] vs 部署 STGT(同一算法配对; 负号 = [{t}] 更便宜) --')
            for r in TAG_ROWS:
                rt = f'{r}@{t}'
                if not data[r] or not data[rt]:
                    print(f'  {rt:<8}缺数据')
                    continue
                s_, r_ = paired(data[r], data[rt])
                print(f'  {rt:<8}{dict(ROWS)[r].strip():<16}{s_:>26}')
                out[f][rt + '_vs_deployed'] = r_ and {k: r_[k] for k in ('tot', 'ci', 'verdict')}
            print()
        if len(tags) >= 2:                        # 两个新 STGT 直接配对(如 w500 vs w1000: 同一流水线, 只差偏好)
            t0, t1 = tags[0], tags[1]
            print(f'  -- [{t0}] vs [{t1}](同一算法配对; 负号 = [{t0}] 更便宜) --')
            for r in TAG_ROWS:
                ra, rb = f'{r}@{t1}', f'{r}@{t0}'
                if not data[ra] or not data[rb]:
                    print(f'  {r:<8}缺数据')
                    continue
                s_, r_ = paired(data[ra], data[rb])
                print(f'  {r:<8}{dict(ROWS)[r].strip():<16}{s_:>26}')
                out[f][f'{r}@{t0}_vs_{t1}'] = r_ and {k: r_[k] for k in ('tot', 'ci', 'verdict')}
            print()
    os.makedirs('runs', exist_ok=True)
    _js = f'runs/{P}t8_table{"_" + a.use_tag if a.use_tag else ""}.json'     # --use_tag 另存, 不覆盖原表
    json.dump(out, open(_js, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'已存 {_js}')


if __name__ == '__main__':
    main()
