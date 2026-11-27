#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
speed_profiles.py —— 把 参考实现的"多图/speed profile"机制接进 MARL 的核心桥接模块
=================================================================================
这是本方案的创新点所在:不再用运动学(选加速度)算速度, 而是原样复用 参考实现的
speed-profile 数据库(dbase, 由飞机动力学模型预先算好), 每个"段(segment)"提供
solCount(=10) 个预算好的速度剖面, 每个剖面 = 一组 (时间, 油耗) 权衡:
    profile 0  = 最快(时间最短, 油耗最多)
    profile 9  = 最慢(时间最长, 油耗最省)
参考实现的 NAMOA* 是"搜索"这些剖面的最优组合出帕累托前沿; 我们改成让 MARL 的
【学习策略】来选每段用哪个剖面 —— 用学习替代搜索, 但"多图(每段多剖面)"这套机制原样保留。

dbase 文件格式(见 database.py::readDbase):
    每行:  段长 \t v0 \t v1 \t ... \t vN \t
    round(段长) 为 key; 值是长度 10*solCount 的扁平数组:
        时间(obj1):  dbEntry[0 : solCount]
        油耗(obj2):  dbEntry[solCount : 2*solCount]
        排放(obj3):  dbEntry[2*solCount : 3*solCount]
        之后是分段线性速度剖面的参数(a1/d1/d2/... 本模块用不到, 我们只取 时间/油耗)
    profile i 的 (时间, 油耗) = (dbEntry[i], dbEntry[solCount+i])

段类型(跟 参考实现 一致):
    'breakaway' 出发第一段;  'hold' 到达最后一段;  'turn' 转弯(固定代价, 无剖面);  'straight' 其余
"""
import os

# 转弯固定燃油系数(照搬 database.py::calculateEdgeTimes 的 turn 分支)
TURN_FUEL = {'light': 0.0240, 'medium': 0.1010, 'heavy': 0.2280}
V_TURN = 5.14   # 转弯速度 m/s


def read_dbase(filename):
    """照搬 database.py::readDbase: {段长(float): [扁平值...]}。"""
    dbase = {}
    with open(filename, 'r') as f:
        for line in f:
            buf = line.split('\t')
            if not buf or not buf[0].strip():
                continue
            try:
                dbase[float(buf[0])] = [float(b) for b in buf[1:-1]]
            except ValueError:
                continue
    return dbase


class SpeedProfiles:
    """加载各机型(medium/heavy)× 各段类型(straight/breakaway/hold)的速度剖面库,
    对外提供 options(段长, 机型, 段类型) -> [(时间, 油耗), ...] 共 solCount 个剖面(快→慢)。"""

    def __init__(self, dbase_files, data_dir=''):
        """dbase_files: {weight_class: {seg_type: 相对路径}}。"""
        self.db = {}
        self.solCount = {}
        for wc, types in dbase_files.items():
            self.db[wc] = {}
            for seg_type, rel in types.items():
                path = os.path.join(data_dir, rel) if data_dir else rel
                d = read_dbase(path)
                self.db[wc][seg_type] = d
                # 记录该库的 solCount(每段几个剖面); 用任一条目推断
                if d and seg_type not in self.solCount:
                    any_entry = next(iter(d.values()))
                    self.solCount[seg_type] = max(1, len(any_entry) // 10)
        # 全局 solCount(动作空间维度); 各库应一致, 取 straight 的
        self.N = self.solCount.get('straight', 10)
        self._len_cache = {}   # (wc,seg_type) -> 排序后的可用段长列表(最近邻查找用)

    def _nearest_len(self, dbase, key, wc, seg_type):
        """dbase 里没有恰好 round(段长) 时, 取最接近的可用段长。"""
        L = round(key)
        if L in dbase:
            return L
        if float(L) in dbase:
            return float(L)
        ck = (wc, seg_type)
        if ck not in self._len_cache:
            self._len_cache[ck] = sorted(dbase.keys())
        keys = self._len_cache[ck]
        if not keys:
            return None
        return min(keys, key=lambda k: abs(k - key))

    def n_profiles(self):
        return self.N

    def options(self, length, weight_class, seg_type):
        """返回该段的所有速度剖面 [(时间_s, 油耗_kg), ...], 索引 0=最快 → N-1=最慢。
        turn 段固定单剖面; 其余查 dbase。"""
        wc = weight_class if weight_class in self.db else 'medium'
        if seg_type == 'turn':
            t = length / V_TURN
            fuel = t * 2 * TURN_FUEL.get(wc, TURN_FUEL['medium'])
            return [(t, fuel)]
        dbase = self.db.get(wc, {}).get(seg_type)
        if not dbase:
            dbase = self.db[wc].get('straight')   # 兜底
        if not dbase:
            # 极端兜底: 常速估算
            t = max(length / V_TURN, 0.1)
            return [(t, 0.02 * length)]
        key = self._nearest_len(dbase, length, wc, seg_type)
        dbEntry = dbase[key]
        sc = max(1, len(dbEntry) // 10)
        opts = [(dbEntry[i], dbEntry[sc + i]) for i in range(sc)]
        # 保证按时间升序(快→慢); dbase 一般已排好, 稳妥起见再排一次
        opts.sort(key=lambda x: x[0])
        return opts

    def pick(self, length, weight_class, seg_type, profile_idx):
        """按剖面索引取 (时间, 油耗); 索引越界则夹紧。turn 段永远第0个。"""
        opts = self.options(length, weight_class, seg_type)
        idx = min(max(profile_idx, 0), len(opts) - 1)
        return opts[idx]

    def raw_dbentry(self, length, weight_class, seg_type):
        """返回该段长在 dbase 里的原始扁平数组(给 参考实现的 calculateEdgeTimes 直接用)。turn 返回全0。"""
        wc = weight_class if weight_class in self.db else 'medium'
        if seg_type == 'turn':
            return [0.0] * 10        # 对齐 参考实现(mo_astar turn 分支): dbEntry=[0]*10, 不查dbase, 恒速5.14
        dbase = self.db.get(wc, {}).get(seg_type) or self.db[wc].get('straight')
        if not dbase:
            return [0.0] * 20
        key = self._nearest_len(dbase, length, wc, seg_type)
        return dbase[key]

    def speed_options(self, length, weight_class, seg_type):
        """把每个剖面换成 (平均速度 m/s, 燃油率 kg/s) —— MARL 每步用它:
        选剖面 i → 本段以速度 v_i 前进、油耗率 fr_i。索引 0=最快 → N-1=最慢/最省油。"""
        out = []
        for (t, fu) in self.options(length, weight_class, seg_type):
            t = max(t, 1e-6)
            out.append((length / t, fu / t))   # (v, fuel_rate)
        return out

    # ==================== 段版真实曲线(4 相位分段线性)====================
    # 照搬 参考实现 database.calculateEdgeTimes 的速度剖面重构:
    #   相位1 加速 a1(距离 d1) → 相位2 匀速 sp_f(距离 d2)
    #   → 相位3 慢减速 a2(距离 d3) → 相位4 快减速 a3=0.98(距离 d4)
    # 段内任意时刻的"已走距离/瞬时速度"都由此还原(替代按边匀速的简化)。

    def curve_params(self, length, weight_class, seg_type, profile_idx,
                     initial_speed=None, stops_at_end=False):
        """提取某段某剖面的真实 4 相位速度曲线参数(不做匀速简化)。
        seg_type: 'straight'/'breakaway'/'hold'/'turn'。
        initial_speed 缺省: breakaway=0, 其余=V_TURN(5.14)。hold 段 stops_at_end=True。
        返回 dict(含 a1/d1/d2/d3/d4/a2/a3/sp_f/sp_f4/initial_speed/t1..t4/total_time/length)。"""
        import math
        wc = weight_class if weight_class in self.db else 'medium'
        if initial_speed is None:
            initial_speed = 0.0 if seg_type == 'breakaway' else V_TURN
        if seg_type == 'hold':
            stops_at_end = True

        if seg_type == 'turn':
            total = length / V_TURN
            return {'seg_type': 'turn', 'length': length, 'initial_speed': V_TURN,
                    'a1': 0.0, 'd1': 0.0, 'd2': length, 'd3': 0.0, 'd4': 0.0,
                    'a2': 0.0, 'a3': 0.0, 'sp_f': V_TURN, 'sp_f4': V_TURN,
                    't1': 0.0, 't2': total, 't3': 0.0, 't4': 0.0, 'total_time': total}

        dbEntry = self.raw_dbentry(length, wc, seg_type)
        sc = max(1, len(dbEntry) // 10)
        # options() 把剖面按时间升序排过;这里按同样口径取"第 profile_idx 快"的原始索引 i
        order = sorted(range(sc), key=lambda k: dbEntry[k])
        idx = min(max(profile_idx, 0), sc - 1)
        i = order[idx]

        a1 = dbEntry[3 * sc + i]
        d1 = dbEntry[4 * sc + i]
        d2 = dbEntry[5 * sc + i]
        d3 = dbEntry[7 * sc + i]
        a2 = dbEntry[8 * sc + i]
        d4 = length - (d1 + d2 + d3)
        a3 = 0.98
        iv = initial_speed

        # 相位时长(照搬 database.py 的分支,含数值兜底)
        if a1 == 0.0:
            t1 = 0.0
        else:
            t1 = (-2 * iv + math.sqrt(max(0.0, 4 * iv * iv + 8 * a1 * d1))) / (2 * a1)
        sp_f = iv + a1 * t1
        t2 = d2 / sp_f if sp_f > 1e-9 else 0.0
        if a2 == 0.0 and d3 == 0.0:
            t3 = 0.0
        elif a2 == 0.0:
            t3 = d3 / sp_f if sp_f > 1e-9 else 0.0
        else:
            abs1 = 4 * sp_f * sp_f - 8 * a2 * d3
            if abs(abs1) < 0.01:
                abs1 = 0.0
            t3 = (2 * sp_f - math.sqrt(max(0.0, abs1))) / (2 * a2)
        sp_f4 = sp_f - a2 * t3
        if a3 == 0.0 and d4 == 0.0:
            t4 = 0.0
        elif a3 == 0.0:
            ls = iv + a1 * t1 - a2 * t3
            t4 = d4 / ls if ls > 1e-9 else 0.0
        elif stops_at_end:
            t4 = sp_f4 / a3 if a3 > 1e-9 else 0.0
        else:
            abs1 = 4 * sp_f4 * sp_f4 - 8 * a3 * d4
            if abs(abs1) < 0.01:
                abs1 = 0.0
            t4 = (2 * sp_f4 - math.sqrt(max(0.0, abs1))) / (2 * a3)

        return {'seg_type': seg_type, 'length': length, 'initial_speed': iv,
                'a1': a1, 'd1': d1, 'd2': d2, 'd3': d3, 'd4': d4, 'a2': a2, 'a3': a3,
                'sp_f': sp_f, 'sp_f4': sp_f4,
                't1': t1, 't2': t2, 't3': t3, 't4': t4,
                'total_time': t1 + t2 + t3 + t4}

    @staticmethod
    def distance_at_time(cp, tau):
        """段内已过时间 tau(秒) → 沿段已走距离(米)。tau<=0 返回 0;超总时长夹到段长。"""
        L = cp['length']
        if tau <= 0.0:
            return 0.0
        t1, t2, t3, t4 = cp['t1'], cp['t2'], cp['t3'], cp['t4']
        iv, a1, sp_f, a2 = cp['initial_speed'], cp['a1'], cp['sp_f'], cp['a2']
        d1, d2, d3, sp_f4, a3 = cp['d1'], cp['d2'], cp['d3'], cp['sp_f4'], cp['a3']
        if tau <= t1:
            return min(L, iv * tau + 0.5 * a1 * tau * tau)
        tau2 = tau - t1
        if tau2 <= t2:
            return min(L, d1 + sp_f * tau2)
        tau3 = tau2 - t2
        if tau3 <= t3:
            return min(L, d1 + d2 + sp_f * tau3 - 0.5 * a2 * tau3 * tau3)
        tau4 = tau3 - t3
        if tau4 <= t4:
            return min(L, d1 + d2 + d3 + sp_f4 * tau4 - 0.5 * a3 * tau4 * tau4)
        return L

    @staticmethod
    def velocity_at_time(cp, tau):
        """段内已过时间 tau(秒) → 瞬时速度(m/s)。"""
        t1, t2, t3, t4 = cp['t1'], cp['t2'], cp['t3'], cp['t4']
        iv, a1, sp_f, a2, sp_f4, a3 = (cp['initial_speed'], cp['a1'], cp['sp_f'],
                                       cp['a2'], cp['sp_f4'], cp['a3'])
        if tau <= 0.0:
            return iv
        if tau <= t1:
            return iv + a1 * tau
        tau2 = tau - t1
        if tau2 <= t2:
            return sp_f
        tau3 = tau2 - t2
        if tau3 <= t3:
            return max(0.0, sp_f - a2 * tau3)
        tau4 = tau3 - t3
        if tau4 <= t4:
            return max(0.0, sp_f4 - a3 * tau4)
        return max(0.0, sp_f4 - a3 * t4)


# ------------------- 自检 -------------------
if __name__ == '__main__':
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    # 相对项目根目录的 data/ 路径(远程跑时 cwd 在项目根)
    DBASE_FILES = {
        'medium': {'straight': 'data/dbase_pek_medium.txt',
                   'breakaway': 'data/dbase_hkg_breakaway_medium.txt',
                   'hold': 'data/dbase_hkg2_hold_medium.txt'},
        'heavy': {'straight': 'data/dbase_pek_heavy.txt',
                  'breakaway': 'data/dbase_hkg_breakaway_heavy.txt',
                  'hold': 'data/dbase_hkg_hold_heavy.txt'},
    }
    print('=== speed_profiles 自检 ===')
    sp = SpeedProfiles(DBASE_FILES)
    print(f'每段剖面数(动作维度) N = {sp.n_profiles()}')
    for L in (50, 100, 200):
        opts = sp.options(L, 'medium', 'straight')
        print(f'\n直行段 {L}m (medium) 的 {len(opts)} 个速度剖面 (时间s, 油耗kg):')
        for i, (t, fu) in enumerate(opts):
            print(f'  profile {i}: 时间 {t:7.2f}s  油耗 {fu:7.3f}kg  '
                  f'{"← 最快" if i == 0 else ("← 最省油" if i == len(opts)-1 else "")}')
    print('\n转弯段 100m (medium):', sp.options(100, 'medium', 'turn'))
    print('自检完成: profile 0 时间最短/油最多, 末尾 时间最长/油最省 —— 这就是每段的时间-油耗权衡。')

    # ===== 段版真实曲线硬验证 =====
    # 判据 A(精确 dbase key 上): 曲线积分总时长 == dbase 存的 obj1(公式正确性);
    # 判据 B(任意段长): 走完曲线距离 == 段长 且 已走距离随时间单调不减(运动自洽)。
    # 注: 真实段长不落在 dbase key 上时, 曲线按真实长度重算 t4(=参考实现 运行时做法),
    #     与 dbase obj1(在最近 key 长度上的存储值)会有 O(档距) 的正常差异 → 段版取曲线时间为准。
    print('\n=== 真实4相位曲线 硬验证 ===')
    ok_all = True
    for seg_type, iv, stop in [('straight', 5.14, False), ('breakaway', 0.0, False),
                               ('hold', 5.14, True)]:
        keys = sorted(sp.db['medium'][seg_type].keys())
        sample_keys = [keys[len(keys) // 4], keys[len(keys) // 2], keys[3 * len(keys) // 4]]
        # 判据 A: 精确 key 上时间必须匹配
        for L in sample_keys:
            opts = sp.options(L, 'medium', seg_type)
            for pidx in range(len(opts)):
                cp = sp.curve_params(L, 'medium', seg_type, pidx, initial_speed=iv, stops_at_end=stop)
                dt = abs(cp['total_time'] - opts[pidx][0])
                good = dt < max(0.05, 0.005 * opts[pidx][0])
                ok_all = ok_all and good
                if not good:
                    print(f'  [FAIL-A] {seg_type} L={L} p{pidx}: '
                          f't_dbase={opts[pidx][0]:.3f} t_curve={cp["total_time"]:.3f} d{dt:.3f}')
        # 判据 B: 任意段长上距离/单调自洽
        for L in (57, 123, 248):
            for pidx in (0, 4, 9):
                cp = sp.curve_params(L, 'medium', seg_type, pidx, initial_speed=iv, stops_at_end=stop)
                t_cv = cp['total_time']
                s_end = sp.distance_at_time(cp, t_cv)
                mono, prev = True, -1.0
                for k in range(int(t_cv * 4) + 2):
                    s = sp.distance_at_time(cp, k / 4.0)
                    if s < prev - 1e-6:
                        mono = False; break
                    prev = s
                good = abs(s_end - L) < max(0.5, 0.005 * L) and mono
                ok_all = ok_all and good
                if not good:
                    print(f'  [FAIL-B] {seg_type} L={L} p{pidx}: '
                          f's_end={s_end:.2f}/L={L} mono={mono}')
        print(f'  {seg_type:9s}: A(精确key时间) + B(任意长度距离/单调) 抽查完成')
    print('真实曲线硬验证:', 'PASS' if ok_all else 'FAIL --- 索引/公式有误')
