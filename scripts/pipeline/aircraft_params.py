#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机型参数 —— 严格照 Yang et al. (Energy 2026) Table 2 + 第5.4节的推力/燃油模型。
两个代表机型: A320(中型/medium) 和 A333(宽体/heavy)。
燃油: 论文按推力级别 η 的燃油流量, 用ICAO在 η=7% 和 η=30% 的值线性插值/外推 (Nikoleris 2011)。
排放: Fuel Flow Method 2 (ICAO), 需要发动机的排放指数 EI(HC/CO/NOx) —— 论文引[41], 具体数值需从
      ICAO Engine Emissions Databank 填入(见下方 EI_* 的 TODO_ICAO)。
"""

# ---- Table 2: 机型规格 ----
AIRCRAFT = {
    'medium': {   # A320
        'name': 'A320',
        'takeoff_weight': 78000.0,     # kg
        'n_engines': 2,
        'rated_output': 111.2e3,       # 单发额定推力 N (2 × 111.2 kN)
        'rolling_resistance': 11.48e3, # N (rolling resistance 11.48 kN)
        'fuel_flow_7': 0.101,          # kg/s @ 7% 推力 (单发? 论文Table2给的是该机型的值)
        'fuel_flow_30': 0.291,         # kg/s @ 30% 推力
        'engine': 'CFM56-5-A1',
    },
    'heavy': {    # A333
        'name': 'A333',
        'takeoff_weight': 230000.0,    # kg
        'n_engines': 2,
        'rated_output': 287.0e3,       # N (2 × 287 kN)
        'rolling_resistance': 33.84e3, # N
        'fuel_flow_7': 0.228,          # kg/s @ 7%
        'fuel_flow_30': 0.724,         # kg/s @ 30%
        'engine': 'CF6-80E1A2',
    },
}

# ---- 第5.4节: 各滑行阶段对应的推力级别 η ----
# acceleration(+0.98)->6% ; slight accel(+0.49)->5.5% ; maintain(0)->5% ;
# decel(-0.98)->5% ; slight decel(-0.49)->5% ; turning->7% ; holding->4%
THRUST_BY_ACC = {
    0.98: 0.06,
    0.49: 0.055,
    0.0: 0.05,
    -0.49: 0.05,
    -0.98: 0.05,
}
THRUST_TURN = 0.07
THRUST_HOLD = 0.04

# ---- 计算加速阶段的推力级别 η (公式6): η = (weight·acc + μ·weight·g)/F_oo ----
MU_ROLLING = 0.015     # 滚动阻力系数 (Chen 2016b, 论文设0.015)
G = 9.81               # m/s^2

# ---- 排放指数 EI (g 排放 / kg 燃油), Fuel Flow Method 2 ----
# TODO_ICAO: 下面是占位符, 需从 ICAO Engine Emissions Databank 按发动机型号在idle/taxi工况填真实值。
# 排放是次要指标(reward主要是time+fuel+conflict), 先占位, 不影响主流程跑通。
EMISSION_INDEX = {
    'medium': {'HC': 0.0, 'CO': 0.0, 'NOx': 0.0},   # TODO_ICAO: CFM56-5-A1 idle EI
    'heavy':  {'HC': 0.0, 'CO': 0.0, 'NOx': 0.0},   # TODO_ICAO: CF6-80E1A2 idle EI
}


def fuel_flow_at_thrust(weight_class, eta):
    """按推力级别 η 线性插值/外推燃油流量 (kg/s)。参照 η=7% 和 η=30% 两点。"""
    p = AIRCRAFT[weight_class]
    ff7, ff30 = p['fuel_flow_7'], p['fuel_flow_30']
    # 线性: ff(η) = ff7 + (ff30-ff7)*(η-0.07)/(0.30-0.07)
    return ff7 + (ff30 - ff7) * (eta - 0.07) / (0.30 - 0.07)


def thrust_for_acceleration(weight_class, acc):
    """加速阶段(acc>0)按公式(6)算推力级别; 其余按 THRUST_BY_ACC 的固定值。
    公式(6): η = (weight·acc + μ·weight·g) / F_oo, F_oo=最大推力(所有发动机)。"""
    if acc in THRUST_BY_ACC:
        return THRUST_BY_ACC[acc]
    p = AIRCRAFT[weight_class]
    F_oo = p['rated_output'] * p['n_engines']
    w = p['takeoff_weight']
    return (w * acc + MU_ROLLING * w * G) / F_oo


def segment_fuel(weight_class, eta, duration):
    """某阶段燃油 = 燃油流量(η) × 该阶段时长 (公式7的单项)。"""
    return fuel_flow_at_thrust(weight_class, eta) * duration


def type_to_weight_class(ac_type_str):
    """把飞机记录里的类型字段映射到 medium/heavy。
    HKG数据里 weight_class 常见为 'medium'/'heavy' 或数字; 这里做稳健映射。"""
    s = str(ac_type_str).strip().lower()
    if s in ('heavy', 'h', '2', 'wide', 'a333', 'a330'):
        return 'heavy'
    return 'medium'
