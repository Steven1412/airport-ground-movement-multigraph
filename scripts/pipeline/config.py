#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MARL 滑行调度复现 —— 全局配置
严格照 Yang et al. (Energy 2026) 附录B/C/D 的超参与设定，不做简化。
论文没有给出具体数值的常数(奖励系数等)标注为 TODO_TUNE，需后续对齐/调参。
"""

# ============ 时间/离散化 (正文 + 附录C) ============
T = 2.0                 # 决策/动作更新间隔 (s)  —— 正文 "taxiing action update interval was set to T = 2 s"
CONFLICT_SUBSTEPS = 11  # 附录C: 一个T内轨迹离散成11个点(0.2s分辨率)做冲突检测
CONFLICT_DT = 0.2       # 附录C: 时间分辨率 0.2 s

# ============ 运动学约束 (第3.2/4节) ============
V_MAX = 15.5            # 最大滑行速度 30 knots ≈ 15.5 m/s
V_TURN = 5.14           # 转弯速度 10 knots = 5.14 m/s
ACC_SET = [-0.98, -0.49, 0.0, 0.49, 0.98]   # 5档加速度 a_ss (m/s^2), 公式(6) —— 老的运动学速度模型用
ACC_MAX = 0.98

# ============ 多图 / speed profile (参考实现 dbase) —— 本方案创新点 ============
# True: 动作从"选加速度(5档)"改成"选速度剖面(N_SPEED_PROFILES档)", 段的(时间,油耗)直接查参考实现的
#       dbase速度剖面库 —— 用学习策略替代NAMOA*对速度剖面的搜索, 多图机制原样保留(创新点)。
# False: 退回原论文的运动学加速度模型。
USE_SPEED_PROFILES = True
DBASE_FILES = {
    'medium': {'straight': 'data/dbase_pek_medium.txt',
               'breakaway': 'data/dbase_hkg_breakaway_medium.txt',
               'hold': 'data/dbase_hkg2_hold_medium.txt'},
    'heavy': {'straight': 'data/dbase_pek_heavy.txt',
              'breakaway': 'data/dbase_hkg_breakaway_heavy.txt',
              'hold': 'data/dbase_hkg_hold_heavy.txt'},
}
N_SPEED_PROFILES = 10    # 每段速度剖面数=动作维度(dbase的solCount); 用 speed_profiles.py 自检确认真实值
# 主动等待动作(复刻论文零冲突的关键补齐): 论文靠5档加速度能减速到~5%推力(近乎停车)在交叉口前让行;
# 我们的speed profile最慢档也是真实滑行速度、停不下来 → 两架在70m交叉区无法靠选速度错开。故在10个
# 前进剖面外多给一个"本步原地等待"动作(=论文减速到5%推力的等价物), 让策略能停一步让行来避冲突。
HOLD_ACTION = True
TURN_ANGLE_THRESHOLD_DEG = 150.0            # 两滑行道夹角<150°算转弯(需提前减速), 正文eq(4)附近
TURN_PREP_FACTOR = 5.0 / 6.0                # 公式(9): angle < 5/6·π 时触发提前减速
SAFETY_THRESHOLD_TAU = 2.0                  # 公式(9)里的安全阈值 τ (提前减速的裕度, s) TODO_TUNE

# ============ 冲突处理总开关 ============
# True  = 复刻 Yang 论文: 无硬屏蔽/无冻结, 冲突用 70m 欧氏只计数+奖励软惩罚, 飞机永不冻结→全到达,
#         "零冲突"靠策略学出来(涌现); SP裸奔会撞(计冲突)。—— 当前任务用这个。
# False = 我们的 参考实现 边独占硬屏蔽(可证明零冲突, 但同步下会gridlock)。
PAPER_MODE = True

# ============ 冲突 (忠实 参考实现的资源/边模型, 非 Yang 的欧氏 pairwise) ============
# 规范: 安全机制 = 参考实现(边时间窗口独占 + ≤60m冲突边预留 + 跑道分隔), 学习架构 = Yang(GAT/GCN)。
# 参考实现 生产用 conflicting_threshold=60m: 占一条边时连带预留所有 ≤60m 的邻边(交叉/汇聚)。
CONFLICTING_EDGES_FILE = 'data/hkg_conflicting_edges_post.txt'
# 60.0 = 忠实参考实现(边+≤60m冲突边); -1 = 纯边独占(关掉冲突边, 和单智能体同模型/更公平, 密集流量吞吐更高)。
# 诊断中: 先用 -1 看同步MARL在"纯边独占"下能否放开; 要复现参考实现严格版再改回 60.0。
CONFLICTING_THRESHOLD = -1
SEPARATION_MIN = 70.0            # (Yang欧氏70m, 现已不用作硬约束; 仅留作参考/软信号)

# ============ 坐标缩放 (附录B) ============
COORD_SCALE = 1.0 / 100.0   # 附录B: 所有距离/空间坐标缩放1/100以稳定梯度

# ============ 网络结构 (附录B) ============
# actor: 残差GAT(node_in=3, edge_in=28, out=256, heads=4) -> GCN(256->8) -> Linear(48->48->6)
GAT_NODE_IN = 3
GAT_EDGE_IN = 28        # 每条边7维 × 最近4架飞机 = 28
GAT_OUT = 256
GAT_HEADS = 4
GCN_OUT = 8
ACTOR_LIN_IN = 48
ACTOR_LIN_HID = 48
ACTOR_LIN_OUT = 1 + ((N_SPEED_PROFILES + (1 if HOLD_ACTION else 0)) if USE_SPEED_PROFILES else 5)   # 1个节点分 + N个速度(剖面/加速度/含等待)分
# 中心化critic(CTDE): 训练时给critic额外喂"全局状态特征"(见env.global_state_features), 执行时actor仍只用局部。
# 直击根因: 冲突是大家一起造成的, 单机局部critic分不清"我这步对整体避冲突的功劳"; 全局value给更准基线。
CENTRALIZED_CRITIC = True
GLOBAL_FEAT_DIM = 8    # 全局状态特征维度(交通负载/平均剩余/平均速度/近距对密度/进度等)
CRITIC_LIN_IN = 40     # critic第一层全连接 in (4状态+2×8嵌入+速度onehot31 + 全局8 = 39; 取40留余量, 不足补0)
CRITIC_LIN_HID = 48
CRITIC_LIN_OUT = 6
# 梯度加权多头 value(CaTR 机制, 破"冲突信号被进度淹没→速度头/避让学不动"): critic 出 K 个价值头, 各预测一个
# 奖励分量的回报(分量=[进度, 效率(油+步+到达), 安全(冲突+邻近)]); 每分量价值损失按其【梯度范数】softmax 加权
# (稀疏难学的"安全"梯度大→自动被加权放大); actor 优势=各分量(归一化后)优势之和→各目标平衡, 安全不再被淹没。
GRAD_WEIGHTED_VALUE = False   # 关: 上一版把策略推到极端慢/省油(+22%时间), 对"降成本"是负分; 保留代码可随时开
N_VALUE_HEADS = 3      # 奖励分量数 = 价值头数(≤CRITIC_LIN_OUT); 顺序: [进度, 效率, 安全]
# GAE(广义优势估计, PPO 提升的核心低风险部分): 用 δ_t=r+γV(s')−V(s) 的 (γλ) 指数加权代替蒙特卡洛回报,
# 大幅降低优势方差 → actor 学得更稳、路由/避让更好, 有机会把冲突-成本前沿整体往里压。value 归一化按 MAPPO 口径:
# 存的 V 是归一化尺度, 算 GAE 时用上一轮 running 统计还原到真实尺度, 回报目标再归一化喂 critic。
USE_GAE = True    # PPO 需要 GAE 优势(正经 MAPPO 口径)
GAE_LAMBDA = 0.95
# 正经 PPO(MAPPO 口径, 补上一直缺的"裁剪+多轮更新"): BC 预训练后冻结 GAT/GCN 编码器当特征提取器,
# PPO 多轮裁剪只训练 actor/critic 头部(存每个决策的候选特征多轮复用)。GAE+优势归一化+value裁剪+Huber。
USE_PPO = False         # 多窗口训练关掉: PPO冻结了编码器, 而多窗口要让整个网络(含GAT/GCN编码器)从多样交通里学 → 用A2C训全网络
PPO_EPOCH = 10          # 同一批数据的更新轮数(MAPPO 常用 10-15)
PPO_CLIP = 0.2          # 裁剪比率 ε
PPO_VALUE_CLIP = True   # value 也裁剪(MAPPO 默认)
PPO_HUBER_DELTA = 10.0  # value 用 Huber, δ=10
GAMMA_PPO = 0.99        # PPO 用 γ=0.99(MAPPO 口径; 我们原 A2C 用 0.95)
# HFTR 深度前瞻观测(CaTR 核心): 给每个候选下一节点, 沿"经它朝终点的最短路"前瞻 HFTR_DEPTH 条边, 累计下游
# 拥堵(每条边上的飞机数, 越近权重越大) + 对向来车数 → 让"选路"提前看到并绕开拥堵/迎面路口。改的是网络输入,
# 直击"用绕路(而非减速)减冲突"→ 有机会同时降冲突和时间。=False 关闭。
USE_HFTR = True
HFTR_DEPTH = 6
LEAKY_RELU_SLOPE = 0.01

# 动作选择矩阵维度 (正文): 行=可选下一节点数(<=3), 列=速度档(5) → 论文 [ro, co]，示例最大 3×5=...
# 正文: "s^t_m = 16" 附近提到 padding; 选路动作 N(n_f)-{n_s} (相邻节点去掉来时节点)
MAX_NEXT_NODES = 3     # 每步最多3个候选下一节点(正文示例) — 不足补padding
N_SPEED_ACTIONS = (N_SPEED_PROFILES + (1 if HOLD_ACTION else 0)) if USE_SPEED_PROFILES else 5   # 速度动作维度(剖面数[+等待]或加速度档数)

# ============ 训练 (附录B, Algorithm 1) ============
LR = 5e-5              # Adam (从1e-4降低, 防长训练毁灭性更新导致策略崩溃)
LR_DECAY = 'default'
GAMMA = 0.95
MAX_EPISODE = 100
MAX_EPOCH = 3
BATCH_SIZE = 1
SEED = 42

# ============ 奖励系数 (v4: 配合优势归一化, 相对平衡比绝对量级更重要) ============
# 关键: 训练用了优势归一化, 所以奖励的绝对量级不敏感, 重点是各项的相对平衡:
#   进度(引导到终点/防绕圈) vs 冲突(避冲突, 要够强) vs 燃油/每步(小)。
# 诊断: 贪心策略乱绕(距离2.4×SP)+爬行 → 说明它没学会用sp_dist特征选路。根因是冲突惩罚压过进度、
# 策略精力全耗在避冲突。对策(课程第一步): 让"高效路由"成主导——进度拉大10×、冲突暂降为次要,
# 先逼它像SP一样直着走/跑起来(贪心距离→SP的30107是成功判据), 之后再逐步加回冲突权重去减冲突。
K_PROGRESS = 3.0      # 进度奖励(2.0→3.0): 压紧路由, 把距离从+17%砸向SP(speed profile版)
R_DONE = 50.0         # 到达终点奖励
C_FUEL = 1.0          # 燃油惩罚(每kg)
# 教训: 强F_CONFLICT必崩训练+毁路由(F=25实测整段崩溃/路由弹回). 改走"训练开resolve": 让"避冲突=省时间"
# 从holds的真实时间代价里自然长出来(有界信号、不炸训练). F_CONFLICT只留小值做辅助对称信号。
F_CONFLICT = 100.0    # 冲突惩罚(50→100): 加"等待"动作后训练冲突已降到9-13, 再加大把"等待"顶成关键时刻argmax、
#                       继续压向0。进度是势能式(等待只推迟不损失), 加大只会多停一步让行、不掉到达; 代价=时间略升
CONFLICT_PENALTY_CAP = 100000   # (原想封顶防雪崩, 实测封顶反而removed了"从崩溃恢复"的机制→永久崩. 故设极大=实质不封顶, 恢复v5行为)
STEP_PENALTY = 1.5    # (PPO测试用: 调回1.5, 和A2C撞7-8地板时同配置, 做"同奖励下 PPO vs A2C"的干净对比)
CONFLICT_DELAY_S = 90.0   # 评估用: 每次冲突的致延误秒数(Yang口径~90s), 算"有效时间"公平比(SP的冲突也计延误)
CONFLICT_FUEL_KG = 12.0   # 评估用: 每次冲突致holding的油耗(≈90s×medium holding油率), 算"有效油耗"公平比
# 邻近×速度 平滑惩罚(修速度头退化的核心): 对"该让行者"(附近<140m有更接近终点的他机), 按 (有多近)×(有多快)
# 罚 → 越近越快罚越狠, 且选慢档/等待能直接降低本步惩罚 → 给速度头一个"去掉路由噪声、只关于速度"的干净梯度,
# 逼它学会自适应调速(贴近高优先级他机就减速让行)。无高优先级他机在旁则不罚(可全速)。=0 关闭。
C_PROX = 10.0         # (PPO测试用: 调回10, 和A2C撞地板时同配置)

# 反应式软减速(执行端安全层, 破"速度头学不动自适应"的死局): 让行者(离终点更远者)贴近更高优先级他机时,
# 本步强制减速(70~100m)或等待(<70m), 在交叉点错开时间避冲突。只减速/等待、飞机照走, 不冻结/不回滚/不绕路,
# 优先级(到终点距离)全序→不死锁。这是SOTA(CaTR用action masking)拿低冲突的思路。=False 关闭。
REACTIVE_SLOWDOWN = True
SLOWDOWN_RADIUS = 100.0   # 贴近更高优先级他机 <此距离(m) → 压慢
HOLD_RADIUS = 70.0        # <此距离(m, =SEPARATION_MIN 冲突半径) → 本步等一下让行
# 反应式强制绕路(破"路由头学不会绕"): 让行者若"选中的下一步下游拥堵", 强制改到下游更空的岔路(用HFTR拥堵打分)。
# 直接逼出学习给不了的绕路行为; 只在路口、且替代明显更空时才改, 防抖动。=False 关闭。
REACTIVE_REROUTE = True
REROUTE_CONG_MARGIN = 1.0   # 替代候选的下游拥堵分需比原选低此值以上才改道(防无谓抖动)

# ============ 方向一第二点: 丰富状态(拥堵/避让前瞻特征) ============
# actor候选特征里加"下一条边是否被占 / cand节点周围拥堵度"→ 让策略提前看到要撞、主动绕开, 少触发hold。
# 硬屏蔽已保证零冲突; 这一层是把"避让"从被动hold变成主动路由, 压低hold延误和成本。可关(消融)。
USE_CONGESTION_FEATURES = True

# 死锁缓解(路线1): 一架飞机被 hold/无进度超过 DEADLOCK_K 步 → 判为卡住, 强制重路由绕开被占资源
# (飞机不能倒车, 只能绕行)。破"卡死领头/链式"死锁, 冲全到达。=0 关闭。
DEADLOCK_K = 5

# 窗口式预留(路线2, 保持同步MARL): 路口迎面门控——进走廊前沿路径前瞻 LOOKAHEAD_L 条边,
# 若有对向来车/更高优先级认领反向 → 绕到无对向岔路, 绕不了则路口等。破迎面死锁。=0 关闭。
LOOKAHEAD_L = 8

# ============ 鲁棒性扰动 (公式29, 第6.3节) ============
RF_RANGE = (0.85, 1.15)   # 速度执行误差 ±15%, 评估鲁棒性用; 训练时可关

# ============ 数据文件 (远程项目根目录相对路径) ============
GRAPH_FILE = 'data/HKG_network_post.txt'
ANGLES_FILE = 'data/PEK5_angles.txt'
AIRCRAFT_DATA_FILE = 'HKG_Aircraft_ICAO_Fixed_Time.txt'
SANDY_CSV = 'hkg_sandi_complete_with_icao.csv'
