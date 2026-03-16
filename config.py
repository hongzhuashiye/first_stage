"""
config.py  ——  全局仿真参数
所有模块从这里读取参数，修改参数只需改这一个文件。
"""
import numpy as np

# ── 时间参数 ──────────────────────────────────────────────
DT          = 0.1          # 仿真步长 (s)
T_MAX       = 120.0        # 最大仿真时长 (s)
T_UPDATE    = 5            # TAAR/CQETA 重计算间隔 (步数)

# ── 空间参数 ──────────────────────────────────────────────
SPACE_X     = (-250, 250)  # x 范围 (m)
SPACE_Y     = (-250, 250)  # y 范围 (m)
SPACE_Z     = (-150,   0)  # z 范围 (m)，0 为水面，负值向下

# ── UUV 参数 ──────────────────────────────────────────────
N_UUV       = 6            # UUV 数量
V_MAX_UUV   = 3.0          # UUV 最大速度 (m/s)
R_CAPTURE   = 15.0         # 捕获半径 rᶜ (m)
R_SAFE_UUV  = 8.0          # UUV 间防碰撞安全距离 (m)
OMEGA_TH    = 3 * np.pi    # 立体角覆盖阈值 (sr)，约75%球面

# ── 目标参数 ──────────────────────────────────────────────
V_MAX_TGT   = 2.5          # 目标最大速度 (m/s)，速度比 ρ ≈ 1.67
TGT_STRATEGY = "evade"     # "straight" | "evade" | "random"
TGT_TURN_STD = 0.3         # 目标转向随机噪声标准差 (rad/s)

# ── 障碍物参数 ──────────────────────────────────────────────
OBSTACLES = [
    {"center": np.array([ 60.0,  40.0, -60.0]), "radius": 20.0},
    {"center": np.array([-80.0, -30.0, -40.0]), "radius": 15.0},
    {"center": np.array([ 20.0, -90.0, -80.0]), "radius": 25.0},
    {"center": np.array([-50.0,  80.0, -30.0]), "radius": 18.0},
]
D_SAFE_OBS  = 5.0          # 障碍物安全缓冲距离 (m)
D_TRANS     = D_SAFE_OBS   # TAAR 障碍物因子过渡距离

# ── 通信参数 ──────────────────────────────────────────────
R_COMM      = 150.0        # 通信半径 (m)
LAMBDA_CH   = 0.008        # 信道衰减系数 λ
LAMBDA_Q    = 0.3          # Q_ij 滑动平均遗忘因子

# ── APF 参数 ──────────────────────────────────────────────
K_ATT       = 1.0          # 引力增益
K_REP_OBS   = 500.0        # 障碍物斥力增益
K_REP_UUV   = 200.0        # UUV 间斥力增益
RHO_OBS     = R_CAPTURE + 10.0   # 障碍物斥力影响半径
RHO_UUV     = R_SAFE_UUV * 2.0  # UUV 斥力影响半径

# ── TAAR 参数 ──────────────────────────────────────────────
TAAR_ALPHA_S  = 0.4        # 威胁度权重：UUV稀疏度
TAAR_ALPHA_O  = 0.3        # 威胁度权重：障碍物畅通度
TAAR_ALPHA_V  = 0.3        # 威胁度权重：速度对齐度
TAAR_BETA     = 0.5        # 半径压缩强度
TAAR_R_MIN    = R_CAPTURE / 3.0   # 合围半径下限
TAAR_R_BASE   = R_CAPTURE * 2.0  # 合围半径基准值
TAAR_R_SENSE  = 100.0      # UUV 有效感知半径 R

# ── EABF 参数 ──────────────────────────────────────────────
EABF_H          = 5        # 预测步数
EABF_R_BASE_EAZ = 20.0     # EAZ 基础半径
EABF_KAPPA      = 2.0      # 预测不确定性扩张系数
EABF_GAMMA      = 1.2      # 封堵势场增益
EABF_W_MAX      = 0.8      # 封堵权重上限
EABF_ALPHA_F    = 0.18     # 一阶低通滤波系数
EABF_COS_TH     = 0.5      # 方向对齐阈值 cos(60°)
EABF_R_NEAR     = R_CAPTURE * 1.2
EABF_R_FAR      = R_COMM * 0.6

# ── 角色判定阈值 ─────────────────────────────────────────
TAU_INNER   = 0.7          # φᵢ > τ_inner → 内圈单元
TAU_OUTER   = 0.3          # φᵢ < τ_outer → 外圈单元

# ── IMM-KF 参数 ──────────────────────────────────────────
IMM_SIGMA_A_CV  = 0.5      # CV 模型过程噪声加速度标准差
IMM_SIGMA_A_CT  = 0.3      # CT 模型过程噪声
IMM_OMEGA       = 0.15     # CT 模型转弯角速度 (rad/s)
IMM_SIGMA_OBS   = 2.0      # 观测噪声标准差 (m)
IMM_MU_INIT     = [0.5, 0.5]   # 初始模型概率
IMM_PI          = [[0.9, 0.1],  # 模型转移概率矩阵
                   [0.1, 0.9]]

# ── 围捕成功判定 ─────────────────────────────────────────
CAPTURE_RADIUS_CHECK = R_CAPTURE   # 所有 UUV 距目标 ≤ 此值
SOLID_ANGLE_TH       = 3 * np.pi   # 立体角覆盖阈值（严苛：75%球面覆盖）

# ── 随机种子 ─────────────────────────────────────────────
RANDOM_SEED = 42
