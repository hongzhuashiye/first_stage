"""
taar.py  ——  TAAR：三维威胁感知自适应合围点生成
============================================================
算法流程：
  1. Fibonacci 球面均匀采样 N 个候选合围方向
  2. 计算每个方向的三分量威胁度 T_i（稀疏度/障碍物/速度）
  3. 按威胁度降序排列候选点
  4. 计算自适应合围半径 r_i（高威胁 → 压缩半径）
  5. 输出 N_UUV 个合围点坐标
"""
import numpy as np
from config import (
    N_UUV,
    TAAR_ALPHA_S, TAAR_ALPHA_O, TAAR_ALPHA_V,
    TAAR_BETA, TAAR_R_MIN, TAAR_R_BASE,
    TAAR_R_SENSE, SPACE_X, SPACE_Y, SPACE_Z,
    R_CAPTURE, D_SAFE_OBS,
)


# ── Fibonacci 球面均匀采样 ────────────────────────────────
def fibonacci_sphere(n: int) -> np.ndarray:
    """
    生成 n 个在单位球面上均匀分布的方向向量。
    Fibonacci 格点法，比随机采样均匀得多。
    返回形状 (n, 3) 的单位向量数组。
    """
    golden = (1 + np.sqrt(5)) / 2          # 黄金比例
    i  = np.arange(n, dtype=float)
    theta = np.arccos(1 - 2 * (i + 0.5) / n)   # 极角
    phi   = 2 * np.pi * i / golden              # 方位角

    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.column_stack([x, y, z])


# ── 障碍物畅通度因子 O_j ──────────────────────────────────
def _obs_factor(center: np.ndarray, direction: np.ndarray,
                r: float, env) -> float:
    """
    在候选合围点 p = center + r * direction 处
    评估与障碍物的畅通度。
    返回值越接近 1.0 越畅通，越接近 0 越危险。
    """
    p = center + r * direction
    min_clearance = np.inf
    for obs in env.get_obstacle_data():
        oc = obs['center']
        or_ = obs['radius']
        dist = np.linalg.norm(p - oc) - or_
        if dist < min_clearance:
            min_clearance = dist

    # sigmoid 软化：safe_margin = D_SAFE_OBS，过渡距离 D_TRANS
    safe = D_SAFE_OBS + 5.0
    if min_clearance >= safe:
        return 1.0
    elif min_clearance <= 0:
        return 0.0
    else:
        return min_clearance / safe


# ── UUV 稀疏度因子 S_j ────────────────────────────────────
def _sparse_factor(direction: np.ndarray,
                   uuv_pos: list,
                   target_pos: np.ndarray,
                   r: float) -> float:
    """
    方向 j 附近已有多少 UUV？越稀疏（没有 UUV）威胁度越高，
    表示该方向"封锁薄弱"，优先派人去。
    返回值越接近 1.0 表示越稀疏（没有覆盖）。
    """
    p_cand = target_pos + r * direction
    min_dist = np.inf
    for p in uuv_pos:
        d = np.linalg.norm(np.array(p) - p_cand)
        if d < min_dist:
            min_dist = d

    # 归一化：距离 > 2*r 视为完全稀疏
    threshold = 2.0 * r
    return min(min_dist / (threshold + 1e-6), 1.0)


# ── 速度对齐度因子 V_j ────────────────────────────────────
def _velocity_factor(direction: np.ndarray,
                     vel_dir_est: np.ndarray) -> float:
    """
    目标速度方向与候选方向的对齐程度。
    目标正在朝 direction 方向逃跑 → 该方向威胁度高（需要抢先封堵）。
    返回 [0, 1]，越对齐越高。
    """
    v = vel_dir_est / (np.linalg.norm(vel_dir_est) + 1e-6)
    cos_sim = float(np.dot(direction, v))
    return (cos_sim + 1.0) / 2.0   # 映射到 [0, 1]


# ── 自适应合围半径 ────────────────────────────────────────
def _adaptive_radius(threat: float) -> float:
    """
    高威胁方向 → 压缩合围半径（逼近目标）
    低威胁方向 → 保持宽松半径
    r = r_base * exp(-β * T)
    """
    r = TAAR_R_BASE * np.exp(-TAAR_BETA * threat)
    return float(np.clip(r, TAAR_R_MIN, TAAR_R_BASE * 1.5))


# ── 主计算函数 ────────────────────────────────────────────
def compute(pos_est: np.ndarray,
            vel_dir_est: np.ndarray,
            uuv_pos: list,
            env,
            n_cand: int = 120) -> list:
    """
    计算 N_UUV 个自适应合围点。
    加入多样性约束：已选方向 60° 范围内不再选，确保均匀包围。
    """
    # 1. 候选方向（Fibonacci 均匀采样）
    directions = fibonacci_sphere(n_cand)

    # 2. 计算每个候选方向的威胁度 + 自适应半径
    threats = np.zeros(n_cand)
    radii   = np.zeros(n_cand)

    for j, d in enumerate(directions):
        r = TAAR_R_BASE
        s_j = _sparse_factor(d, uuv_pos, pos_est, r)
        o_j = _obs_factor(pos_est, d, r, env)
        v_j = _velocity_factor(d, vel_dir_est)
        T_j = (TAAR_ALPHA_S * s_j
               + TAAR_ALPHA_O * (1.0 - o_j)
               + TAAR_ALPHA_V * v_j)
        threats[j] = T_j
        radii[j]   = _adaptive_radius(T_j)

    # 3. 带多样性约束的贪心选取
    #    规则：已选方向集合中，新候选方向与任意已选方向夹角 > MIN_SEP_DEG
    MIN_SEP_COS = np.cos(np.radians(50))   # 50° 分离约束
    sorted_idx  = np.argsort(threats)[::-1]

    bounds_min = np.array([SPACE_X[0], SPACE_Y[0], SPACE_Z[0]], dtype=float)
    bounds_max = np.array([SPACE_X[1], SPACE_Y[1], SPACE_Z[1]], dtype=float)

    selected_dirs = []
    goals = []

    for idx in sorted_idx:
        if len(goals) >= N_UUV:
            break

        d = directions[idx]

        # ── 多样性约束：与已选方向的余弦相似度不超过阈值
        too_close = False
        for sd in selected_dirs:
            if np.dot(d, sd) > MIN_SEP_COS:
                too_close = True
                break
        if too_close:
            continue

        r = radii[idx]
        p = np.clip(pos_est + r * d, bounds_min, bounds_max)

        # 排除障碍物内候选点
        safe = True
        for obs in env.get_obstacle_data():
            if np.linalg.norm(p - obs['center']) < obs['radius'] + D_SAFE_OBS:
                safe = False
                break

        if safe:
            goals.append(p)
            selected_dirs.append(d)

    # 不够时：放宽约束，用 Fibonacci 直接补足（保证方向均匀）
    if len(goals) < N_UUV:
        fallback_dirs = fibonacci_sphere(N_UUV * 4)
        for d in fallback_dirs:
            if len(goals) >= N_UUV:
                break
            r = _adaptive_radius(0.5)
            p = np.clip(pos_est + r * d, bounds_min, bounds_max)
            goals.append(p)

    return goals[:N_UUV]
