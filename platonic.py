"""
platonic.py  ——  柏拉图立体最优合围点生成（两阶段展开-收紧）
============================================================
三项改进：
  1. 两阶段节奏：Phase1 展开（UUV先散到各方向），Phase2 收紧（同步压缩半径）
  2. 终态检测：所有UUV都在2×R_CAPTURE内时，返回 None 触发终态切换
  3. 方向锁定标记：输出每个合围点的"方向签名"，供CQETA判断是否已锁定
"""
import numpy as np
from config import (
    N_UUV, TAAR_R_BASE, TAAR_R_MIN,
    TAAR_ALPHA_S, TAAR_ALPHA_O, TAAR_ALPHA_V, TAAR_BETA,
    D_SAFE_OBS, SPACE_X, SPACE_Y, SPACE_Z,
    R_CAPTURE, T_MAX,
)
from taar import _obs_factor, _velocity_factor, _sparse_factor

# 正八面体6顶点：固定候选方向集，最小夹角90°（理论最优）
OCTAHEDRON_VERTS = np.array([
    [ 1.,  0.,  0.],
    [-1.,  0.,  0.],
    [ 0.,  1.,  0.],
    [ 0., -1.,  0.],
    [ 0.,  0.,  1.],
    [ 0.,  0., -1.],
], dtype=float)

# 两阶段时间参数
T_SPREAD_RATIO  = 0.30   # Phase1结束时刻 = T_MAX * 0.30
T_TIGHTEN_RATIO = 0.55   # Phase2完成时刻（到达R_CAPTURE）

# 终态切换阈值
FINAL_PHASE_DIST = R_CAPTURE * 2.0   # 所有UUV在此距离内 → 触发终态


def _effective_r_base():
    """速度比自适应合围半径基准：ρ越小→r_base越小。"""
    from config import V_MAX_UUV, V_MAX_TGT
    rho = V_MAX_UUV / (V_MAX_TGT + 1e-6)
    r = R_CAPTURE + (TAAR_R_BASE - R_CAPTURE) * min((rho - 1.0) / 0.67, 1.0)
    return float(max(r, R_CAPTURE + 0.5))


def _slide_on_sphere(p_cand, center, r, env, max_iter=8):
    p = p_cand.copy()
    bmin = np.array([SPACE_X[0], SPACE_Y[0], SPACE_Z[0]])
    bmax = np.array([SPACE_X[1], SPACE_Y[1], SPACE_Z[1]])
    for _ in range(max_iter):
        grad = np.zeros(3); safe = True
        for obs in env.get_obstacle_data():
            oc, or_ = obs['center'], obs['radius']
            diff = p - oc
            if np.linalg.norm(diff) < or_ + D_SAFE_OBS + 2.0:
                safe = False
                grad += diff / (np.linalg.norm(diff) + 1e-9)
        if safe: break
        d_dir = (p - center) / (np.linalg.norm(p - center) + 1e-9)
        g_tan = grad - np.dot(grad, d_dir) * d_dir
        if np.linalg.norm(g_tan) > 1e-6:
            d_new = d_dir + 0.3 * g_tan / np.linalg.norm(g_tan)
            p = center + r * d_new / np.linalg.norm(d_new)
            p = np.clip(p, bmin, bmax)
    return p


def compute_platonic_goals(pos_est, vel_dir_est, uuv_pos, env, sim_t=0.0):
    """
    两阶段合围点生成：
      Phase1 (t < T_SPREAD): r = r_base_eff，让UUV先展开到各方向
      Phase2 (t ≥ T_SPREAD): r 从 r_base_eff 线性收紧到 R_CAPTURE

    返回：
      goals    : list[np.ndarray] 长度6，各UUV合围目标点
      final_phase: bool，是否进入终态（所有UUV已在2R_CAPTURE内）
    """
    assert N_UUV == 6

    r_base = _effective_r_base()
    T_spread  = T_MAX * T_SPREAD_RATIO
    T_tighten = T_MAX * T_TIGHTEN_RATIO

    # 两阶段半径上限
    if sim_t < T_spread:
        r_max = r_base                                         # Phase1：展开
    else:
        ratio  = min((sim_t - T_spread) / (T_tighten - T_spread + 1e-6), 1.0)
        r_max  = r_base - (r_base - R_CAPTURE) * ratio        # Phase2：收紧

    # 终态检测：所有UUV都已进入 2×R_CAPTURE 范围
    dists_to_tgt = [float(np.linalg.norm(np.array(p) - pos_est)) for p in uuv_pos]
    final_phase  = all(d <= FINAL_PHASE_DIST for d in dists_to_tgt)

    bmin = np.array([SPACE_X[0], SPACE_Y[0], SPACE_Z[0]])
    bmax = np.array([SPACE_X[1], SPACE_Y[1], SPACE_Z[1]])
    goals = []

    for d in OCTAHEDRON_VERTS:
        S_k = _sparse_factor(d, uuv_pos, pos_est, r_base)
        O_k = _obs_factor(pos_est, d, r_base, env)
        V_k = _velocity_factor(d, vel_dir_est)
        T_k = TAAR_ALPHA_S*S_k + TAAR_ALPHA_O*(1-O_k) + TAAR_ALPHA_V*V_k

        r_k = r_base * np.exp(-TAAR_BETA * T_k)
        r_k = float(max(TAAR_R_MIN, min(r_k, r_max)))

        p = np.clip(pos_est + r_k * d, bmin, bmax)
        p = _slide_on_sphere(p, pos_est, r_k, env)
        goals.append(p)

    return goals, final_phase


def coverage_quality(goals, target_pos):
    dirs = []
    for g in goals:
        diff = np.asarray(g) - np.asarray(target_pos)
        dn = np.linalg.norm(diff)
        if dn > 1e-6: dirs.append(diff / dn)
    dirs = np.array(dirs)
    min_ang = min(
        np.degrees(np.arccos(float(np.clip(np.dot(dirs[i],dirs[j]),-1,1))))
        for i in range(len(dirs)) for j in range(i+1,len(dirs))
    )
    return {'min_angle_deg': round(min_ang,1),
            'uniformity': round(float(1-np.linalg.norm(dirs.mean(axis=0))),3)}
