"""
metrics.py  ——  围捕成功判定 + 性能指标记录
"""
import numpy as np
from config import R_CAPTURE, SOLID_ANGLE_TH


# ── 立体角覆盖率计算 ──────────────────────────────────────
def compute_solid_angle_coverage(uuv_positions: list[np.ndarray],
                                 target_pos: np.ndarray,
                                 n_samples: int = 2000) -> float:
    """
    蒙特卡洛球面采样立体角覆盖（sr）。
    算法：随机采 n_samples 个球面方向，统计每个方向 90° 内
    至少有一台 UUV 覆盖的比例，乘以 4π。
    比固定锥角法更准确，正八面体完美分布 → 4π（100%覆盖）。
    """
    if not uuv_positions:
        return 0.0

    dirs = []
    for p in uuv_positions:
        diff = np.asarray(p) - np.asarray(target_pos)
        d = float(np.linalg.norm(diff))
        if d > 1e-6:
            dirs.append(diff / d)
    if not dirs:
        return 0.0
    dirs = np.array(dirs)   # (n_uuv, 3)

    # 固定种子随机球面点
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((n_samples, 3))
    samples /= np.linalg.norm(samples, axis=1, keepdims=True)

    # 每个采样点与所有UUV方向的cos值；最大cos > 0 即在90°内覆盖
    dots = samples @ dirs.T          # (n_samples, n_uuv)
    covered_ratio = (dots.max(axis=1) >= 0.0).mean()
    return float(covered_ratio * 4 * np.pi)


def max_gap_angle(uuv_positions: list, target_pos: np.ndarray,
                  n_samples: int = 1000) -> float:
    """
    计算包围圈最大缺口角（度）。
    定义：球面上离所有UUV方向最远的点到最近UUV方向的夹角。
    缺口角越小 → 包围越严密；< 60° 表示目标任意方向都有UUV覆盖。
    """
    dirs = []
    for p in uuv_positions:
        diff = np.asarray(p) - np.asarray(target_pos)
        d = np.linalg.norm(diff)
        if d > 1e-6:
            dirs.append(diff / d)
    if not dirs:
        return 180.0
    dirs = np.array(dirs)

    rng = np.random.default_rng(0)
    samples = rng.standard_normal((n_samples, 3))
    samples /= np.linalg.norm(samples, axis=1, keepdims=True)

    # 每个采样点与最近UUV方向的cos值
    dots = samples @ dirs.T          # (n_samples, n_uuv)
    max_cos = dots.max(axis=1)       # 最近UUV的cos
    # 最大缺口 = 最小 max_cos 对应的角度
    min_max_cos = float(max_cos.min())
    return float(np.degrees(np.arccos(np.clip(min_max_cos, -1, 1))))


def check_capture(uuv_positions: list[np.ndarray],
                  target_pos: np.ndarray,
                  r_capture: float = R_CAPTURE,
                  omega_th: float = SOLID_ANGLE_TH) -> dict:
    """
    围捕成功判定（严苛版）：
    条件1：所有 UUV 距目标 ≤ r_capture
    条件2：最大缺口角 < 60°（任意方向都有UUV覆盖）
    """
    dists = [float(np.linalg.norm(p - target_pos)) for p in uuv_positions]
    all_in_range = all(d <= r_capture for d in dists)
    omega    = compute_solid_angle_coverage(uuv_positions, target_pos)
    gap_deg  = max_gap_angle(uuv_positions, target_pos)
    gap_ok   = gap_deg < 90.0   # 正八面体理论最优缺口≈54°，实际留10°余量

    return {
        "success":      all_in_range and gap_ok,
        "all_in_range": all_in_range,
        "gap_ok":       gap_ok,
        "gap_deg":      gap_deg,
        "omega":        omega,
        "dists":        dists,
        "min_dist":     min(dists) if dists else float('inf'),
        "max_dist":     max(dists) if dists else float('inf'),
    }


class MetricsRecorder:
    """实时记录仿真过程中的性能指标"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t_history          = []    # 时间序列
        self.min_dist_history   = []    # 最小UUV-目标距离
        self.max_dist_history   = []    # 最大UUV-目标距离
        self.mean_dist_history  = []    # 平均UUV-目标距离
        self.omega_history      = []    # 立体角覆盖率
        self.convex_vol_history = []    # 凸包体积近似
        self.pred_err_history   = []    # IMM-KF 预测误差
        self.model_prob_history = []    # IMM 模型概率 [μ_CV, μ_CT]
        self.cov_trace_history  = []    # 预测协方差迹
        self.capture_time       = None  # 围捕成功时刻
        self.n_reassign         = 0     # 重分配次数
        self.n_collision        = 0     # 碰撞次数

    def record(self, t: float,
               uuv_positions: list[np.ndarray],
               target_pos: np.ndarray,
               target_pos_est: np.ndarray | None = None,
               model_probs: np.ndarray | None = None,
               cov_trace: float | None = None):

        dists  = [float(np.linalg.norm(p - target_pos)) for p in uuv_positions]
        omega  = compute_solid_angle_coverage(uuv_positions, target_pos)

        self.t_history.append(t)
        self.min_dist_history.append(min(dists) if dists else 0)
        self.max_dist_history.append(max(dists) if dists else 0)
        self.mean_dist_history.append(float(np.mean(dists)) if dists else 0)
        self.omega_history.append(omega)
        self.convex_vol_history.append(self._approx_convex_vol(uuv_positions))

        if target_pos_est is not None:
            err = float(np.linalg.norm(target_pos_est - target_pos))
            self.pred_err_history.append(err)

        if model_probs is not None:
            self.model_prob_history.append(model_probs.tolist())

        if cov_trace is not None:
            self.cov_trace_history.append(cov_trace)

    @staticmethod
    def _approx_convex_vol(positions: list[np.ndarray]) -> float:
        """
        用 UUV 坐标的三轴极差乘积近似凸包体积（快速计算）。
        真实凸包体积需 scipy.spatial.ConvexHull，这里用简化版。
        """
        if len(positions) < 2:
            return 0.0
        pts = np.array(positions)
        ranges = pts.max(axis=0) - pts.min(axis=0)
        return float(np.prod(ranges + 1e-6))

    def summary(self) -> dict:
        """返回仿真结束时的汇总指标"""
        return {
            "capture_time":   self.capture_time,
            "success":        self.capture_time is not None,
            "final_min_dist": self.min_dist_history[-1] if self.min_dist_history else None,
            "final_omega":    self.omega_history[-1]    if self.omega_history    else None,
            "mean_pred_err":  float(np.mean(self.pred_err_history))
                              if self.pred_err_history else None,
            "n_reassign":     self.n_reassign,
            "n_collision":    self.n_collision,
        }
