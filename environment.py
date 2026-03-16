"""
environment.py  ——  三维水下仿真环境
负责：障碍物管理、边界约束、碰撞检测、安全距离查询
"""
import numpy as np
from config import (SPACE_X, SPACE_Y, SPACE_Z, OBSTACLES,
                    D_SAFE_OBS, D_TRANS)


class Obstacle:
    """单个球形障碍物"""
    def __init__(self, center: np.ndarray, radius: float):
        self.center = np.array(center, dtype=float)
        self.radius = float(radius)

    def signed_dist(self, point: np.ndarray) -> float:
        """到障碍物表面的有符号距离（负值=在内部）"""
        return np.linalg.norm(point - self.center) - self.radius

    def is_collision(self, point: np.ndarray, margin: float = 0.0) -> bool:
        return self.signed_dist(point) < margin

    def ray_clearance(self, origin: np.ndarray, direction: np.ndarray,
                      max_dist: float) -> float:
        """
        射线检测：从 origin 沿 direction 方向射线与障碍物的最近距离。
        返回 >= 0 的最小间隙（0 表示穿越障碍物）。
        用于 TAAR 的 O(d̂ᵢ) 因子计算。
        """
        d = direction / (np.linalg.norm(direction) + 1e-9)
        oc = origin - self.center
        a = 1.0
        b = 2.0 * np.dot(oc, d)
        c = np.dot(oc, oc) - self.radius ** 2
        discriminant = b ** 2 - 4 * a * c
        if discriminant < 0:
            # 不相交，返回射线到球心的垂直距离
            return max(0.0, np.sqrt(max(0.0, c - b**2 / 4)))
        t1 = (-b - np.sqrt(discriminant)) / 2
        t2 = (-b + np.sqrt(discriminant)) / 2
        # 只关心 max_dist 范围内的交点
        if t2 < 0 or t1 > max_dist:
            return float('inf')
        return 0.0  # 穿越障碍物


class Environment:
    """仿真环境：障碍物集合 + 空间边界"""

    def __init__(self):
        self.obstacles = [Obstacle(o["center"], o["radius"])
                          for o in OBSTACLES]
        self.x_lim = SPACE_X
        self.y_lim = SPACE_Y
        self.z_lim = SPACE_Z

    # ── 边界处理 ──────────────────────────────────────────
    def clip_to_bounds(self, pos: np.ndarray) -> np.ndarray:
        """将位置裁剪到合法空间范围"""
        return np.clip(pos, 
                       [self.x_lim[0], self.y_lim[0], self.z_lim[0]],
                       [self.x_lim[1], self.y_lim[1], self.z_lim[1]])

    def in_bounds(self, pos: np.ndarray) -> bool:
        return (self.x_lim[0] <= pos[0] <= self.x_lim[1] and
                self.y_lim[0] <= pos[1] <= self.y_lim[1] and
                self.z_lim[0] <= pos[2] <= self.z_lim[1])

    # ── 障碍物查询 ────────────────────────────────────────
    def min_obs_dist(self, pos: np.ndarray) -> float:
        """到所有障碍物表面的最小有符号距离"""
        if not self.obstacles:
            return float('inf')
        return min(o.signed_dist(pos) for o in self.obstacles)

    def nearest_obstacle(self, pos: np.ndarray):
        """返回最近障碍物及其有符号距离"""
        if not self.obstacles:
            return None, float('inf')
        dists = [(o, o.signed_dist(pos)) for o in self.obstacles]
        return min(dists, key=lambda x: x[1])

    def is_collision(self, pos: np.ndarray, margin: float = D_SAFE_OBS) -> bool:
        return any(o.is_collision(pos, margin) for o in self.obstacles)

    def obs_repulsion(self, pos: np.ndarray,
                      k_rep: float, rho: float) -> np.ndarray:
        """
        APF 障碍物斥力场：对所有障碍物求和
        F = k_rep * (1/d - 1/rho) * (1/d²) * ∇d    当 d < rho
        """
        force = np.zeros(3)
        for obs in self.obstacles:
            diff = pos - obs.center
            d = np.linalg.norm(diff)
            d_surface = d - obs.radius  # 到表面距离
            if 0 < d_surface < rho:
                direction = diff / (d + 1e-9)
                mag = k_rep * (1.0 / d_surface - 1.0 / rho) / (d_surface ** 2)
                force += mag * direction
        return force

    # ── TAAR 用：连续障碍物因子 O(d̂ᵢ) ─────────────────────
    def obs_openness(self, origin: np.ndarray,
                     direction: np.ndarray, r_c: float) -> float:
        """
        分段线性连续障碍物畅通度因子 O(d̂ᵢ) ∈ [0,1]。
        0 = 方向被障碍物完全阻挡（高威胁），1 = 路径畅通。
        δᵢ = 合围点 (origin + r_c * d̂ᵢ) 到最近障碍物表面距离
        O  = clip(δᵢ / D_TRANS, 0, 1)
        """
        target_pt = origin + r_c * (direction / (np.linalg.norm(direction) + 1e-9))
        delta = self.min_obs_dist(target_pt)
        return float(np.clip(delta / D_TRANS, 0.0, 1.0))

    # ── 用于可视化的数据 ─────────────────────────────────
    def get_obstacle_data(self):
        """返回障碍物数据列表，供可视化使用"""
        return [{"center": o.center, "radius": o.radius}
                for o in self.obstacles]
