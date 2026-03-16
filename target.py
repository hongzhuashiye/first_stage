"""
target.py  ——  目标智能体（增强逃跑策略）
============================================================
逃跑策略：混合模式
  80% 概率：主动找缺口——检测包围圈最大缺口方向，向那个方向突围
  20% 概率：随机扰动——避免被完全预判
"""
import numpy as np
from config import (V_MAX_TGT, TGT_STRATEGY, TGT_TURN_STD,
                    DT, SPACE_X, SPACE_Y, SPACE_Z)

GAP_SEARCH_N  = 64    # 缺口检测球面采样数
GAP_PROB      = 0.80  # 找缺口概率


class Target:
    def __init__(self, init_pos=None, rng=None):
        self.rng = rng or np.random.default_rng(42)

        if init_pos is not None:
            self.pos = np.array(init_pos, dtype=float)
        else:
            self.pos = np.array([
                self.rng.uniform(-80, 80),
                self.rng.uniform(-80, 80),
                self.rng.uniform(-100, -20),
            ])

        v_dir = self.rng.standard_normal(3)
        v_dir /= np.linalg.norm(v_dir) + 1e-9
        self.vel      = v_dir * V_MAX_TGT
        self.strategy = TGT_STRATEGY
        self.trajectory = [self.pos.copy()]

    # ── 主更新 ────────────────────────────────────────────
    def step(self, uuv_positions, env):
        if self.strategy == "evade":
            desired_vel = self._evade_gap(uuv_positions)
        elif self.strategy == "straight":
            desired_vel = self.vel
        else:
            desired_vel = self._random_velocity()

        noise = self.rng.standard_normal(3) * TGT_TURN_STD
        desired_vel = desired_vel + noise
        speed = np.linalg.norm(desired_vel)
        if speed > V_MAX_TGT:
            desired_vel = desired_vel / speed * V_MAX_TGT

        self.vel = desired_vel
        new_pos  = self.pos + self.vel * DT
        new_pos, self.vel = self._boundary_bounce(new_pos, self.vel)
        new_pos, self.vel = self._obstacle_avoid(new_pos, self.vel, env)
        self.pos = new_pos
        self.trajectory.append(self.pos.copy())
        return self.pos.copy()

    # ── 纯找缺口逃跑策略 ────────────────────────────────
    def _evade_gap(self, uuv_positions):
        if not uuv_positions:
            return self.vel

        # 始终朝最大缺口方向冲（不随机）
        # 球面均匀采样 GAP_SEARCH_N 个候选逃跑方向
        golden = (1 + np.sqrt(5)) / 2
        best_dir   = None
        best_score = -np.inf

        uuv_dirs = []
        for p in uuv_positions:
            diff = p - self.pos
            d = np.linalg.norm(diff)
            if d > 1e-3:
                uuv_dirs.append(diff / d)

        if not uuv_dirs:
            return self.vel

        uuv_dirs = np.array(uuv_dirs)   # (n, 3)

        for i in range(GAP_SEARCH_N):
            theta = np.arccos(1 - 2 * (i + 0.5) / GAP_SEARCH_N)
            phi   = 2 * np.pi * i / golden
            cand  = np.array([
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta),
            ])
            # 该方向上最近的UUV方向夹角（越大=缺口越大）
            cos_vals  = uuv_dirs @ cand          # (n,)
            min_angle = np.arccos(np.clip(cos_vals.max(), -1, 1))
            # 额外奖励：远离UUV质心
            centroid_dir = uuv_dirs.mean(axis=0)
            centroid_dir /= (np.linalg.norm(centroid_dir) + 1e-9)
            away_score = -float(np.dot(cand, centroid_dir))
            # 综合得分：最大缺口角 + 远离质心
            score = min_angle + 0.3 * away_score
            if score > best_score:
                best_score = score
                best_dir   = cand

        if best_dir is None:
            return self.vel
        return best_dir * V_MAX_TGT

    def _random_velocity(self):
        delta   = self.rng.standard_normal(3) * 0.5
        new_vel = self.vel + delta
        speed   = np.linalg.norm(new_vel)
        if speed > V_MAX_TGT:
            new_vel = new_vel / speed * V_MAX_TGT
        return new_vel

    # ── 边界 & 障碍物 ─────────────────────────────────────
    def _boundary_bounce(self, pos, vel):
        for lo, hi, ax in [(SPACE_X[0],SPACE_X[1],0),
                           (SPACE_Y[0],SPACE_Y[1],1),
                           (SPACE_Z[0],SPACE_Z[1],2)]:
            if pos[ax] < lo: pos[ax]=lo; vel[ax]=abs(vel[ax])
            elif pos[ax] > hi: pos[ax]=hi; vel[ax]=-abs(vel[ax])
        return pos, vel

    def _obstacle_avoid(self, pos, vel, env):
        for obs in env.obstacles:
            diff = pos - obs.center
            dist = np.linalg.norm(diff)
            safe_r = obs.radius + 8.0
            if dist < safe_r and dist > 1e-3:
                push   = (diff / dist) * (safe_r - dist) * 0.5
                pos    = pos + push
                normal = diff / dist
                vel_n  = np.dot(vel, normal)
                if vel_n < 0:
                    vel = vel - 2 * vel_n * normal
        return pos, vel

    @property
    def velocity_direction(self):
        n = np.linalg.norm(self.vel)
        return self.vel / n if n > 1e-6 else np.array([1., 0., 0.])
