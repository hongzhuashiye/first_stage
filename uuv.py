"""
uuv.py  ——  单台 UUV 智能体
当前实现：基础 APF 速度合成（引力 + 障碍物斥力 + 邻居斥力）
后续扩展：TAAR 合围点、EABF 封堵势场在此模块集成
"""
import numpy as np
from config import (V_MAX_UUV, K_ATT, K_REP_OBS, K_REP_UUV,
                    RHO_OBS, RHO_UUV, R_SAFE_UUV, DT,
                    SPACE_X, SPACE_Y, SPACE_Z, R_CAPTURE,
                    TAU_INNER, TAU_OUTER, TAAR_R_BASE)


class UUV:
    """单台 UUV 智能体"""

    def __init__(self, uuv_id: int, init_pos: np.ndarray,
                 rng: np.random.Generator = None):
        self.id       = uuv_id
        self.pos      = np.array(init_pos, dtype=float)
        self.vel      = np.zeros(3)
        self.rng      = rng or np.random.default_rng(uuv_id)

        # 分配的合围点（由 TAAR/CQETA 更新，初始为 None）
        self.goal: np.ndarray | None = None

        # 角色：'inner' / 'outer' / 'transition'
        self.role     = 'transition'
        self.phi      = 0.0   # 距离势能值

        # 终态标志：由 simulator 设置，触发直追目标模式
        self.final_phase: bool = False

        # EABF 封堵权重（带低通滤波）
        self.w_block  = 0.0
        self.intercept_pt: np.ndarray | None = None

        # 局部极小值检测
        self._stuck_counter = 0
        self._prev_pos      = self.pos.copy()

        # 通信质量（由 CQETA 更新）
        self.q_self   = 1.0

        # 轨迹记录
        self.trajectory = [self.pos.copy()]

    # ── 主更新函数 ────────────────────────────────────────
    def step(self, target_pos_est: np.ndarray,
             neighbor_positions: list[np.ndarray],
             env,
             intercept_pt: np.ndarray | None = None,
             w_block_raw: float = 0.0,
             alpha_f: float = 0.18) -> np.ndarray:
        """
        计算速度指令并更新位置。
        target_pos_est : 目标预测位置（来自 IMM-KF）
        neighbor_positions : 其他 UUV 的当前位置列表
        env            : Environment 实例
        intercept_pt   : EABF 拦截点（None 表示不启用）
        w_block_raw    : 未滤波封堵权重
        alpha_f        : 低通滤波系数
        """
        # 更新封堵权重（一阶低通滤波）
        self.w_block = (1 - alpha_f) * self.w_block + alpha_f * w_block_raw

        # ── APF 速度 ──────────────────────────────────────
        v_apf = self._apf_velocity(target_pos_est, neighbor_positions, env)

        # ── EABF 封堵速度 ─────────────────────────────────
        v_block = np.zeros(3)
        if (intercept_pt is not None and
                self.role in ('outer', 'transition') and
                self.w_block > 0.01):
            diff = intercept_pt - self.pos
            dist = np.linalg.norm(diff)
            if dist > 1e-3:
                v_block = diff / dist  # 单位向量

        # ── 方向归一化加权合成 ────────────────────────────
        v_apf_n   = self._normalize(v_apf)
        v_block_n = self._normalize(v_block) if np.linalg.norm(v_block) > 1e-3 else v_apf_n

        w = self.w_block if self.role in ('outer', 'transition') else 0.0
        v_blend = (1 - w) * v_apf_n + w * v_block_n
        v_dir   = self._normalize(v_blend)

        # ── 局部极小值检测与脱困 ─────────────────────────
        v_dir = self._stuck_escape(v_dir, target_pos_est)

        # ── 最终速度 ──────────────────────────────────────
        self.vel = V_MAX_UUV * v_dir
        new_pos  = self.pos + self.vel * DT

        # 边界约束
        new_pos = np.clip(new_pos,
                          [SPACE_X[0], SPACE_Y[0], SPACE_Z[0]],
                          [SPACE_X[1], SPACE_Y[1], SPACE_Z[1]])

        self.pos = new_pos
        self.trajectory.append(self.pos.copy())
        return self.pos.copy()

    # ── APF 速度合成 ──────────────────────────────────────
    def _apf_velocity(self, goal: np.ndarray,
                      neighbors: list[np.ndarray],
                      env) -> np.ndarray:
        """
        APF 三分量合成：
        引力（趋向合围点/目标） + 障碍物斥力 + 邻居斥力
        """
        # 引力：三阶段切换
        #   终态（final_phase=True）: 直追目标（正八面体分布已成形，收口）
        #   极近（dist<R_CAPTURE）  : 直追目标
        #   正常阶段               : 趋向合围点 self.goal
        dist_to_tgt = np.linalg.norm(goal - self.pos)
        if self.final_phase or dist_to_tgt < R_CAPTURE or self.goal is None:
            att_target = goal
        else:
            dist_goal_to_tgt = np.linalg.norm(self.goal - goal)
            goal_stale = dist_goal_to_tgt > R_CAPTURE * 3.0
            att_target = goal if goal_stale else self.goal
        diff_att   = att_target - self.pos
        dist_att   = np.linalg.norm(diff_att)
        f_att = K_ATT * diff_att / (dist_att + 1e-6)

        # 障碍物斥力
        f_rep_obs = env.obs_repulsion(self.pos, K_REP_OBS, RHO_OBS)

        # 邻居斥力（防碰撞）
        f_rep_uuv = np.zeros(3)
        for nb_pos in neighbors:
            diff = self.pos - nb_pos
            dist = np.linalg.norm(diff)
            if 0 < dist < RHO_UUV:
                mag = K_REP_UUV * (1.0 / dist - 1.0 / RHO_UUV) / (dist ** 2)
                f_rep_uuv += mag * (diff / dist)

        return f_att + f_rep_obs + f_rep_uuv

    # ── 局部极小值脱困 ────────────────────────────────────
    def _stuck_escape(self, v_dir: np.ndarray,
                      target_pos: np.ndarray) -> np.ndarray:
        """
        检测卡滞（速度长时间为零）并施加随机切向扰动。
        等势面切向运动：在垂直于当前方向的平面内加扰动。
        """
        move_dist = np.linalg.norm(self.pos - self._prev_pos)
        if move_dist < 0.05 * V_MAX_UUV * DT:  # 几乎没动
            self._stuck_counter += 1
        else:
            self._stuck_counter = 0
        self._prev_pos = self.pos.copy()

        if self._stuck_counter > 20:   # 连续 2s 卡住
            # 在切平面内施加随机扰动
            perp = self.rng.standard_normal(3)
            perp -= np.dot(perp, v_dir) * v_dir   # 投影到切平面
            perp_n = self._normalize(perp)
            v_dir  = self._normalize(v_dir + 0.6 * perp_n)
            if self._stuck_counter > 40:
                self._stuck_counter = 0   # 重置计数器

        return v_dir

    # ── 角色更新（由仿真主循环调用）────────────────────────
    def update_role(self, target_pos_est: np.ndarray,
                    r_sense: float = TAAR_R_BASE):
        """
        根据距离势能值 φᵢ 更新角色。
        φᵢ = 1 / (1 + ‖pᵢ - p̂ₜ‖² / R²)
        """
        dist_sq = np.sum((self.pos - target_pos_est) ** 2)
        self.phi = 1.0 / (1.0 + dist_sq / (r_sense ** 2))

        if self.phi > TAU_INNER:
            self.role = 'inner'
        elif self.phi < TAU_OUTER:
            self.role = 'outer'
        else:
            self.role = 'transition'

    # ── 工具函数 ─────────────────────────────────────────
    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else np.array([0., 0., 1.])

    @property
    def dist_to(self):
        def _dist(pos: np.ndarray) -> float:
            return float(np.linalg.norm(self.pos - pos))
        return _dist
