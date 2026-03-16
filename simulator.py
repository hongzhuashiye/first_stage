"""
simulator.py  ——  主仿真循环
整合：Environment / Target / UUV / IMM-KF / Metrics
后续 TAAR/CQETA/EABF 模块直接插入 step() 中标注的扩展点。
"""
import numpy as np
from config import (DT, T_MAX, N_UUV, RANDOM_SEED,
                    R_CAPTURE, SPACE_X, SPACE_Y, SPACE_Z,
                    IMM_SIGMA_OBS, EABF_ALPHA_F)
from environment import Environment
from target      import Target
from uuv         import UUV
from imm_kf      import IMMKalmanFilter
from metrics     import MetricsRecorder, check_capture
import taar
import cqeta
import platonic
from config import T_UPDATE


def _init_uuv_positions(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """
    同侧扇区初始化：所有 UUV 集中在目标同侧 ±45° 扇区内出发。
    这是最不利的初始条件——UUV 需要主动分散形成包围，
    正是检验合围算法几何分布能力的关键场景。
    """
    positions = []
    # 随机选一个主方向作为部署扇区中心
    center_dir = rng.standard_normal(3)
    center_dir /= np.linalg.norm(center_dir) + 1e-9

    for _ in range(n):
        # 在 ±45° 锥角内随机采样方向
        # 先在 z 轴方向生成，再旋转到 center_dir
        cos_half = np.cos(np.radians(45))
        cos_t = rng.uniform(cos_half, 1.0)
        sin_t = np.sqrt(1 - cos_t**2)
        phi   = rng.uniform(0, 2 * np.pi)
        local = np.array([sin_t*np.cos(phi), sin_t*np.sin(phi), cos_t])

        # 将 local z轴 旋转到 center_dir
        z_ax = np.array([0., 0., 1.])
        axis = np.cross(z_ax, center_dir)
        ax_n = np.linalg.norm(axis)
        if ax_n < 1e-6:
            d = local if np.dot(z_ax, center_dir) > 0 else -local
        else:
            axis /= ax_n
            angle = np.arccos(np.clip(np.dot(z_ax, center_dir), -1, 1))
            K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
            R = np.eye(3) + np.sin(angle)*K + (1-np.cos(angle))*K@K
            d = R @ local

        r = rng.uniform(80, 130)
        p = d * r
        p[2] = np.clip(p[2], SPACE_Z[0]+10, SPACE_Z[1]-5)
        positions.append(p)
    return positions


class Simulator:
    """
    单次仿真运行器。
    config_overrides: dict，可覆盖 config.py 中的参数（用于消融实验）。
    """

    def __init__(self, config_overrides: dict = None, seed: int = RANDOM_SEED):
        self.rng = np.random.default_rng(seed)
        self.cfg = config_overrides or {}

        # ── 构建环境 ──────────────────────────────────────
        self.env = Environment()

        # ── 构建目标 ──────────────────────────────────────
        self.target = Target(rng=self.rng)

        # ── 构建 UUV 群 ───────────────────────────────────
        init_positions = _init_uuv_positions(N_UUV, self.rng)
        self.uuvs = [UUV(i, init_positions[i],
                         rng=np.random.default_rng(seed + i + 1))
                     for i in range(N_UUV)]

        # ── 构建 IMM-KF ───────────────────────────────────
        # 初始观测加噪声
        init_obs = (self.target.pos +
                    self.rng.normal(0, IMM_SIGMA_OBS, 3))
        self.imm = IMMKalmanFilter(init_obs)

        # ── 指标记录器 ────────────────────────────────────
        self.metrics = MetricsRecorder()

        # ── 状态 ──────────────────────────────────────────
        self.t          = 0.0
        self.step_n     = 0
        self.step_count = 0
        self.done       = False
        cqeta.reset()
        self.result = None

        # 数据快照（供可视化使用）
        self.snapshots: list[dict] = []

    # ── 主运行函数 ────────────────────────────────────────
    def run(self, record_every: int = 5,
            max_steps: int = None) -> dict:
        """
        运行完整仿真，返回汇总结果。
        record_every: 每隔多少步记录一次快照（供动画使用）
        """
        max_steps = max_steps or int(T_MAX / DT)

        for _ in range(max_steps):
            self.step()
            if _ % record_every == 0:
                self._record_snapshot()
            if self.done:
                break

        self.result = self.metrics.summary()
        return self.result

    # ── 单步更新 ─────────────────────────────────────────
    def step(self):
        if self.done:
            return

        uuv_pos = [u.pos for u in self.uuvs]
        self.step_count += 1

        # ── 1. 目标运动 ───────────────────────────────────
        self.target.step(uuv_pos, self.env)

        # ── 2. IMM-KF 更新 ────────────────────────────────
        obs = (self.target.pos +
               self.rng.normal(0, IMM_SIGMA_OBS, 3))
        self.imm.step(obs)

        pos_est  = self.imm.pos_est        # 预测位置
        vel_est  = self.imm.vel_dir_est    # 预测速度方向
        q_pred   = self.imm.q_pred         # 预测置信度
        pred_seq = self.imm.predict_ahead() # 多步预测轨迹

        # ── 3. 角色更新 ───────────────────────────────────
        for u in self.uuvs:
            u.update_role(pos_est)

        # ── 扩展点 A：柏拉图立体最优合围点生成（两阶段展开-收紧）─
        if self.step_count % T_UPDATE == 0:
            platonic_goals, final_phase = platonic.compute_platonic_goals(
                pos_est     = pos_est,
                vel_dir_est = vel_est,
                uuv_pos     = uuv_pos,
                env         = self.env,
                sim_t       = self.t,
            )

            # ── 扩展点 B：CQETA 任务分配（含方向锁定）──────
            assigned_goals, q_comm = cqeta.assign(
                goals      = platonic_goals,
                uuv_pos    = uuv_pos,
                env        = self.env,
                target_pos = pos_est,          # 用于锁定判断
            )

            # 写入各 UUV：合围点 + 终态标志
            for u, g, q in zip(self.uuvs, assigned_goals, q_comm):
                u.goal        = g
                u.q_self      = float(q)
                u.final_phase = final_phase    # 触发终态直追

        # ── 扩展点 C：EABF 封堵权重 ──────────────────────
        # intercept_pts, w_raws = eabf.compute(pred_seq, uuv_pos, q_pred)
        intercept_pts = [None] * N_UUV
        w_raws        = [0.0]  * N_UUV

        # ── 4. UUV 运动更新 ───────────────────────────────
        other_pos = [[u2.pos for u2 in self.uuvs if u2.id != u.id]
                     for u in self.uuvs]
        for i, u in enumerate(self.uuvs):
            u.step(
                target_pos_est  = pos_est,
                neighbor_positions = other_pos[i],
                env             = self.env,
                intercept_pt    = intercept_pts[i],
                w_block_raw     = w_raws[i],
                alpha_f         = EABF_ALPHA_F,
            )

        # ── 5. 碰撞检测 ───────────────────────────────────
        for u in self.uuvs:
            if self.env.is_collision(u.pos, margin=0):
                self.metrics.n_collision += 1

        # ── 6. 围捕判定 ───────────────────────────────────
        uuv_pos_new = [u.pos for u in self.uuvs]
        capture = check_capture(uuv_pos_new, self.target.pos)

        # ── 7. 指标记录 ───────────────────────────────────
        self.metrics.record(
            t               = self.t,
            uuv_positions   = uuv_pos_new,
            target_pos      = self.target.pos,
            target_pos_est  = pos_est,
            model_probs     = self.imm.model_probs,
            cov_trace       = self.imm.cov_trace,
        )

        if capture["success"] and self.metrics.capture_time is None:
            self.metrics.capture_time = self.t
            self.done = True

        self.t      += DT
        self.step_n += 1

        if self.t >= T_MAX:
            self.done = True

    # ── 快照记录（供可视化） ──────────────────────────────
    def _record_snapshot(self):
        self.snapshots.append({
            "t":          self.t,
            "uuv_pos":    [u.pos.copy() for u in self.uuvs],
            "uuv_roles":  [u.role for u in self.uuvs],
            "target_pos": self.target.pos.copy(),
            "pos_est":    self.imm.pos_est.copy(),
            "pred_seq":   self.imm.predict_ahead(),
            "model_probs":self.imm.model_probs.copy(),
        })

    # ── 状态访问 ─────────────────────────────────────────
    @property
    def uuv_positions(self) -> list[np.ndarray]:
        return [u.pos.copy() for u in self.uuvs]

    @property
    def target_pos(self) -> np.ndarray:
        return self.target.pos.copy()
