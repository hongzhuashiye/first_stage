"""
imm_kf.py  ——  交互多模型卡尔曼滤波器（IMM-KF）
模型1：CV（匀速直线）
模型2：CT（协调转弯）

状态向量：x = [px, py, pz, vx, vy, vz]ᵀ   (6维)
观测向量：z = [px, py, pz]ᵀ               (3维)
"""
import numpy as np
from config import (DT, IMM_SIGMA_A_CV, IMM_SIGMA_A_CT,
                    IMM_OMEGA, IMM_SIGMA_OBS,
                    IMM_MU_INIT, IMM_PI, EABF_H)


# ── 模型矩阵构建 ──────────────────────────────────────────
def _F_cv(dt: float) -> np.ndarray:
    """CV 模型状态转移矩阵"""
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    return F


def _Q_cv(dt: float, sigma_a: float) -> np.ndarray:
    """CV 模型过程噪声协方差"""
    q = sigma_a ** 2
    dt2 = dt ** 2 / 2
    dt3 = dt ** 3 / 3
    dt4 = dt ** 4 / 4
    Q = np.zeros((6, 6))
    for i in range(3):
        Q[i,   i  ] = dt4 * q
        Q[i,   i+3] = dt3 * q
        Q[i+3, i  ] = dt3 * q
        Q[i+3, i+3] = dt2 * 2 * q
    return Q


def _F_ct(dt: float, omega: float) -> np.ndarray:
    """CT 模型状态转移矩阵（转弯运动）"""
    if abs(omega) < 1e-6:
        return _F_cv(dt)
    sin_wt = np.sin(omega * dt)
    cos_wt = np.cos(omega * dt)
    F = np.eye(6)
    F[0, 3] =  sin_wt / omega
    F[0, 4] = -(1 - cos_wt) / omega
    F[1, 3] =  (1 - cos_wt) / omega
    F[1, 4] =  sin_wt / omega
    F[2, 5] =  dt               # z 方向匀速
    F[3, 3] =  cos_wt
    F[3, 4] = -sin_wt
    F[4, 3] =  sin_wt
    F[4, 4] =  cos_wt
    return F


def _Q_ct(dt: float, sigma_a: float) -> np.ndarray:
    """CT 模型过程噪声（简化为各向同性加速度噪声）"""
    return _Q_cv(dt, sigma_a)


# ── 观测矩阵（3×6，只观测位置）───────────────────────────
H = np.zeros((3, 6))
H[0, 0] = H[1, 1] = H[2, 2] = 1.0


class KalmanFilter:
    """单个卡尔曼滤波器（供 IMM 使用）"""

    def __init__(self, F, Q, R):
        self.F = F.copy()
        self.Q = Q.copy()
        self.H = H.copy()
        self.R = R.copy()
        self.x = np.zeros(6)      # 状态均值
        self.P = np.eye(6) * 100  # 状态协方差

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray):
        """z: 3维位置观测"""
        S  = self.H @ self.P @ self.H.T + self.R
        K  = self.P @ self.H.T @ np.linalg.inv(S)
        innov = z - self.H @ self.x
        self.x = self.x + K @ innov
        I_KH   = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        # 返回似然（用于模型概率更新）
        log_likelihood = -0.5 * (innov @ np.linalg.inv(S) @ innov
                                 + np.log(np.linalg.det(S) + 1e-12)
                                 + 3 * np.log(2 * np.pi))
        return float(np.exp(log_likelihood))

    def copy_state(self, x, P):
        self.x = x.copy()
        self.P = P.copy()


class IMMKalmanFilter:
    """
    交互多模型卡尔曼滤波器
    两个模型：CV（匀速）和 CT（协调转弯）
    """

    def __init__(self, init_pos: np.ndarray,
                 dt: float = DT,
                 sigma_a_cv: float = IMM_SIGMA_A_CV,
                 sigma_a_ct: float = IMM_SIGMA_A_CT,
                 omega: float = IMM_OMEGA,
                 sigma_obs: float = IMM_SIGMA_OBS):

        self.dt = dt
        self.n_models = 2

        # 观测噪声协方差
        R = np.eye(3) * sigma_obs ** 2

        # 构建两个模型的卡尔曼滤波器
        F_cv = _F_cv(dt)
        Q_cv = _Q_cv(dt, sigma_a_cv)
        F_ct = _F_ct(dt, omega)
        Q_ct = _Q_ct(dt, sigma_a_ct)

        self.filters = [
            KalmanFilter(F_cv, Q_cv, R),
            KalmanFilter(F_ct, Q_ct, R),
        ]

        # 初始化状态：位置设为初始观测，速度为0
        x0 = np.zeros(6)
        x0[:3] = init_pos.copy()
        P0 = np.eye(6) * 50
        P0[3:, 3:] *= 4  # 速度初始不确定性更大
        for f in self.filters:
            f.copy_state(x0, P0)

        # 模型概率
        self.mu = np.array(IMM_MU_INIT, dtype=float)
        self.mu /= self.mu.sum()

        # 模型转移概率矩阵
        self.Pi = np.array(IMM_PI, dtype=float)

        # 输出存储
        self.x_est  = x0.copy()       # 融合状态估计
        self.P_est  = P0.copy()       # 融合协方差
        self.q_pred = 1.0             # 预测置信度（最高模型概率）

        # 历史记录
        self.history_pos = [init_pos.copy()]
        self.history_cov = [np.trace(P0)]

    # ── IMM 主步骤 ────────────────────────────────────────
    def step(self, z: np.ndarray | None):
        """
        执行一步 IMM：交互→预测→更新→融合
        z: 3维位置观测，None 表示通信中断（纯预测步）
        """
        # Step 1: 交互（混合初始状态）
        x_mix, P_mix = self._interaction()

        # 将混合状态写入各滤波器
        for i, f in enumerate(self.filters):
            f.copy_state(x_mix[i], P_mix[i])

        # Step 2: 各模型独立预测
        for f in self.filters:
            f.predict()

        # Step 3: 更新（有观测时）
        likelihoods = np.ones(self.n_models)
        if z is not None:
            for i, f in enumerate(self.filters):
                likelihoods[i] = f.update(z)

        # Step 4: 更新模型概率
        c_bar = self.Pi.T @ self.mu             # 预测模型概率
        L_weighted = likelihoods * c_bar
        L_sum = L_weighted.sum()
        if L_sum > 1e-12:
            self.mu = L_weighted / L_sum
        else:
            self.mu = c_bar / c_bar.sum()

        # Step 5: 融合输出
        self.x_est = sum(self.mu[i] * self.filters[i].x
                         for i in range(self.n_models))
        self.P_est = np.zeros((6, 6))
        for i, f in enumerate(self.filters):
            diff = f.x - self.x_est
            self.P_est += self.mu[i] * (f.P + np.outer(diff, diff))

        self.q_pred = float(np.max(self.mu))

        # 记录
        self.history_pos.append(self.x_est[:3].copy())
        self.history_cov.append(float(np.trace(self.P_est)))

        return self.x_est.copy(), self.P_est.copy()

    def _interaction(self):
        """计算混合初始状态"""
        # 预测模型概率 μ_j|i = π_ij * μ_i / c̄_j
        c_bar = self.Pi.T @ self.mu
        mu_mix = np.zeros((self.n_models, self.n_models))
        for i in range(self.n_models):
            for j in range(self.n_models):
                if c_bar[j] > 1e-12:
                    mu_mix[i, j] = self.Pi[i, j] * self.mu[i] / c_bar[j]

        x_mix = []
        P_mix = []
        for j in range(self.n_models):
            x_j = sum(mu_mix[i, j] * self.filters[i].x
                      for i in range(self.n_models))
            P_j = np.zeros((6, 6))
            for i in range(self.n_models):
                diff = self.filters[i].x - x_j
                P_j += mu_mix[i, j] * (self.filters[i].P + np.outer(diff, diff))
            x_mix.append(x_j)
            P_mix.append(P_j)

        return x_mix, P_mix

    # ── 多步前向预测 ─────────────────────────────────────
    def predict_ahead(self, h: int = EABF_H) -> list[np.ndarray]:
        """
        基于当前融合状态，向前预测 h 步的位置序列。
        返回 [p̂_{t+1}, ..., p̂_{t+h}]，不修改滤波器状态。
        """
        predictions = []
        # 用融合后各模型独立预测，再加权
        xs = [f.x.copy() for f in self.filters]

        for _ in range(h):
            x_next_list = [f.F @ x for f, x in zip(self.filters, xs)]
            x_fused = sum(self.mu[i] * x_next_list[i]
                          for i in range(self.n_models))
            predictions.append(x_fused[:3].copy())
            xs = x_next_list

        return predictions

    # ── 属性访问 ─────────────────────────────────────────
    @property
    def pos_est(self) -> np.ndarray:
        return self.x_est[:3].copy()

    @property
    def vel_est(self) -> np.ndarray:
        return self.x_est[3:].copy()

    @property
    def vel_dir_est(self) -> np.ndarray:
        v = self.vel_est
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else np.array([1., 0., 0.])

    @property
    def cov_trace(self) -> float:
        return float(np.trace(self.P_est))

    @property
    def model_probs(self) -> np.ndarray:
        return self.mu.copy()
