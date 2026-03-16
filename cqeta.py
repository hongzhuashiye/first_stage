"""
cqeta.py  ——  CQETA：通信质量感知弹性任务重分配（含方向锁定）
============================================================
改进：
  1. 方向锁定：UUV到达自己合围方向后（角度偏差<LOCK_ANGLE_DEG），
     标记为锁定状态，不再参与重分配，避免被反复调度到相近方向
  2. 锁定后的UUV只跟随目标平移（合围点跟随目标移动，但不换方向）
"""
import numpy as np
from config import (N_UUV, R_COMM, LAMBDA_CH, LAMBDA_Q, R_CAPTURE)

LOCK_ANGLE_DEG = 20.0   # UUV方向偏差<此角度即锁定
LOCK_DIST_MULT = 2.5    # UUV距合围点<此倍数*R_CAPTURE即可锁定


def _channel_quality(p_i, p_j):
    d = float(np.linalg.norm(np.array(p_i) - np.array(p_j)))
    if d > R_COMM: return 0.0
    return float(np.exp(-LAMBDA_CH * d))


def compute_comm_quality(uuv_pos, q_prev):
    n = len(uuv_pos); q_new = np.zeros(n)
    for i in range(n):
        nb = [_channel_quality(uuv_pos[i], uuv_pos[j]) for j in range(n) if j!=i]
        q_new[i] = np.mean(nb) if nb else 0.0
    return LAMBDA_Q * q_prev + (1-LAMBDA_Q) * q_new


def _bid_score(uuv_pos, goal, q_i):
    dist = float(np.linalg.norm(np.array(uuv_pos) - np.array(goal))) + 1e-3
    return float(q_i**0.5 / dist)


def cbba_assign(goals, uuv_pos, q_comm, locked, max_iter=10):
    """
    CBBA分配，已锁定的UUV不参与竞价，直接保持原合围点方向。
    locked: list[bool]，长度N_UUV
    """
    n = len(uuv_pos); m = len(goals)
    assert n == m

    # 锁定UUV的分配：保持当前方向最近的合围点
    assigned = np.full(n, -1, dtype=int)
    locked_tasks = set()

    for i in range(n):
        if locked[i]:
            # 找当前UUV方向最接近的合围点（方向一致性优先）
            p_i = np.array(uuv_pos[i])
            best_k, best_cos = -1, -2.0
            for k in range(m):
                if k in locked_tasks: continue
                g = np.array(goals[k])
                # 方向一致性：合围点相对目标的方向 vs UUV当前方向
                d_g = g / (np.linalg.norm(g) + 1e-9)
                d_i = p_i / (np.linalg.norm(p_i) + 1e-9)
                cos_v = float(np.dot(d_g, d_i))
                if cos_v > best_cos:
                    best_cos, best_k = cos_v, k
            if best_k >= 0:
                assigned[i] = best_k
                locked_tasks.add(best_k)

    # 未锁定UUV参与竞价
    free_uuvs  = [i for i in range(n) if not locked[i]]
    free_tasks = [k for k in range(m) if k not in locked_tasks]

    if free_uuvs and free_tasks:
        y = np.zeros((len(free_uuvs), len(free_tasks)))
        for ii, i in enumerate(free_uuvs):
            for kk, k in enumerate(free_tasks):
                y[ii, kk] = _bid_score(uuv_pos[i], goals[k], float(q_comm[i]))

        # 贪心分配
        free_assigned = np.full(len(free_uuvs), -1, dtype=int)
        avail = set(range(len(free_tasks)))
        order = np.argsort(y.max(axis=1))[::-1]
        for ii in order:
            if not avail: break
            scores = [(y[ii,kk], kk) for kk in avail]
            best_kk = max(scores)[1]
            free_assigned[ii] = best_kk
            avail.discard(best_kk)

        # 共识迭代
        for _ in range(max_iter):
            changed = False
            for ii in range(len(free_uuvs)):
                kk = free_assigned[ii]
                if kk < 0: continue
                for jj in range(len(free_uuvs)):
                    if jj==ii: continue
                    if y[jj,kk] > y[ii,kk] + 1e-9:
                        free_assigned[ii] = -1; changed=True; break
            if not changed: break

        # 补分配未成功的
        unassigned = [ii for ii in range(len(free_uuvs)) if free_assigned[ii]<0]
        taken = set(free_assigned[ii] for ii in range(len(free_uuvs)) if free_assigned[ii]>=0)
        remaining = list(set(range(len(free_tasks))) - taken)
        for ii, kk in zip(unassigned, remaining):
            free_assigned[ii] = kk

        for ii, i in enumerate(free_uuvs):
            if free_assigned[ii] >= 0:
                assigned[i] = free_tasks[free_assigned[ii]]

    # 兜底：还有-1的补上
    still_neg = [i for i in range(n) if assigned[i]<0]
    leftover  = [k for k in range(m) if k not in set(assigned)]
    for i, k in zip(still_neg, leftover + list(range(m))):
        assigned[i] = k % m

    return [np.array(goals[assigned[i]]) for i in range(n)]


# ── 持久化状态 ────────────────────────────────────────────
_q_prev  = None
_locked  = None   # list[bool]，长度N_UUV
_lock_dir = None  # list[np.ndarray]，每台UUV锁定时的方向向量


def _update_lock_state(uuv_pos, goals, target_pos):
    """
    检查每台UUV是否达到锁定条件：
      - UUV与自己目标合围点的方向夹角 < LOCK_ANGLE_DEG
      - UUV到目标距离 < LOCK_DIST_MULT * R_CAPTURE
    一旦锁定不再解锁（单向）。
    """
    global _locked, _lock_dir
    n = len(uuv_pos)
    if _locked is None or len(_locked)!=n:
        _locked   = [False]*n
        _lock_dir = [None]*n
    elif _lock_dir is None:
        _lock_dir = [None]*n

    cos_th = np.cos(np.radians(LOCK_ANGLE_DEG))
    tgt = np.array(target_pos)

    for i in range(n):
        if _locked[i]: continue
        p_i = np.array(uuv_pos[i])
        g_i = np.array(goals[i])

        # UUV方向（相对目标）
        d_uuv = p_i - tgt
        d_uuv_n = np.linalg.norm(d_uuv)

        # 合围点方向
        d_goal = g_i - tgt
        d_goal_n = np.linalg.norm(d_goal)

        if d_uuv_n < 1e-3 or d_goal_n < 1e-3:
            continue

        cos_v = float(np.dot(d_uuv/d_uuv_n, d_goal/d_goal_n))
        dist_ok  = d_uuv_n <= LOCK_DIST_MULT * R_CAPTURE

        if cos_v >= cos_th and dist_ok:
            _locked[i]   = True
            _lock_dir[i] = (d_uuv / d_uuv_n).copy()


def assign(goals, uuv_pos, env, target_pos=None):
    """
    CQETA主接口：通信质量更新 + 锁定状态更新 + CBBA分配。
    target_pos: 目标当前位置，用于锁定判断
    """
    global _q_prev, _locked
    n = len(uuv_pos)

    if _q_prev is None or len(_q_prev)!=n:
        _q_prev = np.ones(n)
    if _locked is None:
        _locked = [False]*n

    q_comm = compute_comm_quality(uuv_pos, _q_prev)
    _q_prev = q_comm.copy()

    # 更新锁定状态
    if target_pos is not None:
        _update_lock_state(uuv_pos, goals, target_pos)

    assigned = cbba_assign(goals, uuv_pos, q_comm, _locked)
    return assigned, q_comm


def reset():
    global _q_prev, _locked, _lock_dir
    _q_prev = None; _locked = None; _lock_dir = None
