"""
run_sim.py  ——  仿真入口
运行一次完整仿真，输出：
  - 3D 快照图（PNG）
  - 性能指标曲线（PNG）
  - 动画（GIF）
  - 控制台摘要
"""
import os
import sys
import time

# 确保在 uuv_sim 目录下运行
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulator  import Simulator
from visualizer import plot_snapshot, plot_metrics, animate

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    print('=' * 55)
    print('  多UUV三维水下围捕仿真  ——  第一批：基础场景 + IMM-KF')
    print('=' * 55)

    # ── 构建并运行仿真 ────────────────────────────────────
    sim = Simulator(seed=42)
    print(f'\n初始化完成')
    print(f'  UUV 数量  : {len(sim.uuvs)}')
    print(f'  目标初始位: {sim.target.pos.round(1)}')
    print(f'  目标策略  : {sim.target.strategy}')
    print(f'  障碍物数量: {len(sim.env.obstacles)}')
    print(f'\n开始仿真...')

    t0 = time.time()
    result = sim.run(record_every=3)   # 每3步记录一帧，约3fps×10fps=动画
    elapsed = time.time() - t0

    # ── 控制台输出摘要 ────────────────────────────────────
    print(f'\n仿真完成（耗时 {elapsed:.2f}s，共 {sim.step_n} 步）')
    print('─' * 40)
    if result['success']:
        print(f'  ✓ 围捕成功！  时刻 = {result["capture_time"]:.1f}s')
    else:
        print(f'  ✗ 未完成围捕（超时 {sim.t:.1f}s）')
    print(f'  最终最小距离 : {result["final_min_dist"]:.2f} m')
    print(f'  最终立体角   : {result["final_omega"]:.3f} sr '
          f'（阈值 {6.283:.2f} sr）')
    if result['mean_pred_err'] is not None:
        print(f'  IMM-KF 平均预测误差 : {result["mean_pred_err"]:.2f} m')
    print(f'  碰撞次数     : {result["n_collision"]}')

    # ── 输出图像 ──────────────────────────────────────────
    print('\n生成可视化...')

    # 快照：仿真中间某帧
    mid = len(sim.snapshots) // 2
    if sim.snapshots:
        snap = sim.snapshots[mid]
        # 快照是基于 snapshots 重建状态的，直接用最终状态绘图
    snap_path = os.path.join(OUTPUT_DIR, 'snapshot_final.png')
    plot_snapshot(sim, save_path=snap_path)

    # 指标曲线
    metrics_path = os.path.join(OUTPUT_DIR, 'metrics.png')
    plot_metrics(sim.metrics, save_path=metrics_path)

    # 动画（帧数多时较慢，可注释掉）
    gif_path = os.path.join(OUTPUT_DIR, 'simulation.gif')
    print(f'  生成动画（{len(sim.snapshots)} 帧）...')
    animate(sim, save_path=gif_path, fps=8)

    print(f'\n所有输出文件已保存到: {OUTPUT_DIR}')
    print('  - snapshot_final.png  : 仿真终态 3D 快照')
    print('  - metrics.png         : 性能指标曲线')
    print('  - simulation.gif      : 仿真动画')
    print('=' * 55)

    return result


if __name__ == '__main__':
    main()
