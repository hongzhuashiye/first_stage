"""
visualizer.py  ——  SCI-quality 三维仿真可视化
深色海洋背景 + 线框障碍物 + 清晰轨迹 + 高对比度质点
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from config import (SPACE_X, SPACE_Y, SPACE_Z, R_CAPTURE, N_UUV)

# ══════════════════════════════════════════════════════════
#  Color palette (deep-ocean dark theme)
# ══════════════════════════════════════════════════════════
BG_DARK  = '#0A1628'
BG_PANE  = '#0D1F3C'
GRID_COL = '#1C3A5E'

COLORS = {
    'inner':      '#FF4B4B',
    'transition': '#FFB347',
    'outer':      '#4FC3F7',
    'target':     '#69FF47',
    'target_est': '#00E5FF',
    'pred':       '#CE93D8',
    'obstacle':   '#B0BEC5',
    'traj_inner': '#FF8A80',
    'traj_trans': '#FFD180',
    'traj_outer': '#82B1FF',
    'traj_tgt':   '#B9F6CA',
    'capture_r':  '#FFD700',
    'seafloor':   '#1A3A5C',
}
ROLE_TRAJ  = {'inner': COLORS['traj_inner'],
              'transition': COLORS['traj_trans'],
              'outer': COLORS['traj_outer']}
MARKERS    = {'inner': 'o', 'transition': 's', 'outer': '^'}
MARKERSZ   = {'inner': 52, 'transition': 44, 'outer': 44}


# ══════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════

def _style_ax(ax, title=''):
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(*SPACE_X); ax.set_ylim(*SPACE_Y); ax.set_zlim(*SPACE_Z)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = True
        pane.set_facecolor(BG_PANE)
        pane.set_edgecolor(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.35, alpha=0.55)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo['grid']['color'] = GRID_COL
    ax.set_xlabel('X (m)', fontsize=9, color='#90CAF9', labelpad=5)
    ax.set_ylabel('Y (m)', fontsize=9, color='#90CAF9', labelpad=5)
    ax.set_zlabel('Depth (m)', fontsize=9, color='#90CAF9', labelpad=5)
    ax.tick_params(colors='#607D8B', labelsize=7)
    if title:
        ax.set_title(title, fontsize=10, color='white',
                     fontweight='bold', pad=8)
    return ax


def _draw_obstacle(ax, center, radius):
    """Wireframe sphere — SCI style: visible but non-obstructive."""
    c   = np.array(center)
    col = COLORS['obstacle']
    th  = np.linspace(0, 2*np.pi, 64)

    # equatorial circle
    ax.plot(c[0]+radius*np.cos(th), c[1]+radius*np.sin(th),
            np.full(64, c[2]), color=col, lw=0.9, alpha=0.6, zorder=2)

    # two meridians
    ph = np.linspace(0, np.pi, 32)
    for ang in (0, np.pi/2):
        ax.plot(c[0]+radius*np.sin(ph)*np.cos(ang),
                c[1]+radius*np.sin(ph)*np.sin(ang),
                c[2]+radius*np.cos(ph),
                color=col, lw=0.9, alpha=0.6, zorder=2)

    # two latitude rings
    for lat in (np.pi/4, 3*np.pi/4):
        r2 = radius*np.sin(lat)
        ax.plot(c[0]+r2*np.cos(th), c[1]+r2*np.sin(th),
                np.full(64, c[2]+radius*np.cos(lat)),
                color=col, lw=0.5, alpha=0.3, zorder=2)

    ax.scatter(*c, color=col, s=14, marker='+', alpha=0.8, zorder=3)
    ax.text(c[0], c[1], c[2]+radius+5,
            f'r={radius:.0f}m', fontsize=6, color=col,
            ha='center', alpha=0.8)


def _draw_seafloor(ax):
    z0 = SPACE_Z[0]
    xs = np.linspace(*SPACE_X, 3)
    ys = np.linspace(*SPACE_Y, 3)
    XX, YY = np.meshgrid(xs, ys)
    ax.plot_surface(XX, YY, np.full_like(XX, z0),
                    color=COLORS['seafloor'], alpha=0.22,
                    linewidth=0, zorder=0)


def _draw_capture_ring(ax, pos, r):
    th = np.linspace(0, 2*np.pi, 64)
    ax.plot(pos[0]+r*np.cos(th), pos[1]+r*np.sin(th),
            np.full(64, pos[2]),
            color=COLORS['capture_r'], lw=1.0,
            ls='--', alpha=0.55, zorder=4)


def _legend_handles():
    return [
        Line2D([0],[0], marker='o', color='w',
               markerfacecolor=COLORS['inner'],  markersize=7,
               label='Inner UUV'),
        Line2D([0],[0], marker='s', color='w',
               markerfacecolor=COLORS['transition'], markersize=6,
               label='Transit UUV'),
        Line2D([0],[0], marker='^', color='w',
               markerfacecolor=COLORS['outer'],  markersize=6,
               label='Outer UUV'),
        Line2D([0],[0], marker='*', color='w',
               markerfacecolor=COLORS['target'], markersize=9,
               label='Target (true)'),
        Line2D([0],[0], marker='^', color='w',
               markerfacecolor=COLORS['target_est'], markersize=6,
               label='Target (IMM-KF)'),
        Line2D([0],[0], color=COLORS['pred'], lw=1.5, ls='--',
               label='Predicted traj.'),
        Line2D([0],[0], color=COLORS['obstacle'], lw=1.0,
               label='Obstacle (wireframe)'),
        Line2D([0],[0], color=COLORS['capture_r'], lw=1.0, ls='--',
               label=f'Capture r={R_CAPTURE}m'),
    ]


# ══════════════════════════════════════════════════════════
#  Static snapshot
# ══════════════════════════════════════════════════════════

def plot_snapshot(sim, save_path=None):
    fig = plt.figure(figsize=(11, 8.5), facecolor=BG_DARK)
    ax  = fig.add_subplot(111, projection='3d')
    _style_ax(ax, title=f'Multi-UUV 3D Pursuit  |  t = {sim.t:.1f} s')
    ax.view_init(elev=22, azim=-50)

    _draw_seafloor(ax)

    for obs in sim.env.get_obstacle_data():
        _draw_obstacle(ax, obs['center'], obs['radius'])

    # UUV trajectories — thin, role-colored
    for u in sim.uuvs:
        traj = np.array(u.trajectory)
        if len(traj) < 2:
            continue
        ax.plot(traj[:,0], traj[:,1], traj[:,2],
                color=ROLE_TRAJ[u.role], lw=1.1, alpha=0.6, zorder=3)

    # Target trajectory
    tt = np.array(sim.target.trajectory)
    if len(tt) > 1:
        ax.plot(tt[:,0], tt[:,1], tt[:,2],
                color=COLORS['traj_tgt'], lw=1.3, alpha=0.65, zorder=3)

    # IMM-KF prediction
    pred = sim.imm.predict_ahead()
    if pred:
        pp = np.array([sim.imm.pos_est] + pred)
        ax.plot(pp[:,0], pp[:,1], pp[:,2],
                color=COLORS['pred'], lw=1.8, ls='--',
                marker='D', ms=3.5, alpha=0.9, zorder=5)

    _draw_capture_ring(ax, sim.target.pos, R_CAPTURE)

    # Target markers
    ax.scatter(*sim.target.pos, c=COLORS['target'], s=90,
               marker='*', edgecolors='white', linewidths=0.5,
               depthshade=False, zorder=7)
    ax.scatter(*sim.imm.pos_est, c=COLORS['target_est'], s=50,
               marker='^', edgecolors='white', linewidths=0.4,
               depthshade=False, zorder=7)

    # UUV markers — small but visible
    for u in sim.uuvs:
        ax.scatter(*u.pos, c=COLORS[u.role],
                   s=MARKERSZ[u.role],
                   marker=MARKERS[u.role],
                   edgecolors='white', linewidths=0.6,
                   depthshade=False, zorder=8)
        ax.text(u.pos[0]+4, u.pos[1]+4, u.pos[2]+3,
                f'U{u.id}', fontsize=6.5, color=COLORS[u.role],
                alpha=0.95, zorder=9)

    ax.legend(handles=_legend_handles(), loc='upper left',
              fontsize=7.5, framealpha=0.35,
              facecolor='#0D1F3C', edgecolor=GRID_COL,
              labelcolor='white', handlelength=1.8)

    mu  = sim.imm.model_probs
    n_i = sum(1 for u in sim.uuvs if u.role=='inner')
    n_o = sum(1 for u in sim.uuvs if u.role=='outer')
    min_d = min(float(np.linalg.norm(u.pos-sim.target.pos))
                for u in sim.uuvs)
    info = (f"t = {sim.t:.1f} s  |  step {sim.step_n}\n"
            f"Inner: {n_i}   Outer: {n_o}\n"
            f"Nearest UUV: {min_d:.1f} m\n"
            f"IMM  CV={mu[0]:.2f}  CT={mu[1]:.2f}")
    ax.text2D(0.72, 0.04, info, transform=ax.transAxes,
              fontsize=7.5, color='#B0BEC5',
              va='bottom',
              bbox=dict(boxstyle='round,pad=0.4',
                        facecolor='#0D1F3C',
                        edgecolor=GRID_COL, alpha=0.75))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight',
                    facecolor=BG_DARK)
        print(f'[Viz] Snapshot → {save_path}')
    return fig, ax


# ══════════════════════════════════════════════════════════
#  Animation
# ══════════════════════════════════════════════════════════

def animate(sim, save_path='sim.gif', fps=10, interval=100):
    snaps = sim.snapshots
    if not snaps:
        print('[Viz] No snapshots.'); return None

    fig = plt.figure(figsize=(9, 7), facecolor=BG_DARK)
    ax  = fig.add_subplot(111, projection='3d')
    _style_ax(ax)
    ax.view_init(elev=22, azim=-50)

    _draw_seafloor(ax)
    for obs in sim.env.get_obstacle_data():
        _draw_obstacle(ax, obs['center'], obs['radius'])

    tgt_full = np.array(sim.target.trajectory)
    if len(tgt_full) > 1:
        ax.plot(tgt_full[:,0], tgt_full[:,1], tgt_full[:,2],
                color=COLORS['traj_tgt'], lw=0.5, alpha=0.15)

    # dynamic elements
    uuv_lines = [ax.plot([],[],[], lw=0.9, alpha=0.55, zorder=3)[0]
                 for _ in range(N_UUV)]
    tgt_line, = ax.plot([],[],[], color=COLORS['traj_tgt'],
                         lw=1.1, alpha=0.65, zorder=3)
    pred_line,= ax.plot([],[],[], color=COLORS['pred'],
                         lw=1.6, ls='--', marker='D', ms=3,
                         alpha=0.85, zorder=5)

    uuv_sc = [ax.scatter([],[],[], s=MARKERSZ[snaps[0]['uuv_roles'][i]],
                          marker=MARKERS[snaps[0]['uuv_roles'][i]],
                          edgecolors='white', linewidths=0.5,
                          depthshade=False, zorder=8)
              for i in range(N_UUV)]
    tgt_sc = ax.scatter([],[],[], c=COLORS['target'], s=80,
                         marker='*', edgecolors='white',
                         linewidths=0.5, depthshade=False, zorder=7)
    est_sc = ax.scatter([],[],[], c=COLORS['target_est'], s=45,
                         marker='^', edgecolors='white',
                         linewidths=0.4, depthshade=False, zorder=7)

    time_txt = ax.text2D(0.03, 0.94, '', transform=ax.transAxes,
                          fontsize=8, color='white',
                          bbox=dict(facecolor='#0D1F3C',
                                    edgecolor=GRID_COL,
                                    alpha=0.65, pad=3))
    ax.legend(handles=_legend_handles(), loc='upper right',
              fontsize=6.5, framealpha=0.3,
              facecolor='#0D1F3C', edgecolor=GRID_COL,
              labelcolor='white')

    uuv_hist = [[] for _ in range(N_UUV)]
    tgt_hist  = []

    def _upd(fi):
        snap = snaps[fi]
        tgt_hist.append(snap['target_pos'].copy())
        if len(tgt_hist) > 1:
            th = np.array(tgt_hist)
            tgt_line.set_data_3d(th[:,0], th[:,1], th[:,2])
        tp = snap['target_pos']
        tgt_sc._offsets3d = ([tp[0]],[tp[1]],[tp[2]])
        ep = snap['pos_est']
        est_sc._offsets3d = ([ep[0]],[ep[1]],[ep[2]])
        if snap['pred_seq']:
            pp = np.array([ep]+snap['pred_seq'])
            pred_line.set_data_3d(pp[:,0],pp[:,1],pp[:,2])
        for i in range(N_UUV):
            p = snap['uuv_pos'][i]; role = snap['uuv_roles'][i]
            uuv_hist[i].append(p.copy())
            if len(uuv_hist[i])>1:
                th2 = np.array(uuv_hist[i])
                uuv_lines[i].set_data_3d(th2[:,0],th2[:,1],th2[:,2])
                uuv_lines[i].set_color(ROLE_TRAJ.get(role,COLORS['traj_outer']))
            uuv_sc[i]._offsets3d=([p[0]],[p[1]],[p[2]])
            uuv_sc[i].set_color(COLORS[role])
        mu = snap['model_probs']
        time_txt.set_text(f"t={snap['t']:.1f}s | CV={mu[0]:.2f} CT={mu[1]:.2f}")
        return (*uuv_sc,*uuv_lines,tgt_sc,est_sc,tgt_line,pred_line,time_txt)

    ani = animation.FuncAnimation(fig, _upd, frames=len(snaps),
                                   interval=interval, blit=False)
    ani.save(save_path, writer=animation.PillowWriter(fps=fps),
             dpi=130, savefig_kwargs={'facecolor':BG_DARK})
    print(f'[Viz] Animation → {save_path}  ({len(snaps)} frames)')
    plt.close(fig)
    return ani


# ══════════════════════════════════════════════════════════
#  Metrics plots
# ══════════════════════════════════════════════════════════

def plot_metrics(metrics, save_path=None):
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(12,8), facecolor='#0C1B2E')
    fig.suptitle('Multi-UUV 3D Pursuit — Simulation Metrics',
                 fontsize=13, color='white', fontweight='bold', y=0.98)

    for ax in axes.flat:
        ax.set_facecolor('#0D1F3C')
        for sp in ax.spines.values(): sp.set_edgecolor(GRID_COL)
        ax.tick_params(colors='#90CAF9', labelsize=8)
        ax.xaxis.label.set_color('#90CAF9')
        ax.yaxis.label.set_color('#90CAF9')
        ax.title.set_color('white')
        ax.grid(True, color=GRID_COL, lw=0.5, alpha=0.5)

    t = metrics.t_history

    # distance
    ax = axes[0,0]
    ax.fill_between(t, metrics.min_dist_history, metrics.max_dist_history,
                    color='#1565C0', alpha=0.18, label='Min–Max range')
    ax.plot(t, metrics.min_dist_history,  color='#FF5252', lw=1.5, label='Min dist')
    ax.plot(t, metrics.mean_dist_history, color='#FFD740', lw=1.5, label='Mean dist')
    ax.plot(t, metrics.max_dist_history,  color='#448AFF', lw=1.2, ls='--',
            alpha=0.8, label='Max dist')
    ax.axhline(R_CAPTURE, color='#69FF47', ls=':', lw=1.5,
               label=f'Capture r={R_CAPTURE}m')
    if metrics.capture_time:
        ax.axvline(metrics.capture_time, color='#EA80FC', ls='--', lw=1.5,
                   label='Capture event')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Distance (m)')
    ax.set_title('UUV–Target Distance')
    ax.legend(fontsize=7, framealpha=0.3, facecolor='#0D1F3C',
              edgecolor=GRID_COL, labelcolor='white')

    # solid angle
    ax = axes[0,1]
    omega = np.array(metrics.omega_history)
    ax.fill_between(t, 0, omega, color='#6A1B9A', alpha=0.25)
    ax.plot(t, omega, color='#CE93D8', lw=1.8)
    ax.axhline(2*np.pi, color='#FFD740', ls=':', lw=1.5, label='Threshold 2π sr')
    ax.axhline(4*np.pi, color='#FF6E40', ls=':', lw=1.0, alpha=0.5,
               label='Full sphere 4π sr')
    if metrics.capture_time:
        ax.axvline(metrics.capture_time, color='#EA80FC', ls='--', lw=1.5)
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Solid angle (sr)')
    ax.set_title('Solid Angle Coverage')
    ax.set_ylim(0, 4*np.pi*1.05)
    ax.legend(fontsize=7, framealpha=0.3, facecolor='#0D1F3C',
              edgecolor=GRID_COL, labelcolor='white')

    # prediction error
    ax = axes[1,0]
    if metrics.pred_err_history:
        err = np.array(metrics.pred_err_history)
        te  = t[:len(err)]
        ax.plot(te, err, color='#80DEEA', lw=0.9, alpha=0.5, label='Pred. error')
        ww = min(30,len(err))
        ma = np.convolve(err, np.ones(ww)/ww, 'valid')
        ax.plot(te[:len(ma)], ma, color='#00E5FF', lw=2.0,
                label=f'{ww}-step avg')
    ax2 = ax.twinx()
    if metrics.cov_trace_history:
        ct = np.array(metrics.cov_trace_history)
        ax2.fill_between(t[:len(ct)], 0, ct, color='#FF8F00', alpha=0.12)
        ax2.plot(t[:len(ct)], ct, color='#FFB300', lw=1.0, alpha=0.6,
                 ls='--', label='Cov. trace')
        ax2.set_ylabel('Covariance trace', color='#FFB300', fontsize=8)
        ax2.tick_params(colors='#FFB300', labelsize=7)
        ax2.set_facecolor('#0D1F3C')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Position error (m)')
    ax.set_title('IMM-KF Estimation Error')
    h1,l1 = ax.get_legend_handles_labels()
    h2,l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2,l1+l2, fontsize=7, framealpha=0.3,
              facecolor='#0D1F3C', edgecolor=GRID_COL, labelcolor='white')

    # model probs
    ax = axes[1,1]
    if metrics.model_prob_history:
        mp = np.array(metrics.model_prob_history)
        tm = t[:len(mp)]
        ax.fill_between(tm, mp[:,0], alpha=0.2, color='#448AFF')
        ax.fill_between(tm, mp[:,1], alpha=0.2, color='#FF5252')
        ax.plot(tm, mp[:,0], color='#448AFF', lw=1.8, label='CV (straight)')
        ax.plot(tm, mp[:,1], color='#FF5252', lw=1.8, label='CT (turning)')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Model probability')
    ax.set_title('IMM Model Probability Evolution')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, framealpha=0.3, facecolor='#0D1F3C',
              edgecolor=GRID_COL, labelcolor='white')

    plt.tight_layout(rect=[0,0,1,0.97])
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight',
                    facecolor='#0C1B2E')
        print(f'[Viz] Metrics → {save_path}')
    return fig
