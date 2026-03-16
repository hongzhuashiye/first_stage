"""
viz_interactive.py  ——  Plotly 交互式 3D 可视化
- 可旋转/缩放/平移
- 追捕者（UUV）：6种亮色，小圆点，真正逐点颜色渐变轨迹
- 逃逸者（Target）：白色圆点，淡绿渐变轨迹
- 障碍物：线框球
- 图像缩放到实际轨迹范围，细节清晰
"""
import numpy as np
import plotly.graph_objects as go

# ── 颜色 ──────────────────────────────────────────────────
UUV_COLORS = [
    '#FF4136',  # 红
    '#FF851B',  # 橙
    '#FFDC00',  # 黄
    '#2ECC40',  # 绿
    '#00BFFF',  # 天蓝
    '#B10DC9',  # 紫
]
TGT_COLOR = '#FFFFFF'
OBS_COLOR = '#607D8B'
BG        = '#060F1E'
GRID      = '#0D2137'


def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def _make_gradient_colors(hex_color, n, alpha_min=0.05, alpha_max=1.0):
    """
    生成 n 个颜色字符串，从暗淡→鲜亮，实现真正的渐变效果。
    旧端：与背景混合（很暗）；新端：原色全亮。
    """
    r, g, b = _hex_to_rgb(hex_color)
    br, bg_, bb = _hex_to_rgb(BG)  # 背景色
    colors = []
    for i in range(n):
        t = i / max(n - 1, 1)
        # 与背景色线性插值：t=0最暗，t=1原色
        t_curved = t ** 1.8  # 曲线使末端更亮、头部更暗
        ri = int(br + (r - br) * t_curved)
        gi = int(bg_ + (g - bg_) * t_curved)
        bi = int(bb + (b - bb) * t_curved)
        ri, gi, bi = (max(0, min(255, v)) for v in (ri, gi, bi))
        colors.append(f'rgb({ri},{gi},{bi})')
    return colors


def _sphere_wireframe(cx, cy, cz, r, n=24):
    lines = []
    th = np.linspace(0, 2*np.pi, n)
    ph = np.linspace(0, np.pi, n)
    # 赤道
    lines.append((cx + r*np.cos(th), cy + r*np.sin(th), np.full(n, cz)))
    # 两条经线
    for ang in (0, np.pi/2):
        lines.append((cx + r*np.sin(ph)*np.cos(ang),
                      cy + r*np.sin(ph)*np.sin(ang),
                      cz + r*np.cos(ph)))
    # 两条纬线
    for lat in (np.pi/4, 3*np.pi/4):
        r2 = r * np.sin(lat)
        lines.append((cx + r2*np.cos(th), cy + r2*np.sin(th),
                      np.full(n, cz + r*np.cos(lat))))
    return lines


def _tight_range(all_points, pad=20):
    """计算所有轨迹点的紧凑范围，加 pad 米余量"""
    pts = np.vstack(all_points)
    mn = pts.min(axis=0) - pad
    mx = pts.max(axis=0) + pad
    return mn, mx


def build_figure(sim) -> go.Figure:
    fig = go.Figure()

    # ── 收集所有轨迹点，用于计算紧凑视窗 ──────────────────
    all_pts = []
    for u in sim.uuvs:
        t = np.array(u.trajectory)
        if len(t): all_pts.append(t)
    tgt_traj = np.array(sim.target.trajectory)
    if len(tgt_traj): all_pts.append(tgt_traj)

    if all_pts:
        mn, mx = _tight_range(all_pts, pad=25)
        # z 不超出合法深度范围
        xr = [float(mn[0]), float(mx[0])]
        yr = [float(mn[1]), float(mx[1])]
        zr = [max(float(mn[2]), -150), min(float(mx[2]), 0)]
    else:
        xr, yr, zr = [-250,250], [-250,250], [-150,0]

    # ── 障碍物线框 ────────────────────────────────────────
    for obs in sim.env.get_obstacle_data():
        c, r = obs['center'], obs['radius']
        for xs, ys, zs in _sphere_wireframe(*c, r):
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs, mode='lines',
                line=dict(color=OBS_COLOR, width=1.2),
                opacity=0.45, showlegend=False, hoverinfo='skip'))

    # ── UUV 轨迹（逐点颜色渐变）+ 当前位置 ────────────────
    for i, u in enumerate(sim.uuvs):
        col  = UUV_COLORS[i % len(UUV_COLORS)]
        traj = np.array(u.trajectory)
        if len(traj) < 2:
            continue

        # 逐点颜色：每个点一个颜色，从暗到亮
        n_pts  = len(traj)
        colors = _make_gradient_colors(col, n_pts)

        # Scatter3d 用 marker 模式画点连成线（真正逐点着色）
        # 同时画一条细底线做轨迹形状，再叠加彩色点
        fig.add_trace(go.Scatter3d(
            x=traj[:,0], y=traj[:,1], z=traj[:,2],
            mode='markers',
            marker=dict(
                color=colors,
                size=2.5,         # 轨迹点：极小
                opacity=1.0,
            ),
            showlegend=(i == 0),   # 只第一台在图例出现代表整组
            name=f'UUV {i}',
            legendgroup=f'uuv{i}',
            hoverinfo='skip',
        ))

        # 当前位置：小圆点，带白边
        fig.add_trace(go.Scatter3d(
            x=[u.pos[0]], y=[u.pos[1]], z=[u.pos[2]],
            mode='markers',
            marker=dict(
                color=col, size=6,          # ← 质点：小
                symbol='circle',
                line=dict(color='white', width=1.2),
            ),
            name=f'UUV {i}',
            legendgroup=f'uuv{i}',
            showlegend=True,
            hovertemplate=(f'UUV {i}<br>'
                           f'x=%{{x:.1f}} m<br>'
                           f'y=%{{y:.1f}} m<br>'
                           f'z=%{{z:.1f}} m<extra></extra>'),
        ))

    # ── 目标轨迹（白→淡绿渐变）+ 当前位置 ────────────────
    tgt = np.array(sim.target.trajectory)
    if len(tgt) >= 2:
        n_pts  = len(tgt)
        colors = _make_gradient_colors('#00FF88', n_pts)
        fig.add_trace(go.Scatter3d(
            x=tgt[:,0], y=tgt[:,1], z=tgt[:,2],
            mode='markers',
            marker=dict(color=colors, size=2.5, opacity=1.0),
            showlegend=False,
            legendgroup='target',
            hoverinfo='skip',
        ))

    fig.add_trace(go.Scatter3d(
        x=[sim.target.pos[0]],
        y=[sim.target.pos[1]],
        z=[sim.target.pos[2]],
        mode='markers',
        marker=dict(
            color=TGT_COLOR, size=8,        # ← 目标：稍大便于识别
            symbol='circle',
            line=dict(color='#00FF88', width=2),
        ),
        name='Target',
        legendgroup='target',
        showlegend=True,
        hovertemplate='Target<br>x=%{x:.1f}<br>y=%{y:.1f}<br>z=%{z:.1f}<extra></extra>',
    ))

    # ── 布局：紧凑视窗 ─────────────────────────────────────
    # 计算三轴实际跨度，等比例设置 aspectratio
    dx = xr[1] - xr[0]
    dy = yr[1] - yr[0]
    dz = zr[1] - zr[0]
    ref = max(dx, dy, 1)

    fig.update_layout(
        title=dict(
            text=f'Multi-UUV 3D Pursuit  |  t = {sim.t:.1f} s',
            font=dict(color='white', size=14),
            x=0.5, xanchor='center',
        ),
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=700,
        scene=dict(
            bgcolor=BG,
            xaxis=dict(
                title='X (m)', range=xr,
                backgroundcolor=GRID,
                gridcolor='#1C3A5E', showbackground=True,
                tickfont=dict(color='#90CAF9', size=8),
                color='#90CAF9',
            ),
            yaxis=dict(
                title='Y (m)', range=yr,
                backgroundcolor=GRID,
                gridcolor='#1C3A5E', showbackground=True,
                tickfont=dict(color='#90CAF9', size=8),
                color='#90CAF9',
            ),
            zaxis=dict(
                title='Depth (m)', range=zr,
                backgroundcolor=GRID,
                gridcolor='#1C3A5E', showbackground=True,
                tickfont=dict(color='#90CAF9', size=8),
                color='#90CAF9',
            ),
            camera=dict(eye=dict(x=1.3, y=1.3, z=0.7)),
            aspectmode='manual',
            aspectratio=dict(x=dx/ref, y=dy/ref,
                             z=max(dz/ref, 0.3)),
        ),
        legend=dict(
            font=dict(color='white', size=11),
            bgcolor='rgba(6,15,30,0.8)',
            bordercolor='#1C3A5E',
            borderwidth=1,
            x=0.01, y=0.99,
            itemsizing='constant',
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def save_html(sim, path='pursuit_3d.html'):
    """保存为可交互的独立 HTML 文件"""
    fig = build_figure(sim)
    fig.write_html(path, include_plotlyjs='cdn', full_html=True)
    print(f'[Viz] Interactive HTML → {path}')
    return fig


# ── 动画版（帧动画，同样可旋转）──────────────────────────
def build_animation(sim, step_every=5) -> go.Figure:
    """
    构建带时间滑块的动画版。
    step_every: 每隔多少步取一帧
    """
    snaps = sim.snapshots
    if not snaps:
        print('[Viz] No snapshots'); return None

    frames = []
    # 预先收集每帧的UUV历史轨迹
    uuv_hist = [[] for _ in range(len(sim.uuvs))]
    tgt_hist  = []

    for snap in snaps:
        tgt_hist.append(snap['target_pos'].copy())
        for i in range(len(sim.uuvs)):
            uuv_hist[i].append(snap['uuv_pos'][i].copy())

        frame_data = []

        # 障碍物（每帧重绘，但不变）
        for obs in sim.env.get_obstacle_data():
            c, r = obs['center'], obs['radius']
            for xs, ys, zs in _sphere_wireframe(*c, r):
                frame_data.append(go.Scatter3d(
                    x=xs, y=ys, z=zs, mode='lines',
                    line=dict(color=OBS_COLOR, width=1.5),
                    opacity=0.5, showlegend=False, hoverinfo='skip'))

        # UUV 轨迹（渐变）+ 当前位置（小圆点）
        for i in range(len(sim.uuvs)):
            col  = UUV_COLORS[i % len(UUV_COLORS)]
            hist = np.array(uuv_hist[i])
            if len(hist) > 1:
                grad = _make_gradient_colors(col, len(hist))
                frame_data.append(go.Scatter3d(
                    x=hist[:,0], y=hist[:,1], z=hist[:,2],
                    mode='markers',
                    marker=dict(color=grad, size=2.5, opacity=1.0),
                    showlegend=False, hoverinfo='skip'))
            p = snap['uuv_pos'][i]
            frame_data.append(go.Scatter3d(
                x=[p[0]], y=[p[1]], z=[p[2]], mode='markers',
                marker=dict(color=col, size=6, symbol='circle',
                            line=dict(color='white', width=1.2)),
                showlegend=False, hoverinfo='skip'))

        # 目标轨迹（渐变）+ 当前位置
        th = np.array(tgt_hist)
        if len(th) > 1:
            grad_t = _make_gradient_colors('#00FF88', len(th))
            frame_data.append(go.Scatter3d(
                x=th[:,0], y=th[:,1], z=th[:,2],
                mode='markers',
                marker=dict(color=grad_t, size=2.5, opacity=1.0),
                showlegend=False, hoverinfo='skip'))
        tp = snap['target_pos']
        frame_data.append(go.Scatter3d(
            x=[tp[0]], y=[tp[1]], z=[tp[2]], mode='markers',
            marker=dict(color=TGT_COLOR, size=8, symbol='circle',
                        line=dict(color='#00FF88', width=2)),
            showlegend=False, hoverinfo='skip'))

        frames.append(go.Frame(
            data=frame_data,
            name=f"{snap['t']:.1f}"))

    # 初始帧 = 第一帧
    fig = go.Figure(data=frames[0].data, frames=frames)

    # tight range from all trajectories
    all_pts2 = ([np.array(h) for h in uuv_hist if len(h)] +
                ([np.array(tgt_hist)] if tgt_hist else []))
    if all_pts2:
        mn2, mx2 = _tight_range(all_pts2, pad=25)
        xr2 = [float(mn2[0]), float(mx2[0])]
        yr2 = [float(mn2[1]), float(mx2[1])]
        zr2 = [max(float(mn2[2]), -150), min(float(mx2[2]), 0)]
    else:
        xr2, yr2, zr2 = [-250,250], [-250,250], [-150,0]
    dx2 = xr2[1]-xr2[0]; dy2 = yr2[1]-yr2[0]; dz2 = zr2[1]-zr2[0]
    ref2 = max(dx2, dy2, 1)

    fig.update_layout(
        title=dict(text='Multi-UUV 3D Pursuit — Interactive Animation',
                   font=dict(color='white', size=14),
                   x=0.5, xanchor='center'),
        paper_bgcolor=BG,
        height=680,
        scene=dict(
            bgcolor=BG,
            xaxis=dict(title='X (m)', range=xr2,
                       backgroundcolor=GRID, gridcolor='#1C3A5E',
                       showbackground=True, color='#90CAF9',
                       tickfont=dict(color='#90CAF9', size=8)),
            yaxis=dict(title='Y (m)', range=yr2,
                       backgroundcolor=GRID, gridcolor='#1C3A5E',
                       showbackground=True, color='#90CAF9',
                       tickfont=dict(color='#90CAF9', size=8)),
            zaxis=dict(title='Depth (m)', range=zr2,
                       backgroundcolor=GRID, gridcolor='#1C3A5E',
                       showbackground=True, color='#90CAF9',
                       tickfont=dict(color='#90CAF9', size=8)),
            camera=dict(eye=dict(x=1.3, y=1.3, z=0.7)),
            aspectmode='manual',
            aspectratio=dict(x=dx2/ref2, y=dy2/ref2, z=max(dz2/ref2, 0.3)),
        ),
        updatemenus=[dict(
            type='buttons', showactive=False,
            y=0.02, x=0.5, xanchor='center',
            buttons=[
                dict(label='▶ Play',
                     method='animate',
                     args=[None, dict(frame=dict(duration=80, redraw=True),
                                     fromcurrent=True,
                                     mode='immediate')]),
                dict(label='⏸ Pause',
                     method='animate',
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        mode='immediate')]),
            ],
            font=dict(color='white', size=12),
            bgcolor='#0D2137', bordercolor='#1C3A5E',
        )],
        sliders=[dict(
            steps=[dict(method='animate',
                        args=[[f.name],
                              dict(mode='immediate',
                                   frame=dict(duration=80, redraw=True))],
                        label=f.name)
                   for f in frames],
            currentvalue=dict(prefix='t = ', suffix=' s',
                               font=dict(color='white', size=11)),
            bgcolor='#0D2137', bordercolor='#1C3A5E',
            font=dict(color='white'),
            y=0.08, x=0.05, len=0.9,
        )],
        margin=dict(l=0, r=0, t=40, b=80),
    )
    return fig


def save_animation_html(sim, path='pursuit_animation.html'):
    """保存带播放控制的动画 HTML"""
    fig = build_animation(sim)
    if fig:
        fig.write_html(path, include_plotlyjs='cdn', full_html=True)
        print(f'[Viz] Animation HTML → {path}')
    return fig
