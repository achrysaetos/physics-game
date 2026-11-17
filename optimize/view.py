"""Draws a planned trajectory as a grid of stick frames, each from the side and from the front:
`dwopt frames` output on stdin, PNG out. Right limbs red, left limbs blue.
usage: optimize/dwopt frames <traj> 0.5 | python3 optimize/view.py out.png [title]"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = ['#666', '#c33', '#36c']
frames = []
for line in sys.stdin:
    f = line.split()
    if f[0] == 'frame':
        frames.append((float(f[1]), []))
    else:
        frames[-1][1].append([float(x) for x in f])
cols = 6
rows = (len(frames) + cols - 1) // cols
fig, axes = plt.subplots(2 * rows, cols, figsize=(2.6 * cols, 2.2 * 2 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis('off')
for k, (t, geoms) in enumerate(frames):
    xy = np.array([[g[3], g[4]] for g in geoms])
    c = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    for v, (i, j) in enumerate([(0, 2), (1, 2)]):
        ax = axes[2 * (k // cols) + v][k % cols]
        ax.axis('on')
        ax.set_xticks([]); ax.set_yticks([])
        for typ, r, half, x, y, z, ax_, ay, az, side in sorted(geoms, key=lambda g: -g[4 - i] if v == 0 else g[3]):
            p = np.array([x, y, z])
            col = COLORS[int(side)]
            if int(typ) == 3:
                a = np.array([ax_, ay, az]) * half
                e = np.stack([p - a, p + a])
                ax.plot(e[:, i], e[:, j], lw=max(2, 90 * r), color=col, solid_capstyle='round')
            else:
                ax.add_patch(plt.Circle((p[i], p[j]), r, color=col))
        # The trunk's capsules lie across the body, so join head, chest, waist and pelvis as a spine.
        trunk = [g for g in geoms if int(g[9]) == 0]
        if len(trunk) == 5:
            spine = np.array([[trunk[k][3 + i], trunk[k][3 + j]] for k in (2, 0, 1, 3, 4)])
            ax.plot(spine[:, 0], spine[:, 1], lw=6, color='#555', solid_capstyle='round', zorder=0)
        ax.axhline(0, color='#aa8', lw=1)
        ax.set_xlim(c[i] - 1.0, c[i] + 1.0)
        ax.set_ylim(-0.05, 1.6)
        ax.set_aspect('equal')
        ax.set_title(f'{t:.1f} s {"side" if v == 0 else "front"}', fontsize=8)
fig.suptitle(sys.argv[2] if len(sys.argv) > 2 else '')
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=75)
