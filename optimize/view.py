"""Draws a planned trajectory as a grid of 3D stick frames: `dwopt frames` output on stdin, PNG out.
usage: optimize/dwopt frames <traj> 0.5 | python3 optimize/view.py out.png [title]"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

frames = []
for line in sys.stdin:
    f = line.split()
    if f[0] == 'frame':
        frames.append((float(f[1]), []))
    else:
        frames[-1][1].append([float(x) for x in f])
cols = 6
rows = (len(frames) + cols - 1) // cols
fig = plt.figure(figsize=(3.2 * cols, 3.2 * rows))
for k, (t, geoms) in enumerate(frames):
    ax = fig.add_subplot(rows, cols, k + 1, projection='3d')
    for typ, r, half, x, y, z, ax_, ay, az in geoms:
        p = np.array([x, y, z])
        if int(typ) == 3:  # capsule
            a = np.array([ax_, ay, az]) * half
            e = np.stack([p - a, p + a])
            ax.plot(e[:, 0], e[:, 1], e[:, 2], lw=max(1.5, 60 * r), color='#7a6', solid_capstyle='round')
        else:
            ax.scatter([x], [y], [z], s=(400 * r) ** 2 / 4, color='#7a6')
    c = np.mean([[g[3], g[4]] for g in geoms], axis=0)
    ax.set_xlim(c[0] - 0.8, c[0] + 0.8)
    ax.set_ylim(c[1] - 0.8, c[1] + 0.8)
    ax.set_zlim(0, 1.6)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=12, azim=-60)
    ax.set_title(f'{t:.1f} s', fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
fig.suptitle(sys.argv[2] if len(sys.argv) > 2 else '')
plt.subplots_adjust(left=0, right=1, bottom=0, top=0.95, wspace=0, hspace=0.05)
plt.savefig(sys.argv[1], dpi=70)
