"""Quick checkpoint triage on the game arena, mirroring the judge's walk, pistol and shove trials.

python3 train/evaluate.py walk=<ckpt> [getup=<ckpt>]. The judge (test/realism.mjs on the wasm) is
the real gate; this exists to rank checkpoints without a wasm rebuild."""
import sys

import numpy as np
import torch

from core import PISTOL, SF, SHOVE, SHOVE_RANGE, Core
from ppo import mlp

BRAIN_NET = {0: 'walk', 2: 'getup'}


def load(path):
    c = torch.load(path, weights_only=False)
    net = mlp(90, 21)
    net.load_state_dict(c['actor'])
    mean, std = c['obs_mean'], np.sqrt(c['obs_var'] + 1e-8)
    return lambda o: net(torch.from_numpy(np.clip((o - mean) / std, -10, 10).astype(np.float32))).detach().numpy()


class Sim:
    def __init__(self, nets):
        self.c = Core(1, 'assets/arena.xml')
        self.c.set_external_policy(1)
        self.nets = nets

    def run(self, seconds, each=None):
        for _ in range(int(round(seconds / 0.025))):
            st = self.c.state()[0]
            net = self.nets.get(BRAIN_NET.get(int(st[0])))
            self.c.act(net(self.c.observe()) if net else np.zeros((1, 21)))
            self.c.step(5)
            if each:
                each(self.c.state()[0])
        return self.c.state()[0]

    def reset(self, x, y):
        self.c.set_player(0.0, 0.0, 0.0)
        self.c.respawn(0, x, y, float(np.arctan2(-y, -x)))


def main():
    nets = {k: load(v) for k, v in (a.split('=', 1) for a in sys.argv[1:])}
    s = Sim(nets)
    rng = np.random.default_rng(0)

    s.reset(8, 0)
    fell = []
    z = s.run(10, lambda st: fell.append(st[0] != 0))
    print(f'walk: covered {8 - np.hypot(z[2], z[3]):.2f} m in 10 s, fell={any(fell)}')

    standing = 0
    for i in range(20):
        s.reset(5 + rng.random() * 3, -1 + 2 * rng.random())
        s.run(1 + rng.random())
        t = (s.c.body_pos('z0_torso') + s.c.body_pos('z0_waist_lower')) / 2
        o = np.array([0, 0, 1.6])
        s.c.shoot(*o, *(t - o), PISTOL)
        z = s.run(2)
        standing += z[SF['brain']] == 0 and z[SF['falls']] == 0
    print(f'pistol torso: {standing}/20 on their feet')

    stood = 0
    up_times = []
    for i in range(20):
        s.reset(1.2, 0)
        s.run(0.3 + rng.random())
        s.c.shove(SHOVE, SHOVE_RANGE)
        z = s.run(1.5)
        falls0 = z[SF['falls']]
        was_up = []
        ts = []
        s.run(10, lambda st: (was_up.append(st[0] == 0 and st[4] > 1.0), ts.append(st[0])))
        stood += any(was_up)
        if falls0 > 0 and any(was_up):
            up_times.append(1.5 + 0.025 * was_up.index(True))
    print(f'shove: {stood}/20 up within 10 s; fell-and-got-up times {np.round(up_times, 1).tolist()}')

    got_up = []
    for i in range(10):
        s.reset(3, 0)
        s.run(0.5)
        s.c.set_player(2.0, 0.0, 0.0)
        s.c.shove(2.5 * SHOVE, SHOVE_RANGE)
        s.c.set_player(0.0, 0.0, 0.0)
        t = []
        z0 = s.run(1.5)
        z = s.run(10, lambda st: t.append(st[0]))
        k = next((j for j in range(1, len(t)) if t[j] == 0 and t[j - 1] == 2), None)
        closed = np.hypot(z0[2], z0[3]) - np.hypot(z[2], z[3])
        got_up.append((None if k is None else round(1.5 + 0.025 * k, 1), round(float(closed), 1)))
    print(f'knockdown (87 N*s shove): (back to Walk s, m closed in 10 s) {got_up}')


if __name__ == '__main__':
    main()
