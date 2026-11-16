"""Vectorized walk-toward-goal task on the game's own core, with the game's own hits and shoves.

Each worker process owns one world holding K zombies parked far apart; every zombie is an
independent episode with its own pinned goal."""
import multiprocessing as mp

import numpy as np

from core import BRAINS, LIMBS, PISTOL, SHOTGUN, SHOVE, SHOVE_RANGE, Core

DECISION_DT = 0.025
EPISODE_S = 20.0
SPACING = 40.0
TARGETS = ['torso', 'waist_lower', 'pelvis', 'thigh_right', 'thigh_left', 'shin_right', 'shin_left',
           'foot_right', 'foot_left', 'upper_arm_right', 'upper_arm_left', 'lower_arm_right', 'lower_arm_left']

# Indices into the observation (core/deadweight.cc observe()).
O_HEIGHT, O_UPZ, O_VEL, O_QVEL, O_GOAL, O_DIST, O_TONE, O_PREV = 0, 3, 7, 34, 55, 57, 58, 63
ARMS = slice(15, 21)


def walk_speed(tone_legs):
    return 0.9 * (0.4 + 0.6 * tone_legs)


class WalkTask:
    def __init__(self, k, seed, difficulty):
        self.core = Core(k, 'train/arena.xml')
        self.core.set_external_policy(1)
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.difficulty = difficulty
        self.t = np.zeros(k)
        self.next_goal = np.zeros(k)
        self.next_event = np.zeros(k)
        self.origin = np.array([[SPACING * (i % 8), SPACING * (i // 8)] for i in range(k)], float)
        for i in range(k):
            self.reset(i)

    def reset(self, i):
        r = self.rng
        x, y = self.origin[i]
        self.core.respawn(i, x, y, r.uniform(-np.pi, np.pi))
        if r.random() < 0.4 * self.difficulty:
            limb = r.integers(1, 6)
            self.core.set_strength(i, int(limb), float(r.choice([0.3, 0.5, 0.85, 0.09])))
        self.t[i] = 0
        self.new_goal(i)
        self.next_event[i] = r.uniform(1.0, 4.0)

    def new_goal(self, i):
        r = self.rng
        st = self.core.state()[i]
        ang = r.uniform(-np.pi, np.pi)
        dist = r.uniform(0.0, 0.8) if r.random() < 0.15 else r.uniform(2.0, 12.0)
        self.core.pin_goal(i, float(st[2] + dist * np.cos(ang)), float(st[3] + dist * np.sin(ang)))
        self.next_goal[i] = self.t[i] + r.uniform(4.0, 10.0)

    def perturb(self, i):
        r, c = self.rng, self.core
        roll = r.random()
        if roll < 0.25:
            st = c.state()[i]
            ang = r.uniform(-np.pi, np.pi)
            c.set_player(float(st[2] - np.cos(ang)), float(st[3] - np.sin(ang)), float(ang))
            c.shove(SHOVE * r.uniform(0.5, 1.3), SHOVE_RANGE)
            c.set_player(-1000.0, -1000.0, 0.0)
            return
        impulse = SHOTGUN if roll < 0.4 else PISTOL
        target = c.body_pos(f'z{i}_{TARGETS[r.integers(len(TARGETS))]}')
        ang, dist = r.uniform(-np.pi, np.pi), r.uniform(2.0, 5.0)
        origin = target + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
        origin[2] = r.uniform(0.8, 2.0)
        d = target - origin
        c.shoot(*origin, *d, impulse)

    def step(self, actions):
        c = self.core
        prev_obs = c.observe()
        c.act(actions)
        c.step(int(round(DECISION_DT / 0.005)))
        self.t += DECISION_DT
        obs = c.observe()
        st = c.state()
        rew = self.reward(obs, prev_obs, actions)
        brain = st[:, 0].astype(int)
        term = brain != 0
        rew[term] -= 5.0
        trunc = (self.t >= EPISODE_S) & ~term
        final = obs.copy()
        for i in range(self.k):
            if term[i] or trunc[i] or not np.isfinite(obs[i]).all():
                term[i] |= not np.isfinite(obs[i]).all()
                self.reset(i)
                continue
            if self.t[i] >= self.next_goal[i]:
                self.new_goal(i)
            if self.t[i] >= self.next_event[i]:
                if self.rng.random() < self.difficulty:
                    self.perturb(i)
                self.next_event[i] = self.t[i] + self.rng.uniform(1.0, 4.0)
        return c.observe(), np.nan_to_num(rew).astype(np.float32), term, trunc, np.nan_to_num(final), np.ones(self.k, bool)

    def reward(self, obs, prev, actions):
        g = obs[:, O_GOAL:O_GOAL + 2]
        v = obs[:, O_VEL:O_VEL + 2]
        v_goal = (v * g).sum(1)
        v_lat = np.linalg.norm(v - v_goal[:, None] * g, axis=1)
        legs = np.minimum(obs[:, O_TONE + 1], obs[:, O_TONE + 2])
        v_star = np.where(obs[:, O_DIST] > 0.9, walk_speed(legs), 0.0)
        track = np.exp(-((v_goal - v_star) ** 2 + 0.5 * v_lat ** 2) / 0.08)
        tilt = np.arccos(np.clip(obs[:, O_UPZ], -1, 1))
        upright = np.exp(-np.maximum(0, tilt - 0.25) ** 2 / 0.05)
        a = np.clip(actions, -1, 1)
        smooth = ((a - prev[:, O_PREV:O_PREV + 21]) ** 2).sum(1)
        arms = (a[:, ARMS] ** 2).sum(1)
        qvel = (obs[:, O_QVEL:O_QVEL + 21] ** 2).sum(1)
        return 1.0 + 1.5 * track + 0.3 * g[:, 0] + 0.3 * upright - 0.05 * smooth - 0.05 * arms - 0.0005 * qvel


class GetUpTask:
    """Knock the zombie down with a hard shove, let the core settle it (Fallen), then the policy acts
    while the core holds it in GettingUp. Success is the core's own GettingUp -> Walk transition."""

    def __init__(self, k, seed, difficulty):
        self.core = Core(k, 'train/arena.xml')
        self.core.set_external_policy(1)
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.difficulty = difficulty
        self.t = np.zeros(k)
        self.knocked = np.zeros(k, bool)
        self.prev_brain = np.zeros(k, int)
        self.origin = np.array([[SPACING * (i % 8), SPACING * (i // 8)] for i in range(k)], float)
        for i in range(k):
            self.reset(i)

    def reset(self, i):
        r = self.rng
        x, y = self.origin[i]
        self.core.respawn(i, x, y, r.uniform(-np.pi, np.pi))
        if r.random() < 0.4 * self.difficulty:
            self.core.set_strength(i, int(r.integers(1, 6)), float(r.choice([0.3, 0.5, 0.85])))
        ang = r.uniform(-np.pi, np.pi)
        self.core.pin_goal(i, x + 6 * np.cos(ang), y + 6 * np.sin(ang))
        self.t[i] = 0
        self.knocked[i] = False
        self.prev_brain[i] = 0

    def step(self, actions):
        c = self.core
        st = c.state()
        brain = st[:, 0].astype(int)
        acting = brain == 2
        prev_obs = c.observe()
        a = np.where(acting[:, None], actions, 0.0)
        c.act(a)
        c.step(int(round(DECISION_DT / 0.005)))
        self.t += DECISION_DT
        obs = c.observe()
        nb = c.state()[:, 0].astype(int)
        h = obs[:, O_HEIGHT]
        up = obs[:, O_UPZ]
        smooth = ((np.clip(a, -1, 1) - prev_obs[:, O_PREV:O_PREV + 21]) ** 2).sum(1)
        qvel = (obs[:, O_QVEL:O_QVEL + 21] ** 2).sum(1)
        rew = h / 1.25 + 0.5 * up - 0.02 * smooth - 0.0001 * qvel
        success = acting & (nb == 0)
        fail = acting & (nb != 2) & ~success
        rew = np.where(success, 100.0, rew)
        term = success | fail | ~np.isfinite(obs).all(1)
        trunc = np.zeros(self.k, bool)
        final = obs.copy()
        for i in range(self.k):
            if term[i]:
                if success[i] or self.rng.random() < 0.5 or not np.isfinite(obs[i]).all():
                    self.reset(i)
                continue
            if not self.knocked[i] and nb[i] == 0 and self.t[i] > 0.2:
                st_i = c.state()[i]
                ang = self.rng.uniform(-np.pi, np.pi)
                c.set_player(float(st_i[2] - np.cos(ang)), float(st_i[3] - np.sin(ang)), float(ang))
                c.shove(SHOVE * self.rng.uniform(1.0, 2.5), SHOVE_RANGE)
                c.set_player(-1000.0, -1000.0, 0.0)
                self.knocked[i] = True
            if self.t[i] > 30:
                self.reset(i)
        now = c.state()[:, 0].astype(int) == 2
        return c.observe(), np.where(acting, np.nan_to_num(rew), 0).astype(np.float32), term, trunc, np.nan_to_num(final), now


TASKS = dict(walk=WalkTask, getup=GetUpTask)


def worker(conn, task_name, k, seed, difficulty):
    task = TASKS[task_name](k, seed, difficulty)
    conn.send((task.core.observe(), task.core.state()[:, 0] == (2 if task_name == 'getup' else 0)))
    while True:
        cmd, payload = conn.recv()
        if cmd == 'step':
            conn.send(task.step(payload))
        elif cmd == 'difficulty':
            task.difficulty = payload
        else:
            return


class VecEnv:
    def __init__(self, task, workers, k, seed=0, difficulty=0.0):
        ctx = mp.get_context('fork')
        self.conns, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, task, k, seed + 1000 * w, difficulty), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        first = [c.recv() for c in self.conns]
        self.obs = np.concatenate([f[0] for f in first])
        self.active = np.concatenate([f[1] for f in first])
        self.k = k

    def step(self, actions):
        for w, c in enumerate(self.conns):
            c.send(('step', actions[w * self.k:(w + 1) * self.k]))
        parts = [c.recv() for c in self.conns]
        return [np.concatenate(x) for x in zip(*parts)]

    def set_difficulty(self, d):
        for c in self.conns:
            c.send(('difficulty', d))

    def close(self):
        for c in self.conns:
            c.send(('close', None))
