"""Light get-up environment on MJX: the game's model, muscles and knockdown states, batched.

One env is one zombie lying where a light knockdown in the game left it (data/starts.txt, from
`dwopt harvestlight`). Every EVERY physics steps the policy sets a PD target per joint; stiffness,
damping and torque cap are the game's (core/deadweight.cc kActuators) times that zombie's tone and
strength, written into the actuator the way drive() writes them. Nothing else pushes the body.

The episode ends when the hand-off holds (balanced stand the walk controller can take) or after
EPISODE_S. core/getup_policy.h computes the same observation and hand-off in C++; parity.py checks
the two agree.
"""
import dataclasses
import os

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import derivative as mjx_derivative
from mujoco.mjx._src.types import BiasType

import model as zmodel

ACT = 30
OBS = 1 + 3 + ACT + 3 + 3 + ACT + ACT + ACT
EVERY = 5  # physics steps per policy step: 40 Hz at the game's 5 ms
EPISODE_S = 5.0
HOLD_STEPS = 8  # policy steps the hand-off must hold (0.2 s)

# Hand-off to the walk controller: torso upright, COM high and over the feet, both feet down, hands
# off the floor, nearly still. Mirrors getupHandOff() in core/getup_policy.h.
STAND_COM = 0.80  # m; standing COM is 0.89
STAND_UP = 0.80  # torso z axis' world z
STAND_OVER = 0.15  # m, COM to feet midpoint (kBearOver)
FOOT_DOWN = 0.08  # m, foot body origin; standing is 0.027
HAND_UP = 0.50  # m
STAND_SPEED = 0.6  # m/s, torso


_deriv_smooth_vel = mjx_derivative.deriv_smooth_vel


def _deriv_without_clamped(m, d):
  """implicitfast's damping derivative as MuJoCo computes it: without force-clamped actuators.

  MJX 4.0.1 (jax) keeps them, which at a muscle's torque cap integrates damping that is not there;
  the game's muscles hit their caps often enough for that to throw a body around in one step.
  """
  qderiv = _deriv_smooth_vel(m, d)
  f, lo, hi = d.actuator_force, m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]
  clamped = (m.actuator_forcelimited != 0) & ((f <= lo) | (f >= hi))
  vel = m.actuator_biasprm[:, 2] * (m.actuator_biastype == BiasType.AFFINE) * clamped
  moment = d._impl.actuator_moment
  return qderiv - moment.T @ (moment * vel[:, None])


mjx_derivative.deriv_smooth_vel = _deriv_without_clamped


def read_starts(path):
  qpos, qvel, scale, tags = [], [], [], []
  with open(path) as f:
    for line in f:
      v = line.split()
      if len(v) != 1 + 37 + 36 + 30 + 1:
        continue
      x = np.array(v[1:], np.float64)
      qpos.append(x[:37])
      qvel.append(x[37:73])
      scale.append(x[73:103] * x[103])
      tags.append(v[0].split('-')[0])
  return np.array(qpos), np.array(qvel), np.array(scale), tags


def read_refs(path):
  rows = [line.split() for line in open(path)]
  return np.array([[float(x) for x in r[3:]] for r in rows])


def quat_rows(q):
  """Rotation matrix of a (w, x, y, z) quaternion."""
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  return jp.stack([
      jp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
      jp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
      jp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
  ], -2)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class State:
  data: mjx.Data
  scale: jax.Array  # tone * strength per actuator
  prev: jax.Array  # last action
  obs: jax.Array
  steps: jax.Array  # policy steps this episode
  hold: jax.Array  # policy steps the hand-off has held
  key: jax.Array


class GetupEnv:

  def __init__(self, starts=os.path.join(zmodel.DATA, 'starts.txt'), refs=os.path.join(zmodel.DATA, 'refs.txt')):
    self.mj, meta, _ = zmodel.load()
    self.mx = mjx.put_model(self.mj, impl='jax')
    acts = meta['actuators']
    self.act_id = jp.array([a['id'] for a in acts])
    self.jq = jp.array([a['qpos'] for a in acts])
    self.jd = jp.array([a['dof'] for a in acts])
    self.gear = jp.array([a['gear'] for a in acts])
    self.kp = jp.array([a['kp'] for a in acts])
    self.kd = jp.array([a['kd'] for a in acts])
    self.cap = jp.array([a['max_torque'] for a in acts])
    rng = np.array([a['range'] for a in acts])
    self.lo, self.hi = jp.array(rng[:, 0]), jp.array(rng[:, 1])
    b = meta['body']
    self.torso, self.feet, self.hands = b['torso'], jp.array([b['foot_right'], b['foot_left']]), jp.array([b['hand_right'], b['hand_left']])
    self.zdof = jp.arange(meta['dof'], meta['dof'] + 36)
    qpos, qvel, scale, self.tags = read_starts(starts)
    self.start_qpos, self.start_qvel, self.start_scale = jp.array(qpos), jp.array(qvel), jp.array(scale)
    self.ref = self.features(jp.array(read_refs(refs)))
    self.data0 = mjx.make_data(self.mx)
    self.episode_steps = int(round(EPISODE_S / (EVERY * self.mj.opt.timestep)))

  # --- what the policy sees -------------------------------------------------------------------
  def observe(self, d, scale, prev):
    q = d.qpos
    R = quat_rows(q[3:7])
    return jp.concatenate([
        q[2:3],
        -R[2],  # gravity in the chest's frame
        q[self.jq],
        R.T @ d.qvel[0:3],
        d.qvel[3:6],
        0.1 * d.qvel[self.jd],
        scale,
        prev,
    ])

  def features(self, qpos):
    """Heading-free pose: chest height, its tilt, the joints. qpos is (..., 37)."""
    R = quat_rows(qpos[..., 3:7])
    return jp.concatenate([2 * qpos[..., 2:3], -R[..., 2, :], qpos[..., self.jq]], -1)

  # --- muscles ----------------------------------------------------------------------------------
  def muscles(self, scale, action):
    """Actuator fields for a policy action, as drive() in core/deadweight.cc sets them."""
    m = self.mx
    kp, kd, cap = self.kp * scale, self.kd * scale, self.cap * scale
    g = self.gear
    gain = m.actuator_gainprm.at[self.act_id, 0].set(kp / g)
    bias = m.actuator_biasprm.at[self.act_id, 0].set(0.0)
    bias = bias.at[self.act_id, 1].set(-kp / (g * g)).at[self.act_id, 2].set(-kd / (g * g))
    force = m.actuator_forcerange.at[self.act_id, 0].set(-cap / g).at[self.act_id, 1].set(cap / g)
    target = self.lo + 0.5 * (jp.clip(action, -1, 1) + 1) * (self.hi - self.lo)
    return m.replace(actuator_gainprm=gain, actuator_biasprm=bias, actuator_forcerange=force), target

  # --- hand-off -----------------------------------------------------------------------------------
  def stand(self, d):
    com = d.subtree_com[self.torso]
    up = d.xmat[self.torso][2, 2]
    feet = d.xpos[self.feet]
    mid = feet[:, :2].mean(0)
    return ((up > STAND_UP) & (com[2] > STAND_COM) & (jp.linalg.norm(com[:2] - mid) < STAND_OVER)
            & jp.all(feet[:, 2] < FOOT_DOWN) & jp.all(d.xpos[self.hands][:, 2] > HAND_UP)
            & (jp.linalg.norm(d.qvel[0:3]) < STAND_SPEED))

  # --- episode ------------------------------------------------------------------------------------
  def reset(self, key):
    key, pick = jax.random.split(key)
    i = jax.random.randint(pick, (), 0, self.start_qpos.shape[0])
    d = self.data0.replace(qpos=self.start_qpos[i], qvel=self.start_qvel[i])
    d = mjx.forward(self.mx, d)
    scale = self.start_scale[i]
    prev = jp.zeros(ACT)
    zero = jp.zeros((), jp.int32)
    return State(d, scale, prev, self.observe(d, scale, prev), zero, zero, key)

  def step(self, s, action):
    """One policy step. Returns the next state (reset if the episode ended), reward, done, info."""
    action = jp.clip(action, -1, 1)
    m, target = self.muscles(s.scale, action)
    d0 = s.data.replace(ctrl=s.data.ctrl.at[self.act_id].set(target))

    def physics(d, _):
      d = mjx.step(m, d)
      power = jp.sum(jp.abs(d.qfrc_actuator[self.zdof] * d.qvel[self.zdof]))
      return d, power

    d, power = jax.lax.scan(physics, d0, None, length=EVERY)
    steps = s.steps + 1
    stand = self.stand(d)
    hold = jp.where(stand, s.hold + 1, 0)
    success = hold >= HOLD_STEPS
    timeout = steps >= self.episode_steps
    bad = ~jp.all(jp.isfinite(d.qpos))

    reward, parts = self.reward(s.data, d, action, s.prev, power.mean(), success, steps)
    done = success | timeout | bad
    obs = self.observe(d, s.scale, action)
    key, k = jax.random.split(s.key)
    nxt = State(d, s.scale, action, obs, steps, hold, key)
    fresh = self.reset(k)
    out = jax.tree.map(lambda a, b: jp.where(done, a, b), fresh, nxt)
    info = dict(parts, success=success.astype(jp.float32), truncated=(timeout & ~success & ~bad).astype(jp.float32),
                final_obs=obs, stand=stand.astype(jp.float32), com=d.subtree_com[self.torso][2])
    return out, jp.where(bad, -10.0, reward), done.astype(jp.float32), info

  def reward(self, d0, d, action, prev, power, success, steps):
    """Progress up, a pose prior from the reference get-ups, effort, and the stand itself."""
    def potential(dd):
      return 10 * dd.subtree_com[self.torso][2] + 2 * dd.xmat[self.torso][2, 2]

    progress = potential(d) - potential(d0)
    f = self.features(d.qpos)
    gap = jp.min(jp.mean((self.ref - f) ** 2, -1))
    prior = 0.05 * jp.exp(-gap / 0.15)
    effort = -5e-6 * power
    smooth = -0.05 * jp.mean((action - prev) ** 2)
    time = -0.03
    bonus = jp.where(success, 20.0 + 20.0 * (1 - steps / self.episode_steps), 0.0)
    parts = dict(progress=progress, prior=prior, effort=effort, smooth=smooth, bonus=bonus)
    return progress + prior + effort + smooth + time + bonus, parts
