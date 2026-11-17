"""Checks the trainer against the game's core on one start, policy step by policy step.

  python train/getup/parity.py train/getup/runs/<run>/latest.npz [start] [steps]

Runs the policy three ways: in the core (optimize/dwopt policyobs, built with the core/getup_weights.h
exported from this checkpoint), in MuJoCo on the CPU, and in GetupEnv on MJX. Prints, per step, the
largest observation gap of each against the core. Contacts make the bodies drift apart slowly, so
the first steps should agree to float precision and later ones only closely.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import env as genv  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def load_policy(path):
  z = np.load(path)
  layers = [(z[f"['params']['pi'][{i}]['w']"], z[f"['params']['pi'][{i}]['b']"]) for i in range(3)]
  mean, var = z["['norm']['mean']"], z["['norm']['var']"]

  def act(obs):
    x = np.clip((np.float32(obs) - mean) / np.sqrt(var + 1e-8), -5, 5).astype(np.float32)
    for w, b in layers[:-1]:
      x = np.tanh(x @ w + b)
    return np.clip(x @ layers[-1][0] + layers[-1][1], -1, 1)

  return act


def core_run(start, steps):
  out = subprocess.run([os.path.join(ROOT, 'optimize/dwopt'), 'policyobs', os.path.join(genv.zmodel.DATA, 'starts.txt'), str(start), str(steps)],
                       capture_output=True, text=True, check=True, cwd=ROOT).stdout.split('\n')
  obs = [np.array(line.split()[1:], float) for line in out if line.startswith('obs')]
  act = [np.array(line.split()[1:], float) for line in out if line.startswith('act')]
  return np.array(obs), np.array(act)


def cpu_run(e, policy, start, steps):
  m = e.mj
  d = mujoco.MjData(m)
  d.qpos[:], d.qvel[:] = np.asarray(e.start_qpos[start]), np.asarray(e.start_qvel[start])
  mujoco.mj_forward(m, d)
  scale = e.start_scale[start]
  prev = np.zeros(genv.ACT, np.float32)
  obs_all = []
  for _ in range(steps):
    obs = np.asarray(e.observe(d, scale, jp.asarray(prev)))
    obs_all.append(obs)
    prev = policy(obs)
    mx, target = e.muscles(scale, jp.asarray(prev))
    for f in ('actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange'):
      getattr(m, f)[:] = np.asarray(getattr(mx, f))
    d.ctrl[np.asarray(e.act_id)] = np.asarray(target)
    for _ in range(genv.EVERY):
      mujoco.mj_step(m, d)
  return np.array(obs_all)


def mjx_run(e, policy, start, steps):
  s = e.reset(jax.random.PRNGKey(0))
  d = e.data0.replace(qpos=e.start_qpos[start], qvel=e.start_qvel[start])
  d = genv.mjx.forward(e.mx, d)
  scale = e.start_scale[start]
  s = genv.State(d, scale, jp.zeros(genv.ACT), e.observe(d, scale, jp.zeros(genv.ACT)), s.steps, s.hold, s.key)
  step = jax.jit(e.step)
  obs_all = []
  for _ in range(steps):
    obs_all.append(np.asarray(s.obs))
    s, _, done, _ = step(s, jp.asarray(policy(np.asarray(s.obs))))
    if float(done):
      break
  return np.array(obs_all)


def main():
  ckpt = sys.argv[1]
  start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
  steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12
  e = genv.GetupEnv()
  policy = load_policy(ckpt)
  core_obs, core_act = core_run(start, steps)
  first = np.abs(policy(core_obs[0]) - core_act[0]).max()
  print(f'start {start} ({e.tags[start]}): first command, core network vs checkpoint: {first:.2g}' +
        ('' if first < 1e-4 else '  <- core/getup_weights.h is not this checkpoint; export and rebuild dwopt'))
  cpu_obs = cpu_run(e, policy, start, steps)
  mjx_obs = mjx_run(e, policy, start, steps)
  print('step  t(s)   |obs gap| CPU MuJoCo   MJX')
  for k in range(min(len(core_obs), len(cpu_obs), len(mjx_obs))):
    gap = np.abs(mjx_obs[k] - core_obs[k])
    print(f'{k:4d} {k * genv.EVERY * 0.005:5.3f}   {np.abs(cpu_obs[k] - core_obs[k]).max():.2e}   {gap.max():.2e} (obs {gap.argmax()})')


if __name__ == '__main__':
  main()
