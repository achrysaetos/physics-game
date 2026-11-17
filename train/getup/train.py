"""Train the light get-up policy. One command on one GPU:

  python train/getup/train.py --run gpu1

--smoke runs a few minutes on CPU with a handful of envs to prove the pipeline end to end. The run
prints its measured throughput and the wall time projected for --policy-steps, writes checkpoints
to train/getup/runs/<run>/, and at the end exports the policy for the core (export.py).
"""
import argparse
import dataclasses
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402
import numpy as np  # noqa: E402

import env as genv  # noqa: E402
import export  # noqa: E402
import ppo  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def save(path, ts, it, steps):
  flat = {}
  for k, v in jax.tree_util.tree_flatten_with_path({'params': ts['params'], 'norm': ts['norm']})[0]:
    flat[jax.tree_util.keystr(k)] = np.asarray(v)
  np.savez(path, iteration=it, policy_steps=steps, **flat)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--run', default='getup')
  ap.add_argument('--smoke', action='store_true', help='CPU, 16 envs, stop after --minutes')
  ap.add_argument('--envs', type=int)
  ap.add_argument('--policy-steps', type=float, default=2e8, help='total policy steps (x5 physics steps)')
  ap.add_argument('--minutes', type=float, default=0, help='stop after this long (0: run to --policy-steps)')
  ap.add_argument('--every', type=int, default=50, help='iterations between checkpoints')
  ap.add_argument('--seed', type=int, default=0)
  a = ap.parse_args()

  cfg = ppo.Config()
  if a.smoke:
    cfg = dataclasses.replace(cfg, envs=16, unroll=16, minibatches=4)
    a.minutes = a.minutes or 4
    a.every = 2
  if a.envs:
    cfg = dataclasses.replace(cfg, envs=a.envs)
  out = os.path.join(HERE, 'runs', a.run)
  os.makedirs(out, exist_ok=True)

  print(f'jax {jax.__version__} on {jax.devices()}; envs {cfg.envs}, unroll {cfg.unroll}', flush=True)
  t0 = time.time()
  env = genv.GetupEnv()
  print(f'{env.start_qpos.shape[0]} starts ({", ".join(f"{t} {env.tags.count(t)}" for t in ("back", "side", "front"))}), '
        f'{env.ref.shape[0]} reference poses, episode {genv.EPISODE_S} s', flush=True)
  trainer = ppo.PPO(env, cfg)
  ts = trainer.start(jax.random.PRNGKey(a.seed))
  per_iter = cfg.envs * cfg.unroll
  iters = int(np.ceil(a.policy_steps / per_iter))
  steps, it, timed, timed_steps = 0, 0, None, 0
  while it < iters:
    ts, m = trainer.iterate(ts)
    m = jax.device_get(m)
    it += 1
    steps += per_iter
    now = time.time()
    if it == 1:
      print(f'compiled and ran the first iteration in {now - t0:.0f} s', flush=True)
      timed = now
    else:
      timed_steps += per_iter
    rate = timed_steps / (now - timed) if timed_steps else 0
    eta = (iters - it) * per_iter / rate / 3600 if rate else float('nan')
    print(f'it {it:5d} steps {steps:.3g} | {rate:7.0f} policy steps/s ({5 * rate:.0f} physics) | reward/step {m["reward"]:+.3f} '
          f'progress {m["progress"]:+.4f} prior {m["prior"]:.4f} effort {m["effort"]:+.4f} | episodes {int(m["episodes"])} '
          f'stood {int(m["stands"])} | com {m["com"]:.2f} | std {m["std"]:.2f} vloss {m["value_loss"]:.3f} | '
          f'{eta:.2f} h to {a.policy_steps:.2g}', flush=True)
    if it % a.every == 0 or it == iters:
      save(os.path.join(out, 'latest.npz'), ts, it, steps)
    if a.minutes and now - t0 > 60 * a.minutes:
      print(f'stopping after {a.minutes:g} min', flush=True)
      break
  save(os.path.join(out, 'latest.npz'), ts, it, steps)
  header = os.path.join(out, 'getup_weights.h')
  export.write(os.path.join(out, 'latest.npz'), header)
  print(f'checkpoint {os.path.join(out, "latest.npz")}, core weights {header}', flush=True)


if __name__ == '__main__':
  main()
