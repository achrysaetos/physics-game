# Light get-up on a GPU

This directory trains a get-up policy for zombies that a light knockdown put on the floor. The game
does not use the policy yet: nothing here is wired into the brain.

## Run it

You need one NVIDIA GPU with a CUDA 13 driver, and Python 3.11 or later.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r train/getup/requirements.txt
python train/getup/train.py --run gpu1
```

The run prints its throughput and the wall time it projects for the whole run. It saves
`train/getup/runs/gpu1/latest.npz` every 50 iterations. At the end it writes
`train/getup/runs/gpu1/getup_weights.h`. To run it longer or shorter, set `--policy-steps`
(default 2e8 policy steps, which is 1e9 physics steps). To stop it at a wall-clock limit, set
`--minutes`.

To put a checkpoint into the core and judge it on the game's own physics:

```sh
python train/getup/export.py train/getup/runs/gpu1/latest.npz core/getup_weights.h
optimize/build.sh                                       # dwopt, with the new weights
optimize/dwopt policyeval train/getup/data/starts.txt 0 200   # stood n/200, by back/side/front
python train/getup/parity.py train/getup/runs/gpu1/latest.npz 0 40
npm run build:wasm && node test/policycost.mjs && node test/realism.mjs
```

`policyeval` runs the policy on the native core. That is the same code and model as the game,
with the brain switched off for the zombie under test. The result is the number to trust. MJX in
float32 is close to the core but is not bit-exact.

Without a GPU, `pip install -r train/getup/requirements-cpu.txt` and then
`python train/getup/train.py --smoke` run the same pipeline on 16 environments for 4 minutes.

## Cost and time

This was not measured on a GPU, because the machine that built it has none. On 4 CPU cores, MJX
runs about 450 physics steps per second. The single-threaded native core runs about 30,000.
On a GPU the cost is set by contacts. The game's body collides with itself, which gives 199
candidate contact pairs per zombie, against about 10 for MJX's usual floor-only humanoid. Expect
something like 50k to 300k physics steps per second on one A100 or H100 with 4096 environments.
For the default 1e9 physics steps:

| GPU throughput (physics steps/s) | Wall time | On-demand cost at about $2 to $4 per GPU-hour |
| --- | --- | --- |
| 300k | about 1 h | $2 to $4 |
| 100k | about 3 h | $6 to $12 |
| 50k | about 6 h | $12 to $24 |

The first iteration also compiles, which takes a few minutes. The run prints the measured
throughput and the projected wall time, so stop it within the first minute if the projection is
off. A reasonable first check is `--minutes 30`, then `policyeval` on that checkpoint.

## What matches the game

| Part | Source |
| --- | --- |
| Model | `data/zombie.xml`, written by `optimize/dwopt exportmodel` from the game's own spec build (`buildWorld` in `core/deadweight.cc`): de Leva masses, the 30 muscles, floor friction, 5 ms step, implicitfast. MJCF rounds to 6 digits, so `model.py` writes all 425 numeric arrays of the game's compiled model (`data/zombie.arrays`) over the compile. |
| Muscles | Each policy step (40 Hz) sets a PD target per joint over its full range. Stiffness, damping and torque cap are `kActuators` × tone × strength, written into the actuator the way `drive()` writes them. Feedforward is zero. Nothing else applies a force or torque. |
| Starts | `data/starts.txt`: 1378 real in-game light knockdowns (1122 on the back, 70 on the side, 186 on the front) (`dwopt harvestlight`, seeds 100000 to 101499; tests use seeds under 100 and tuning uses 1001 and up), taken at the moment the brain decides to get up. Each start keeps its tone and strengths. Tags are back, side or front, from the chest's facing. |
| Hand-off | Held for 0.2 s: chest upright, COM above 0.8 m and within 0.15 m (`kBearOver`) of the feet midpoint, both feet down, hands off the floor, chest speed under 0.6 m/s. The walk controller can take over from this state. Identical in `env.py` (`stand`) and `core/getup_policy.h` (`getupStands`). |
| Policy | Normalized 130-float observation, then two tanh layers of 128, then 30 outputs clipped to [-1, 1]. `core/getup_policy.h` runs the same network in C++. `node test/policycost.mjs` puts all 20 zombies on the policy. On a machine that other jobs shared, a 5 ms step then cost 1315 to 1495 us, against 1175 to 1266 us without the policy, so 13 to 76 us for each network pass. The budget is 1500 us. |

One MJX fix lives in `env.py`. MuJoCo leaves force-clamped actuators out of implicitfast's damping
derivative. MJX 4.0.1 (the jax implementation) keeps them in. A zombie's muscles often sit at
their caps, and with the derivative in, a body flew apart within a few steps. `env.py` patches the
derivative. After the patch, `parity.py` puts MJX within 1e-6 of the core in float64 and within
about 1e-2 in float32 over 1 s. CPU MuJoCo matches the core to 1e-6. MuJoCo Warp
(`mujoco-warp` 4.0.1) loads the model. It is probably faster on contacts, but it needs per-world
muscle parameters and the same derivative check, and neither was verified here.

## Reward

Each policy step adds up these terms:

- The rise in `10 × COM height + 2 × chest uprightness`.
- A pose prior, `0.05 × exp(-d / 0.15)`. Here `d` is the distance to the nearest of 632 reference
  poses (`data/refs.txt`, from `dwopt refdump`). The reference poses are the baked Rise and Sit
  clips (`core/getup.h`) and the CMU subject 140 get-ups (`optimize/data`), each mirrored.
  `d` compares heading-free features: chest height, chest tilt and the 30 joints.
- An effort penalty on joint power.
- A penalty on action changes.
- -0.03 per step, to favor a fast stand.
- On the hand-off, a bonus of 20, plus up to 20 more the sooner it comes.

An episode lasts at most 5 s. A timeout is bootstrapped from the value function and is not
treated as terminal.

The pose prior compares one state against single frames, so it does not judge motion. If the
policy stands but looks wrong, try an adversarial motion prior next: a discriminator on pairs of
states, trained against the same reference poses.

## Files

| File | What it is |
| --- | --- |
| `train.py` | The one command: PPO on MJX, checkpoints, and export at the end. |
| `env.py` | The batched environment: starts, muscles, observation, reward, hand-off. |
| `ppo.py` | PPO in plain JAX and optax. |
| `model.py` | Loads the exported model with the game's exact arrays. |
| `export.py` | Turns a checkpoint into `core/getup_weights.h`. |
| `parity.py` | Compares the core, CPU MuJoCo and MJX, step by step. |
| `data/` | The model, starts and reference poses, regenerated by `optimize/dwopt exportmodel train/getup/data/zombie`, `harvestlight` and `refdump`. |
