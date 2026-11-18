# Learned zombie controller (parked)

For the GPU get-up trainer that matches the current game, see `getup/README.md`.

This directory trains a muscles-only zombie controller with PPO on CPU. The game does not use it:
`core/deadweight.cc` is still the base controller. Work stopped after about 50 minutes of training to
free the CPU, so treat every number below as an early checkpoint.

## What it is

`learned/deadweight.cc` is a drop-in replacement for `core/deadweight.cc`, with the same C ABI and
zombie state layout. It removes the hand-of-god wrench (`xfrc_applied`), the stagger knockdown and
the forced fall on shove. Two small MLPs (90 inputs, two ELU layers of 128, 21 outputs) set the PD
servo targets every 5 physics steps (40 Hz), within the base commit's torque limits:

- `walk` runs in Walk. Each action is an offset of at most 1 rad from a neutral pose (soft knees,
  arms reaching forward).
- `getup` runs in GettingUp. Each action spans the joint's full range, because rising needs deep
  hip and knee flexion.

Brain transitions are physical only. A zombie enters Fallen when its tilt passes 45 degrees or its
torso drops below 0.85 m. It lies limp until it settles, then enters GettingUp, and returns to Walk
once it is upright. GettingUp has no timeout. A shove applies only its impulse and does no damage.
`policy.h` holds the forward pass, and `export.py` generates `policy_weights.inc` from checkpoints.

Training steps the game's own code. `build-native.sh` compiles `learned/deadweight.cc` into a
native shared library, linked against MuJoCo built natively from the same pinned source as the
wasm. `envs.py` drives it through the training hooks (`dw_observe`, `dw_act`, `dw_pin_goal`,
`dw_set_strength`, `dw_set_external_policy`). Perturbations go through the real `dw_shoot` and
`dw_shove`, so the policy sees the game's actual impulses, damage and flinch. One world holds 16
zombies, spaced 40 m apart on a plain floor (`arena.xml`). Each zombie runs its own episode toward
its own pinned goal.

## Run

```sh
MUJOCO_SRC=../mujoco-physics train/build-native.sh
cd train
python3 ppo.py --run walk1 --task walk --minutes 110        # 4 workers x 16 zombies
python3 ppo.py --run getup1 --task getup --minutes 100
python3 evaluate.py walk=checkpoints/walk.pt getup=checkpoints/getup.pt
python3 export.py walk=checkpoints/walk.pt getup=checkpoints/getup.pt
```

To play it, copy `learned/{deadweight.cc,policy.h,policy_weights.inc}` over `core/`, then run
`npm run build:wasm`.

Throughput is about 8k policy steps/s for walk on 4 cores. Two runs at once slow each other down a
lot because their torch threads compete; run them one at a time, or pass `--threads 1`.

## What converged (numbers)

**Walk** (`checkpoints/walk.pt`, run walk1 then walk2 then walk3, about 6M samples). On the game
arena, `evaluate.py` gives:

- walk: covered 5.69 m in 10 s, never fell
- pistol torso: 20/20 on their feet
- shove: 20/20 stayed up. The policy catches a 35 N*s shove, and shoves up to 63 N*s, by stepping.

The wasm judge with this walk policy (`test/realism.mjs`, run while three trainers loaded the CPU)
passed 7 of 8 checks:

```
PASS  walks on its own  covered 5.71 m in 10 s (0.57 m/s, need >= 0.3), fell=false
PASS  pistol torso shot does not floor it  20/20 still on their feet 2 s later ...
PASS  shoved down, it keeps coming  20/20 got going again within 10 s (20 stood up, 0 crawled >= 0.5 m)
PASS  headshot kills ...    PASS  stable under abuse  150 brawls, non-finite 0, new MuJoCo warnings 0
FAIL  20 zombies affordable  1580 us per 5 ms step in Node WASM (need < 1500)
PASS  no hidden hand  largest external force/torque on any zombie body: 0.0 (must be exactly 0)
```

That cost was measured under full training load. The base controller measured 1023 us on an idle
machine. The MLP adds about 4 forward passes per step for 20 zombies. Nobody has timed it idle yet.

`test/hitfeel.mjs` peak displacement versus an unshot twin: torso 3 cm, thigh 7 cm, shin 16 cm,
forearm 12 cm, none fell, and no number of torso shots knocks it down. The native evaluation
reproduced the wasm walk distance (5.69 m against 5.71 m), so the policy transfers.

Two pistol shots to the shins (each leg's strength falls to 0.3) drop it in 5 of 5 trials. A
shotgun to the torso or thigh, six torso shots, and two thigh shots drop it in 0 of 5.

**Getup** (`checkpoints/getup.pt`, getup1 to getup5, about 8M samples) did not converge to
standing.

- A sit-up/torso-height reward stalled in a sitting posture at 0.43 m torso height. The cause was
  partly structural: with the walk policy's 1 rad range around neutral, the hips and knees cannot
  flex far enough to get the feet under the body. Switching to the full joint range fixed that, but
  it never stood up in about 3M more samples.
- It did learn to crawl. After an 87 N*s knockdown with healthy legs, it crawls about 0.4 m/s
  toward the player: 4.0 m in 10 s in every one of 10 trials. With both legs at 0.3 strength (the
  realistic two-shin knockdown) it does not yet crawl. It closed -0.1 to 0 m.

## Still fake or untested

- The gait came from reward shaping (tracking speed, arm-pose penalty, stance-width penalty) with
  no motion reference. The filmstrips show a narrow, upright, fast walk with arms folded at chest
  height. It does not read as a shamble.
- Nothing stands up from the ground yet. A downed zombie either crawls (healthy legs) or lies there
  (crippled legs).
- `test/scenarios.mjs` still tests the base controller. A draft for the new contract was discarded when the work was parked. It said: torso pistol shots
  no longer knock down, a shove must drive the zombie back, two shin shots knock it down, and a
  crawl toward the player counts as recovery.
- Directions for a GPU run: train getup with a reverse curriculum or a motion prior. Train more
  crippled-leg starts. Measure the 20-zombie cost idle. If it is over budget, use explicit wasm SIMD
  intrinsics in `policy.h`, which now only splits each dot product into four partial sums.
