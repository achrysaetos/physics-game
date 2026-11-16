# Dead Weight

Browser zombie game prototype. MuJoCo (compiled to WebAssembly) is the only physics engine.
Milestone 1 has one active-ragdoll zombie that walks toward you, falls when shot or shoved,
gets up, and limps after a leg shot.

## Run

```sh
npm install
npm start            # http://localhost:8080/  (?bench=N spawns N zombies)
```

Click to lock the mouse. WASD moves, click shoots, E shoves, R respawns the zombie in front of you.

## Verify

```sh
npm test             # Node scenario checks against the wasm core
npm run bench        # Node and headless Chromium per-step cost; rewrites docs/m1-results.md
npm run screenshot   # headless Chromium screenshot to docs/m1-screenshot.png
```

`npm run bench` and `npm run screenshot` use the globally installed `playwright` package.

## Layout

- `core/deadweight.cc` is the game core: world assembly, zombie brain and controller, flat C ABI.
- `wasm/` holds the committed build output. `npm run build:wasm` rebuilds it. It expects emsdk 4.0.10 and a
  checkout of mujoco-physics at the pinned commit as siblings of this repo (override with `EMSDK` and
  `MUJOCO_SRC`), and builds the MuJoCo static libs into `.build/` on first run.
- `src/core.js` wraps the ABI for both the worker and the Node tests.
- `src/worker.js` steps physics at a fixed 5 ms to wall clock. `src/main.js` renders and handles input.
- `assets/humanoid.xml` is MuJoCo's humanoid (Apache-2.0, see `assets/LICENSE.mujoco`), used as the
  zombie body template.

## Muscles only

A zombie moves only through its 21 joint motors, each a PD servo capped at an adult male's peak joint
torque. Nothing else pushes on its bodies: no external wrench, no velocity edits, no welds. A shot
delivers the round's real momentum, cuts the hit limb's strength, and briefly drops that limb's
muscle tone (a flinch); any stagger or fall is the controller failing to absorb it.

Two learned policies choose the servo targets 40 times a second: `walk` (head for the player, keep
balance under hits and shoves, limp on damaged legs) and `getup` (rise from the ground after a fall).
Both are small MLPs whose weights are compiled into the core from `core/policy_weights.inc`.

## Training

`train/` trains the policies with PPO on the game's own core, built natively, so the trained
policy sees exactly the physics and hit logic the game runs.

```sh
train/build-native.sh                                  # core/deadweight.cc -> train/native/libdeadweight.so
python3 train/ppo.py --run walk1 --task walk --minutes 110
python3 train/ppo.py --run getup1 --task getup --minutes 120
python3 train/evaluate.py walk=train/runs/walk1/latest.pt getup=train/runs/getup1/latest.pt
python3 train/export.py walk=<ckpt> getup=<ckpt>      # rewrites core/policy_weights.inc
npm run build:wasm
```
