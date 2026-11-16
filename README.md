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

## The assist is not physics

Zombies do not balance on their own. While walking or getting up, an external wrench on the torso
and pelvis (`xfrc_applied`) keeps them upright, servos horizontal velocity toward the player, and
carries part of their weight. It is scaled by a `balance` value that drops to 0 when a zombie
falls, so a fallen or dead zombie is a plain ragdoll. Leg damage lowers the PD strength of that
leg and the gait amplitude, and also scales the servo's target speed.
