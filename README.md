# Dead Weight

Browser zombie game prototype. MuJoCo (compiled to WebAssembly) is the only physics engine.
Milestone 1 has one active-ragdoll zombie that walks toward you on its own muscles, staggers when
shot or shoved, falls to a shotgun, crawls when it cannot stand, and limps after a leg shot.

## Run

```sh
npm install
npm start            # http://localhost:8080/  (?bench=N spawns N zombies)
```

Click to lock the mouse. WASD moves. Left click fires the pistol (1 and 2 pick the left-click weapon),
right click fires the shotgun as nine pellets, E shoves, R respawns the zombie in front of you.

## Verify

```sh
npm test             # Node scenario checks against the wasm core
npm run bench        # Node and headless Chromium per-step cost; rewrites docs/m1-results.md
npm run screenshot   # headless Chromium screenshot to docs/m1-screenshot.png
NODE_PATH=$(npm root -g) node test/gore.mjs        # wound ballistics checks and effect cost, 20 zombies
NODE_PATH=$(npm root -g) node test/filmstrip.mjs torso shotgun out.png 4 1 side
```

`test/filmstrip.mjs` steps the live page by exact sim time, so frames land where they are asked for
however slowly headless Chromium renders. `docs/visceral/` holds the filmstrips of the wound effects.

`npm run bench` and `npm run screenshot` use the globally installed `playwright` package.

## Layout

- `core/deadweight.cc` is the game core: world assembly, zombie brain and controller, flat C ABI.
- `wasm/` holds the committed build output. `npm run build:wasm` rebuilds it. It expects emsdk 4.0.10 and a
  checkout of mujoco-physics at the pinned commit as siblings of this repo (override with `EMSDK` and
  `MUJOCO_SRC`), and builds the MuJoCo static libs into `.build/` on first run.
- `src/core.js` wraps the ABI for both the worker and the Node tests.
- `src/worker.js` steps physics at a fixed 5 ms to wall clock and fires shots the moment they arrive.
  `src/main.js` renders and handles input.
- `src/gore.js` is the wound ballistics: wounds painted into each segment's own texture, pooled blood
  and dust particles, splats on floor and walls, pools under bodies that lie still, muzzle flash and
  tracers. `src/sfx.js` synthesizes the gunshots and the flesh and hard-surface impacts.
- `assets/humanoid.xml` is MuJoCo's humanoid (Apache-2.0, see `assets/LICENSE.mujoco`), used as the
  zombie body template.

## Muscles only

Zombies move only through their joint motors, capped at an adult male's peak joint torques. No
external force touches a zombie body; `node test/realism.mjs` checks that and seven other limits.
The controller follows Coros, Beaudoin and van de Panne (2009): gravity compensation and a virtual
force on the center of mass delivered through the loaded leg, trunk orientation held by the
loaded hip, and SIMBICON-style swing foot placement from the center of mass's position and
velocity (Yin, Loken and van de Panne 2007). A motion-capture walk cycle sets the stance knee,
the swing foot's clearance and the abdomen's motion. Leg hits weaken that leg's motors, so it
limps. A shotgun blast or repeated hits overwhelm it, the muscles give out and it falls. Down on
its back with working legs it tries the motion-capture get-up once, then crawls on hands and knees.

- `test/realism.mjs` is the realism judge. `test/gaitlab.mjs` is the tuning bench for the
  controller's gains. `test/scenefilm.mjs` films a scripted scene at exact sim times.
- `scripts/retarget.mjs` downloads the clips, fits the humanoid's joints to them and writes
  `core/clips.h`. `node scripts/retarget.mjs --view Walk out.png` draws the source and the fit
  side by side.

Motion capture comes from the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu),
which is free for all uses: subject 2 trial 1 (walk) and subject 140 trial 4 (getting up from
the floor), through the BVH conversion at github.com/una-dinosauria/cmu-mocap. "The data used in
this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF
EIA-0196217."
