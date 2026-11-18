# Dead Weight

Browser zombie game prototype. MuJoCo (compiled to WebAssembly) is the only physics engine, and every
zombie moves only by its own joint muscles: a 75 kg body with adult torque limits, hit by rounds that
carry real momentum. Wounds bleed by the litre, take strength and then consciousness, and a downed
zombie keeps dragging itself toward you until the blood runs out.

| Pistol round to the chest | Shotgun blast | Down, it keeps coming (4x speed) |
|---|---|---|
| ![pistol](docs/clips/pistol.gif) | ![shotgun](docs/clips/shotgun.gif) | ![crawl](docs/clips/crawl.gif) |

Clips are recorded headless with `NODE_PATH=$(npm root -g) node scripts/gifclip.mjs <pistol|shotgun|crawl> out.gif`.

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
NODE_PATH=$(npm root -g) node test/stills.mjs out.png 'film:1200;shoot:chest:pistol;film:3000;snap:player,chest'
NODE_PATH=$(npm root -g) node test/neckclip.mjs out.png  # whether head and chest skin cross as the neck bends
NODE_PATH=$(npm root -g) node test/stretch.mjs heat.png   # how much shoulder skin stretches or squeezes
NODE_PATH=$(npm root -g) node test/effectsprof.mjs   # which effects take the main thread's time under fire
NODE_PATH=$(npm root -g) node test/frameprof.mjs     # where the software renderer's frame time goes
node test/poolfloor.mjs                              # overlapping pools spread over one floor
```

`test/filmstrip.mjs` steps the live page by exact sim time, so frames land where they are asked for
however slowly headless Chromium renders. `test/stills.mjs` takes stills from named cameras at
scripted moments (`SCREEN=1920x1080` keeps the middle 640x480 at one pixel per pixel, to judge size
on a real screen). `docs/visceral/` holds the filmstrips of the wound effects.

`npm run bench` and `npm run screenshot` use the globally installed `playwright` package.

## Layout

- `core/deadweight.cc` is the game core: world assembly, zombie brain and controller, flat C ABI.
- `wasm/` holds the committed build output. `npm run build:wasm` rebuilds it. It expects emsdk 4.0.10 and a
  checkout of mujoco-physics at the pinned commit as siblings of this repo (override with `EMSDK` and
  `MUJOCO_SRC`), and builds the MuJoCo static libs into `.build/` on first run.
- `src/core.js` wraps the ABI for both the worker and the Node tests.
- `src/worker.js` steps physics at a fixed 5 ms to wall clock and fires shots the moment they arrive.
  `src/main.js` renders and handles input.
- `src/body.js` fits the skinned body asset to the humanoid's rest pose by body name, and
  `src/zombies.js` drives one bone per MuJoCo body from the physics pose, with three levels of detail
  and a coarse skin that only casts the shadow, and moves and turns the skin of the shoulders and
  neck by their pose-space correctives (`src/correctives.js`) before skinning. The neck bends through
  a helper bone halfway between chest and head.
- `src/hair.js` grows the short crop as skinned fur shells over the scalp, stained from the blood layer.
- `src/gore.js` is the wound ballistics: pooled blood and dust particles, splats on floor and walls
  shaped by the angle they land at, muzzle flash and tracers. `src/pools.js` spreads the blood the core
  says a lying body has lost, alive or dead, as a thin viscous film on a rough, slightly tilted floor, around the
  body that blocks it (one hashed floor field over the whole arena), and draws it with a glossy meniscus that clots from the thin edge in.
  `src/wounds.js` puts wounds on the skinned body: a decal per wound (a dark cavity with a
  normal-mapped rim, or a torn exit), and stains, runs, cloth soak and blood on the hands that press
  a wound, painted into one blood layer per zombie over the whole UV atlas (`src/bloodlayer.js`).
  `src/mist.js` is the aerosol. `src/sfx.js` synthesizes the gunshots and the
  flesh and hard-surface impacts.
- `scripts/build-body.mjs` builds `assets/visual/body.*` from the MakeHuman base mesh (muscle and
  bone relief, fingers curled into a relaxed half fist, hair cover per vertex) and runs
  `scripts/bake-skin.mjs` for the skin, hair line, brows and clothes textures; `scripts/bake-wounds.mjs` draws the wound
  decal atlas. `scripts/fit-shoulders.mjs` fits the shoulders' skin weights over the chest, a
  helper bone halfway between chest and arm, and the arm, to poses dumped by `test/stretch.mjs`,
  into `assets/visual/shoulders.json`, and `scripts/fit-correctives.mjs` fits per-vertex shoulder
  displacements, driven by how each arm is turned against the chest, to the same poses, into
  `assets/visual/correctives.json`. `scripts/fit-neck.mjs` measures and fits the neck the same way
  (poses from `test/stretch.mjs` or `test/neckclip.mjs`), into `assets/visual/neck.json`, against
  the cut test of `test/neckcut.mjs`. `node test/gore.mjs` checks the wound effects, the skinning and their cost with 20
  zombies; `node test/filmstrip.mjs` films a shot.
- `assets/humanoid.xml` is MuJoCo's humanoid (Apache-2.0, see `assets/LICENSE.mujoco`), used as the
  zombie body template.
- `assets/visual/body.*` is derived from the MakeHuman base mesh hm08 (`makehuman/data/3dobjs/base.obj`
  in github.com/makehumancommunity/makehuman), released under CC0 1.0. The textures are generated by
  the bake scripts.

## Muscles only

Zombies move only through their joint motors, capped at an adult male's peak joint torques. No
external force touches a zombie body; `node test/realism.mjs` checks that and seven other limits.
The controller follows Coros, Beaudoin and van de Panne (2009): gravity compensation and a virtual
force on the center of mass delivered through the loaded leg, trunk orientation held by the
loaded hip, and SIMBICON-style swing foot placement from the center of mass's position and
velocity (Yin, Loken and van de Panne 2007). A motion-capture walk cycle sets the stance knee,
the swing foot's clearance and the abdomen's motion. Leg hits weaken that leg's motors, so it
limps. A shotgun blast or repeated hits overwhelm it, the muscles give out and it falls.

## Blood and the floor

Every wound bleeds at a rate set by where it is and how hard it was hit (`kBodyLimbs` in the core).
Limb wounds clot over minutes; chest and belly wounds do not. The blood lost lowers muscle tone
and strength from 15% of the blood volume, takes consciousness between 30% and 40%, and kills at
50%, following the ATLS hemorrhage classes. Untreated, a shotgun blast to the chest kills in about
three and a half minutes and a 9 mm round to it in about fifteen; a round through the thigh clots.

A zombie on the floor that is too hurt to rise stays down. It writhes, curls round its wounds,
lies still and breathes, strains to push up and collapses, rolls onto its side, reaches toward the
player, grabs the player's ankle when it is within reach, and drags itself on its forearms toward
the player. Each zombie leans toward some of these more than others, and what it has just done it
is least likely to do again. The grab is a hand pressed on the player's leg through contact only;
nothing holds it there. As the blood runs out it goes agonal: the stare fixes, the gasps slow, the
limbs still, then it dies.

`zombieState()` carries the blood lost, the bleeding rate, consciousness, the floor activity,
hands on the player and whether it is too hurt to rise; `test/state.mjs` reads the field and
activity names from the core source.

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
