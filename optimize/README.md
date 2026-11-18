# Get-up optimizer

Offline tools for the zombie's get-up and kneel. `dwopt.cc` compiles `core/deadweight.cc` into a
native binary, so every tool here runs the game's own model, muscles, damage and brain. The native
core matches the wasm build: `node optimize/parity.mjs` compares the torso track of one shotgun
knockdown, and `dwopt knockdown 1 12` reproduces `node test/getup.mjs 12` peak heights exactly.

## Build

```sh
optimize/build.sh   # MUJOCO_SRC defaults to ../mujoco-physics, MUJOCO_NATIVE to .build/mujoco-native
```

`build.sh` builds the native MuJoCo into `MUJOCO_NATIVE` on first run.

## Labs

Each lab replays a test's scene natively in seconds. Set `DW_ROOT` to the repo root.
`DW_TUNE="kTuckHip=1.5,kKneelCom=0.7"` overrides gains by their names in the core's `Tune` enum.

| Command | Scene | Prints |
| --- | --- | --- |
| `dwopt knockdown <first> <n>` | `test/getup.mjs` shotgun knockdowns | per seed: stood time, peak chest and hips, furthest stage, brain and stage timeline |
| `dwopt legshot` | `test/reflexes.mjs` leg-shot cases | per case: seconds on one knee |
| `dwopt gauntlet <first> <n>` | `test/scenarios.mjs` brawl gauntlet | recovered share (close to, not bit-equal with, the wasm run) |
| `dwopt roll <starts> <s>` | harvested lying states | how many roll face down with the drag's roll toward a far player; with `DW_STAGE=<n>` (0 Kneel, 1 Track), how many stand from that get-up stage; `DW_EVERY=<steps>` thins its trace |
| `dwopt tuck <starts> <i> <hip> <knee> <push>` | one lying state | hip and chest height under a held tuck pose |
| `dwopt crouch <starts> <i> <pitch> <hip> <knee> <rise>` | a teleported crouch | whether the walk's balance stands it up |
| `dwopt light <first> <n>` | `test/reflexes.mjs` light knockdowns (shove or trip at full strength) | per seed: stood time, peaks, how far into the get-up reference it got (`ref`), the furthest milestone (`reached`: 1 face down, 2 hands and knees, 3 bear, 4 squatting with the hands off, 5 handed to the walk), seconds on each reference, brain and stage timeline |
| `dwopt down <seed> <s> <near>` | `test/reflexes.mjs` shotgun knockdowns, player at the origin or `near` m off | each floor activity as it starts, with blood, consciousness and grip; `DW_FORCE=<n>` holds one activity, `DW_TRACE=<t>` prints breathing from `t` |
| `dwopt drag <starts> <s>` | harvested lying states | army-crawl speed toward the player and the share of time face down (`DW_SPLIT=0/1` halves, `DW_FULL=1` full strength, `DW_ANGLE=<deg>` the player that far off the body's line, alternating sides) |

| `dwopt diag` | the bare model | joint ranges and the hamstring limit, balanced flat-foot squat poses with their torque shares and whether the walk's fall gate accepts them, hip-hinge poses, contact friction |
| `dwopt ffplay <spec> <from> [idx]` | a get-up key spec (`optimize/keys/*.ff`, format in the core above `parseKeys`) played by the core's key player | feature track per 0.2 s and the score; `DW_PITCH=1` segment pitches, `DW_TRACE=1` joint torques |
| `dwopt ffcem <spec> <from> <idx,idx> <out>` | CEM over a spec's numbers (keys starting `!` stay fixed), scored over each start at each `DW_STRENGTHS` (default `1`) | best cost per iteration; writes the best spec to `out` |
| `dwopt wbcstand` | standing still, then a 40 N*s shove | COM and chest height under the whole-body QP (`wbc` in the core) |
| `dwopt keyinfo <keys>` | an authored key file (`optimize/keys/*.keys`) | each key's fitted contacts and misses; `DW_Q=1` adds the joints |
| `dwopt bake <out.h> Name=<keys or tsv>...` (the game's: `Rise=optimize/keys/rise.keys Sit=optimize/keys/sit.keys`) | key files or retargeted mocap (`optimize/data/getup-*.tsv`) | writes the reference table (`core/getup.h`) after checking the left-right mirror |
| `dwopt refframes <clip> <mirror> <every>` | a baked reference, posed frame by frame | stick frames for `view.py` |
| `dwopt trackref <clip> <mirror> <from> <idx> [s]` | the tracked get-up (`trackStep`) from `<from>`; `DW_T0` is where in the reference it starts | COM, chest and reference clock per 0.25 s; `DW_FRAMES` draws it; build with `DWFLAGS=-DWBC_DEBUG` for support, contacts and point goals |
| `dwopt exportmodel <out>` | one zombie on `train/arena.xml`, as the game compiles it | `<out>.xml`, `<out>.arrays` (every numeric array at full precision) and `<out>.json` (addresses, muscle table) for `train/getup`; fails if the MJCF does not recompile to the game's model |
| `dwopt harvestlight <first> <n> <out>` | `dwopt light` knockdowns | appends a start (tagged back, side or front) each time the brain decides to get up |
| `dwopt refdump <out>` | the baked clips and the CMU 140 get-ups, each mirrored | one line of qpos per reference pose, for the trainer's pose prior |
| `dwopt policyobs <starts> <i> <steps>` | the learned get-up (`core/getup_policy.h`) from one start | its observation and command each policy step, for `train/getup/parity.py` |
| `dwopt policyeval <starts> <first> <n>` | the learned get-up on the exact core, brain off for that zombie | per start: time to the hand-off or not; totals by back, side and front |

`DW_COMACC=<s> dwopt light ...`, built with `DWFLAGS=-DWBC_DEBUG_QP`, prints the COM acceleration the whole-body QP plans next to the one that happened, over the first `s` of each tracked rise.

`node test/trackcost.mjs [down] [s]` (with `TUNE=kTrackEvery=4,...`) shoves `down` of 20 zombies over at once and prints the wasm step cost by how many run the tracked get-up.

`<from>` is `supine`, `prone`, `ref:<clip>,<t>` (a baked reference's pose at t, at rest on the floor), `pose:<pelvis lean>,<hip_y>,<knee>,<ankle_y>,<abdomen_y>` (dropped onto the
floor at that pose) or a starts file. From a starts file the muscles take that start's tone and
strength (`DW_FULL=1`: full); `DW_CAP` scales them further. `DW_HOLD` is how long the last key is held
and scored, `DW_LIMIT` caps the run, `DW_PART=1` scores a spec that does not end standing on its
goals alone.

`DW_FRAMES=<steps>` on `knockdown`, `legshot` (with `DW_CASE`), `roll` (with `DW_IDX`), `tuck` and
`ffplay` prints stick-figure frames instead. Draw them with
`... | python3 optimize/view.py out.png "title"`.

## Gain search

`cma.py` runs CMA-ES over a parameter file (`name init sigma lo hi` per line), scoring each candidate
with a lab. It copies the binary into the run directory, checkpoints every generation to
`state.json`, and resumes when rerun.

```sh
python3 optimize/cma.py optimize/bear.params optimize/runs/bear1 40          # knockdowns 1001-1032
CMA_LAB=legshot python3 optimize/cma.py optimize/kneel2.params optimize/runs/kneel4 40
CMA_LAB=roll python3 optimize/cma.py optimize/roll.params optimize/runs/roll1 40
CMA_LAB=drag python3 optimize/cma.py optimize/drag.params optimize/runs/drag2 40   # hurt, full strength, player 75 deg off
python3 optimize/apply.py optimize/runs/kneel4/state.json                     # write the best into the core
```

Knockdown training seeds start at 1001, so the tests' seeds 1 to 12 stay held out. After `apply.py`,
rebuild the wasm (`npm run build:wasm`) and rerun the tests.

## Trajectory optimization

`dwopt plan` is the first approach: MPPI (default) or iLQR (`DW_ILQR=1`, with exact block finite
differences under `DW_BLOCKFD=1`) over muscle PD targets, through phase waypoints from lying to
standing (`DW_PHASED=1`). `dwopt harvest` writes the lying states it plans from
(`data/starts.txt`). `dwopt track` follows a plan with time-varying LQR gains. `dwopt export` writes
a reference library header. `sweep.sh` and `continue.sh` run settings sweeps and strength
continuation. `progress.tsv` logs what each attempt found.
