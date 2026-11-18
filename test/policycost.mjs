// Price of the learned get-up (core/getup_policy.h) in WASM: 20 zombies stepping as in the game,
// with and without all 20 running the policy at its 40 Hz (one network pass per zombie every 5th
// step). The policy is not wired into the brain, so it is called beside the step here.
// usage: node test/policycost.mjs [seconds]
import fs from 'fs';
import createModule from '../wasm/deadweight.mjs';

const BUDGET = 1500;  // us per 5 ms step for 20 zombies, as test/realism.mjs
const EVERY = 5;
const seconds = Number(process.argv[2] ?? 4), steps = Math.round(seconds / 0.005);
const asset = (name) => fs.readFileSync(new URL(`../assets/${name}`, import.meta.url), 'utf8');

const M = await createModule();
const str = (s) => M.stringToNewUTF8(s);
if (M._dw_init(str(asset('arena.xml')), str(asset('humanoid.xml')), 20) < 0) throw new Error(M.UTF8ToString(M._dw_error()));
M._dw_set_player(0, 0, 0);
M._dw_step(200);

function run(policy) {
  const t0 = performance.now();
  for (let i = 0; i < steps; i++) {
    if (policy && i % EVERY === 0) for (let z = 0; z < 20; z++) M._dw_getup_policy(z);
    M._dw_step(1);
  }
  return ((performance.now() - t0) * 1000) / steps;
}

run(false);
const base = run(false), withPolicy = run(true);
const pass = (withPolicy - base) * EVERY / 20;
console.log(`20 zombies: ${base.toFixed(0)} us per step without, ${withPolicy.toFixed(0)} us with all 20 on the policy (+${(withPolicy - base).toFixed(0)} us, ${pass.toFixed(1)} us per network pass)`);
console.log(withPolicy < BUDGET ? `within the ${BUDGET} us budget` : `OVER the ${BUDGET} us budget`);
process.exit(withPolicy < BUDGET ? 0 : 1);
