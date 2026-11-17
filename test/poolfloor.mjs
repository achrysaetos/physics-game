// Two pools laid over the same spot from patches centered in different places spread over one
// floor: the same blood poured at the same point wets the same cells to the same depth.
// usage: node test/poolfloor.mjs
import { createPools } from '../src/pools.js';

const scene = { add() {} };
const spread = (cx, cy) => {
  const P = createPools(scene, 1);
  P.start(0, cx, cy, 0);
  for (let t = 0; t < 400; t++) {
    if (t < 200) P.pour(0, 0.1, 0.1, 2e-6);
    P.update(0.05, 1e9);
  }
  return P;
};
const a = spread(0, 0), b = spread(0.37, -0.21);
let both = 0, either = 0, worst = 0;
for (let x = -0.6; x <= 0.6; x += 0.01) {
  for (let y = -0.6; y <= 0.6; y += 0.01) {
    const ha = a.depthAt(x, y), hb = b.depthAt(x, y);
    if (ha > 8e-5 || hb > 8e-5) either++;
    if (ha > 8e-5 && hb > 8e-5) both++;
    worst = Math.max(worst, Math.abs(ha - hb));
  }
}
const ok = either > 100 && both / either > 0.98 && worst < 1e-4;
console.log(`${ok ? 'PASS' : 'FAIL'}  one floor under overlapping pools  ${both} of ${either} wet points wet in both pools, depths differ by up to ${(1000 * worst).toFixed(3)} mm (need > 98% shared, < 0.1 mm)`);
process.exit(ok ? 0 : 1);
