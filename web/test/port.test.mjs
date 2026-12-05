// Checks the JavaScript trainer against the trees the native program recorded: same split
// features, thresholds, covers and leaf values, bit for bit. Run: node web/test/port.test.mjs
import { readFileSync } from 'node:fs';
import { Booster, expDet, logDet, shap, shapBrute, margin } from '../src/boost.js';

const rec = JSON.parse(readFileSync(new URL('../src/recorded.json', import.meta.url)));
let failures = 0;
const check = (ok, msg) => { if (!ok) { failures++; console.error('FAIL ' + msg); } };

for (const x of [-30, -2.5, -0.1, 0, 0.7, 3, 40]) check(Math.abs(expDet(x) - Math.exp(x)) <= 4e-16 * Math.exp(x), 'exp ' + x);
for (const x of [1e-300, 0.3, 1, 2, 7.5, 1e200]) check(Math.abs(logDet(x) - Math.log(x)) <= 4e-16 * Math.abs(Math.log(x)) + 1e-300, 'log ' + x);

for (const preset of rec.presets) {
  const b = new Booster(preset.points, rec.params);
  check(b.base === preset.base, `${preset.name}: base ${b.base} vs ${preset.base}`);
  let same = 0;
  for (let t = 0; t < preset.trees.length; t++) {
    const mine = b.step(), theirs = preset.trees[t];
    const eq = JSON.stringify(mine) === JSON.stringify(theirs);
    check(eq, `${preset.name}: tree ${t} differs\n  js     ${JSON.stringify(mine).slice(0, 300)}\n  native ${JSON.stringify(theirs).slice(0, 300)}`);
    if (!eq) break;
    same++;
  }
  // TreeSHAP on the recorded model: additivity, and the brute-force Shapley values, at every
  // round count (deep trees reuse both features along a path) and on a grid of points.
  const probes = preset.points.slice(0, 20).map((p) => [p[0], p[1]]);
  for (let i = 0; i <= 6; i++) for (let j = 0; j <= 6; j++) probes.push([-1.2 + 0.4 * i, -1.2 + 0.4 * j]);
  for (const rounds of [1, 2, Math.ceil(preset.trees.length / 2), preset.trees.length]) {
    for (const [x, y] of probes) {
      const s = shap(preset.base, preset.trees, x, y, rounds);
      const b = shapBrute(preset.base, preset.trees, x, y, rounds);
      const m = margin(preset.base, preset.trees, x, y, rounds);
      const tol = 1e-9 * (1 + Math.abs(m));
      check(Math.abs(s.bias + s.phi[0] + s.phi[1] - m) <= tol, `${preset.name}: SHAP additivity`);
      check(Math.abs(s.phi[0] - b.phi[0]) <= tol && Math.abs(s.phi[1] - b.phi[1]) <= tol &&
        Math.abs(s.bias - b.bias) <= tol, `${preset.name}: TreeSHAP ${s.phi} vs brute force ${b.phi}`);
    }
  }
  console.log(`${preset.name}: ${same}/${preset.trees.length} trees identical to the native recording`);
}
if (failures) { console.error(`${failures} failure(s)`); process.exit(1); }
console.log('port matches the native trainer');
