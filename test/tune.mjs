// Gain overrides for tuning runs: TUNE="kTuckHip=1.5,kRiseRate=0.3" becomes [{ i, v }] by reading the
// Tune enum in core/deadweight.cc, so names stay right when gains are added.
import fs from 'fs';

export function tuneOverrides(spec = process.env.TUNE ?? '') {
  if (!spec) return [];
  const src = fs.readFileSync(new URL('../core/deadweight.cc', import.meta.url), 'utf8');
  const body = src.slice(src.indexOf('enum Tune : int {'), src.indexOf('kTuneCount'));
  const names = [...body.matchAll(/^\s*(k\w+),/gm)].map((m) => m[1]);
  return spec.split(',').map((kv) => {
    const [name, v] = kv.split('=');
    const i = names.indexOf(name.trim());
    if (i < 0) throw new Error(`unknown gain ${name}`);
    return { i, v: Number(v) };
  });
}
