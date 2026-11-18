import fs from 'fs';
import { loadCore } from '../src/core.js';

const asset = (name) => fs.readFileSync(new URL(`../assets/${name}`, import.meta.url), 'utf8');

export async function makeWorld(nzombies) {
  const core = await loadCore();
  core.init(asset('arena.xml'), asset('humanoid.xml'), nzombies);
  core.setPlayer(0, 0, 0);
  return core;
}
