// Renders a scripted scene as a grid of frames at exact sim times, from a side camera that follows
// the zombie. Unlike test/filmstrip.mjs (the live page, wall clock), frames here are deterministic.
// usage: NODE_PATH=$(npm root -g) node test/scenefilm.mjs <scene> <out.png>
import { createRequire } from 'module';
import { spawn } from 'child_process';
import { PISTOL_IMPULSE, SHOTGUN_IMPULSE, SHOVE_IMPULSE } from '../src/core.js';
import { tuneOverrides } from './tune.mjs';
import { knockdownPlan, lightPlan } from './getup.mjs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const range = (from, step, n) => Array.from({ length: n }, (_, i) => +(from + i * step).toFixed(3));
const start = [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: 5, y: 0, yaw: Math.PI }];
const side = { follow: true, eye: [0.4, -3.2, 1.0] };
const SCENES = {
  walk: { ...side, events: start, frames: range(1, 0.1, 12), title: 'walking, 0.1 s apart' },
  'pistol-torso': { ...side, events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: PISTOL_IMPULSE }], frames: range(1.45, 0.05, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the chest at 1.50 s` },
  'pistol-thigh': { ...side, events: [...start, { t: 1.5, type: 'shoot', body: 'thigh_left', child: 'shin_left', impulse: PISTOL_IMPULSE }], frames: range(1.45, 0.1, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the left thigh at 1.50 s` },
  'shotgun-torso': { ...side, events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }], frames: range(1.45, 0.1, 12), title: `shotgun ${SHOTGUN_IMPULSE} N*s to the chest at 1.50 s` },
  'shove-front': { ...side, events: [...start, { t: 1.5, type: 'shove', from: Math.PI, impulse: SHOVE_IMPULSE, restore: [0, 0] }], frames: range(1.45, 0.1, 12), title: `${SHOVE_IMPULSE} N*s shove backward at 1.50 s` },
  'shove-back': { ...side, events: [...start, { t: 1.5, type: 'shove', from: 0, impulse: SHOVE_IMPULSE, restore: [0, 0] }], frames: range(1.45, 0.1, 12), title: `${SHOVE_IMPULSE} N*s shove from behind at 1.50 s` },
  'pistol-gut': { ...side, eye: [-2.0, -2.2, 1.3], events: [...start, { t: 1.5, type: 'shoot', body: 'waist_lower', impulse: PISTOL_IMPULSE }], frames: range(1.45, 0.15, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the gut at 1.50 s` },
  'pistol-arm': { ...side, eye: [-2.0, -2.2, 1.3], events: [...start, { t: 1.5, type: 'shoot', body: 'upper_arm_right', child: 'lower_arm_right', impulse: PISTOL_IMPULSE }], frames: range(1.45, 0.15, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the right upper arm at 1.50 s` },
  'shotgun-writhe': { ...side, eye: [0.9, -2.4, 1.3], lookZ: 0.3, events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }], frames: range(1.45, 0.3, 12), title: `shotgun ${SHOTGUN_IMPULSE} N*s to the chest at 1.50 s, 0.3 s apart` },
  death: { ...side, events: [...start, { t: 1.5, type: 'shoot', body: 'head', impulse: PISTOL_IMPULSE }], frames: range(1.45, 0.12, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the head at 1.50 s` },
  'shotgun-down': {
    ...side, eye: [0.8, -2.2, 0.9],
    events: [...start, ...[1, 1.1, 1.2, 1.3].map((t) => ({ t, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }))],
    frames: range(4, 0.3, 12), title: 'four shotgun blasts to the chest from 1 s; from 4 s, 0.3 s apart', eye: [0.9, -1.8, 1.2], lookZ: 0.25,
  },
  'side-roll': {
    ...side, eye: [0.8, -2.2, 0.9],
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: 4, y: 0.3, yaw: Math.PI }, ...[1, 1.1, 1.2, 1.3].map((t) => ({ t, type: 'shoot', body: 'torso', impulse: SHOTGUN_IMPULSE }))],
    frames: range(3, 0.25, 12), title: 'four shotgun blasts to the upper chest from 1 s; roll attempts 0.25 s apart', eye: [0.9, -1.4, 1.6], lookZ: 0.15,
  },
  getup: {
    ...side, eye: [0.6, -2.6, 1.2], lookZ: 0.45,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: 4, y: 0.3, yaw: Math.PI }, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }],
    frames: range(4, 0.6, 12), title: `shotgun ${SHOTGUN_IMPULSE} N*s to the chest at 1.50 s; getting up, 0.6 s apart`,
  },
  kneel: {
    ...side, eye: [0.6, -2.6, 1.0], lookZ: 0.5,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: 6, y: 0.3, yaw: Math.PI },
      ...[1.5, 1.8].map((t) => ({ t, type: 'shoot', body: 'thigh_left', child: 'shin_left', impulse: PISTOL_IMPULSE }))],
    frames: range(1.9, 0.25, 12), title: 'two pistol rounds to the left thigh at 1.5 and 1.8 s; 0.25 s apart',
  },
  'kneel-one': {
    ...side, eye: [0.6, -2.6, 1.0], lookZ: 0.5,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: 6, y: 0.3, yaw: Math.PI },
      { t: 1.5, type: 'shoot', body: 'thigh_left', child: 'shin_left', impulse: 2 * PISTOL_IMPULSE }],
    frames: range(1.5, 0.2, 12), title: `a ${2 * PISTOL_IMPULSE} N*s round to the left thigh at 1.5 s; 0.2 s apart`,
  },
  'neck-duck': {
    ...side, eye: [0.2, -1.3, 1.6], lookZ: 1.4,
    events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: PISTOL_IMPULSE }],
    frames: range(1.47, 0.03, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the chest at 1.50 s; the neck ducks the head, 30 ms apart`,
  },
  ...Object.fromEntries([['left', 0.08], ['right', -0.08]].map(([sideName, across]) => [`twist-${sideName}`, {
    follow: true, eye: [-1.6, 0.0, 2.6], lookZ: 1.1,
    events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', across, impulse: PISTOL_IMPULSE }],
    frames: range(1.45, 0.05, 12), title: `pistol to the ${sideName} side of the chest at 1.50 s, seen from behind and above; 50 ms apart`,
  }])),
  limp: {
    ...side,
    events: [...start, { t: 1.5, type: 'shoot', body: 'shin_left', impulse: PISTOL_IMPULSE }],
    frames: range(3.5, 0.15, 12), title: `pistol ${PISTOL_IMPULSE} N*s to the left shin at 1.50 s; limping from 3.5 s, 0.15 s apart`,
  },
  'stay-down': {
    ...side, eye: [0.9, -2.4, 1.4], lookZ: 0.2,
    events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }],
    frames: range(3, 1.5, 12), title: `shotgun ${SHOTGUN_IMPULSE} N*s to the chest at 1.50 s; on the floor, 1.5 s apart`,
  },
  grab: {
    follow: true, eye: [1.2, -2.0, 1.6], lookZ: 0.2, showPlayer: true,
    events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }, { t: 4, type: 'player', x: 3.2, y: 0.3 }],
    frames: range(4, 0.5, 12), title: 'shotgun to the chest at 1.5 s; at 4 s the player steps up beside it; 0.5 s apart',
  },
  'bleed-out': {
    ...side, eye: [0.9, -2.0, 1.2], lookZ: 0.15,
    events: [...start, { t: 1.5, type: 'shoot', body: 'torso', child: 'waist_lower', impulse: SHOTGUN_IMPULSE }],
    frames: range(120, 8, 12), title: 'shotgun to the chest at 1.5 s, untreated; 120 s to 208 s, 8 s apart',
  },
  'legs-down': {
    ...side,
    events: [...start, ...['shin_left', 'shin_right', 'thigh_left'].map((body) => ({ t: 1, type: 'shoot', body, impulse: PISTOL_IMPULSE }))],
    frames: range(7, 0.5, 12), title: 'three pistol rounds to the legs at 1 s; from 7 s, 0.5 s apart', eye: [0.9, -1.8, 1.2], lookZ: 0.25,
  },
};

{
  const k = knockdownPlan(Number(process.env.SEED ?? 1));
  SCENES.lab = {
    ...side, eye: [0.6, -2.6, 1.2], lookZ: 0.45,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: k.x, y: k.y, yaw: k.yaw }, { t: k.walk, type: 'shoot', body: k.body, impulse: SHOTGUN_IMPULSE }],
    frames: range(k.walk + 3, 0.5, 12), title: `get-up lab seed ${process.env.SEED ?? 1}: shotgun to the ${k.body} at ${k.walk.toFixed(2)} s`,
  };
}

{
  const k = knockdownPlan(2);
  SCENES.drag = {
    follow: true, eye: [1.4, -2.2, 1.8], lookZ: 0.2, showPlayer: true,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: k.x, y: k.y, yaw: k.yaw }, { t: k.walk, type: 'shoot', body: k.body, impulse: SHOTGUN_IMPULSE }],
    frames: range(k.walk + 4, 4, 12), title: `shotgun to the ${k.body} at ${k.walk.toFixed(2)} s; on the floor with the player 2 to 4 m off, 4 s apart`,
  };
}

{
  const seed = Number(process.env.SEED ?? 1), k = lightPlan(seed);
  SCENES.light = {
    ...side, eye: [0.6, -2.6, 1.2], lookZ: 0.45,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: k.x, y: k.y, yaw: k.yaw },
      ...(k.limb ? [{ t: k.walk, type: 'shoot', body: k.limb, impulse: PISTOL_IMPULSE }] : []),
      { t: k.walk + (k.limb ? 0.2 : 0), type: 'shove', from: k.shoveAngle, impulse: k.shoveImpulse, restore: [0, 0] }],
    frames: range(k.walk + 0.5, 0.7, 12), title: `light knockdown seed ${seed}: ${k.limb ? `pistol to the ${k.limb}, then ` : ''}a ${k.shoveImpulse.toFixed(0)} N*s shove at full strength; 0.7 s apart`,
  };
}

{
  // test/floorlife.mjs's leg-shot fall: pistol rounds to alternate thighs, half a second apart.
  const seed = Number(process.env.SEED ?? 1), walk = 1.5 + 0.13 * seed;
  SCENES['legs-floor'] = {
    follow: true, eye: [1.4, -2.2, 1.8], lookZ: 0.2, showPlayer: true,
    events: [{ t: -1, type: 'player', x: 0, y: 0 }, { t: -1, type: 'respawn', x: 4 + (seed % 3), y: 0.3 * (seed % 2 ? 1 : -1), yaw: Math.PI },
      ...[0, 1].map((n) => ({ t: walk + 0.5 * n, type: 'shoot', body: (seed + n) % 2 ? 'thigh_left' : 'thigh_right', child: (seed + n) % 2 ? 'shin_left' : 'shin_right', impulse: PISTOL_IMPULSE }))],
    frames: range(walk + 2, 2, 90), title: `leg-shot fall seed ${seed}: pistol rounds to the thighs from ${walk.toFixed(2)} s; on the floor, 2 s apart`,
  };
}

const [name = 'walk', out = `docs/realism/${name}.png`, from, step, count] = process.argv.slice(2);
const scene = SCENES[name];
if (!scene) throw new Error(`unknown scene ${name}; known: ${Object.keys(SCENES).join(' ')}`);
if (process.env.EYE) scene.eye = process.env.EYE.split(',').map(Number);
if (from) scene.frames = range(Number(from), Number(step ?? 0.5), Number(count ?? 12));
scene.events = [...tuneOverrides().map(({ i, v }) => ({ t: -2, type: 'tune', i, v })), ...scene.events];

const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  page.on('response', (r) => r.status() >= 400 && console.log('http', r.status(), r.url()));
  await page.goto(`http://localhost:${port}/test/scene.html`);
  await page.waitForFunction(() => window.ready);
  const frames = await page.evaluate((s) => window.film(s), { width: 320, height: 240, ...scene });
  const cells = frames.map((f) => `<figure><img src="${f.url}"><figcaption>${f.t.toFixed(2)} s ${f.brain}</figcaption></figure>`).join('');
  const grid = await browser.newPage({ viewport: { width: 4 * 320, height: 100 }, deviceScaleFactor: 1 });
  await grid.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}h1{font-size:14px;margin:8px}
    main{display:grid;grid-template-columns:repeat(4,320px)}figure{margin:0}img{width:320px;height:240px;display:block}figcaption{height:18px}</style>
    <h1>${scene.title} (sim time, follow camera)</h1><main>${cells}</main>`);
  await grid.screenshot({ path: out, fullPage: true });
  console.log(`scenefilm ${out}`);
} finally {
  await browser.close();
  server.kill();
}
