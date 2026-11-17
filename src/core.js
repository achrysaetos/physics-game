import createModule from '../wasm/deadweight.mjs';

// Projectile momentum in N*s (mass * muzzle velocity): 9mm 124 gr at 360 m/s, and nine 00-buck
// pellets at 400 m/s for a 12-gauge.
export const PISTOL_IMPULSE = 0.008 * 360;
export const SHOTGUN_IMPULSE = 9 * 0.0035 * 400;
export const GUN_IMPULSE = PISTOL_IMPULSE;
// A shotgun blast is fired as separate pellets, each carrying its share of the momentum. spread is
// the per-axis standard deviation of a pellet's direction in rad (00 buck, open cylinder choke).
export const Weapons = Object.freeze({
  pistol: { pellets: 1, impulse: PISTOL_IMPULSE, spread: 0, cooldown: 0.15 },
  shotgun: { pellets: 9, impulse: SHOTGUN_IMPULSE / 9, spread: 0.014, cooldown: 0.8 },
});
export const SHOVE_IMPULSE = 35;
export const SHOVE_RANGE = 1.6;
export const EYE_HEIGHT = 1.6;
export const DT = 0.005;

export const Brain = Object.freeze(['Walk', 'Fallen', 'GettingUp', 'Crawl', 'Dead']);
export const HitFlag = Object.freeze({ zombie: 1, killed: 2, knockdown: 4 });
export const Limbs = Object.freeze(['head', 'torso', 'legR', 'legL', 'armR', 'armL']);

// Mirrors StateField in core/deadweight.cc.
export const SF = Object.freeze({
  brain: 0, time: 1, x: 2, y: 3, height: 4, speed: 5, tiltDeg: 6, tone: 7,
  limbStrength: 8, falls: 14, getUps: 15, getUpStage: 16, facing: 17, stageStep: 18, blood: 19, bleed: 20,
});

export async function loadCore() {
  const M = await createModule();
  const withString = (s, fn) => {
    const p = M.stringToNewUTF8(s);
    try { return fn(p); } finally { M._free(p); }
  };

  // Views are re-created per call because memory growth detaches the old buffers.
  const f32 = (ptr, n) => M.HEAPF32.subarray(ptr >> 2, (ptr >> 2) + n);

  return {
    init(arenaXml, zombieXml, nzombies) {
      const ngeom = withString(arenaXml, (a) => withString(zombieXml, (z) => M._dw_init(a, z, nzombies)));
      if (ngeom < 0) throw new Error(`dw_init: ${M.UTF8ToString(M._dw_error())}`);
      return ngeom;
    },
    setPlayer: (x, y, yaw) => M._dw_set_player(x, y, yaw),
    step: (n) => M._dw_step(n),
    shoot: (o, d, impulse) => M._dw_shoot(o[0], o[1], o[2], d[0], d[1], d[2], impulse),
    lastHit() {
      const h = f32(M._dw_last_hit(), 10);
      return { point: [h[0], h[1], h[2]], normal: [h[3], h[4], h[5]], body: h[6], zombie: h[7], limb: h[8], flags: h[9] };
    },
    shove: (impulse, range) => M._dw_shove(impulse, range),
    respawn: (i, x, y, yaw) => M._dw_respawn(i, x, y, yaw),
    bodyId: (name) => withString(name, (p) => M._dw_body_id(p)),
    bodyPos(id) {
      const base = (M._dw_xpos() >> 3) + 3 * id;
      return Array.from(M.HEAPF64.subarray(base, base + 3));
    },
    joints(i, n) {
      const base = M._dw_joints(i) >> 3;
      return M.HEAPF64.slice(base, base + n);
    },
    time: () => M._dw_time(),
    externalWrench: () => M._dw_zombie_external_wrench(),
    zombieMass: (i) => M._dw_zombie_mass(i),
    tune: (i, v) => M._dw_tune(i, v),
    warnings: () => M._dw_warnings(),
    nonfinite: () => M._dw_nonfinite() !== 0,
    get ngeom() { return M._dw_ngeom(); },
    get nzombie() { return M._dw_nzombie(); },
    get stateStride() { return M._dw_state_stride(); },
    geomInfo: () => f32(M._dw_geom_info(), M._dw_ngeom() * M._dw_geom_info_stride()),
    pose: () => f32(M._dw_pose(), M._dw_ngeom() * M._dw_pose_stride()),
    zombieState: () => f32(M._dw_zombie_state(), M._dw_nzombie() * M._dw_state_stride()),
    zombie(i) {
      const s = f32(M._dw_zombie_state() + 4 * i * M._dw_state_stride(), M._dw_state_stride());
      return {
        brain: Brain[s[SF.brain]], time: s[SF.time], x: s[SF.x], y: s[SF.y], height: s[SF.height],
        speed: s[SF.speed], tiltDeg: s[SF.tiltDeg], tone: s[SF.tone],
        strength: Object.fromEntries(Limbs.map((l, k) => [l, s[SF.limbStrength + k]])),
        falls: s[SF.falls], getUps: s[SF.getUps],
      };
    },
  };
}
