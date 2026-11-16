// Synthesized gun and impact sounds. Impacts arrive late by distance / speed of sound, so a far
// hit is heard after it is seen.
const SPEED_OF_SOUND = 343;

export function createSfx() {
  let ctx = null, noise = null, out = null;

  function ensure() {
    if (ctx) return ctx.state === 'running';
    const Ctx = globalThis.AudioContext ?? globalThis.webkitAudioContext;
    if (!Ctx) return false;
    ctx = new Ctx();
    noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const d = noise.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    out = ctx.createDynamicsCompressor();
    out.connect(ctx.destination);
    return ctx.state === 'running';
  }

  function burst(t, { type, freq, q = 0.7, gain, decay }) {
    const src = ctx.createBufferSource();
    src.buffer = noise;
    src.playbackRate.value = 0.8 + Math.random() * 0.4;
    const filter = ctx.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = freq;
    filter.Q.value = q;
    const env = ctx.createGain();
    env.gain.setValueAtTime(gain, t);
    env.gain.exponentialRampToValueAtTime(0.0001, t + decay);
    src.connect(filter).connect(env).connect(out);
    src.start(t, Math.random() * 0.5, decay + 0.02);
  }

  function thump(t, { from, to, gain, decay }) {
    const osc = ctx.createOscillator();
    osc.frequency.setValueAtTime(from, t);
    osc.frequency.exponentialRampToValueAtTime(to, t + decay);
    const env = ctx.createGain();
    env.gain.setValueAtTime(gain, t);
    env.gain.exponentialRampToValueAtTime(0.0001, t + decay);
    osc.connect(env).connect(out);
    osc.start(t);
    osc.stop(t + decay + 0.02);
  }

  return {
    // Call from a user gesture; browsers keep audio suspended until one.
    unlock() {
      ensure();
      ctx?.resume();
    },

    gun(weapon) {
      if (!ensure()) return;
      const t = ctx.currentTime, big = weapon === 'shotgun';
      burst(t, { type: 'lowpass', freq: big ? 2200 : 3200, gain: big ? 0.9 : 0.6, decay: big ? 0.32 : 0.18 });
      burst(t, { type: 'highpass', freq: 5000, gain: 0.25, decay: 0.04 });
      thump(t, { from: big ? 110 : 150, to: 40, gain: big ? 0.9 : 0.5, decay: big ? 0.25 : 0.12 });
    },

    impact(kind, distance) {
      if (!ensure()) return;
      const t = ctx.currentTime + distance / SPEED_OF_SOUND;
      const gain = Math.min(1, 3 / Math.max(1, distance));
      if (kind === 'flesh') {
        thump(t, { from: 120, to: 55, gain: 0.7 * gain, decay: 0.09 });
        burst(t, { type: 'lowpass', freq: 900, gain: 0.5 * gain, decay: 0.08 });
        burst(t + 0.01, { type: 'bandpass', freq: 380, q: 2, gain: 0.35 * gain, decay: 0.12 });
      } else {
        burst(t, { type: 'bandpass', freq: 2800, q: 1.2, gain: 0.45 * gain, decay: 0.05 });
        thump(t, { from: 900, to: 500, gain: 0.08 * gain, decay: 0.03 });
        burst(t + 0.005, { type: 'lowpass', freq: 600, gain: 0.2 * gain, decay: 0.15 });
      }
    },
  };
}
