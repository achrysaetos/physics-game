// Learned light get-up (train/getup): the observation, network, muscle commands and hand-off the
// trainer uses, in the order and units of train/getup/env.py. Included by deadweight.cc after the
// muscles; not wired into the brain.
#pragma once
#include "getup_weights.h"

constexpr int kGetupEvery = 5;  // physics steps per policy step
static_assert(kGetupObs == 1 + 3 + 3 + 3 + 4 * kActCount && kGetupOut == kActCount, "core/getup_weights.h is for another observation");

void getupObserve(const Zombie& z, float obs[kGetupObs]) {
  const double* q = d->qpos + z.qpos;
  const double* v = d->qvel + z.dof;
  double R[9], vb[3];
  mju_quat2Mat(R, q + 3);
  mju_mulMatTVec3(vb, R, v);
  int k = 0;
  obs[k++] = (float)q[2];
  for (int i = 0; i < 3; i++) obs[k++] = (float)-R[6 + i];  // gravity in the chest's frame
  for (int a = 0; a < kActCount; a++) obs[k++] = (float)d->qpos[z.jq[a]];
  for (int i = 0; i < 3; i++) obs[k++] = (float)vb[i];
  for (int i = 0; i < 3; i++) obs[k++] = (float)v[3 + i];
  for (int a = 0; a < kActCount; a++) obs[k++] = (float)(0.1 * d->qvel[z.jd[a]]);
  for (int a = 0; a < kActCount; a++) obs[k++] = (float)(z.tone * z.strength[a]);
  for (int a = 0; a < kActCount; a++) obs[k++] = z.getupAct[a];
}

// Four partial sums per row, so the compiler can keep them in one SIMD register without
// reassociating floats on its own.
template <int In, int Out>
void getupLayer(const float* w, const float* b, const float* x, float* y, bool squash) {
  for (int o = 0; o < Out; o++) {
    float s[4] = {0, 0, 0, 0};
    const float* row = w + o * In;
    int i = 0;
    for (; i + 4 <= In; i += 4)
      for (int k = 0; k < 4; k++) s[k] += row[i + k] * x[i + k];
    for (; i < In; i++) s[0] += row[i] * x[i];
    const float sum = b[o] + (s[0] + s[1]) + (s[2] + s[3]);
    y[o] = squash ? std::tanh(sum) : sum;
  }
}

void getupForward(const float obs[kGetupObs], float act[kGetupOut]) {
  float x[kGetupObs], h0[kGetupHidden], h1[kGetupHidden];
  for (int i = 0; i < kGetupObs; i++) x[i] = std::fmin(5.f, std::fmax(-5.f, (obs[i] - kGetupObsMean[i]) * kGetupObsScale[i]));
  getupLayer<kGetupObs, kGetupHidden>(kGetupW0, kGetupB0, x, h0, true);
  getupLayer<kGetupHidden, kGetupHidden>(kGetupW1, kGetupB1, h0, h1, true);
  getupLayer<kGetupHidden, kGetupOut>(kGetupW2, kGetupB2, h1, act, false);
  for (int a = 0; a < kGetupOut; a++) act[a] = std::fmin(1.f, std::fmax(-1.f, act[a]));
}

// The game's muscles at this zombie's tone and strength, aimed where the last command points.
void getupDrive(const Zombie& z) {
  for (int a = 0; a < kActCount; a++) {
    const double* r = m->jnt_range + 2 * z.jnt[a];
    const double scale = z.tone * z.strength[a];
    const Muscle mu{r[0] + 0.5 * (z.getupAct[a] + 1) * (r[1] - r[0]), kActuators[a].kp * scale, kActuators[a].kd * scale, 0};
    drive(z.act[a], mu, scale * kActuators[a].maxTorque);
  }
}

void getupStep(Zombie& z) {
  float obs[kGetupObs];
  getupObserve(z, obs);
  getupForward(obs, z.getupAct);
  getupDrive(z);
}

// Balanced on both feet, upright and nearly still: what the walk controller can take over.
// Same test as GetupEnv.stand() in train/getup/env.py.
[[maybe_unused]] bool getupStands(const Zombie& z) {
  const double* com = d->subtree_com + 3 * z.torso;
  double mid[2], speed = mju_norm3(d->qvel + z.dof);
  for (int i = 0; i < 2; i++) mid[i] = 0.5 * (d->xpos[3 * z.foot[0] + i] + d->xpos[3 * z.foot[1] + i]);
  return d->xmat[9 * z.torso + 8] > 0.8 && com[2] > 0.8 && std::hypot(com[0] - mid[0], com[1] - mid[1]) < 0.15 &&
         d->xpos[3 * z.foot[0] + 2] < 0.08 && d->xpos[3 * z.foot[1] + 2] < 0.08 && d->xpos[3 * z.hand[0] + 2] > 0.5 &&
         d->xpos[3 * z.hand[1] + 2] > 0.5 && speed < 0.6;
}
