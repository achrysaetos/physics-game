// Learned zombie controllers: obs -> normalize -> 2 ELU layers -> joint target offsets.
// Weights come from policy_weights.inc, which train/export.py generates from checkpoints.
#pragma once
#include <cmath>

namespace policy {

constexpr int kObs = 90, kHidden = 128, kAct = 21;

struct Mlp {
  const float* obsMean;
  const float* obsInvStd;
  const float* w1;  // [kHidden][kObs]
  const float* b1;
  const float* w2;  // [kHidden][kHidden]
  const float* b2;
  const float* w3;  // [kAct][kHidden]
  const float* b3;
};

// Four independent partial sums let the wasm SIMD build vectorize the dot product without fast-math.
inline void dense(const float* w, const float* b, const float* x, int in, int out, float* y, bool elu) {
  for (int o = 0; o < out; o++) {
    const float* row = w + o * in;
    float s[4] = {0, 0, 0, 0};
    int i = 0;
    for (; i + 4 <= in; i += 4) {
      for (int l = 0; l < 4; l++) s[l] += row[i + l] * x[i + l];
    }
    float sum = b[o] + (s[0] + s[1]) + (s[2] + s[3]);
    for (; i < in; i++) sum += row[i] * x[i];
    y[o] = elu && sum < 0 ? std::exp(sum) - 1 : sum;
  }
}

inline void forward(const Mlp& n, const float* obs, float* act) {
  float x[kObs], h1[kHidden], h2[kHidden];
  for (int i = 0; i < kObs; i++) {
    float v = (obs[i] - n.obsMean[i]) * n.obsInvStd[i];
    x[i] = v < -10 ? -10 : (v > 10 ? 10 : v);
  }
  dense(n.w1, n.b1, x, kObs, kHidden, h1, true);
  dense(n.w2, n.b2, h1, kHidden, kHidden, h2, true);
  dense(n.w3, n.b3, h2, kHidden, kAct, act, false);
}

#include "policy_weights.inc"

}  // namespace policy
