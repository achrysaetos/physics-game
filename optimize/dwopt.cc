// Offline get-up optimizer. The game core is compiled into this translation unit, so the optimizer
// plans on the exact model, muscles and damage rules the game runs.
#include "../core/deadweight.cc"

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

std::string root() {
  const char* r = std::getenv("DW_ROOT");
  return r ? r : ".";
}

void initWorld(int n, const char* world = "/assets/arena.xml") {
  const std::string arena = slurp(root() + world), body = slurp(root() + "/assets/humanoid.xml");
  if (dw_init(arena.c_str(), body.c_str(), n) < 0) {
    std::fprintf(stderr, "dw_init: %s\n", dw_error());
    std::exit(1);
  }
  dw_set_player(0, 0, 0);
  // DW_TUNE="kTuckHip=1.5,kRiseRate=0.3" overrides gains by their names in the Tune enum.
  if (const char* spec = std::getenv("DW_TUNE")) {
    const std::string src = slurp(root() + "/core/deadweight.cc");
    const std::string body = src.substr(src.find("enum Tune : int {"), src.find("kTuneCount") - src.find("enum Tune : int {"));
    std::vector<std::string> names;
    std::istringstream lines(body);
    for (std::string line; std::getline(lines, line);) {
      const size_t k = line.find_first_not_of(' ');
      if (k != std::string::npos && line[k] == 'k' && line.find(',') != std::string::npos) names.push_back(line.substr(k, line.find(',') - k));
    }
    std::istringstream items(spec);
    for (std::string kv; std::getline(items, kv, ',');) {
      const std::string name = kv.substr(0, kv.find('='));
      const auto it = std::find(names.begin(), names.end(), name);
      if (it == names.end()) {
        std::fprintf(stderr, "unknown gain %s\n", name.c_str());
        std::exit(1);
      }
      tune[it - names.begin()] = std::atof(kv.c_str() + kv.find('=') + 1);
    }
  }
}

constexpr double kEye = 1.6, kShotgun = 9 * 0.0035 * 400;

void shootAt(const char* name, double impulse) {
  const double* t = d->xpos + 3 * dw_body_id(name);
  dw_shoot(0, 0, kEye, t[0], t[1], t[2] - kEye, impulse);
}

// Same scene as optimize/parity.mjs: walk, shotgun to the chest, lie, get up.
int parity() {
  initWorld(1);
  dw_respawn(0, 4, 0, mjPI);
  dw_step(300);
  shootAt("z0_torso", kShotgun);
  for (int i = 0; i <= 80; i++) {
    const double* p = d->xpos + 3 * zombies[0].torso;
    std::printf("%.2f %.4f %.4f %.4f %d\n", i * 0.05, p[0], p[1], p[2], (int)zombies[0].brain);
    dw_step(10);
  }
  return 0;
}

// A zombie's own state, moved so its hips sit over the origin and it faces +x along the floor.
// Strengths and tone travel with it: a get-up is only as good as the muscles that perform it.
constexpr int kNq = 7 + kActCount, kNv = kZombieNv, kNx = 2 * kNv;
struct Start {
  double qpos[kNq], qvel[kNv], strength[kActCount], tone;
  std::string tag;
};

void canonicalize(double* qpos, double* qvel, double x, double y, double yaw) {
  qpos[0] -= x;
  qpos[1] -= y;
  const double c = std::cos(-yaw), s = std::sin(-yaw);
  const double px = qpos[0], py = qpos[1], vx = qvel[0], vy = qvel[1];
  qpos[0] = c * px - s * py;
  qpos[1] = s * px + c * py;
  qvel[0] = c * vx - s * vy;
  qvel[1] = s * vx + c * vy;
  double r[4], out[4];
  yawQuat(r, -yaw);
  mju_mulQuat(out, r, qpos + 3);
  mju_copy4(qpos + 3, out);
}

Start capture(const Zombie& z, const std::string& tag) {
  Start st;
  mju_copy(st.qpos, d->qpos + z.qpos, kNq);
  mju_copy(st.qvel, d->qvel + z.dof, kNv);
  canonicalize(st.qpos, st.qvel, d->xpos[3 * z.pelvis], d->xpos[3 * z.pelvis + 1], bodyYaw(z));
  mju_copy(st.strength, z.strength, kActCount);
  st.tone = vitality(z);
  st.tag = tag;
  return st;
}

void writeStart(std::ostream& o, const Start& st) {
  o << st.tag;
  o.precision(9);
  for (double v : st.qpos) o << ' ' << v;
  for (double v : st.qvel) o << ' ' << v;
  for (double v : st.strength) o << ' ' << v;
  o << ' ' << st.tone << '\n';
}

std::vector<Start> readStarts(const std::string& path) {
  std::vector<Start> out;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream in(line);
    Start st;
    in >> st.tag;
    for (double& v : st.qpos) in >> v;
    for (double& v : st.qvel) in >> v;
    for (double& v : st.strength) in >> v;
    in >> st.tone;
    if (in) out.push_back(st);
  }
  return out;
}

struct Rng {
  uint64_t s;
  double uniform() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (s >> 11) * (1.0 / 9007199254740992.0);
  }
  double normal() {
    const double u = std::fmax(uniform(), 1e-12), v = uniform();
    return std::sqrt(-2 * std::log(u)) * std::cos(2 * mjPI * v);
  }
};

const char* kTargets[] = {"torso", "waist_lower", "pelvis", "thigh_right", "thigh_left", "shin_right", "shin_left",
                          "foot_right", "upper_arm_left", "upper_arm_right", "lower_arm_left"};

void shootFrom(const double origin[3], const char* body, double impulse) {
  char name[64];
  std::snprintf(name, sizeof(name), "z0_%s", body);
  const double* t = d->xpos + 3 * dw_body_id(name);
  dw_shoot(origin[0], origin[1], origin[2], t[0] - origin[0], t[1] - origin[1], t[2] - origin[2], impulse);
}

// Knocks the zombie down the ways the game does and records every lying state it comes to rest in,
// the moment its brain stops lying there. Seeds are disjoint from the tests' seeds, so the tests'
// knockdowns stay held out.
int harvest(int n, int seed0, const std::string& out) {
  initWorld(1);
  std::ofstream f(out, std::ios::app);
  Zombie& z = zombies[0];
  int got = 0;
  for (int seed = seed0; seed < seed0 + n; seed++) {
    Rng r{0x9e3779b97f4a7c15ull * (uint64_t)seed};
    for (int i = 0; i < 5; i++) r.uniform();
    const double a = 2 * mjPI * r.uniform(), dist = 3 + 3 * r.uniform();
    dw_set_player(0, 0, 0);
    dw_respawn(0, dist * std::cos(a), dist * std::sin(a), a + mjPI);
    dw_step((int)((0.5 + 1.5 * r.uniform()) / 0.005));
    const int kind = seed % 4;
    const char* kinds[] = {"shotgun", "brawl", "thighs", "shotgun_low"};
    const double eye[3] = {0, 0, kEye};
    if (kind == 0) {
      const char* parts[] = {"torso", "waist_lower", "torso", "pelvis"};
      shootFrom(eye, parts[(int)(4 * r.uniform())], kShotgun * (0.8 + 0.4 * r.uniform()));
    } else if (kind == 3) {
      const char* parts[] = {"thigh_left", "thigh_right", "pelvis", "waist_lower"};
      shootFrom(eye, parts[(int)(4 * r.uniform())], kShotgun * (0.8 + 0.4 * r.uniform()));
    } else if (kind == 2) {
      for (const char* leg : {"thigh_left", "thigh_right", "thigh_left", "thigh_right", "shin_left", "shin_right"}) {
        shootFrom(eye, leg, 2.88 * (0.8 + 0.6 * r.uniform()));
        dw_step((int)(0.3 / 0.005));
      }
    } else {
      const int events = 2 + (int)(4 * r.uniform());
      for (int e = 0; e < events; e++) {
        const double* p = d->xpos + 3 * z.torso;
        const double ang = 2 * mjPI * r.uniform();
        if (r.uniform() < 0.6) {
          const char* body = kTargets[(int)(11 * r.uniform())];
          const double dd = 2 + 3 * r.uniform();
          const double o[3] = {p[0] + dd * std::cos(ang), p[1] + dd * std::sin(ang), 0.8 + 1.2 * r.uniform()};
          dw_set_player(o[0], o[1], ang + mjPI);
          shootFrom(o, body, 2.88 * (0.5 + r.uniform()) * (r.uniform() < 0.3 ? 4.4 : 1));
        } else {
          dw_set_player(p[0] + std::cos(ang), p[1] + std::sin(ang), ang + mjPI);
          dw_shove(35 * (0.5 + r.uniform()) * (r.uniform() < 0.4 ? 2.5 : 1), 1.6);
        }
        dw_set_player(0, 0, 0);
        dw_step((int)(2.5 * r.uniform() / 0.005));
      }
    }
    // Every time it comes to rest and its brain decides what to do next, that is a start.
    Brain last = z.brain;
    for (int i = 0; i < (int)(12 / 0.005); i++) {
      dw_step(1);
      if (last == Brain::Fallen && z.brain != Brain::Fallen && z.brain != Brain::Dead) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "%s-%d-%d", kinds[kind], seed, i);
        writeStart(f, capture(z, tag));
        got++;
      }
      last = z.brain;
    }
    if (std::getenv("DW_VERBOSE")) std::printf("seed %d %s falls %d brain %d\n", seed, kinds[kind], z.falls, (int)z.brain);
  }
  std::printf("%d starts from %d scenes appended to %s\n", got, n, out.c_str());
  return 0;
}

// ---- Planner: receding-horizon MPPI over muscle targets, on the exact model ----
//
// The plan is what the game's muscles take as commands: a PD target per actuator, at the stiffness
// and torque cap that the zombie's damaged strength and tone leave it. Targets are piecewise linear
// between knots kKnotDt apart; each MPC step samples perturbed knot sequences, rolls each one out
// over the horizon, averages them weighted by exp(-cost), and executes kExec steps of the result.

double env(const char* name, double fallback) {
  const char* v = std::getenv(name);
  return v ? std::atof(v) : fallback;
}

constexpr int kKnots = 10, kExec = 10;
const double kKnotDt = env("DW_KNOT_DT", 0.1);
constexpr double kDt = 0.005;

struct Knots {
  double u[kKnots][kActCount];
  void at(double t, double out[kActCount]) const {
    const double x = clamp(t / kKnotDt, 0, kKnots - 1 - 1e-9);
    const int i = (int)x;
    const double f = x - i;
    for (int a = 0; a < kActCount; a++) out[a] = (1 - f) * u[i][a] + f * u[i + 1][a];
  }
};

// One planned get-up: per step the zombie's qpos, qvel and the muscle targets applied, all in the
// start's canonical frame.
struct Traj {
  std::vector<double> qpos, qvel, ctrl;
  int steps() const { return (int)ctrl.size() / kActCount; }
};

struct Task {
  double rate = env("DW_RATE", 0.25);  // m/s the chest is asked to rise at, a hurt person's pace
  double top = 1.2;                    // chest height it rises to
  double h0 = 0;                       // chest height at the start
  double wHeight = env("DW_W_HEIGHT", 40), wUp = env("DW_W_UP", 6), wBalance = env("DW_W_BAL", 30),
         wVel = env("DW_W_VEL", 1.5), wEffort = env("DW_W_EFFORT", 2), wJointVel = env("DW_W_JV", 0.01),
         wPose = env("DW_W_POSE", 0.5);
  double wPelvis = env("DW_W_PELVIS", 0), pelvisTop = 0.95, p0 = 0;
  int phase = -1;  // index into kPhases, or -1 for the plain height ramp
  bool balanceAlways = env("DW_BAL_ALWAYS", 0) != 0;
  const Traj* guide = nullptr;  // an earlier solution to stay near (continuation), or none
  double wGuide = env("DW_W_GUIDE", 3);
};

// Waypoints a hurt person passes through getting up: onto the front, up on hands and knees, up onto
// the knees or a foot, then standing. Each phase scores a few body features against a target; the
// optimizer finds the muscle commands that get there, and the planner moves to the next phase once
// every feature is within tolerance. Low features (hands, knees, feet) only count above target.
// Balance, HandsUnder and KneesUnder are squared horizontal distances: COM to the middle of the
// feet, each hand to its shoulder, each knee to its hip. The optimizer sees them per axis.
enum Feature : int { fChest, fPelvis, fUp, fFwd, fHands, fKnees, fFootLow, fFootHigh, fBalance, fHandsUnder, fKneesUnder, kFeatureCount };
constexpr bool kOneSided[kFeatureCount] = {false, false, false, false, true, true, true, true, true, true, true};
constexpr bool kSquared[kFeatureCount] = {false, false, false, false, false, false, false, false, true, true, true};
struct Phase {
  const char* name;
  double target[kFeatureCount], weight[kFeatureCount], tol[kFeatureCount];
};
constexpr double kAny = 99;
const double WU = env("DW_W_UNDER", 20);
//                     chest  pelvis  up    fwd   hands knees footLo footHi bal   hUnder kUnder
const Phase kPhases[] = {
    {"roll",       {0.2,  0.15,  0,    -1,   0,    0,    0,     0,     0,    0,     0},
                   {2,    0,     0,    20,   0,    0,    0,     0,     0,    0,     0},
                   {kAny, kAny,  kAny, 0.3,  kAny, kAny, kAny,  kAny,  kAny, kAny,  kAny}},
    {"all fours",  {0.42, 0.42,  0,    -1,   0.08, 0.1,  0,     0,     0,    0,     0},
                   {40,   40,    0,    10,   20,   10,   0,     0,     0,    WU,    WU},
                   {0.07, 0.07,  kAny, 0.4,  0.08, 0.08, kAny,  kAny,  kAny, kAny,  kAny}},
    {"kneel up",   {0.9,  0.55,  0.7,  0,    0,    0,    0.13,  0,     0,    0,     0},
                   {30,   30,    15,   0,    0,    0,    10,    0,     5,    0,     0},
                   {0.12, 0.1,   0.25, kAny, kAny, kAny, 0.05,  kAny,  kAny, kAny,  kAny}},
    {"crouch",     {0.95, 0.62,  0.6,  0,    0,    0,    0,     0.13,  0,    0,     0},
                   {40,   30,    10,   0,    0,    0,    0,     10,    60,   0,     0},
                   {0.1,  0.06,  0.25, kAny, kAny, kAny, kAny,  0.04,  0.01, kAny,  kAny}},
    {"stand",      {1.2,  0.9,   0.95, 0,    0,    0,    0,     0.13,  0,    0,     0},
                   {40,   20,    20,   0,    0,    0,    0,     10,    60,   0,     0},
                   {0.08, 0.08,  0.1,  kAny, kAny, kAny, kAny,  0.04,  0.01, kAny,  kAny}},
};
constexpr int kPhaseCount = sizeof(kPhases) / sizeof(kPhases[0]);

// Horizontal positions: [hands][right hand, right shoulder, left hand, left shoulder] and the same for
// knees and hips.
void underPairs(const mjData* dd, double out[2][4][2]) {
  const Zombie& z = zombies[0];
  for (int side = 0; side < 2; side++) {
    const int hip = m->body_parentid[z.shin[side]];
    const int ids[2][2] = {{z.hand[side], z.shoulder[side]}, {z.shin[side], hip}};
    for (int k = 0; k < 2; k++)
      for (int p = 0; p < 2; p++)
        for (int i = 0; i < 2; i++) out[k][2 * side + p][i] = dd->xpos[3 * ids[k][p] + i];
  }
}

void features(const mjData* dd, double f[kFeatureCount]) {
  const Zombie& z = zombies[0];
  f[fChest] = dd->xpos[3 * z.torso + 2];
  f[fPelvis] = dd->xpos[3 * z.pelvis + 2];
  f[fUp] = dd->xmat[9 * z.torso + 8];
  f[fFwd] = dd->xmat[9 * z.torso + 6];
  f[fHands] = 0.5 * (dd->xpos[3 * z.hand[0] + 2] + dd->xpos[3 * z.hand[1] + 2]);
  f[fKnees] = 0.5 * (dd->xpos[3 * z.shin[0] + 2] + dd->xpos[3 * z.shin[1] + 2]);
  const double a = dd->xpos[3 * z.foot[0] + 2], b = dd->xpos[3 * z.foot[1] + 2];
  f[fFootLow] = std::fmin(a, b);
  f[fFootHigh] = std::fmax(a, b);
  const double* com = dd->subtree_com + 3 * z.torso;
  double feet[2];
  for (int i = 0; i < 2; i++) feet[i] = 0.5 * (dd->xpos[3 * z.foot[0] + i] + dd->xpos[3 * z.foot[1] + i]);
  f[fBalance] = mju_pow(com[0] - feet[0], 2) + mju_pow(com[1] - feet[1], 2);
  double pairs[2][4][2];
  underPairs(dd, pairs);
  for (int k = 0; k < 2; k++) {
    f[fHandsUnder + k] = 0;
    for (int p = 0; p < 2; p++)
      for (int i = 0; i < 2; i++) f[fHandsUnder + k] += mju_pow(pairs[k][2 * p][i] - pairs[k][2 * p + 1][i], 2);
  }
}

double featureGap(const Phase& ph, const double f[kFeatureCount], int i) {
  const double g = f[i] - ph.target[i];
  return kOneSided[i] ? std::fmax(0, g) : std::fabs(g);
}

bool phaseDone(const Phase& ph, const double f[kFeatureCount]) {
  for (int i = 0; i < kFeatureCount; i++)
    if (featureGap(ph, f, i) > ph.tol[i]) return false;
  return true;
}

int headBody = -1;

void setMuscles(const Start& st) {
  const Zombie& z = zombies[0];
  const bool full = env("DW_FULL", 0) != 0;
  for (int a = 0; a < kActCount; a++) {
    const double tone = env("DW_TONE", st.tone), strength = std::fmax(st.strength[a], env("DW_STRENGTH_FLOOR", 0));
    // DW_LAMBDA blends from full strength (0) to the start's own (1), for continuation.
    const double lambda = env("DW_LAMBDA", 1);
    const double scale = full ? 1 : 1 + lambda * (tone * strength - 1);
    const Muscle mu{0, kActuators[a].kp * scale, kActuators[a].kd * scale, 0};
    drive(z.act[a], mu, scale * kActuators[a].maxTorque);
  }
}

void loadStart(mjData* dd, const Start& st) {
  const Zombie& z = zombies[0];
  mj_resetData(m, dd);
  const int mocap = m->body_mocapid[playerBody];
  dd->mocap_pos[3 * mocap] = 50;
  dd->mocap_pos[3 * mocap + 1] = 50;
  mju_copy(dd->qpos + z.qpos, st.qpos, kNq);
  mju_copy(dd->qvel + z.dof, st.qvel, kNv);
  mj_forward(m, dd);
}

void holdPose(const mjData* dd, Knots& k) {
  const Zombie& z = zombies[0];
  for (int i = 0; i < kKnots; i++)
    for (int a = 0; a < kActCount; a++) k.u[i][a] = dd->qpos[z.jq[a]];
}

// Cost of one step's outcome. t is time since the get-up began.
double stepCost(const mjData* dd, const Task& task, double t, const double prevCom[3]) {
  const Zombie& z = zombies[0];
  if (task.phase >= 0) {
    const Phase& ph = kPhases[task.phase];
    double f[kFeatureCount], c = 0;
    features(dd, f);
    for (int i = 0; i < kFeatureCount; i++) {
      const double g = featureGap(ph, f, i);
      c += ph.weight[i] * (kSquared[i] ? g : g * g);
    }
    const double* com = dd->subtree_com + 3 * z.torso;
    double vel2 = 0, effort = 0, jv = 0;
    for (int i = 0; i < 3; i++) vel2 += mju_pow((com[i] - prevCom[i]) / kDt, 2);
    for (int a = 0; a < kActCount; a++) {
      const int act = z.act[a];
      effort += mju_pow(dd->actuator_force[act] / std::fmax(m->actuator_forcerange[2 * act + 1], 1e-6), 2);
      jv += mju_pow(dd->qvel[z.jd[a]], 2);
    }
    return c + task.wVel * vel2 + task.wEffort * effort / kActCount + task.wJointVel * jv;
  }
  const double chest = dd->xpos[3 * z.torso + 2];
  const double goal = std::fmin(task.top, task.h0 + task.rate * t);
  const double lack = std::fmax(0, goal - chest);
  const double progress = clamp((goal - task.h0) / (task.top - task.h0), 0, 1);
  const double up = dd->xmat[9 * z.torso + 8];
  const double pelvis = dd->xpos[3 * z.pelvis + 2];
  const double pLack = std::fmax(0, std::fmin(task.pelvisTop, task.p0 + task.rate * t) - pelvis);
  const double* com = dd->subtree_com + 3 * z.torso;
  double vel2 = 0;
  for (int i = 0; i < 3; i++) vel2 += mju_pow((com[i] - prevCom[i]) / kDt, 2);
  double feet[2] = {0, 0};
  for (int s = 0; s < 2; s++)
    for (int i = 0; i < 2; i++) feet[i] += 0.5 * dd->xpos[3 * z.foot[s] + i];
  const double standing = task.balanceAlways ? 1 : clamp((chest - 0.6) / 0.5, 0, 1);
  const double off2 = mju_pow(com[0] - feet[0], 2) + mju_pow(com[1] - feet[1], 2);
  double effort = 0, jv = 0, pose = 0;
  double stand[kActCount];
  standPose(stand);
  for (int a = 0; a < kActCount; a++) {
    const int act = z.act[a];
    const double cap = m->actuator_forcerange[2 * act + 1];
    effort += mju_pow(dd->actuator_force[act] / std::fmax(cap, 1e-6), 2);
    jv += mju_pow(dd->qvel[z.jd[a]], 2);
    pose += mju_pow(dd->qpos[z.jq[a]] - stand[a], 2);
  }
  return task.wHeight * lack * lack + task.wPelvis * pLack * pLack + task.wUp * progress * (1 - up) + task.wBalance * standing * off2 +
         task.wVel * vel2 + task.wEffort * effort / kActCount + task.wJointVel * jv + task.wPose * standing * pose / kActCount;
}

double rollout(mjData* dd, const Knots& k, const Task& task, double t0, int steps) {
  const Zombie& z = zombies[0];
  double cost = 0, u[kActCount], com[3];
  for (int s = 0; s < steps; s++) {
    k.at(s * kDt, u);
    for (int a = 0; a < kActCount; a++) dd->ctrl[z.act[a]] = u[a];
    mju_copy3(com, dd->subtree_com + 3 * z.torso);
    mj_step(m, dd);
    cost += stepCost(dd, task, t0 + (s + 1) * kDt, com);
  }
  return cost * kDt;
}

struct Planner {
  int samples = (int)env("DW_SAMPLES", 40), iters = (int)env("DW_ITERS", 2), threads = (int)env("DW_THREADS", 4);
  int horizonSteps = (int)std::lround((kKnots - 1) * kKnotDt / kDt);
  double sigma = env("DW_SIGMA", 0.25);
  std::vector<mjData*> scratch;
  Rng rng{12345};
  Planner() {
    for (int i = 0; i < threads; i++) scratch.push_back(mj_makeData(m));
  }
  ~Planner() {
    for (mjData* s : scratch) mj_deleteData(s);
  }

  void improve(const mjData* now, Knots& nom, const Task& task, double t) {
    std::vector<Knots> cand(samples, nom);
    for (int i = 1; i < samples; i++)
      for (int k = 0; k < kKnots; k++)
        for (int a = 0; a < kActCount; a++) cand[i].u[k][a] += sigma * (a >= kNeckY ? 0.4 : 1) * rng.normal();
    std::vector<double> cost(samples);
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; w++) {
      pool.emplace_back([&, w] {
        for (int i = w; i < samples; i += threads) {
          mj_copyData(scratch[w], m, now);
          cost[i] = rollout(scratch[w], cand[i], task, t, horizonSteps);
        }
      });
    }
    for (auto& th : pool) th.join();
    std::vector<double> sorted = cost;
    std::sort(sorted.begin(), sorted.end());
    const double lambda = std::fmax(1e-9, (sorted[samples / 4] - sorted[0]));
    double wsum = 0;
    Knots next{};
    for (int i = 0; i < samples; i++) {
      const double w = std::exp(-(cost[i] - sorted[0]) / lambda);
      wsum += w;
      for (int k = 0; k < kKnots; k++)
        for (int a = 0; a < kActCount; a++) next.u[k][a] += w * cand[i].u[k][a];
    }
    for (int k = 0; k < kKnots; k++)
      for (int a = 0; a < kActCount; a++) nom.u[k][a] = next.u[k][a] / wsum;
  }
};


// ---- iLQR over blocks of kBlock steps with the targets held ----
//
// Gauss-Newton on a residual vector: the phase's feature gaps, root and joint velocities, and the
// muscle effort (kp (target - q) / cap, the torque the PD target asks for). Block dynamics come
// from one mjd_transitionFD per block, composed over its kBlock steps.

constexpr int kBlock = 5;
constexpr int kGuideR = 4 + kActCount;
constexpr int kNr = kFeatureCount - 3 + 2 + 8 + 3 + kActCount + kActCount + kGuideR;

struct Residual {
  double r[kNr];
};

// Residuals of the state in dd for controls u (kActuators order).
// t: time since the get-up began, for the guide.
void residual(const mjData* dd, const Task& task, double t, const double u[kActCount], double r[kNr]) {
  const Zombie& z = zombies[0];
  const Phase& ph = kPhases[task.phase];
  double f[kFeatureCount];
  features(dd, f);
  int n = 0;
  for (int i = 0; i < kFeatureCount; i++) {
    if (kSquared[i]) continue;
    r[n++] = std::sqrt(ph.weight[i]) * (kOneSided[i] ? std::fmax(0, f[i] - ph.target[i]) : f[i] - ph.target[i]);
  }
  const double* com = dd->subtree_com + 3 * z.torso;
  for (int i = 0; i < 2; i++) {
    const double feet = 0.5 * (dd->xpos[3 * z.foot[0] + i] + dd->xpos[3 * z.foot[1] + i]);
    r[n++] = std::sqrt(ph.weight[fBalance]) * (com[i] - feet);
  }
  double pairs[2][4][2];
  underPairs(dd, pairs);
  for (int k = 0; k < 2; k++)
    for (int p = 0; p < 2; p++)
      for (int i = 0; i < 2; i++) r[n++] = std::sqrt(ph.weight[fHandsUnder + k]) * (pairs[k][2 * p][i] - pairs[k][2 * p + 1][i]);
  for (int i = 0; i < 3; i++) r[n++] = std::sqrt(task.wVel) * dd->qvel[z.dof + i];
  for (int a = 0; a < kActCount; a++) r[n++] = std::sqrt(task.wJointVel) * dd->qvel[z.jd[a]];
  for (int a = 0; a < kActCount; a++) {
    const int act = z.act[a];
    const double kp = -m->actuator_biasprm[mjNBIAS * act + 1] * m->actuator_gear[6 * act];
    const double cap = std::fmax(m->actuator_forcerange[2 * act + 1], 1e-6);
    r[n++] = std::sqrt(task.wEffort / kActCount) * kp * (u[a] - dd->qpos[z.jq[a]]) / cap;
  }
  if (task.guide) {
    const int s = std::min(task.guide->steps() - 1, (int)std::lround(t / kDt));
    const double* g = &task.guide->qpos[(size_t)s * kNq];
    const double* q = dd->qpos + z.qpos;
    const double w = std::sqrt(task.wGuide);
    double rot[3];
    mju_subQuat(rot, q + 3, g + 3);
    r[n++] = w * 3 * (q[2] - g[2]);
    for (int i = 0; i < 3; i++) r[n++] = w * rot[i];
    for (int a = 0; a < kActCount; a++) r[n++] = w * 0.5 * (dd->qpos[z.jq[a]] - g[z.jq[a] - z.qpos]);
  } else {
    for (int i = 0; i < kGuideR; i++) r[n++] = 0;
  }
}

struct Ilqr {
  int H = (int)env("DW_H", 40), threads = (int)env("DW_THREADS", 4);
  double t0 = 0;  // plan time at the start of the horizon
  double mu = 1e-3, kScale = env("DW_KSCALE", 1);
  std::vector<double> U;              // H x kActCount nominal targets
  std::vector<double> Xq, Xv;         // (H+1) block-boundary states along the nominal
  std::vector<double> A, B, Kfb, kff; // per block
  std::vector<mjData*> scratch;
  double cost = 0;

  Ilqr() {
    for (int i = 0; i < std::max(threads, 6); i++) scratch.push_back(mj_makeData(m));
  }
  ~Ilqr() {
    for (mjData* s : scratch) mj_deleteData(s);
  }
  void hold(const mjData* now) {
    const Zombie& z = zombies[0];
    U.assign((size_t)H * kActCount, 0);
    for (int k = 0; k < H; k++)
      for (int a = 0; a < kActCount; a++) U[(size_t)k * kActCount + a] = now->qpos[z.jq[a]];
  }
  void control(int step, double u[kActCount]) const {
    const int k = std::min(H - 1, step / kBlock);
    for (int a = 0; a < kActCount; a++) u[a] = U[(size_t)k * kActCount + a];
  }
  const Traj* guide = nullptr;
  // Guide controls for the block that starts at plan time t, if there is a guide.
  bool guideAt(double t, double* u) const {
    if (!guide) return false;
    const int s = std::min(guide->steps() - 1, (int)std::lround(t / kDt));
    for (int a = 0; a < kActCount; a++) u[a] = guide->ctrl[(size_t)s * kActCount + a];
    return true;
  }
  void shift(int blocks) {
    for (int k = 0; k < H; k++) {
      const int from = k + blocks;
      if (from < H) {
        for (int a = 0; a < kActCount; a++) U[(size_t)k * kActCount + a] = U[(size_t)from * kActCount + a];
      } else if (!guideAt(t0 + from * kBlock * kDt, &U[(size_t)k * kActCount])) {
        for (int a = 0; a < kActCount; a++) U[(size_t)k * kActCount + a] = U[(size_t)(H - 1) * kActCount + a];
      }
    }
  }

  // Rolls out from `now` with u = U + alpha k + K dx; returns the cost and, if keep, stores the
  // new nominal.
  double rollout(mjData* dd, const mjData* now, const Task& task, double alpha, bool feedback, std::vector<double>* Uout,
                 std::vector<double>* Xqo, std::vector<double>* Xvo) {
    const Zombie& z = zombies[0];
    mj_copyData(dd, m, now);
    double c = 0, r[kNr], u[kActCount], dx[kNx];
    for (int k = 0; k < H; k++) {
      if (Xqo) {
        for (int i = 0; i < kNq; i++) (*Xqo)[(size_t)k * kNq + i] = dd->qpos[z.qpos + i];
        for (int i = 0; i < kNv; i++) (*Xvo)[(size_t)k * kNv + i] = dd->qvel[z.dof + i];
      }
      for (int a = 0; a < kActCount; a++) u[a] = U[(size_t)k * kActCount + a];
      if (feedback) {
        mj_differentiatePos(m, dx, 1, &Xq[(size_t)k * kNq], dd->qpos + z.qpos);
        for (int i = 0; i < kNv; i++) dx[kNv + i] = dd->qvel[z.dof + i] - Xv[(size_t)k * kNv + i];
        const double* K = &Kfb[(size_t)k * kActCount * kNx];
        for (int a = 0; a < kActCount; a++) {
          u[a] += alpha * kff[(size_t)k * kActCount + a];
          for (int j = 0; j < kNx; j++) u[a] += kScale * K[a * kNx + j] * dx[j];
        }
      }
      if (Uout)
        for (int a = 0; a < kActCount; a++) (*Uout)[(size_t)k * kActCount + a] = u[a];
      for (int a = 0; a < kActCount; a++) dd->ctrl[z.act[a]] = u[a];
      for (int s = 0; s < kBlock; s++) mj_step(m, dd);
      residual(dd, task, t0 + (k + 1) * kBlock * kDt, u, r);
      c += mju_dot(r, r, kNr);
    }
    if (Xqo) {
      for (int i = 0; i < kNq; i++) (*Xqo)[(size_t)H * kNq + i] = dd->qpos[z.qpos + i];
      for (int i = 0; i < kNv; i++) (*Xvo)[(size_t)H * kNv + i] = dd->qvel[z.dof + i];
    }
    return c * kBlock * kDt;
  }

  bool blockFD = env("DW_BLOCKFD", 0) != 0;

  // End state of kBlock steps from base, in tangent coordinates relative to `ref` (qpos).
  static void blockEnd(mjData* w, const mjData* base, const double* ref, double* out) {
    const Zombie& z = zombies[0];
    for (int s = 0; s < kBlock; s++) mj_step(m, w);
    mj_differentiatePos(m, out, 1, ref, w->qpos + z.qpos);
    for (int i = 0; i < kNv; i++) out[kNv + i] = w->qvel[z.dof + i];
    (void)base;
  }

  // Centered finite differences of the whole block map, so contacts that come and go inside the
  // block are in the derivative.
  static void blockDerivatives(mjData* dd, double* Ak, double* Bk) {
    const Zombie& z = zombies[0];
    mjData* base = mj_makeData(m);
    mjData* w = mj_makeData(m);
    mj_copyData(base, m, dd);
    const double eps = 1e-5;
    std::vector<double> q0(base->qpos + z.qpos, base->qpos + z.qpos + kNq);
    double plus[kNx], minus[kNx];
    for (int j = 0; j < kNx + kActCount; j++) {
      for (int sgn = 0; sgn < 2; sgn++) {
        mj_copyData(w, m, base);
        const double e = sgn == 0 ? eps : -eps;
        if (j < kNv) {
          double dv[kNv] = {0};
          dv[j] = 1;
          mj_integratePos(m, w->qpos, dv, e);
        } else if (j < kNx) {
          w->qvel[z.dof + j - kNv] += e;
        } else {
          w->ctrl[z.act[j - kNx]] += e;
        }
        blockEnd(w, base, q0.data(), sgn == 0 ? plus : minus);
      }
      for (int i = 0; i < kNx; i++) {
        const double g = (plus[i] - minus[i]) / (2 * eps);
        if (j < kNx) Ak[i * kNx + j] = g;
        else Bk[i * kActCount + j - kNx] = g;
      }
    }
    mj_deleteData(base);
    mj_deleteData(w);
  }

  // Block transition and residual Jacobians at block k of the nominal.
  void linearize(int k, mjData* dd, const Task& task, double* Ak, double* Bk, double* Jx, double* Ju, double* r0) {
    const Zombie& z = zombies[0];
    const double* u = &U[(size_t)k * kActCount];
    mju_copy(dd->qpos + z.qpos, &Xq[(size_t)k * kNq], kNq);
    mju_copy(dd->qvel + z.dof, &Xv[(size_t)k * kNv], kNv);
    for (int a = 0; a < kActCount; a++) dd->ctrl[z.act[a]] = u[a];
    mj_forward(m, dd);
    std::vector<double> A1(kNx * kNx), B1(kNx * m->nu), Ba(kNx * kActCount), tmp(kNx * kNx), tmpB(kNx * kActCount);
    if (blockFD) {
      blockDerivatives(dd, Ak, Bk);
    } else {
      mjd_transitionFD(m, dd, 1e-6, 0, A1.data(), B1.data(), nullptr, nullptr);
      for (int i = 0; i < kNx; i++)
        for (int a = 0; a < kActCount; a++) Ba[i * kActCount + a] = B1[i * m->nu + z.act[a]];
      mju_copy(Ak, A1.data(), kNx * kNx);
      mju_copy(Bk, Ba.data(), kNx * kActCount);
      for (int j = 1; j < kBlock; j++) {
        mju_mulMatMat(tmpB.data(), A1.data(), Bk, kNx, kNx, kActCount);
        for (int i = 0; i < kNx * kActCount; i++) Bk[i] = tmpB[i] + Ba[i];
        mju_mulMatMat(tmp.data(), A1.data(), Ak, kNx, kNx, kNx);
        mju_copy(Ak, tmp.data(), kNx * kNx);
      }
    }
    // Residuals are taken at the block's end state, so their Jacobian chains through the block.
    mju_copy(dd->qpos + z.qpos, &Xq[(size_t)(k + 1) * kNq], kNq);
    mju_copy(dd->qvel + z.dof, &Xv[(size_t)(k + 1) * kNv], kNv);
    mj_kinematics(m, dd);
    mj_comPos(m, dd);
    const double tEnd = t0 + (k + 1) * kBlock * kDt;
    residual(dd, task, tEnd, u, r0);
    double Jend[kNr * kNx];
    const double eps = 1e-6;
    std::vector<double> q0(dd->qpos + z.qpos, dd->qpos + z.qpos + kNq);
    for (int j = 0; j < kNx; j++) {
      double r1[kNr], dv[kNv] = {0};
      if (j < kNv) {
        dv[j] = 1;
        mju_copy(dd->qpos + z.qpos, q0.data(), kNq);
        mj_integratePos(m, dd->qpos, dv, eps);
        mj_kinematics(m, dd);
        mj_comPos(m, dd);
        residual(dd, task, tEnd, u, r1);
        mju_copy(dd->qpos + z.qpos, q0.data(), kNq);
      } else {
        dd->qvel[z.dof + j - kNv] += eps;
        residual(dd, task, tEnd, u, r1);
        dd->qvel[z.dof + j - kNv] -= eps;
      }
      for (int i = 0; i < kNr; i++) Jend[i * kNx + j] = (r1[i] - r0[i]) / eps;
    }
    mj_kinematics(m, dd);
    mj_comPos(m, dd);
    // Effort residuals depend on u directly; everything depends on u through the block's end state.
    mju_mulMatMat(Jx, Jend, Ak, kNr, kNx, kNx);
    mju_mulMatMat(Ju, Jend, Bk, kNr, kNx, kActCount);
    const int e0 = kNr - kActCount;
    for (int a = 0; a < kActCount; a++) {
      const int act = z.act[a];
      const double kp = -m->actuator_biasprm[mjNBIAS * act + 1] * m->actuator_gear[6 * act];
      const double cap = std::fmax(m->actuator_forcerange[2 * act + 1], 1e-6);
      Ju[(e0 + a) * kActCount + a] += std::sqrt(task.wEffort / kActCount) * kp / cap;
    }
  }

  void improve(const mjData* now, const Task& task) {
    const Zombie& z = zombies[0];
    (void)z;
    Xq.assign((size_t)(H + 1) * kNq, 0);
    Xv.assign((size_t)(H + 1) * kNv, 0);
    cost = rollout(scratch[0], now, task, 0, false, nullptr, &Xq, &Xv);
    A.assign((size_t)H * kNx * kNx, 0);
    B.assign((size_t)H * kNx * kActCount, 0);
    std::vector<double> Jx((size_t)H * kNr * kNx), Ju((size_t)H * kNr * kActCount), R0((size_t)H * kNr);
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; w++) {
      pool.emplace_back([&, w] {
        for (int k = w; k < H; k += threads)
          linearize(k, scratch[w], task, &A[(size_t)k * kNx * kNx], &B[(size_t)k * kNx * kActCount], &Jx[(size_t)k * kNr * kNx],
                    &Ju[(size_t)k * kNr * kActCount], &R0[(size_t)k * kNr]);
      });
    }
    for (auto& th : pool) th.join();
    for (int k = 0; k < H; k++) {
      double amax = 0;
      for (int i = 0; i < kNx * kNx; i++) amax = std::fmax(amax, std::fabs(A[(size_t)k * kNx * kNx + i]));
      if ((!std::isfinite(amax) || amax > 2e3) && k > 0) {
        mju_copy(&A[(size_t)k * kNx * kNx], &A[(size_t)(k - 1) * kNx * kNx], kNx * kNx);
        mju_copy(&B[(size_t)k * kNx * kActCount], &B[(size_t)(k - 1) * kNx * kActCount], kNx * kActCount);
      }
    }
    // Backward pass, Gauss-Newton: l = |r(x_{k+1}(x_k, u_k))|^2.
    Kfb.assign((size_t)H * kActCount * kNx, 0);
    kff.assign((size_t)H * kActCount, 0);
    double dV1 = 0, dV2 = 0;
    for (int attempt = 0; attempt < 8; attempt++) {
      std::vector<double> Vx(kNx, 0), Vxx(kNx * kNx, 0);
      bool ok = true;
      for (int k = H - 1; k >= 0 && ok; k--) {
        const double* a = &A[(size_t)k * kNx * kNx];
        const double* b = &B[(size_t)k * kNx * kActCount];
        const double* jx = &Jx[(size_t)k * kNr * kNx];
        const double* ju = &Ju[(size_t)k * kNr * kActCount];
        const double* r = &R0[(size_t)k * kNr];
        std::vector<double> Qx(kNx), Qu(kActCount), Qxx(kNx * kNx), Quu(kActCount * kActCount), Qux(kActCount * kNx),
            VA(kNx * kNx), VB(kNx * kActCount), t1(kNx * kNx);
        mju_mulMatTVec(Qx.data(), jx, r, kNr, kNx);
        mju_mulMatTVec(Qu.data(), ju, r, kNr, kActCount);
        std::vector<double> tx(kNx), tu(kActCount);
        mju_mulMatTVec(tx.data(), a, Vx.data(), kNx, kNx);
        mju_mulMatTVec(tu.data(), b, Vx.data(), kNx, kActCount);
        for (int i = 0; i < kNx; i++) Qx[i] = 2 * Qx[i] + tx[i];
        for (int i = 0; i < kActCount; i++) Qu[i] = 2 * Qu[i] + tu[i];
        mju_mulMatTMat(Qxx.data(), jx, jx, kNr, kNx, kNx);
        mju_mulMatTMat(Quu.data(), ju, ju, kNr, kActCount, kActCount);
        mju_mulMatTMat(Qux.data(), ju, jx, kNr, kActCount, kNx);
        mju_mulMatMat(VA.data(), Vxx.data(), a, kNx, kNx, kNx);
        mju_mulMatMat(VB.data(), Vxx.data(), b, kNx, kNx, kActCount);
        mju_mulMatTMat(t1.data(), a, VA.data(), kNx, kNx, kNx);
        for (int i = 0; i < kNx * kNx; i++) Qxx[i] = 2 * Qxx[i] + t1[i];
        std::vector<double> t2(kActCount * kActCount), t3(kActCount * kNx);
        mju_mulMatTMat(t2.data(), b, VB.data(), kNx, kActCount, kActCount);
        mju_mulMatTMat(t3.data(), b, VA.data(), kNx, kActCount, kNx);
        for (int i = 0; i < kActCount * kActCount; i++) Quu[i] = 2 * Quu[i] + t2[i];
        for (int i = 0; i < kActCount * kNx; i++) Qux[i] = 2 * Qux[i] + t3[i];
        std::vector<double> L(Quu);
        for (int i = 0; i < kActCount; i++) L[i * kActCount + i] += mu;
        if (mju_cholFactor(L.data(), kActCount, 0) < kActCount) {
          ok = false;
          break;
        }
        double* K = &Kfb[(size_t)k * kActCount * kNx];
        double* kk = &kff[(size_t)k * kActCount];
        mju_cholSolve(kk, L.data(), Qu.data(), kActCount);
        mju_scl(kk, kk, -1, kActCount);
        {
          double qkk = 0;
          for (int i = 0; i < kActCount; i++)
            for (int j = 0; j < kActCount; j++) qkk += kk[i] * Quu[i * kActCount + j] * kk[j];
          dV1 += mju_dot(kk, Qu.data(), kActCount);
          dV2 += 0.5 * qkk;
        }
        for (int c = 0; c < kNx; c++) {
          double col[kActCount], out[kActCount];
          for (int i = 0; i < kActCount; i++) col[i] = Qux[i * kNx + c];
          mju_cholSolve(out, L.data(), col, kActCount);
          for (int i = 0; i < kActCount; i++) K[i * kNx + c] = -out[i];
        }
        // V = Q terms with the policy plugged in.
        std::vector<double> KtQuu(kNx * kActCount), t4(kNx * kNx);
        for (int i = 0; i < kNx; i++) {
          double v = Qx[i];
          for (int j = 0; j < kActCount; j++) {
            double qk = 0;
            for (int l = 0; l < kActCount; l++) qk += Quu[j * kActCount + l] * kk[l];
            v += K[j * kNx + i] * qk + K[j * kNx + i] * Qu[j] + Qux[j * kNx + i] * kk[j];
          }
          Vx[i] = v;
        }
        mju_mulMatTMat(KtQuu.data(), K, Quu.data(), kActCount, kNx, kActCount);
        mju_mulMatMat(t4.data(), KtQuu.data(), K, kNx, kActCount, kNx);
        for (int i = 0; i < kNx; i++)
          for (int j = 0; j < kNx; j++) {
            double v = Qxx[i * kNx + j] + t4[i * kNx + j];
            for (int l = 0; l < kActCount; l++) v += K[l * kNx + i] * Qux[l * kNx + j] + Qux[l * kNx + i] * K[l * kNx + j];
            Vxx[i * kNx + j] = v;
          }
        for (int i = 0; i < kNx; i++)
          for (int j = 0; j < i; j++) Vxx[i * kNx + j] = Vxx[j * kNx + i] = 0.5 * (Vxx[i * kNx + j] + Vxx[j * kNx + i]);
      }
      if (ok) break;
      mu *= 10;
      dV1 = dV2 = 0;
    }
    // Forward pass: line search in parallel.
    const double alphas[6] = {1, 0.5, 0.25, 0.12, 0.05, 0.02};
    std::vector<double> c(6);
    std::vector<std::vector<double>> Us(6, std::vector<double>((size_t)H * kActCount));
    pool.clear();
    for (int w = 0; w < 6; w++)
      pool.emplace_back([&, w] { c[w] = rollout(scratch[w], now, task, alphas[w], true, &Us[w], nullptr, nullptr); });
    for (auto& th : pool) th.join();
    int best = (int)(std::min_element(c.begin(), c.end()) - c.begin());
    if (std::getenv("DW_DEBUG")) {
      std::printf("    cost %.4g |", cost);
      for (int w = 0; w < 6; w++) std::printf(" a%.2g: %+.3g (pred %+.3g)", alphas[w], c[w] - cost, (alphas[w] * dV1 + alphas[w] * alphas[w] * dV2) * kBlock * kDt);
      std::printf(" mu %.1e\n", mu);
    }
    if (c[best] < cost) {
      U = Us[best];
      cost = c[best];
      mu = std::fmax(1e-6, mu * 0.3);
    } else {
      mu = std::fmin(1e6, mu * 10);
    }
  }
};


void writeTraj(const std::string& path, const Traj& tr) {
  std::ofstream f(path + ".tmp", std::ios::binary);
  const int n = tr.steps();
  f.write((const char*)&n, sizeof(n));
  f.write((const char*)tr.qpos.data(), sizeof(double) * tr.qpos.size());
  f.write((const char*)tr.qvel.data(), sizeof(double) * tr.qvel.size());
  f.write((const char*)tr.ctrl.data(), sizeof(double) * tr.ctrl.size());
  f.close();
  std::rename((path + ".tmp").c_str(), path.c_str());
}

Traj readTraj(const std::string& path) {
  Traj tr;
  std::ifstream f(path, std::ios::binary);
  int n = 0;
  f.read((char*)&n, sizeof(n));
  tr.qpos.resize((size_t)n * kNq);
  tr.qvel.resize((size_t)n * kNv);
  tr.ctrl.resize((size_t)n * kActCount);
  f.read((char*)tr.qpos.data(), sizeof(double) * tr.qpos.size());
  f.read((char*)tr.qvel.data(), sizeof(double) * tr.qvel.size());
  f.read((char*)tr.ctrl.data(), sizeof(double) * tr.ctrl.size());
  return tr;
}

// Plans one get-up from start `st`; returns seconds until it stood, or -1.
double plan(const Start& st, Task task, Planner& pl, Traj& tr, double tmax, bool verbose) {
  const Zombie& z = zombies[0];
  setMuscles(st);
  mjData* real = mj_makeData(m);
  loadStart(real, st);
  task.h0 = real->xpos[3 * z.torso + 2];
  task.p0 = real->xpos[3 * z.pelvis + 2];
  Knots nom;
  holdPose(real, nom);
  const bool phased = env("DW_PHASED", 0) != 0;
  double f[kFeatureCount];
  features(real, f);
  if (phased) task.phase = f[fFwd] < -0.6 ? 1 : 0;
  if (phased && f[fChest] > 0.3 && f[fPelvis] > 0.3) task.phase = (int)env("DW_PHASE_FROM_FOURS", 2);
  double inTol = 0;
  double stoodFor = 0, stoodAt = -1;
  const bool useIlqr = env("DW_ILQR", 0) != 0;
  Ilqr il;
  if (useIlqr) {
    il.hold(real);
    il.guide = task.guide;
    for (int k = 0; k < il.H; k++) il.guideAt(k * kBlock * kDt, &il.U[(size_t)k * kActCount]);
    task.phase = std::max(task.phase, 0);
  }
  for (int k = 0; k * kExec * kDt < tmax; k++) {
    const double t = k * kExec * kDt;
    for (int it = 0; it < pl.iters; it++) {
      il.t0 = t;
      if (useIlqr) il.improve(real, task);
      else pl.improve(real, nom, task, t);
    }
    double u[kActCount];
    for (int s = 0; s < kExec; s++) {
      if (useIlqr) il.control(s, u);
      else nom.at(s * kDt, u);
      for (int a = 0; a < kActCount; a++) real->ctrl[z.act[a]] = u[a];
      for (int i = 0; i < kNq; i++) tr.qpos.push_back(real->qpos[z.qpos + i]);
      for (int i = 0; i < kNv; i++) tr.qvel.push_back(real->qvel[z.dof + i]);
      for (int a = 0; a < kActCount; a++) tr.ctrl.push_back(u[a]);
      mj_step(m, real);
    }
    Knots shifted;
    for (int i = 0; i < kKnots; i++) nom.at(kExec * kDt + i * kKnotDt, shifted.u[i]);
    nom = shifted;
    if (useIlqr) il.shift(kExec / kBlock);
    const double chest = real->xpos[3 * z.torso + 2];
    const double up = real->xmat[9 * z.torso + 8];
    if (verbose && k % 10 == 0) std::printf("  t %.2f chest %.2f up %.2f phase %d cost %.3g mu %.1e\n", t, chest, up, task.phase, il.cost, il.mu);
    if (phased) {
      features(real, f);
      inTol = phaseDone(kPhases[task.phase], f) ? inTol + kExec * kDt : 0;
      if (inTol >= 0.25 && task.phase == (int)env("DW_LAST_PHASE", -1)) {
        stoodAt = t;
        break;
      }
      if (inTol >= 0.25 && task.phase < kPhaseCount - 1) {
        task.phase++;
        inTol = 0;
        if (verbose) std::printf("  t %.2f -> %s\n", t, kPhases[task.phase].name);
      }
    }
    stoodFor = chest > task.top - 0.1 && up > 0.85 ? stoodFor + kExec * kDt : 0;
    if (stoodFor >= 1.0) {
      stoodAt = t - 1.0;
      break;
    }
  }
  mj_deleteData(real);
  return stoodAt;
}

int planCmd(const std::string& startsPath, const std::string& outDir, int first, int count) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  Planner pl;
  Task task;
  Traj guide;
  if (const char* g = std::getenv("DW_GUIDE")) {
    guide = readTraj(g);
    task.guide = &guide;
  }
  for (int i = first; i < std::min((int)starts.size(), first + count); i++) {
    const std::string path = outDir + "/" + starts[i].tag + ".traj";
    if (std::ifstream(path)) continue;
    Traj tr;
    auto t0 = std::chrono::steady_clock::now();
    const double stood = plan(starts[i], task, pl, tr, env("DW_TMAX", 10.0), std::getenv("DW_VERBOSE"));
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s: %s in %.1f s wall\n", starts[i].tag.c_str(), stood >= 0 ? ("stood at " + std::to_string(stood)).c_str() : "did not stand", wall);
    std::fflush(stdout);
    writeTraj(path, tr);
  }
  return 0;
}


// ---- Keyframe get-ups refined by the cross-entropy method ----
//
// A get-up is a short list of key poses, each with a duration; the muscle targets ease from one
// key to the next (smoothstep). The initial keys sketch how hurt people get up: hands under the
// chest, push up onto all fours with the elbows locked, bring the stronger leg forward, come up
// over it into a half kneel, stand. CEM then searches the key poses and durations over full
// rollouts on the exact model from the real lying state, so the result is whatever motion the
// zombie's damaged muscles can actually perform. Roll keys come first when it is not face down.

struct Key {
  int phase;  // kPhases goal scored when this key ends, -1 none
  double dur;
  double q[kActCount];
};

void armTarget(Zombie& zz, int side, double fwd, double out, double up, double q[kActCount]) {
  const double rel[3] = {fwd, side == 0 ? -out : out, up};
  double local[3];
  fromShoulder(zz, side, rel, local);
  for (int it = 0; it < 40; it++) armIK(zz, side, local);
  for (int k = 0; k < kArmDof; k++) q[kArmActs[side][k]] = zz.armQ[side][k];
}

constexpr double kElbowLock = -1.6;

// Key durations and leg angles, overridable as DW_POSE="1.0,1.2,..." while sketching.
double kPoseEnv[19] = {1.2, 1.2, 1.2, -2.0, -0.5, -0.2, 1.4, -2.3, -2.3, -0.6, 0.55, -0.15, 1.2, -1.4, -1.7, -0.5, -2.3, -2.4, 0.5};
bool poseEnvRead = [] {
  if (const char* v = std::getenv("DW_POSE")) {
    std::stringstream in(v);
    std::string item;
    for (int i = 0; i < 19 && std::getline(in, item, ','); i++) kPoseEnv[i] = std::atof(item.c_str());
  }
  return true;
}();  // past straight: the joint limit carries the load

std::vector<Key> initialKeys(const mjData* dd, const Start& st) {
  Zombie zz = zombies[0];
  for (int side = 0; side < 2; side++)
    for (int k = 0; k < kArmDof; k++) zz.armQ[side][k] = dd->qpos[zz.jq[kArmActs[side][k]]];
  const int lead = st.strength[kKneeL] > st.strength[kKneeR] ? 1 : 0, trail = 1 - lead;
  std::vector<Key> keys;
  const auto legs = [](double q[kActCount], int side, double hipX, double hipY, double knee, double ankle) {
    const int o = side * kLegStride;
    q[kHipXR + o] = hipX;
    q[kHipYR + o] = hipY;
    q[kKneeR + o] = knee;
    q[kAnkYR + o] = ankle;
  };
  const double fwd = dd->xmat[9 * zz.torso + 6];
  if (fwd > -0.5) {
    // Lowest side: where gravity points in the chest's frame. The upper arm reaches across and the
    // upper leg swings over, which levers the body onto its front.
    const int low = dd->xmat[9 * zz.torso + 7] > 0 ? 0 : 1, high = 1 - low;
    Key r1{-1, 1.0, {0}};
    armTarget(zz, high, 0.35, -0.45, -0.05, r1.q);
    armTarget(zz, low, 0.0, 0.1, 0.45, r1.q);
    legs(r1.q, high, 0.3, -1.2, -1.4, 0);
    legs(r1.q, low, 0, -0.3, -0.4, 0);
    r1.q[kAbdZ] = high == 0 ? 0.4 : -0.4;
    keys.push_back(r1);
    Key r2 = r1;
    r2.phase = 0;
    r2.dur = 0.9;
    armTarget(zz, high, 0.45, -0.25, 0.0, r2.q);
    legs(r2.q, high, 0.1, -0.6, -0.8, 0);
    keys.push_back(r2);
  }
  // Face down: hands under the chest, push up onto all fours with the elbows locked, tuck the toes
  // and lift the knees into a bear stance, walk the weight back over the feet into a squat with the
  // hands still down, then bring the chest up into a crouch that the walking balance can stand up
  // out of.
  const double* P = kPoseEnv;
  Key gather{-1, P[0], {0}};
  armTarget(zz, 0, 0.3, 0.12, -0.12, gather.q);
  armTarget(zz, 1, 0.3, 0.12, -0.12, gather.q);
  // Knees drawn in under the hips first, so the arms only lift the chest off the thighs: a press-up
  // off the floor needs more elbow torque than a hurt arm has.
  for (int side = 0; side < 2; side++) legs(gather.q, side, 0, P[16], P[17], P[18]);
  const bool onFours = dd->xpos[3 * zz.torso + 2] > 0.3;
  if (!onFours) keys.push_back(gather);
  Key fours{1, P[1], {0}};
  armTarget(zz, 0, 0.6, 0.03, 0.05, fours.q);
  armTarget(zz, 1, 0.6, 0.03, 0.05, fours.q);
  fours.q[kElbR] = fours.q[kElbL] = kElbowLock;
  for (int side = 0; side < 2; side++) legs(fours.q, side, 0, -1.57, -1.57, 0.5);
  if (!onFours) keys.push_back(fours);
  Key bear = fours;
  bear.phase = -1;
  bear.dur = P[2];
  for (int side = 0; side < 2; side++) legs(bear.q, side, 0, P[3], P[4], P[5]);
  keys.push_back(bear);
  Key squat = bear;
  squat.dur = P[6];
  for (int side = 0; side < 2; side++) legs(squat.q, side, 0, P[7], P[8], P[9]);
  armTarget(zz, 0, P[10], 0.05, P[11], squat.q);
  armTarget(zz, 1, P[10], 0.05, P[11], squat.q);
  squat.q[kElbR] = squat.q[kElbL] = kElbowLock;
  keys.push_back(squat);
  Key crouch{-1, P[12], {0}};
  standPose(crouch.q);
  crouch.q[kAbdY] = -0.3;
  for (int side = 0; side < 2; side++) legs(crouch.q, side, 0, P[13], P[14], P[15]);
  armTarget(zz, 0, 0.25, 0.05, -0.4, crouch.q);
  armTarget(zz, 1, 0.25, 0.05, -0.4, crouch.q);
  keys.push_back(crouch);
  return keys;
}

constexpr double kHold = 1.5;  // s standing still after the last key, scored as the stand phase

struct KeyResult {
  double cost, standScore;
  bool stood;
};

double smoothstep(double x) {
  x = clamp(x, 0, 1);
  return x * x * (3 - 2 * x);
}

// Runs a keyframe sequence from the start state in dd (overwritten), scoring it; records it into
// tr when given.
KeyResult runKeys(mjData* dd, const mjData* start, const std::vector<Key>& keys, const Task& task, Traj* tr) {
  const Zombie& z = zombies[0];
  mj_copyData(dd, m, start);
  double prev[kActCount], u[kActCount], com[3], f[kFeatureCount];
  for (int a = 0; a < kActCount; a++) prev[a] = start->qpos[z.jq[a]];
  double cost = 0;
  KeyResult res{0, 0, false};
  const Phase& standPh = kPhases[kPhaseCount - 1];
  const size_t nk = keys.size();
  for (size_t k = 0; k <= nk; k++) {
    const double dur = k < nk ? keys[k].dur : kHold;
    const int steps = (int)std::lround(dur / kDt);
    for (int s = 0; s < steps; s++) {
      const double w = k < nk ? smoothstep((s + 1) * kDt / dur) : 1;
      const double* to = k < nk ? keys[k].q : keys[nk - 1].q;
      for (int a = 0; a < kActCount; a++) u[a] = prev[a] + w * (to[a] - prev[a]);
      for (int a = 0; a < kActCount; a++) dd->ctrl[z.act[a]] = u[a];
      if (tr) {
        for (int i = 0; i < kNq; i++) tr->qpos.push_back(dd->qpos[z.qpos + i]);
        for (int i = 0; i < kNv; i++) tr->qvel.push_back(dd->qvel[z.dof + i]);
        for (int a = 0; a < kActCount; a++) tr->ctrl.push_back(u[a]);
      }
      mju_copy3(com, dd->subtree_com + 3 * z.torso);
      mj_step(m, dd);
      double effort = 0, vel2 = 0;
      for (int a = 0; a < kActCount; a++) {
        const int act = z.act[a];
        effort += mju_pow(dd->actuator_force[act] / std::fmax(m->actuator_forcerange[2 * act + 1], 1e-6), 2);
      }
      for (int i = 0; i < 3; i++) vel2 += mju_pow((dd->subtree_com[3 * z.torso + i] - com[i]) / kDt, 2);
      cost += kDt * (task.wEffort * effort / kActCount + task.wVel * vel2);
      if (k == nk) {
        features(dd, f);
        double c = 0;
        for (int i = 0; i < kFeatureCount; i++) {
          const double g = featureGap(standPh, f, i);
          c += standPh.weight[i] * (kSquared[i] ? g : g * g);
        }
        cost += kDt * 4 * c;
      }
    }
    if (k < nk) {
      for (int a = 0; a < kActCount; a++) prev[a] = keys[k].q[a];
      if (keys[k].phase >= 0) {
        features(dd, f);
        const Phase& ph = kPhases[keys[k].phase];
        for (int i = 0; i < kFeatureCount; i++) {
          const double g = featureGap(ph, f, i);
          cost += 0.5 * ph.weight[i] * (kSquared[i] ? g : g * g);
        }
      }
    }
  }
  features(dd, f);
  res.stood = f[fChest] > 1.05 && f[fUp] > 0.85 && f[fBalance] < 0.02;
  res.standScore = f[fChest];
  res.cost = cost + 50 * std::fmax(0, 1.1 - f[fChest]);
  return res;
}

constexpr int kKeyParams = 1 + kActCount;

std::vector<Key> unpack(const std::vector<Key>& shape, const double* theta) {
  std::vector<Key> keys = shape;
  for (size_t k = 0; k < keys.size(); k++) {
    keys[k].dur = clamp(theta[k * kKeyParams], 0.4, 2.5);
    for (int a = 0; a < kActCount; a++) keys[k].q[a] = theta[k * kKeyParams + 1 + a];
  }
  return keys;
}

// Cross-entropy search over key poses and durations. Returns the best keys found.
std::vector<Key> cem(const mjData* start, const std::vector<Key>& init, const Task& task, bool verbose) {
  const int n = (int)init.size() * kKeyParams;
  const int samples = (int)env("DW_SAMPLES", 48), elites = (int)env("DW_ELITES", 8), iters = (int)env("DW_CEM_ITERS", 30);
  const int threads = (int)env("DW_THREADS", 4);
  std::vector<double> mean(n), sigma(n);
  for (size_t k = 0; k < init.size(); k++) {
    mean[k * kKeyParams] = init[k].dur;
    sigma[k * kKeyParams] = env("DW_SIGMA_T", 0.25);
    for (int a = 0; a < kActCount; a++) {
      mean[k * kKeyParams + 1 + a] = init[k].q[a];
      sigma[k * kKeyParams + 1 + a] = env("DW_SIGMA", 0.25) * (a >= kNeckY ? 0.3 : 1);
    }
  }
  std::vector<mjData*> scratch;
  for (int w = 0; w < threads; w++) scratch.push_back(mj_makeData(m));
  Rng rng{0x5eedull + (uint64_t)env("DW_SEED", 1)};
  std::vector<double> best = mean;
  double bestCost = 1e300;
  for (int it = 0; it < iters; it++) {
    std::vector<std::vector<double>> th(samples, mean);
    for (int i = 1; i < samples; i++)
      for (int j = 0; j < n; j++) th[i][j] += sigma[j] * rng.normal();
    if (it > 0) th[1] = best;
    std::vector<KeyResult> res(samples);
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; w++)
      pool.emplace_back([&, w] {
        for (int i = w; i < samples; i += threads) res[i] = runKeys(scratch[w], start, unpack(init, th[i].data()), task, nullptr);
      });
    for (auto& t : pool) t.join();
    std::vector<int> order(samples);
    for (int i = 0; i < samples; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return res[a].cost < res[b].cost; });
    if (res[order[0]].cost < bestCost) {
      bestCost = res[order[0]].cost;
      best = th[order[0]];
    }
    for (int j = 0; j < n; j++) {
      double mu = 0, var = 0;
      for (int e = 0; e < elites; e++) mu += th[order[e]][j] / elites;
      for (int e = 0; e < elites; e++) var += mju_pow(th[order[e]][j] - mu, 2) / elites;
      mean[j] = mu;
      sigma[j] = std::fmax(0.6 * sigma[j] + 0.4 * std::sqrt(var), j % kKeyParams == 0 ? 0.03 : 0.02);
    }
    if (verbose)
      std::printf("  iter %d best %.3f (chest %.2f%s) elite mean %.3f\n", it, res[order[0]].cost, res[order[0]].standScore,
                  res[order[0]].stood ? ", stood" : "", res[order[elites - 1]].cost);
  }
  for (mjData* s : scratch) mj_deleteData(s);
  return unpack(init, best.data());
}

int keysCmd(const std::string& startsPath, const std::string& outDir, int first, int count) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  Task task;
  mjData* start = mj_makeData(m);
  mjData* dd = mj_makeData(m);
  for (int i = first; i < std::min((int)starts.size(), first + count); i++) {
    const std::string path = outDir + "/" + starts[i].tag + ".traj";
    if (std::ifstream(path)) continue;
    auto t0 = std::chrono::steady_clock::now();
    setMuscles(starts[i]);
    loadStart(start, starts[i]);
    const std::vector<Key> keys = cem(start, initialKeys(start, starts[i]), task, std::getenv("DW_VERBOSE"));
    Traj tr;
    const KeyResult r = runKeys(dd, start, keys, task, &tr);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double total = kHold;
    for (const Key& k : keys) total += k.dur;
    std::printf("%s: %s, chest %.2f, %.1f s long, cost %.3f, %.0f s wall\n", starts[i].tag.c_str(), r.stood ? "stood" : "did not stand",
                r.standScore, total, r.cost, wall);
    std::fflush(stdout);
    writeTraj(path, tr);
  }
  mj_deleteData(start);
  mj_deleteData(dd);
  return 0;
}

// ---- Tracking: time-varying LQR around a planned get-up ----
//
// State error is MuJoCo's tangent-space difference: 36 position coordinates (root translation,
// root rotation vector, joints) then 36 velocities. Gains come from a discrete Riccati sweep over
// mjd_transitionFD linearizations along the trajectory, every kGainEvery steps.

constexpr int kGainEvery = kBlock;

struct Gains {
  int every = kGainEvery;
  std::vector<float> K;  // per gain sample: kActCount x kNx, row-major
  const float* at(int step) const {
    const int n = (int)K.size() / (kActCount * kNx);
    const int i = std::min(n - 1, step / every);
    return &K[(size_t)i * kActCount * kNx];
  }
};

void stateCost(const Start& st, double Q[kNx], double R[kActCount]) {
  for (int i = 0; i < kNx; i++) Q[i] = 0;
  Q[0] = Q[1] = 0.2;
  Q[2] = 10;
  Q[3] = Q[4] = 30;
  Q[5] = 2;
  for (int i = 6; i < kNv; i++) Q[i] = 3;
  for (int i = kNv; i < kNv + 6; i++) Q[i] = 0.3;
  for (int i = kNv + 6; i < kNx; i++) Q[i] = 0.03;
  for (int a = 0; a < kActCount; a++) R[a] = env("DW_LQR_R", 1.0);
  (void)st;
}

// Writes the state (in model coordinates) of trajectory step s into dd.
void setState(mjData* dd, const Traj& tr, int s) {
  const Zombie& z = zombies[0];
  mju_copy(dd->qpos + z.qpos, &tr.qpos[(size_t)s * kNq], kNq);
  mju_copy(dd->qvel + z.dof, &tr.qvel[(size_t)s * kNv], kNv);
  for (int a = 0; a < kActCount; a++) dd->ctrl[z.act[a]] = tr.ctrl[(size_t)s * kActCount + a];
}

Gains lqr(const Start& st, const Traj& tr) {
  const Zombie& z = zombies[0];
  setMuscles(st);
  mjData* dd = mj_makeData(m);
  const int nv = (int)m->nv, nu = (int)m->nu;
  if (nv != kNv) {
    std::fprintf(stderr, "planner world must hold only the zombie (nv %d)\n", nv);
    std::exit(1);
  }
  double Q[kNx], R[kActCount];
  stateCost(st, Q, R);
  const int n = tr.steps() / kGainEvery;
  // One linearization per block of kGainEvery steps, over the whole block (the reference holds its
  // targets for a block, as the iLQR planner did).
  std::vector<std::vector<double>> As(n, std::vector<double>(kNx * kNx)), Bs(n, std::vector<double>(kNx * kActCount));
  std::vector<double> tmp(kNx * kNx);
  for (int i = 0; i < n; i++) {
    loadStart(dd, st);
    setState(dd, tr, i * kGainEvery);
    mj_forward(m, dd);
    Ilqr::blockDerivatives(dd, As[i].data(), Bs[i].data());
  }
  Gains g;
  g.K.resize((size_t)n * kActCount * kNx);
  std::vector<double> P(kNx * kNx, 0), PA(kNx * kNx), PB(kNx * kActCount), S(kActCount * kActCount), K(kActCount * kNx),
      BtPA(kActCount * kNx), AmBK(kNx * kNx), Pn(kNx * kNx);
  for (int i = 0; i < kNx; i++) P[i * kNx + i] = 10 * Q[i];
  for (int i = n - 1; i >= 0; i--) {
    const double* a = As[i].data();
    const double* b = Bs[i].data();
    mju_mulMatMat(PA.data(), P.data(), a, kNx, kNx, kNx);
    mju_mulMatMat(PB.data(), P.data(), b, kNx, kNx, kActCount);
    mju_mulMatTMat(S.data(), b, PB.data(), kNx, kActCount, kActCount);
    for (int k = 0; k < kActCount; k++) S[k * kActCount + k] += R[k];
    mju_mulMatTMat(BtPA.data(), b, PA.data(), kNx, kActCount, kNx);
    mju_cholFactor(S.data(), kActCount, 1e-9);
    for (int c = 0; c < kNx; c++) {
      double col[kActCount], out[kActCount];
      for (int r = 0; r < kActCount; r++) col[r] = BtPA[r * kNx + c];
      mju_cholSolve(out, S.data(), col, kActCount);
      for (int r = 0; r < kActCount; r++) K[r * kNx + c] = out[r];
    }
    // P = Q + A'P(A - BK), symmetrized.
    mju_mulMatMat(AmBK.data(), b, K.data(), kNx, kActCount, kNx);
    for (int k = 0; k < kNx * kNx; k++) AmBK[k] = a[k] - AmBK[k];
    mju_mulMatMat(tmp.data(), P.data(), AmBK.data(), kNx, kNx, kNx);
    mju_mulMatTMat(Pn.data(), a, tmp.data(), kNx, kNx, kNx);
    for (int r = 0; r < kNx; r++)
      for (int c = 0; c < kNx; c++) P[r * kNx + c] = 0.5 * (Pn[r * kNx + c] + Pn[c * kNx + r]) + (r == c ? Q[r] : 0);
    for (int k = 0; k < kActCount * kNx; k++) g.K[(size_t)i * kActCount * kNx + k] = (float)K[k];
    if (std::getenv("DW_DEBUG") && i % 10 == 0) {
      double pmax = 0, kmax = 0;
      for (double v : P) pmax = std::fmax(pmax, std::fabs(v));
      for (double v : K) kmax = std::fmax(kmax, std::fabs(v));
      std::printf("riccati %d: |P| %.3g |K| %.3g\n", i, pmax, kmax);
    }
  }
  mj_deleteData(dd);
  return g;
}

// Error of the zombie's state in dd against trajectory step s, in tangent space.
void stateError(const mjData* dd, const Traj& tr, int s, double dx[kNx]) {
  const Zombie& z = zombies[0];
  mj_differentiatePos(m, dx, 1, &tr.qpos[(size_t)s * kNq], dd->qpos + z.qpos);
  for (int i = 0; i < kNv; i++) dx[kNv + i] = dd->qvel[z.dof + i] - tr.qvel[(size_t)s * kNv + i];
}

// Follows trajectory `tr` from start `st` with u = u_ref - K dx (no gains: open loop on the
// targets). Returns the chest height at the end, and prints a short track.
double track(const Start& st, const Traj& tr, const Gains* g, bool verbose) {
  const Zombie& z = zombies[0];
  setMuscles(st);
  mjData* dd = mj_makeData(m);
  loadStart(dd, st);
  double dx[kNx];
  for (int s = 0; s < tr.steps(); s++) {
    stateError(dd, tr, s, dx);
    const float* K = g ? g->at(s) : nullptr;
    for (int a = 0; a < kActCount; a++) {
      double u = tr.ctrl[(size_t)s * kActCount + a];
      if (K)
        for (int j = 0; j < kNx; j++) u -= K[a * kNx + j] * dx[j];
      dd->ctrl[z.act[a]] = u;
    }
    mj_step(m, dd);
    if (verbose && s % 200 == 0) {
      const double* ref = &tr.qpos[(size_t)s * kNq];
      std::printf("  t %.1f chest %.2f up %.2f | root err %.3f m\n", s * kDt, dd->xpos[3 * z.torso + 2], dd->xmat[9 * z.torso + 8],
                  std::hypot(std::hypot(dd->qpos[z.qpos] - ref[0], dd->qpos[z.qpos + 1] - ref[1]), dd->qpos[z.qpos + 2] - ref[2]));
    }
  }
  const double chest = dd->xpos[3 * z.torso + 2];
  mj_deleteData(dd);
  return chest;
}

// ---- Export: the reference library the game core tracks ----
//
// optimize/library.txt lists one reference per line: <segment> <starts file> <start tag> <traj>.
// Each becomes knots every kGainEvery steps (state, targets, the knot's own canonical frame and
// root attitude for picking an entry point) and int8 LQR gains with a scale per actuator row.

int exportCmd(const std::string& manifest, const std::string& out) {
  initWorld(1, "/optimize/floor.xml");
  const Zombie& z = zombies[0];
  std::ifstream list(manifest);
  std::ostringstream refs, knots;
  std::string line;
  int first = 0, nref = 0;
  knots.precision(6);
  while (std::getline(list, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream in(line);
    std::string segment, startsPath, tag, trajPath;
    in >> segment >> startsPath >> tag >> trajPath;
    const std::vector<Start> starts = readStarts(root() + "/" + startsPath);
    const Start* st = nullptr;
    for (const Start& s : starts)
      if (s.tag == tag) st = &s;
    if (!st) {
      std::fprintf(stderr, "no start %s in %s\n", tag.c_str(), startsPath.c_str());
      return 1;
    }
    const Traj tr = readTraj(root() + "/" + trajPath);
    const Gains g = lqr(*st, tr);
    const int n = (int)g.K.size() / (kActCount * kNx);
    refs << "    {Segment::" << segment << ", " << first << ", " << n << ", {";
    for (int a = 0; a < kActCount; a++) refs << (a ? ", " : "") << (float)(st->tone * st->strength[a]);
    refs << "}},  // " << tag << "\n";
    for (int i = 0; i < n; i++) {
      const int step = i * kGainEvery;
      mju_copy(d->qpos + z.qpos, &tr.qpos[(size_t)step * kNq], kNq);
      mj_kinematics(m, d);
      double canonQ[kNq], canonV[kNv];
      mju_copy(canonQ, &tr.qpos[(size_t)step * kNq], kNq);
      mju_copy(canonV, &tr.qvel[(size_t)step * kNv], kNv);
      const double frame[3] = {d->xpos[3 * z.pelvis], d->xpos[3 * z.pelvis + 1], bodyYaw(z)};
      canonicalize(canonQ, canonV, frame[0], frame[1], frame[2]);
      knots << "    {{";
      for (int k = 0; k < kNq; k++) knots << (k ? "," : "") << (float)tr.qpos[(size_t)step * kNq + k];
      knots << "}, {";
      for (int k = 0; k < kNv; k++) knots << (k ? "," : "") << (float)tr.qvel[(size_t)step * kNv + k];
      knots << "}, {";
      for (int a = 0; a < kActCount; a++) knots << (a ? "," : "") << (float)tr.ctrl[(size_t)step * kActCount + a];
      knots << "}, {" << (float)frame[0] << "," << (float)frame[1] << "," << (float)frame[2] << "}, {";
      for (int k = 0; k < 4; k++) knots << (k ? "," : "") << (float)canonQ[3 + k];
      knots << "}, {";
      const float* K = &g.K[(size_t)i * kActCount * kNx];
      float rowScale[kActCount];
      for (int a = 0; a < kActCount; a++) {
        float big = 0;
        for (int j = 0; j < kNx; j++) big = std::fmax(big, std::fabs(K[a * kNx + j]));
        rowScale[a] = big / 127;
        knots << (a ? "," : "") << rowScale[a];
      }
      knots << "}, {";
      for (int a = 0; a < kActCount; a++)
        for (int j = 0; j < kNx; j++)
          knots << (a || j ? "," : "") << (rowScale[a] > 0 ? (int)std::lround(K[a * kNx + j] / rowScale[a]) : 0);
      knots << "}},\n";
    }
    first += n;
    nref++;
    std::fprintf(stderr, "%s %s: %d knots\n", segment.c_str(), tag.c_str(), n);
  }
  std::ofstream f(out);
  f << "// Generated by optimize/dwopt export from optimize/library.txt. Do not edit by hand.\n"
       "// Get-up references planned offline on the exact model (optimize/README.md), with time-varying\n"
       "// LQR gains for tracking them. Knots are kRefKnotSteps physics steps apart; states are in the\n"
       "// reference's canonical frame (hips over the origin at the start, facing +x).\n"
       "#pragma once\n\n"
       "constexpr int kRefKnotSteps = " << kGainEvery << ";\n"
       "constexpr int kRefNq = " << kNq << ", kRefNv = " << kNv << ", kRefNx = " << kNx << ";\n\n"
       "enum class Segment : int { GetUp, Kneel };\n\n"
       "struct RefInfo {\n"
       "  Segment segment;\n"
       "  int first, knots;\n"
       "  float scale[" << kActCount << "];  // muscle scale (tone x strength) it was planned with\n"
       "};\n\n"
       "struct RefKnot {\n"
       "  float q[" << kNq << "], v[" << kNv << "], u[" << kActCount << "];\n"
       "  float frame[3];  // this knot's own hips x, y and facing, for entering the reference here\n"
       "  float attitude[4];  // root orientation with that facing removed\n"
       "  float kScale[" << kActCount << "];\n"
       "  signed char K[" << kActCount * kNx << "];  // target change per state error, x kScale per row\n"
       "};\n\n"
       "constexpr RefInfo kRefs[] = {\n" << refs.str() << "};\n"
       "constexpr int kRefCount = " << nref << ";\n\n"
       "constexpr RefKnot kRefKnots[] = {\n" << knots.str() << "};\n";
  return 0;
}

// Prints the zombie's capsules and spheres every `every` s of a trajectory, for optimize/view.py.
void dumpFrame(double t) {
  std::printf("frame %.3f\n", t);
  for (int g = 0; g < m->ngeom; g++) {
    if (bodyZombie[m->geom_bodyid[g]] != 0) continue;
    const double* p = d->geom_xpos + 3 * g;
    const double* R = d->geom_xmat + 9 * g;
    const char* name = mj_id2name(m, mjOBJ_BODY, m->geom_bodyid[g]);
    const int side = std::strstr(name, "right") ? 1 : std::strstr(name, "left") ? 2 : 0;
    std::printf("%d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %d\n", (int)m->geom_type[g], m->geom_size[3 * g], m->geom_size[3 * g + 1],
                p[0], p[1], p[2], R[2], R[5], R[8], side);
  }
}

int framesCmd(const std::string& path, double every) {
  initWorld(1, "/optimize/floor.xml");
  const Zombie& z = zombies[0];
  const Traj tr = readTraj(path);
  const int stride = std::max(1, (int)std::lround(every / kDt));
  for (int s = 0; s < tr.steps(); s += stride) {
    mju_copy(d->qpos + z.qpos, &tr.qpos[(size_t)s * kNq], kNq);
    mj_kinematics(m, d);
    dumpFrame(s * kDt);
  }
  return 0;
}

// dwopt track <starts> <traj dir> <ref tag> <start tag>: follows the reference from another start,
// open loop and with LQR.
int trackCmd(const std::string& startsPath, const std::string& dir, const std::string& refTag, const std::string& startTag) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  const Start* ref = nullptr;
  const Start* from = nullptr;
  for (const Start& s : starts) {
    if (s.tag == refTag) ref = &s;
    if (s.tag == startTag) from = &s;
  }
  if (!ref || !from) return 1;
  const Traj tr = readTraj(dir + "/" + refTag + ".traj");
  auto t0 = std::chrono::steady_clock::now();
  const Gains g = lqr(*ref, tr);
  {
    int bad = 0;
    double big = 0;
    for (float k : g.K) {
      if (!std::isfinite(k)) bad++;
      else big = std::fmax(big, std::fabs(k));
    }
    std::printf("gain entries non-finite %d, largest %.3g\n", bad, big);
  }
  std::printf("gains in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::printf("open loop: chest %.2f\n", track(*from, tr, nullptr, true));
  std::printf("lqr: chest %.2f\n", track(*from, tr, &g, true));
  return 0;
}

// Feasibility probe: puts the zombie on all fours and holds the pose with PD at a start's
// strength. Prints the chest and pelvis height over 3 s.
int poseCmd(const std::string& startsPath, int idx, double armFwd) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  Start st = starts[idx];
  Zombie& z = zombies[0];
  setMuscles(st);
  mj_resetData(m, d);
  const int mocap = m->body_mocapid[playerBody];
  d->mocap_pos[3 * mocap] = 50;
  double* q = d->qpos + z.qpos;
  q[0] = 0, q[1] = 0, q[2] = 0.6;
  q[3] = std::cos(mjPI / 4), q[4] = 0, q[5] = std::sin(mjPI / 4), q[6] = 0;
  double target[kActCount] = {0};
  for (int o : {0, kLegStride}) {
    target[kHipYR + o] = -1.57;
    target[kKneeR + o] = -1.57;
  }
  for (int side = 0; side < 2; side++) {
    const double rel[3] = {armFwd, side == 0 ? -0.03 : 0.03, 0};
    double local[3];
    fromShoulder(z, side, rel, local);
    for (int k = 0; k < kArmDof; k++) z.armQ[side][k] = 0;
    for (int it = 0; it < 50; it++) armIK(z, side, local);
    for (int k = 0; k < kArmDof; k++) target[kArmActs[side][k]] = z.armQ[side][k];
  }
  for (int a = 0; a < kActCount; a++) d->qpos[z.jq[a]] = target[a];
  for (int a : {kElbR, kElbL}) std::printf("elbow IK %.2f rad\n", target[a]);
  if (std::getenv("DW_LOCK")) target[kElbR] = target[kElbL] = env("DW_LOCK", 1.5);
  for (int a = 0; a < kActCount; a++) d->ctrl[z.act[a]] = target[a];
  mj_forward(m, d);
  double lowest = 1;
  for (int g = 0; g < m->ngeom; g++)
    if (bodyZombie[m->geom_bodyid[g]] == 0) lowest = std::fmin(lowest, d->geom_xpos[3 * g + 2] - m->geom_size[3 * g]);
  q[2] -= lowest - 0.002;
  mj_forward(m, d);
  const double bend = env("DW_BEND", 0);
  for (int s = 0; s <= (bend ? 1400 : 600); s++) {
    if (bend && s == 400) d->ctrl[z.act[kElbR]] = d->ctrl[z.act[kElbL]] = bend;
    if (bend && s == 700) d->ctrl[z.act[kElbR]] = d->ctrl[z.act[kElbL]] = kElbowLock;
    if (s % 100 == 0)
      std::printf("t %.1f chest %.2f pelvis %.2f hands %.2f %.2f\n", s * kDt, d->xpos[3 * z.torso + 2], d->xpos[3 * z.pelvis + 2],
                  d->xpos[3 * z.hand[0] + 2], d->xpos[3 * z.hand[1] + 2]);
    mj_step(m, d);
  }
  if (const char* out = std::getenv("DW_SAVE")) {
    std::ofstream f(out, std::ios::app);
    Start pose = capture(z, "allfours-" + st.tag);
    mju_copy(pose.strength, st.strength, kActCount);
    pose.tone = st.tone;
    writeStart(f, pose);
  }
  return 0;
}

// Probe: can the walk controller's balance stand the zombie up out of a crouch? Teleports it into
// a crouch at a start's strength and tone, then raises the COM height goal over `rise` s.
int crouchCmd(const std::string& startsPath, int idx, double rootPitch, double hip, double knee, double rise) {
  initWorld(1, "/optimize/floor.xml");
  const Start st = readStarts(startsPath)[idx];
  Zombie& z = zombies[0];
  dw_respawn(0, 0, 0, 0);
  mju_copy(z.strength, st.strength, kActCount);
  z.trauma = (1 / st.tone - 1) / tune[kDrain];
  double* q = d->qpos + z.qpos;
  double pitch[4], yaw[4];
  const double axis[3] = {0, 1, 0};
  mju_axisAngle2Quat(pitch, axis, rootPitch);
  yawQuat(yaw, 0);
  mju_mulQuat(q + 3, yaw, pitch);
  double pose[kActCount];
  standPose(pose);
  pose[kAbdY] = -0.3;
  const double pelvisPitch = rootPitch + pose[kAbdY];
  for (int o : {0, kLegStride}) {
    pose[kHipYR + o] = hip;
    pose[kKneeR + o] = knee;
    pose[kAnkYR + o] = knee - hip - pelvisPitch;
  }
  for (int a = 0; a < kActCount; a++) d->qpos[z.jq[a]] = pose[a];
  mj_forward(m, d);
  settle(z);
  mj_forward(m, d);
  const double h0 = z.com[2], top = tune[kComHeight];
  dw_set_player(0.8, 0, mjPI);
  for (int s = 0; s <= 800; s++) {
    tune[kComHeight] = h0 + (top - h0) * smoothstep(s * kDt / rise);
    if (s % 100 == 0)
      std::printf("t %.1f com %.2f chest %.2f pelvis tilt %.0f deg brain %d\n", s * kDt, z.com[2], d->xpos[3 * z.torso + 2],
                  std::acos(clamp(d->xmat[9 * z.pelvis + 8], -1, 1)) * 180 / mjPI, (int)z.brain);
    dw_step(1);
  }
  return 0;
}

// Runs the sketched keys from a lying start on the game core itself, then hands the crouch to the
// walking balance with its COM goal rising over 2 s. Writes the whole motion for view.py.
int tryKeysCmd(const std::string& startsPath, int idx, const std::string& out) {
  initWorld(1, "/optimize/floor.xml");
  const Start st = readStarts(startsPath)[idx];
  Zombie& z = zombies[0];
  dw_respawn(0, 0, 0, 0);
  mju_copy(z.strength, st.strength, kActCount);
  z.trauma = (1 / st.tone - 1) / tune[kDrain];
  setMuscles(st);
  loadStart(d, st);
  const std::vector<Key> keys = initialKeys(d, st);
  Traj tr;
  double prev[kActCount], f[kFeatureCount];
  for (int a = 0; a < kActCount; a++) prev[a] = d->qpos[z.jq[a]];
  const auto record = [&](const double* u) {
    for (int i = 0; i < kNq; i++) tr.qpos.push_back(d->qpos[z.qpos + i]);
    for (int i = 0; i < kNv; i++) tr.qvel.push_back(d->qvel[z.dof + i]);
    for (int a = 0; a < kActCount; a++) tr.ctrl.push_back(u[a]);
  };
  double t = 0;
  for (const Key& k : keys) {
    const int steps = (int)std::lround(k.dur / kDt);
    double u[kActCount];
    for (int s = 0; s < steps; s++) {
      const double w = smoothstep((s + 1) * kDt / k.dur);
      for (int a = 0; a < kActCount; a++) u[a] = prev[a] + w * (k.q[a] - prev[a]);
      for (int a = 0; a < kActCount; a++) d->ctrl[z.act[a]] = u[a];
      record(u);
      mj_step(m, d);
    }
    t += k.dur;
    mju_copy(prev, k.q, kActCount);
    features(d, f);
    std::printf("t %.1f chest %.2f pelvis %.2f up %.2f fwd %.2f hands %.2f knees %.2f feet %.2f/%.2f bal %.3f\n", t, f[fChest], f[fPelvis], f[fUp],
                f[fFwd], f[fHands], f[fKnees], f[fFootLow], f[fFootHigh], f[fBalance]);
  }
  // Hand over to the walk: the core's own controller from here on.
  mj_forward(m, d);
  mju_copy3(z.com, d->subtree_com + 3 * z.torso);
  mju_zero3(z.vel);
  z.brain = Brain::Walk;
  z.gait = {false, 0, 0, {0, 0}};
  z.t = 0;
  z.heading = bodyYaw(z);
  dw_set_player(d->xpos[3 * z.pelvis] + 0.8 * std::cos(z.heading), d->xpos[3 * z.pelvis + 1] + 0.8 * std::sin(z.heading), 0);
  const double h0 = z.com[2], top = tune[kComHeight];
  for (int s = 0; s < 800; s++) {
    tune[kComHeight] = h0 + (top - h0) * smoothstep(s * kDt / 2.0);
    double u[kActCount];
    for (int a = 0; a < kActCount; a++) u[a] = d->ctrl[z.act[a]];
    record(u);
    dw_step(1);
  }
  tune[kComHeight] = top;
  features(d, f);
  std::printf("after walk handoff: chest %.2f up %.2f brain %d\n", f[fChest], f[fUp], (int)z.brain);
  writeTraj(out, tr);
  return 0;
}

// The tests' own scenes, run natively so a core change is checked without a wasm build.
uint32_t mulberry(uint32_t& a) {
  a += 0x6d2b79f5u;
  uint32_t t = (a ^ (a >> 15)) * (1u | a);
  t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
  return t ^ (t >> 14);
}

double bodyZ(const char* name) {
  char full[64];
  std::snprintf(full, sizeof(full), "z0_%s", name);
  return d->xpos[3 * dw_body_id(full) + 2];
}

// test/reflexes.mjs "a leg shot drops it to one knee": seconds on one knee per case.
int legshotCmd() {
  initWorld(1);
  struct Case { const char *leg, *child; int n; double impulse; };
  const Case cases[] = {{"thigh_left", "shin_left", 2, 1}, {"thigh_right", "shin_right", 2, 1}, {"shin_left", nullptr, 2, 1.5},
                        {"shin_right", nullptr, 2, 1.5}, {"thigh_left", "shin_left", 1, 2}, {"thigh_right", "shin_right", 1, 2},
                        {"thigh_left", "shin_left", 3, 1}, {"shin_left", nullptr, 1, 2}};
  int held = 0;
  for (const Case& c : cases) {
    dw_set_player(0, 0, 0);
    dw_respawn(0, 6, 0.3, mjPI);
    dw_step(300);
    for (int k = 0; k < c.n; k++) {
      char a[64], b[64];
      std::snprintf(a, sizeof(a), "z0_%s", c.leg);
      std::snprintf(b, sizeof(b), "z0_%s", c.child ? c.child : c.leg);
      const double* pa = d->xpos + 3 * dw_body_id(a);
      const double* pb = d->xpos + 3 * dw_body_id(b);
      dw_shoot(0, 0, kEye, (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2 - kEye, c.impulse * 2.88);
      dw_step(60);
    }
    double kneel = 0, best = 0, near = 0, nearBest = 0;
    for (int i = 0; i < 1000; i++) {
      dw_step(1);
      const double l = bodyZ("shin_left"), r = bodyZ("shin_right"), pelvis = bodyZ("pelvis");
      const bool down = std::fmin(l, r) < 0.15 && std::fmax(l, r) > 0.3 && pelvis > 0.45;
      kneel = down ? kneel + 0.005 : 0;
      best = std::fmax(best, kneel);
      near = std::fmin(l, r) < 0.2 && pelvis > 0.3 ? near + 0.005 : 0;
      nearBest = std::fmax(nearBest, near);
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 50) == 0 && &c == cases + (int)env("DW_CASE", 0)) dumpFrame(i * 0.005);
      if (std::getenv("DW_VERBOSE") && i % (int)env("DW_VERBOSE", 100) == 0)
        {
          const Zombie& z = zombies[0];
          auto tq = [&](int a) { return d->actuator_force[z.act[a]] * m->actuator_gear[6 * z.act[a]]; };
          auto cap = [&](int a) { return m->actuator_forcerange[2 * z.act[a] + 1] * m->actuator_gear[6 * z.act[a]]; };
          std::printf("  %s t %.2f brain %d stage %d shins %.2f %.2f pelvis %.2f kneeR %.0f/%.0f hipR %.0f/%.0f ankR %.0f/%.0f footDown %d %d\n", c.leg, i * 0.005, (int)z.brain,
                      (int)z.stage, l, r, pelvis, tq(kKneeR), cap(kKneeR), tq(kHipYR), cap(kHipYR), tq(kAnkYR), cap(kAnkYR), z.footDown[0], z.footDown[1]);
        }
    }
    held += best >= 1;
    std::printf("%s x%d: on one knee %.2f s, near %.2f s, brain %d, chest %.2f\n", c.leg, c.n, best, nearBest, (int)zombies[0].brain, d->xpos[3 * zombies[0].torso + 2]);
  }
  std::printf("held >= 1 s in %d of 8\n", held);
  return 0;
}

// A knockdown that leaves the body whole: one pistol round to a limb in a third of the seeds, then a
// hard shove (a body check) from any side. Mirrors lightPlan() in test/getup.mjs.
struct LightPlan {
  const char* limb;  // nullptr: no round
  double shoveAngle, shoveImpulse;
};

template <class Rnd>
LightPlan lightPlan(Rnd& rnd) {
  static const char* const kLimbs[] = {"thigh_right", "thigh_left", "upper_arm_right", "upper_arm_left", "shin_right", "shin_left"};
  LightPlan p;
  p.limb = rnd() < 1.0 / 3 ? kLimbs[(int)(rnd() * 6)] : nullptr;
  p.shoveAngle = rnd() * 2 * mjPI;
  p.shoveImpulse = 70 + 30 * rnd();
  return p;
}

void lightKnock(const LightPlan& p) {
  if (p.limb) {
    shootAt((std::string("z0_") + p.limb).c_str(), 2.88);
    dw_step(40);
  }
  const Zombie& z = zombies[0];
  const double zx = d->xpos[3 * z.torso], zy = d->xpos[3 * z.torso + 1];
  dw_set_player(zx + std::cos(p.shoveAngle), zy + std::sin(p.shoveAngle), p.shoveAngle + mjPI);
  dw_shove(p.shoveImpulse, 1.6);
  dw_set_player(0, 0, 0);
}

// test/getup.mjs knockdown(): seconds from the fall until it stood, for seeds first..first+n-1.
// With `light`, test/getup.mjs lightKnockdown() instead: an unhurt or barely hurt body bowled over
// by a hard shove, sometimes after one pistol round to a limb.
int knockdownCmd(int first, int n, bool light = false) {
  initWorld(1);
  int stood = 0, fell = 0;
  for (int seed = first; seed < first + n; seed++) {
    uint32_t a = seed;
    auto rnd = [&] { return mulberry(a) / 4294967296.0; };
    const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
    const char* body = (const char*[]){"torso", "waist_lower", "torso"}[(int)(rnd() * 3)];
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
    dw_step((int)std::lround(walk / 0.005));
    if (light) {
      const LightPlan lp = lightPlan(rnd);
      body = lp.limb ? lp.limb : "shove";
      lightKnock(lp);
    } else {
      shootAt((std::string("z0_") + body).c_str(), kShotgun);
    }
    const Zombie& z = zombies[0];
    double fellAt = -1, stoodAt = -1, peak = 0, hips = 0;
    int stage = -1;
    std::string log;
    int last = -1;
    for (int i = 1; i <= (int)std::lround(12.5 / 0.005); i++) {
      dw_step(1);
      const double t = i * 0.005;
      if (fellAt < 0 && z.brain != Brain::Walk) fellAt = t;
      if (z.brain == Brain::GettingUp) {
        peak = std::fmax(peak, d->xpos[3 * z.torso + 2]);
        hips = std::fmax(hips, d->xpos[3 * z.pelvis + 2]);
        if (z.stage != Stage::Kneel) stage = std::max(stage, (int)z.stage);
      }
      const int label = z.brain == Brain::GettingUp ? 100 + 10 * (int)z.stage + z.sub : (int)z.brain;
      if (label != last) {
        char e[32];
        std::snprintf(e, sizeof(e), " %.2f:%d(%.1f)", t, label, d->xmat[9 * z.torso + 6]);
        log += e;
        last = label;
      }
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 100) == 0) dumpFrame(t);
      if (fellAt >= 0 && stoodAt < 0 && z.brain == Brain::Walk && d->xpos[3 * z.torso + 2] > 1.1) stoodAt = t;
      if (fellAt >= 0 && t > fellAt + 12) break;
    }
    if (fellAt < 0) continue;
    fell++;
    stood += stoodAt > 0;
    if (std::getenv("DW_FRAMES")) continue;
    std::printf("seed %d %s: %s | peak chest %.2f hips %.2f stage %d |%s\n", seed, body,
                stoodAt > 0 ? (std::to_string(stoodAt - fellAt) + " s").c_str() : "did not stand", peak, hips, stage, log.c_str());
  }
  std::printf("stood within 12 s: %d/%d\n", stood, fell);
  return 0;
}

const char* const kBrainNames[] = {"Walk", "Fallen", "GettingUp", "Crawl", "Dead"};
const char* const kDownNames[] = {"Writhe", "Curl", "Rest", "Strain", "Side", "Reach", "Grab", "Drag", "Agonal"};

// test/reflexes.mjs stay-down scenes: a shotgun knockdown (seed as in knockdown), then the player
// stands `near` m from where it fell (0: stays at the origin); prints each change of what it does
// on the floor with the blood lost, the chest height and how far it has moved, until it dies or
// `seconds` pass.
int downCmd(int seed, double seconds, double near) {
  initWorld(1);
  uint32_t a = seed;
  auto rnd = [&] { return mulberry(a) / 4294967296.0; };
  const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
  const char* const kTrunk[] = {"torso", "waist_lower", "torso"};
  const char* body = kTrunk[(int)(rnd() * 3)];
  dw_set_player(0, 0, 0);
  dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
  dw_step((int)std::lround(walk / 0.005));
  shootAt((std::string("z0_") + body).c_str(), kShotgun);
  const Zombie& z = zombies[0];
  dw_step(200);
  const double x0 = z.com[0], y0 = z.com[1];
  if (near > 0) {
    const double n = std::hypot(x0, y0);
    dw_set_player(x0 * (1 - near / n), y0 * (1 - near / n), 0);
  }
  int last = -2;
  double chest = 0;
  for (int i = 1; i <= (int)std::lround(seconds / 0.005); i++) {
    // DW_FORCE=<n> holds it at one activity (Down order) whenever it would choose, for probing.
    if (std::getenv("DW_FORCE") && z.brain == Brain::Fallen && z.down != Down::Writhe && z.down != Down::Agonal && z.down != Down::Grab &&
        (int)z.down != (int)env("DW_FORCE", 0))
      enterDown(zombies[0], (Down)(int)env("DW_FORCE", 0));
    if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 100) == 0) dumpFrame(i * 0.005);
    dw_step(1);
    if (std::getenv("DW_TRACE") && i * 0.005 > env("DW_TRACE", 0) && i % 10 == 0) {
      const double* h = d->xpos + 3 * dw_body_id("z0_head");
      std::printf("  t %.2f down %d len %.3f abdY %.2f (%.0f Nm) neckY %.2f tone %.2f breath %.2f\n", i * 0.005, (int)z.down, mju_dist3(h, d->xpos + 3 * z.pelvis),
                  jointPos(z, kAbdY), d->actuator_force[z.act[kAbdY]] * m->actuator_gear[6 * z.act[kAbdY]], jointPos(z, kNeckY), z.tone, z.breath);
    }
    const int label = z.brain == Brain::Fallen ? (int)z.down : 100 + (int)z.brain;
    chest = std::fmax(chest, d->xpos[3 * z.torso + 2]);
    if (label != last && !std::getenv("DW_FRAMES")) {
      std::printf("%7.2f %-9s blood %.3f aware %.2f chest %.2f peak %.2f moved %.2f facing %.2f grip %.0f\n", i * 0.005,
                  label >= 100 ? kBrainNames[label - 100] : kDownNames[label], bloodLost(z), consciousness(z), d->xpos[3 * z.torso + 2], chest,
                  std::hypot(z.com[0] - x0, z.com[1] - y0), facing(z), zombieState[kSfGrip]);
      last = label;
      chest = 0;
    }
    if (z.brain == Brain::Dead) break;
  }
  return 0;
}

// Probe: from a lying start at its own strength, hold PD targets for the legs (hip, knee) and arms
// (sphinx push share), and print how high the hips and chest get.
int tuckCmd(const std::string& startsPath, int idx, double hip, double knee, double push) {
  initWorld(1, "/optimize/floor.xml");
  const Start st = readStarts(startsPath)[idx];
  Zombie& z = zombies[0];
  setMuscles(st);
  loadStart(d, st);
  armFromPose(z, 0);
  armFromPose(z, 1);
  for (int s = 0; s <= 600; s++) {
    for (int side = 0; side < 2; side++) {
      Muscle cmd[kActCount];
      restPose(cmd);
      pushArm(z, side, push, cmd);
      for (int k = 0; k < kArmDof; k++) d->ctrl[z.act[kArmActs[side][k]]] = cmd[kArmActs[side][k]].target;
      const int o = side * kLegStride;
      // DW_SEQ: one knee at a time, the other leg long until DW_SEQ s.
      const bool wait = side == 1 && s * kDt < env("DW_SEQ", 0);
      d->ctrl[z.act[kHipYR + o]] = wait ? 0 : -hip;
      d->ctrl[z.act[kKneeR + o]] = wait ? -0.2 : -knee;
      d->ctrl[z.act[kAnkYR + o]] = 0.6;
      d->ctrl[z.act[kHipXR + o]] = env("DW_HIPX", 0.08);
    }
    if (s % 100 == 0) {
      if (std::getenv("DW_FRAMES")) dumpFrame(s * kDt);
      else
        std::printf("t %.1f chest %.2f pelvis %.2f fwd %.2f hipY %.2f %.2f knee %.2f %.2f torque hip %.0f/%.0f knee %.0f/%.0f\n", s * kDt, d->xpos[3 * z.torso + 2],
                    d->xpos[3 * z.pelvis + 2], d->xmat[9 * z.torso + 6], d->qpos[z.jq[kHipYR]], d->qpos[z.jq[kHipYL]], d->qpos[z.jq[kKneeR]], d->qpos[z.jq[kKneeL]],
                    d->actuator_force[z.act[kHipYR]] * m->actuator_gear[6 * z.act[kHipYR]], m->actuator_forcerange[2 * z.act[kHipYR] + 1] * m->actuator_gear[6 * z.act[kHipYR]],
                    d->actuator_force[z.act[kKneeR]] * m->actuator_gear[6 * z.act[kKneeR]], m->actuator_forcerange[2 * z.act[kKneeR] + 1] * m->actuator_gear[6 * z.act[kKneeR]]);
    }
    mj_step(m, d);
  }
  return 0;
}

// test/scenarios.mjs "brawl gauntlet": random shots and shoves, then 9 s to recover.
int gauntletCmd(int first, int n) {
  initWorld(1);
  const Zombie& z = zombies[0];
  int fellSeqs = 0, recovered = 0, deaths = 0, unstable = 0;
  const int warn0 = dw_warnings();
  auto run = [](double sec) { dw_step((int)std::lround(sec / 0.005)); };
  for (int seed = first; seed < first + n; seed++) {
    uint32_t st = seed;
    auto rnd = [&] { return mulberry(st) / 4294967296.0; };
    const double a = rnd() * 2 * mjPI, r = 3 + rnd() * 5;
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(a), r * std::sin(a), std::atan2(-r * std::sin(a), -r * std::cos(a)));
    run(0.5 + rnd());
    const int nev = 1 + (int)(rnd() * 4);
    for (int e = 0; e < nev; e++) {
      const double zx = (float)d->xpos[3 * z.torso], zy = (float)d->xpos[3 * z.torso + 1];
      if (rnd() < 0.6) {
        char name[64];
        std::snprintf(name, sizeof(name), "z0_%s", kTargets[(int)(rnd() * 11)]);
        const double* p = d->xpos + 3 * dw_body_id(name);
        const double t[3] = {p[0], p[1], p[2]};
        const double ang = rnd() * 2 * mjPI, dist = 2 + rnd() * 3;
        const double o[3] = {t[0] + dist * std::cos(ang), t[1] + dist * std::sin(ang), 0.8 + rnd() * 1.2};
        dw_set_player(o[0], o[1], ang + mjPI);
        dw_shoot(o[0], o[1], o[2], t[0] - o[0], t[1] - o[1], t[2] - o[2], 2.88 * (0.5 + rnd()));
      } else {
        const double ang = rnd() * 2 * mjPI;
        dw_set_player(zx + std::cos(ang), zy + std::sin(ang), ang + mjPI);
        dw_shove(35 * (0.5 + rnd()), 1.6);
      }
      dw_set_player(0, 0, 0);
      run(rnd() * 2.5);
    }
    const double before = std::hypot(d->xpos[3 * z.torso], d->xpos[3 * z.torso + 1]);
    run(9);
    const double closed = before - std::hypot(d->xpos[3 * z.torso], d->xpos[3 * z.torso + 1]);
    unstable += dw_nonfinite() != 0;
    if (z.brain == Brain::Dead) {
      deaths++;
    } else if (z.falls > 0) {
      fellSeqs++;
      // As test/scenarios.mjs: too hurt to rise, staying down is right; fit, it must be coming.
      const bool severe = !fitToRise(z);
      const bool ok = severe ? z.brain != Brain::Walk : z.brain == Brain::Walk || closed >= 0.5;
      recovered += ok;
      if (!ok && std::getenv("DW_VERBOSE"))
        std::printf("seed %d: brain %d stage %d h %.2f closed %.2f knees %.2f/%.2f\n", seed, (int)z.brain, (int)z.stage, d->xpos[3 * z.torso + 2], closed,
                    z.strength[kKneeR], z.strength[kKneeL]);
    }
  }
  std::printf("gauntlet: recovered %d/%d = %.1f%%, deaths %d, non-finite %d, warnings %d\n", recovered, fellSeqs, 100.0 * recovered / std::max(1, fellSeqs), deaths,
              unstable, dw_warnings() - warn0);
  return 0;
}

// Army crawl from every harvested start that lies face down, at the start's own strength: the
// player stands 4 m away along the way the head points, and the zombie drags itself for `seconds`.
// Prints the mean speed toward the player and the share that got at least 0.3 m closer.
int dragCmd(const std::string& startsPath, double seconds) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  Zombie& z = zombies[0];
  int tried = 0, moved = 0, prone = 0;
  double total = 0;
  for (const Start& st : starts) {
    dw_respawn(0, 0, 0, 0);
    loadStart(d, st);
    if (!faceDown(z)) continue;
    // DW_SPLIT=0 or 1 keeps every other prone start, so a search can train on one half and be
    // judged on the other.
    if (std::getenv("DW_SPLIT") && (prone++ & 1) != (int)env("DW_SPLIT", 0)) continue;
    tried++;
    mju_copy(z.strength, st.strength, kActCount);
    z.trauma = (1 / st.tone - 1) / tune[kDrain];
    if (std::getenv("DW_FULL")) {
      for (double& s : z.strength) s = 1;
      z.trauma = 0;
    }
    const double* head = d->xpos + 3 * dw_body_id("z0_head");
    const double* pel = d->xpos + 3 * z.pelvis;
    double dir[2] = {head[0] - pel[0], head[1] - pel[1]};
    const double n = std::hypot(dir[0], dir[1]);
    dir[0] /= n, dir[1] /= n;
    dw_set_player(pel[0] + 4 * dir[0], pel[1] + 4 * dir[1], 0);
    mj_forward(m, d);
    for (int i = 0; i < 3; i++) z.com[i] = d->subtree_com[3 * z.torso + i];
    const double start = std::hypot(player[0] - z.com[0], player[1] - z.com[1]);
    enter(z, Brain::Fallen);
    enterDown(z, Down::Drag);
    z.downFor = 1e9;
    for (int i = 0; i < (int)(seconds / kDt); i++) {
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 100) == 0 && tried == 1 + (int)env("DW_IDX", 0)) dumpFrame(i * kDt);
      dw_step(1);
      z.downT = 0;
      if (z.down != Down::Drag) enterDown(z, Down::Drag), z.downFor = 1e9;
    }
    const double gain = start - std::hypot(player[0] - z.com[0], player[1] - z.com[1]);
    total += gain;
    moved += gain >= 0.3;
    if (std::getenv("DW_VERBOSE")) std::printf("%s: %.2f m closer, facing %.2f\n", st.tag.c_str(), gain, facing(z));
  }
  if (std::getenv("DW_FRAMES")) return 0;
  std::printf("dragged: %d/%d got >= 0.3 m closer in %.0f s, mean %.1f cm/s\n", moved, tried, seconds, 100 * total / std::max(1, tried) / seconds);
  return 0;
}

// Rolling onto the front from every harvested start that is not already face down: the core's own
// crawl brain, which rolls first. Prints how many end face down within `seconds`.
int rollCmd(const std::string& startsPath, double seconds) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  Zombie& z = zombies[0];
  int tried = 0, rolled = 0;
  double total = 0;
  for (size_t k = 0; k < starts.size(); k++) {
    const Start& st = starts[k];
    if (std::getenv("DW_IDX") && (int)k != (int)env("DW_IDX", 0)) continue;
    dw_respawn(0, 0, 0, 0);
    loadStart(d, st);
    // DW_STAGE: start the get-up at that stage instead, and count standing.
    const int stage = (int)env("DW_STAGE", -1);
    if (stage < 0 && faceDown(z)) continue;
    tried++;
    mju_copy(z.strength, st.strength, kActCount);
    z.trauma = (1 / st.tone - 1) / tune[kDrain];
    if (std::getenv("DW_FULL")) {
      for (double& s : z.strength) s = 1;
      z.trauma = 0;
    }
    if (stage >= 0) {
      armFromPose(z, 0);
      armFromPose(z, 1);
      mj_forward(m, d);
      for (int i = 0; i < 3; i++) z.com[i] = d->subtree_com[3 * z.torso + i];
      enter(z, Brain::GettingUp);
      z.stageTries = 0;
      enterStage(z, (Stage)stage);
    } else {
      enter(z, Brain::Crawl);
    }
    double at = -1;
    for (int i = 0; i < (int)(seconds / kDt) && at < 0; i++) {
      dw_step(1);
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 40) == 0) dumpFrame(i * kDt);
      if (std::getenv("DW_TRACE") && i % 100 == 0) {
        auto tq = [&](int a) { return d->actuator_force[z.act[a]] * m->actuator_gear[6 * z.act[a]]; };
        std::printf("  t %.1f brain %d stage %d com %.2f hips %.2f knee %.2f (%.0f) hip %.2f (%.0f) ankle %.2f (%.0f) elbow %.0f\n", i * kDt, (int)z.brain, (int)z.stage,
                    z.com[2], d->xpos[3 * z.pelvis + 2], jointPos(z, kKneeR), tq(kKneeR), jointPos(z, kHipYR), tq(kHipYR), jointPos(z, kAnkYR), tq(kAnkYR), tq(kElbR));
      }
      if (stage < 0 ? faceDown(z) : z.brain == Brain::Walk && d->xpos[3 * z.torso + 2] > 1.1) at = i * kDt;
    }
    rolled += at >= 0;
    total += at >= 0 ? at : seconds;
    if (std::getenv("DW_VERBOSE")) std::printf("%s: %s\n", st.tag.c_str(), at >= 0 ? std::to_string(at).c_str() : "no");
  }
  if (std::getenv("DW_FRAMES")) return 0;
  std::printf("%s: %d/%d, mean time %.2f s\n", std::getenv("DW_STAGE") ? "stood" : "rolled face down", rolled, tried, total / std::max(1, tried));
  return 0;
}


// ---- Diagnosis: is standing up from a squat possible for this body at all? ----
//
// Puts the body in a flat-footed squat: shin tilted forward by `shin`, knee flexed `knee`, pelvis
// leaning `lean` (rad, all sagittal), arms forward as standing. Returns false if a joint or the
// hamstring tendon is out of range. Fills the static joint torques that hold it on both feet.
bool squatPose(double knee, double shin, double lean, double tau[kActCount], double* comOver, double* tendon, std::string* why) {
  Zombie& z = zombies[0];
  double q[kActCount];
  standPose(q);
  q[kAbdY] = 0;
  for (int o : {0, kLegStride}) {
    q[kKneeR + o] = -knee;
    const double thigh = shin - knee;  // world pitch of the thigh: knee forward is negative
    q[kHipYR + o] = thigh - lean;
    q[kAnkYR + o] = -shin;
  }
  double* qp = d->qpos + z.qpos;
  const double axis[3] = {0, 1, 0};
  mju_axisAngle2Quat(qp + 3, axis, lean);
  qp[0] = qp[1] = 0;
  qp[2] = 1;
  for (int a = 0; a < kActCount; a++) d->qpos[z.jq[a]] = q[a];
  mj_kinematics(m, d);
  mj_comPos(m, d);
  mj_tendon(m, d);
  double sole = 1e9;
  for (int g = 0; g < m->ngeom; g++) {
    const int b = m->geom_bodyid[g];
    if (b == z.foot[0] || b == z.foot[1]) sole = std::fmin(sole, d->geom_xpos[3 * g + 2] - m->geom_size[3 * g]);
  }
  qp[2] -= sole;
  mj_kinematics(m, d);
  mj_comPos(m, d);
  mju_copy3(z.com, d->subtree_com + 3 * z.torso);
  double fc[3];
  footCenter(z, 0, fc);
  *comOver = z.com[0] - fc[0];
  *tendon = d->ten_length[0];
  bool ok = true;
  for (int a = 0; a < kActCount; a++) {
    const double* r = m->jnt_range + 2 * z.jnt[a];
    if (q[a] < r[0] - 1e-9 || q[a] > r[1] + 1e-9) {
      ok = false;
      if (why) *why += std::string(" ") + kActuators[a].name;
    }
  }
  if (*tendon < m->tendon_range[0]) {
    ok = false;
    if (why) *why += " hamstring";
  }
  for (int a = 0; a < kActCount; a++) {
    tau[a] = 0;
    for (int side = 0; side < 2; side++) tau[a] += 0.5 * gravityTorque(z, a, z.foot[side]);
  }
  return ok;
}

int diagCmd() {
  initWorld(1, "/optimize/floor.xml");
  Zombie& z = zombies[0];
  std::printf("== joint ranges (deg) ==\n");
  for (int a : {kHipYR, kKneeR, kAnkYR, kAbdY, kHipXR, kElbR}) {
    const double* r = m->jnt_range + 2 * z.jnt[a];
    std::printf("  %-14s %7.1f %7.1f   max torque %3.0f N*m\n", kActuators[a].name, r[0] * 180 / mjPI, r[1] * 180 / mjPI, kActuators[a].maxTorque);
  }
  std::printf("  hamstring tendon 0.5 hip_y - 0.5 knee in [%.2f, %.2f]: hip flexion may exceed knee flexion by at most %.0f deg\n",
              m->tendon_range[0], m->tendon_range[1], -2 * m->tendon_range[0] * 180 / mjPI);
  std::printf("  (human straight-leg raise 70-90 deg: hip flexion beyond knee flexion of about 80 deg)\n");
  std::printf("== flat-footed squat to stand: COM over the middle of the feet ==\n");
  std::printf("  knee  shin  lean | hip_y  ankle tendon | chest pelvisTilt walkGate | torque/max: hip knee ankle abd | ok\n");
  for (double knee = 2.3; knee > 0.05; knee -= 0.2) {
    // The lean that puts the COM over the feet, by bisection, for the shin angle a squat takes.
    double bestLean = -1, bestShin = 0, bestScore = 0;
    for (double shin = 0.0; shin <= 0.85; shin += 0.05) {
      if (shin > knee) break;
      double lo = -0.4, hi = 1.5, tau[kActCount], over, ten;
      squatPose(knee, shin, lo, tau, &over, &ten, nullptr);
      const double overLo = over;
      squatPose(knee, shin, hi, tau, &over, &ten, nullptr);
      if ((overLo > 0) == (over > 0)) continue;
      for (int it = 0; it < 40; it++) {
        const double mid = 0.5 * (lo + hi);
        squatPose(knee, shin, mid, tau, &over, &ten, nullptr);
        ((over > 0) == (overLo > 0) ? lo : hi) = mid;
      }
      // Keep the in-range pose with the least peak torque share, else the least stretched hamstring.
      const double lean = 0.5 * (lo + hi);
      const bool ok = squatPose(knee, shin, lean, tau, &over, &ten, nullptr);
      double peak = 0;
      for (int a = 0; a < kActCount; a++) peak = std::fmax(peak, std::fabs(tau[a]) / kActuators[a].maxTorque);
      const double score = ok ? peak : 10 - ten;
      if (bestLean < 0 || score < bestScore) bestLean = lean, bestShin = shin, bestScore = score;
    }
    if (bestLean < 0) {
      std::printf("  %.2f  no balanced flat-footed pose\n", knee);
      continue;
    }
    double tau[kActCount], over, ten;
    std::string why;
    const bool ok = squatPose(knee, bestShin, bestLean, tau, &over, &ten, &why);
    const double chest = d->xpos[3 * z.torso + 2];
    const double tilt = std::acos(clamp(d->xmat[9 * z.pelvis + 8], -1, 1));
    const bool gate = !(tilt > kFallTilt || chest < kFallHeight);
    auto ratio = [&](int a) { return std::fabs(tau[a]) / kActuators[a].maxTorque; };
    std::printf("  %.2f  %.2f  %.2f | %5.2f  %5.2f  %5.2f | %.2f  %4.0f deg  %-6s | %.2f %.2f %.2f %.2f | %s%s\n", knee, bestShin, bestLean,
                d->qpos[z.jq[kHipYR]], d->qpos[z.jq[kAnkYR]], ten, chest, tilt * 180 / mjPI, gate ? "walk" : "FALLEN", ratio(kHipYR), ratio(kKneeR),
                ratio(kAnkYR), ratio(kAbdY), ok ? "ok" : "OUT:", why.c_str());
  }
  std::printf("== hands-and-knees to standing through a squat: the hip-hinge poses on the way ==\n");
  std::printf("  (feet flat, knees bent `knee`, trunk pitched `lean` from vertical, hands reaching the floor)\n");
  for (double lean : {0.8, 1.0, 1.2, 1.4}) {
    for (double knee : {0.6, 1.0, 1.4, 1.8}) {
      double tau[kActCount], over, ten;
      std::string why;
      const double shin = std::fmin(0.8, 0.45 * knee);
      const bool ok = squatPose(knee, shin, lean, tau, &over, &ten, &why);
      std::printf("  lean %.1f knee %.1f shin %.2f: hip_y %.2f tendon %.2f (limit %.2f) hands z %.2f COM %+.2f m from foot center %s%s\n", lean, knee, shin,
                  d->qpos[z.jq[kHipYR]], ten, m->tendon_range[0], d->xpos[3 * z.hand[0] + 2], over, ok ? "ok" : "OUT:", why.c_str());
    }
  }
  std::printf("== contacts: what grips the floor ==\n");
  for (const char* b : {"hand_right", "foot_right", "shin_right", "torso", "pelvis"}) {
    const int body = dw_body_id((std::string("z0_") + b).c_str());
    for (int g = 0; g < m->ngeom; g++)
      if (m->geom_bodyid[g] == body)
        std::printf("  %-12s geom friction %.2f condim %d contype %d conaffinity %d\n", b, m->geom_friction[3 * g], m->geom_condim[g], m->geom_contype[g],
                    m->geom_conaffinity[g]);
  }
  const int floor = mj_name2id(m, mjOBJ_GEOM, "floor");
  std::printf("  floor         geom friction %.2f condim %d  -> a contact takes the larger friction and condim\n", m->geom_friction[3 * floor], m->geom_condim[floor]);
  std::printf("  joint passive stiffness (N*m/rad) hip_y %.0f knee %.0f ankle_y %.0f abdomen_y %.0f; damping hip_y %.0f\n", m->jnt_stiffness[z.jnt[kHipYR]],
              m->jnt_stiffness[z.jnt[kKneeR]], m->jnt_stiffness[z.jnt[kAnkYR]], m->jnt_stiffness[z.jnt[kAbdY]], m->dof_damping[z.jd[kHipYR]]);
  return 0;
}

// ---- Sketching a get-up by hand: key poses eased into one another, PD only ----
//
// A keys file holds one key per line: `<seconds> name=value ...`. A joint name without its side
// (hip_y, knee, shoulder1, ...) sets both sides: the left side's mirrored axes take the same angle.
// hand_right=f,o,u puts that hand at (forward, outward, up) from its shoulder in the chest's frame
// by IK. `#` starts a comment. Each key starts from the previous key's targets.
struct SketchKey {
  double dur;
  double q[kActCount];
};

std::vector<SketchKey> readSketch(const std::string& path, const double q0[kActCount]) {
  std::vector<SketchKey> keys;
  std::ifstream f(path);
  double prev[kActCount];
  mju_copy(prev, q0, kActCount);
  Zombie zz = zombies[0];
  for (std::string line; std::getline(f, line);) {
    line = line.substr(0, line.find('#'));
    std::istringstream in(line);
    SketchKey k;
    if (!(in >> k.dur)) continue;
    mju_copy(k.q, prev, kActCount);
    for (std::string item; in >> item;) {
      const std::string name = item.substr(0, item.find('=')), val = item.substr(item.find('=') + 1);
      if (name.rfind("hand_", 0) == 0) {
        double v[3];
        std::sscanf(val.c_str(), "%lf,%lf,%lf", &v[0], &v[1], &v[2]);
        const int side = name == "hand_right" ? 0 : 1;
        for (int j = 0; j < kArmDof; j++) zz.armQ[side][j] = k.q[kArmActs[side][j]];
        armTarget(zz, side, v[0], v[1], v[2], k.q);
        continue;
      }
      bool found = false;
      for (int a = 0; a < kActCount; a++) {
        const std::string full = kActuators[a].name;
        if (full == name || full == name + "_right" || full == name + "_left") k.q[a] = std::atof(val.c_str()), found = true;
      }
      if (!found) std::fprintf(stderr, "unknown joint %s\n", name.c_str()), std::exit(1);
    }
    keys.push_back(k);
    mju_copy(prev, k.q, kActCount);
  }
  return keys;
}

// Teleports the zombie onto its back (up > 0) or front, head toward +x, in pose q, and lets it
// settle for `settle` s holding that pose at full stiffness: the canonical lying state.
void lieDown(bool faceUp, const double q[kActCount], double settle) {
  Zombie& z = zombies[0];
  mj_resetData(m, d);
  const int mocap = m->body_mocapid[playerBody];
  d->mocap_pos[3 * mocap] = 50;
  d->mocap_pos[3 * mocap + 1] = 50;
  double* qp = d->qpos + z.qpos;
  const double axis[3] = {0, 1, 0};
  mju_axisAngle2Quat(qp + 3, axis, faceUp ? -mjPI / 2 : mjPI / 2);
  if (faceUp) {
    double yaw[4], out[4];
    yawQuat(yaw, mjPI);
    mju_mulQuat(out, yaw, qp + 3);
    mju_copy4(qp + 3, out);
  }
  qp[0] = qp[1] = 0;
  qp[2] = 0.3;
  for (int a = 0; a < kActCount; a++) d->qpos[z.jq[a]] = q[a];
  mj_forward(m, d);
  double lowest = 1;
  for (int g = 0; g < m->ngeom; g++)
    if (bodyZombie[m->geom_bodyid[g]] == 0) lowest = std::fmin(lowest, d->geom_xpos[3 * g + 2] - m->geom_size[3 * g]);
  qp[2] -= lowest - 0.005;
  for (int a = 0; a < kActCount; a++) d->ctrl[z.act[a]] = q[a];
  for (int s = 0; s < (int)(settle / kDt); s++) mj_step(m, d);
}

// Full table stiffness; torque capped at `cap` of each muscle's maximum.
void fullMuscles(double cap) {
  const Zombie& z = zombies[0];
  for (int a = 0; a < kActCount; a++) drive(z.act[a], {0, kActuators[a].kp, kActuators[a].kd, 0}, cap * kActuators[a].maxTorque);
}

// The start for a key search: the canonical lying state, a placed pose, or a harvested one.
void keyStart(const std::string& from, int idx) {
  double q0[kActCount] = {0};
  if (from == "supine" || from == "prone") {
    lieDown(from == "supine", q0, 1.0);
  } else if (from.rfind("pose:", 0) == 0) {
    // pose:pitch,hip,knee,ankle,abdomen: dropped onto the floor at that lean and those joints.
    double v[5] = {0, 0, 0, 0, 0};
    std::sscanf(from.c_str() + 5, "%lf,%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3], &v[4]);
    for (int side = 0; side < 2; side++) {
      q0[kHipYR + side * kLegStride] = v[1];
      q0[kKneeR + side * kLegStride] = v[2];
      q0[kAnkYR + side * kLegStride] = v[3];
    }
    q0[kAbdY] = v[4];
    lieDown(false, q0, 0);
    const double axis[3] = {0, 1, 0};
    mju_axisAngle2Quat(d->qpos + zombies[0].qpos + 3, axis, v[0]);
    d->qpos[zombies[0].qpos + 2] = 1;
    mj_forward(m, d);
    double lowest = 1;
    for (int g = 0; g < m->ngeom; g++)
      if (bodyZombie[m->geom_bodyid[g]] == 0) lowest = std::fmin(lowest, d->geom_xpos[3 * g + 2] - m->geom_size[3 * g]);
    d->qpos[zombies[0].qpos + 2] -= lowest - 0.002;
  } else {
    loadStart(d, readStarts(from)[idx]);
  }
  mj_forward(m, d);
}

// dwopt sketch <keys> <supine|prone|starts file> [idx]: plays the keys from a lying state.
int sketchCmd(const std::string& keysPath, const std::string& from, int idx) {
  initWorld(1, "/optimize/floor.xml");
  Zombie& z = zombies[0];
  fullMuscles(env("DW_CAP", 1));
  double q0[kActCount] = {0};
  keyStart(from, idx);
  for (int a = 0; a < kActCount; a++) q0[a] = d->qpos[z.jq[a]];
  const std::vector<SketchKey> keys = readSketch(keysPath, q0);
  const bool frames = std::getenv("DW_FRAMES") != nullptr;
  const int every = (int)env("DW_FRAMES", 40);
  double prev[kActCount], t = 0;
  mju_copy(prev, q0, kActCount);
  int step = 0;
  for (size_t k = 0; k <= keys.size(); k++) {
    const double dur = k < keys.size() ? keys[k].dur : env("DW_HOLD", 1.0);
    const double* to = k < keys.size() ? keys[k].q : keys.back().q;
    for (int s = 0; s < (int)std::lround(dur / kDt); s++, step++) {
      const double w = k < keys.size() ? smoothstep((s + 1) * kDt / dur) : 1;
      for (int a = 0; a < kActCount; a++) d->ctrl[z.act[a]] = prev[a] + w * (to[a] - prev[a]);
      mj_step(m, d);
      t += kDt;
      if (frames && step % every == 0) dumpFrame(t);
      if (!frames && step % 20 == 0) {
        double fc[3], f1[3];
        footCenter(z, 0, fc);
        footCenter(z, 1, f1);
        const double* com = d->subtree_com + 3 * z.torso;
        std::printf("t %.2f key %zu chest %.2f pelvis %.2f up %.2f fwd %+.2f com %.2f com-feet %+.2f %+.2f hands %.2f %.2f\n", t, k, d->xpos[3 * z.torso + 2],
                    d->xpos[3 * z.pelvis + 2], d->xmat[9 * z.torso + 8], d->xmat[9 * z.torso + 6], com[2], com[0] - 0.5 * (fc[0] + f1[0]),
                    com[1] - 0.5 * (fc[1] + f1[1]), d->xpos[3 * z.hand[0] + 2], d->xpos[3 * z.hand[1] + 2]);
      }
    }
    if (k < keys.size()) mju_copy(prev, keys[k].q, kActCount);
  }
  return 0;
}

// ---- Key poses searched by the cross-entropy method, in few dimensions ----
//
// Each key is a whole-body pose from a few numbers: its duration; per leg hip flexion, knee,
// ankle and hip spread; abdomen flexion, twist and side bend, neck flexion; and where each hand
// goes from its shoulder (forward, outward, up in the chest's frame, by IK). A spec file holds one
// key per line as name=value, a name without _r or _l setting both sides (hand=f,o,u), unnamed
// values carried from the key before, then optional goals after `|` that the pose must meet when
// the key ends: chest>0.3, pelvis>0.4, up>0.5, fwd<0.2, bal<0.05 (COM to the middle of the feet,
// horizontally). A line starting with `!` is played but not searched. The last key is held for
// DW_HOLD s and must end standing.
enum KeyParam : int {
  kpDur, kpHipYR, kpKneeR, kpAnkleR, kpHipXR, kpHipYL, kpKneeL, kpAnkleL, kpHipXL,
  kpAbdY, kpAbdZ, kpAbdX, kpNeckY, kpHandR, kpHandL = kpHandR + 3, kKP = kpHandL + 3
};
const char* const kKPNames[kKP] = {"dur", "hip_y_r", "knee_r", "ankle_y_r", "hip_x_r", "hip_y_l", "knee_l", "ankle_y_l", "hip_x_l", "abdomen_y",
                                   "abdomen_z", "abdomen_x", "neck_y", "hf_r", "ho_r", "hu_r", "hf_l", "ho_l", "hu_l"};
enum KeyFeature : int { kfChest, kfPelvis, kfUp, kfFwd, kfBal, kfCount };
const char* const kKFNames[kfCount] = {"chest", "pelvis", "up", "fwd", "bal"};
struct KeyGoal {
  int f;
  bool above;
  double v;
};
struct KeySpec {
  double p[kKP];
  std::vector<KeyGoal> goals;
  bool fixed = false;
  // Weight shares the muscles carry on the hands, knees, feet and buttocks (sup=h,k,f,b), and the
  // spring per kg pulling the COM over the middle of those supports (com=kp); ffplay only.
  double sup[5] = {0, 0, 0, 0, 0};
  double comKp = 0;
  double comZ = 0;      // COM height goal (comz=), 0 none
  double pitch = 99;    // pelvis forward lean goal (pitch=), rad; 99 none
  double legStiff = 1;  // leg muscles' share of their table stiffness (legs=)
  int comTo = -1;       // support group the COM servo aims at (comto=), -1 the share-weighted middle
  double untilBal = 0;  // hold the key past its time, up to 2 s more, until bal < this (until=)
};

int keyParam(const std::string& name) {
  for (int i = 0; i < kKP; i++)
    if (name == kKPNames[i]) return i;
  return -1;
}

std::vector<KeySpec> readKeySpec(const std::string& path) {
  std::vector<KeySpec> keys;
  double p[kKP] = {0.6};
  for (int i = kpHandR; i < kKP; i += 3) p[i] = 0.1, p[i + 1] = 0.1, p[i + 2] = -0.4;
  double sup[5] = {0, 0, 0, 0, 0}, comKp = 0, comZ = 0, pitch = 99, legStiff = 1;
  int comTo = -1;
  std::ifstream f(path);
  for (std::string line; std::getline(f, line);) {
    line = line.substr(0, line.find('#'));
    if (line.find_first_not_of(" \t") == std::string::npos) continue;
    KeySpec k;
    const size_t bang = line.find('!');
    if (bang != std::string::npos && bang == line.find_first_not_of(" \t")) k.fixed = true, line[bang] = ' ';
    const std::string pose = line.substr(0, line.find('|'));
    const std::string goals = line.find('|') == std::string::npos ? "" : line.substr(line.find('|') + 1);
    std::istringstream in(pose);
    for (std::string item; in >> item;) {
      const std::string name = item.substr(0, item.find('=')), val = item.substr(item.find('=') + 1);
      if (name == "sup") {
        std::sscanf(val.c_str(), "%lf,%lf,%lf,%lf,%lf", &sup[0], &sup[1], &sup[2], &sup[3], &sup[4]);
        continue;
      }
      if (name == "comz" || name == "pitch" || name == "legs") {
        (name == "comz" ? comZ : name == "pitch" ? pitch : legStiff) = std::atof(val.c_str());
        continue;
      }
      if (name == "com") {
        comKp = std::atof(val.c_str());
        continue;
      }
      if (name == "comto") {
        comTo = std::atoi(val.c_str());
        continue;
      }
      if (name == "until") {
        k.untilBal = std::atof(val.c_str());
        continue;
      }
      std::vector<std::string> sides = {name};
      if (keyParam(name) < 0 && name != "hand_r" && name != "hand_l") sides = {name + "_r", name + "_l"};
      for (const std::string& n : sides) {
        if (n == "hand_r" || n == "hand_l") {
          const int i = n == "hand_r" ? kpHandR : kpHandL;
          std::sscanf(val.c_str(), "%lf,%lf,%lf", &p[i], &p[i + 1], &p[i + 2]);
          continue;
        }
        const int i = keyParam(n);
        if (i < 0) std::fprintf(stderr, "unknown key value %s\n", name.c_str()), std::exit(1);
        p[i] = std::atof(val.c_str());
      }
    }
    mju_copy(k.p, p, kKP);
    mju_copy(k.sup, sup, 5);
    k.comKp = comKp;
    k.comZ = comZ;
    k.pitch = pitch;
    k.legStiff = legStiff;
    k.comTo = comTo;
    std::istringstream gin(goals);
    for (std::string g; gin >> g;) {
      const size_t op = g.find_first_of("<>");
      int fi = 0;
      while (fi < kfCount && g.substr(0, op) != kKFNames[fi]) fi++;
      if (fi == kfCount) std::fprintf(stderr, "unknown goal %s\n", g.c_str()), std::exit(1);
      k.goals.push_back({fi, g[op] == '>', std::atof(g.c_str() + op + 1)});
    }
    keys.push_back(k);
  }
  return keys;
}

// Joint targets of a key. Joints the key does not name stay at zero, the neutral standing pose.
void keyPose(const double p[kKP], double q[kActCount]) {
  for (int a = 0; a < kActCount; a++) q[a] = 0;
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride, b = side * 4;
    q[kHipYR + o] = p[kpHipYR + b];
    q[kKneeR + o] = p[kpKneeR + b];
    q[kAnkYR + o] = p[kpAnkleR + b];
    q[kHipXR + o] = p[kpHipXR + b];
  }
  q[kAbdY] = p[kpAbdY];
  q[kAbdZ] = p[kpAbdZ];
  q[kAbdX] = p[kpAbdX];
  q[kNeckY] = p[kpNeckY];
  Zombie zz = zombies[0];
  for (int side = 0; side < 2; side++) {
    for (int k = 0; k < kArmDof; k++) zz.armQ[side][k] = 0;
    const double* h = p + (side == 0 ? kpHandR : kpHandL);
    armTarget(zz, side, h[0], h[1], h[2], q);
  }
}

double keyFeature(const mjData* dd, int f) {
  const Zombie& z = zombies[0];
  switch (f) {
    case kfChest: return dd->xpos[3 * z.torso + 2];
    case kfPelvis: return dd->xpos[3 * z.pelvis + 2];
    case kfUp: return dd->xmat[9 * z.torso + 8];
    case kfFwd: return dd->xmat[9 * z.torso + 6];
    default: {
      double feet[2] = {0, 0};
      for (int side = 0; side < 2; side++) {
        const double* R = dd->xmat + 9 * z.foot[side];
        for (int i = 0; i < 2; i++) feet[i] += 0.5 * (dd->xpos[3 * z.foot[side] + i] + 0.035 * R[3 * i]);
      }
      const double* com = dd->subtree_com + 3 * z.torso;
      return std::hypot(com[0] - feet[0], com[1] - feet[1]);
    }
  }
}

struct KeyRun {
  double cost;
  double chest;  // at the end
  bool stood;
};

// Plays keys from `start`; with `tr`, records the motion.
KeyRun playKeys(mjData* dd, const mjData* start, const std::vector<KeySpec>& keys, Traj* tr, bool frames = false) {
  const Zombie& z = zombies[0];
  mj_copyData(dd, m, start);
  double prev[kActCount], to[kActCount];
  for (int a = 0; a < kActCount; a++) prev[a] = start->qpos[z.jq[a]];
  const double hold = env("DW_HOLD", 1.0);
  KeyRun run{0, 0, false};
  int step = 0;
  for (size_t k = 0; k <= keys.size(); k++) {
    const bool last = k == keys.size();
    const double dur = last ? hold : clamp(keys[k].p[0], 0.2, 3);
    keyPose(keys[last ? k - 1 : k].p, to);
    for (int s = 0; s < (int)std::lround(dur / kDt); s++, step++) {
      const double w = last ? 1 : smoothstep((s + 1) * kDt / dur);
      for (int a = 0; a < kActCount; a++) dd->ctrl[z.act[a]] = prev[a] + w * (to[a] - prev[a]);
      if (tr) {
        for (int i = 0; i < kNq; i++) tr->qpos.push_back(dd->qpos[z.qpos + i]);
        for (int i = 0; i < kNv; i++) tr->qvel.push_back(dd->qvel[z.dof + i]);
        for (int a = 0; a < kActCount; a++) tr->ctrl.push_back(dd->ctrl[z.act[a]]);
      }
      mj_step(m, dd);
      if (frames && step % (int)env("DW_FRAMES", 40) == 0) {
        mju_copy(d->qpos, dd->qpos, m->nq);
        mj_kinematics(m, d);
        dumpFrame(step * kDt);
      }
      double effort = 0;
      for (int a = 0; a < kActCount; a++) effort += mju_pow(dd->actuator_force[z.act[a]] / m->actuator_forcerange[2 * z.act[a] + 1], 2);
      run.cost += kDt * 0.2 * effort / kActCount;
      if (last) {
        const double lack = std::fmax(0, 1.15 - keyFeature(dd, kfChest)), tip = std::fmax(0, 0.9 - keyFeature(dd, kfUp));
        run.cost += kDt * (40 * lack * lack + 10 * tip * tip + 40 * mju_pow(keyFeature(dd, kfBal), 2));
      }
    }
    if (!last) {
      for (const KeyGoal& g : keys[k].goals) {
        const double miss = g.above ? g.v - keyFeature(dd, g.f) : keyFeature(dd, g.f) - g.v;
        if (miss > 0) run.cost += 20 * miss * miss + 0.2 * miss;
      }
      mju_copy(prev, to, kActCount);
    }
  }
  run.chest = keyFeature(dd, kfChest);
  run.stood = run.chest > 1.1 && keyFeature(dd, kfUp) > 0.85 && keyFeature(dd, kfBal) < 0.1;
  return run;
}

void writeKeySpec(const std::string& path, const std::vector<KeySpec>& keys) {
  std::ofstream f(path);
  f.precision(4);
  for (const KeySpec& k : keys) {
    if (k.fixed) f << "! ";
    for (int i = 0; i < kpHandR; i++) f << kKPNames[i] << '=' << k.p[i] << ' ';
    f << "hand_r=" << k.p[kpHandR] << ',' << k.p[kpHandR + 1] << ',' << k.p[kpHandR + 2] << ' ';
    f << "hand_l=" << k.p[kpHandL] << ',' << k.p[kpHandL + 1] << ',' << k.p[kpHandL + 2] << ' ';
    if (!k.goals.empty()) f << '|';
    for (const KeyGoal& g : k.goals) f << ' ' << kKFNames[g.f] << (g.above ? '>' : '<') << g.v;
    f << '\n';
  }
}


// dwopt keycem <spec> <supine|prone|starts> <idx> <out spec>: CEM over the keys' numbers.
int keycemCmd(const std::string& specPath, const std::string& from, int idx, const std::string& out) {
  initWorld(1, "/optimize/floor.xml");
  fullMuscles(env("DW_CAP", 1));
  keyStart(from, idx);
  mjData* start = mj_makeData(m);
  mj_copyData(start, m, d);
  std::vector<KeySpec> init = readKeySpec(specPath);
  const int n = (int)init.size() * kKP;
  // Which numbers move: elbow and lead only when the spec sets them.
  std::vector<double> mean(n), sigma(n);
  const double sAng = env("DW_SIGMA", 0.2), sHand = env("DW_SIGMA_HAND", 0.06), sDur = env("DW_SIGMA_T", 0.12);
  for (size_t k = 0; k < init.size(); k++)
    for (int i = 0; i < kKP; i++) {
      mean[k * kKP + i] = init[k].p[i];
      sigma[k * kKP + i] = init[k].fixed ? 0 : i == kpDur ? sDur : i >= kpHandR ? sHand : sAng;
    }
  const int samples = (int)env("DW_SAMPLES", 48), elites = (int)env("DW_ELITES", 8), iters = (int)env("DW_CEM_ITERS", 40);
  const int threads = (int)env("DW_THREADS", 3);
  std::vector<mjData*> scratch;
  for (int w = 0; w < threads; w++) scratch.push_back(mj_makeData(m));
  Rng rng{0x5eedull + (uint64_t)env("DW_SEED", 1)};
  auto unpackKeys = [&](const std::vector<double>& th) {
    std::vector<KeySpec> keys = init;
    for (size_t k = 0; k < keys.size(); k++) mju_copy(keys[k].p, &th[k * kKP], kKP);
    return keys;
  };
  std::vector<double> best = mean;
  KeyRun bestRun = playKeys(scratch[0], start, init, nullptr);
  std::printf("init cost %.3f chest %.2f\n", bestRun.cost, bestRun.chest);
  for (int it = 0; it < iters; it++) {
    std::vector<std::vector<double>> th(samples, mean);
    for (int i = 1; i < samples; i++)
      for (int j = 0; j < n; j++) th[i][j] += sigma[j] * rng.normal();
    th[std::min(1, samples - 1)] = best;
    std::vector<KeyRun> res(samples);
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; w++)
      pool.emplace_back([&, w] {
        for (int i = w; i < samples; i += threads) res[i] = playKeys(scratch[w], start, unpackKeys(th[i]), nullptr);
      });
    for (auto& t : pool) t.join();
    std::vector<int> order(samples);
    for (int i = 0; i < samples; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return res[a].cost < res[b].cost; });
    if (res[order[0]].cost < bestRun.cost) bestRun = res[order[0]], best = th[order[0]];
    for (int j = 0; j < n; j++) {
      if (sigma[j] == 0) continue;
      double mu = 0, var = 0;
      for (int e = 0; e < elites; e++) mu += th[order[e]][j] / elites;
      for (int e = 0; e < elites; e++) var += mju_pow(th[order[e]][j] - mu, 2) / elites;
      mean[j] = mu;
      sigma[j] = std::fmax(0.7 * sigma[j] + 0.3 * std::sqrt(var), 0.01);
    }
    std::printf("iter %d best %.3f chest %.2f%s | this iter %.3f\n", it, bestRun.cost, bestRun.chest, bestRun.stood ? " stood" : "", res[order[0]].cost);
    std::fflush(stdout);
    writeKeySpec(out, unpackKeys(best));
  }
  for (mjData* s : scratch) mj_deleteData(s);
  return 0;
}

// Support group of a zombie body: 0 hands and forearms, 1 knees (shins and thighs), 2 feet,
// 3 buttocks (pelvis and lower waist), 4 back (chest, head, upper arms).
int supGroup(int body) {
  static const int kGroup[] = {4, 4, 3, 3, 1, 1, 2, 1, 1, 2, 4, 0, 0, 4, 0, 0};
  return kGroup[bodySite[body]];
}

// Plays keys on the game world's own zombie (global d) with the muscles carrying the body's weight
// on the key's supports (the core's carry(): gravity through each support's joints, shared by its
// weight), so the pose follows the keys instead of sagging under soft muscles. Prints a feature
// track or, with DW_FRAMES, stick frames. Returns the run's score as playKeys does.
KeyRun ffPlay(const std::vector<KeySpec>& keys, bool frames, bool verbose) {
  Zombie& z = zombies[0];
  double prev[kActCount], to[kActCount], prevSup[5];
  for (int a = 0; a < kActCount; a++) prev[a] = d->qpos[z.jq[a]];
  mju_copy(prevSup, keys[0].sup, 5);
  for (int i = 0; i < 3; i++) z.com[i] = d->subtree_com[3 * z.torso + i];
  const double hold = env("DW_HOLD", 1.0), cap = env("DW_CAP", 1);
  mj_forward(m, d);
  const double yaw0 = bodyYaw(z);
  KeyRun run{0, 0, false};
  int step = 0;
  for (size_t k = 0; k <= keys.size(); k++) {
    const bool last = k == keys.size();
    const KeySpec& key = keys[last ? k - 1 : k];
    const double dur = last ? hold : clamp(key.p[0], 0.2, 3);
    keyPose(key.p, to);
    // COM height and pelvis lean ease from where they are as the key starts.
    const double keyComZ = d->subtree_com[3 * z.torso + 2];
    const double keyPitch = std::atan2(std::hypot(d->xmat[9 * z.pelvis + 2], d->xmat[9 * z.pelvis + 5]), d->xmat[9 * z.pelvis + 8]);
    const int steps = (int)std::lround(dur / kDt), extra = key.untilBal > 0 ? (int)std::lround(2 / kDt) : 0;
    for (int s = 0; s < steps + extra; s++, step++) {
      if (s >= steps && keyFeature(d, kfBal) < key.untilBal) break;
      const double w = last ? 1 : smoothstep(std::fmin(1.0, (s + 1) * kDt / dur));
      mj_step1(m, d);
      senseFeet();
      sense(z);
      Muscle cmd[kActCount];
      for (int a = 0; a < kActCount; a++) cmd[a] = {prev[a] + w * (to[a] - prev[a]), kActuators[a].kp, kActuators[a].kd, 0};
      double sw[5], tau[kActCount] = {0}, F[3] = {0, 0, 0};
      for (int g = 0; g < 5; g++) sw[g] = prevSup[g] + w * (key.sup[g] - prevSup[g]);
      auto share = [&](int body) { return sw[supGroup(body)]; };
      if (key.comKp > 0) {
        // Toward the share-weighted middle of the contacts.
        FloorContact c[kMaxContacts];
        const int n = floorContacts(z, c);
        double goal[3] = {0, 0, z.com[2]}, total = 0;
        for (int k = 0; k < n; k++) {
          const double s = key.comTo < 0 ? share(c[k].body) : supGroup(c[k].body) == key.comTo;
          for (int i = 0; i < 2; i++) goal[i] += s * c[k].p[i];
          total += s;
        }
        if (total > 0) {
          for (int i = 0; i < 2; i++) goal[i] /= total;
          comForce(z, goal, key.comKp, F);
          F[2] = 0;
        }
      }
      if (key.comZ > 0) {
        const double goal = keyComZ + w * (key.comZ - keyComZ), kz = env("DW_KZ", 30);
        F[2] = z.mass * (kz * (goal - z.com[2]) - 2 * std::sqrt(kz) * z.vel[2]);
      }
      double M[3] = {0, 0, 0};
      if (key.pitch < 50) {
        double err[3];
        orientationError(z.pelvis, yaw0, keyPitch + w * (key.pitch - keyPitch), err);
        const double* spin = d->cvel + 6 * z.pelvis;
        const double kr = env("DW_KR", 300);
        for (int i = 0; i < 3; i++) M[i] = -(kr * err[i] - 0.15 * kr * spin[i]);
      }
      statics(z, share, F, tau, nullptr, M);
      if (const double kb = env("DW_KB", 0); kb > 0 && key.sup[2] > 0.5) {
        // Ankle strategy: lean the shins back as the COM drifts ahead of the feet.
        double feet[2] = {0, 0};
        for (int side = 0; side < 2; side++)
          for (int i = 0; i < 2; i++) feet[i] += 0.5 * (d->xpos[3 * z.foot[side] + i] + 0.035 * d->xmat[9 * z.foot[side] + 3 * i]);
        const double c = std::cos(yaw0), sn = std::sin(yaw0);
        const double e = (z.com[0] - feet[0]) * c + (z.com[1] - feet[1]) * sn - env("DW_BOFF", 0), ev = z.vel[0] * c + z.vel[1] * sn;
        for (int side = 0; side < 2; side++) cmd[kAnkYR + side * kLegStride].target += kb * e + env("DW_KBD", 0.3) * ev;
      }
      for (int side = 0; side < 2; side++)
        for (int a = kHipXR + side * kLegStride; a <= kAnkXR + side * kLegStride; a++) cmd[a].kp *= key.legStiff, cmd[a].kd *= key.legStiff;
      for (int a = 0; a < kActCount; a++) {
        cmd[a].ff = tau[a];
        drive(z.act[a], cmd[a], cap * kActuators[a].maxTorque);
      }
      mj_step2(m, d);
      if (std::getenv("DW_TRACE") && step % 10 == 0) {
        auto tq = [&](int a) { return d->actuator_force[z.act[a]] * m->actuator_gear[6 * z.act[a]]; };
        std::printf("  %.2f", step * kDt);
        for (int a : {kSh1R, kSh2R, kElbR, kHipYR, kKneeR, kAnkYR})
          std::printf(" | %s q %.2f u %.2f ff %.0f out %.0f", kActuators[a].name, jointPos(z, a), cmd[a].target, cmd[a].ff, tq(a));
        std::printf(" | touch h%d k%d f%d\n", touching[z.hand[0]] > 0, touching[z.shin[0]] > 0, touching[z.foot[0]] > 0);
      }
      if (frames && step % (int)env("DW_FRAMES", 40) == 0) dumpFrame(step * kDt);
      if (verbose && step % 40 == 0)
        std::printf("t %.1f key %zu chest %.2f pelvis %.2f up %.2f fwd %+.2f bal %.2f | hands %d%d knees %d%d feet %d%d butt %d\n", step * kDt, k,
                    keyFeature(d, kfChest), keyFeature(d, kfPelvis), keyFeature(d, kfUp), keyFeature(d, kfFwd), keyFeature(d, kfBal),
                    touching[z.hand[0]] > 0, touching[z.hand[1]] > 0, touching[z.shin[0]] > 0, touching[z.shin[1]] > 0, touching[z.foot[0]] > 0,
                    touching[z.foot[1]] > 0, touching[z.pelvis] > 0);
      if (last) {
        const double lack = std::fmax(0, 1.15 - keyFeature(d, kfChest)), tip = std::fmax(0, 0.9 - keyFeature(d, kfUp));
        run.cost += kDt * (40 * lack * lack + 10 * tip * tip + 40 * mju_pow(keyFeature(d, kfBal), 2));
      }
    }
    if (!last) {
      for (const KeyGoal& g : key.goals) {
        const double miss = g.above ? g.v - keyFeature(d, g.f) : keyFeature(d, g.f) - g.v;
        if (miss > 0) run.cost += 20 * miss * miss + 0.2 * miss;
      }
      mju_copy(prev, to, kActCount);
      mju_copy(prevSup, key.sup, 5);
    }
  }
  run.chest = keyFeature(d, kfChest);
  run.stood = run.chest > 1.1 && keyFeature(d, kfUp) > 0.85 && keyFeature(d, kfBal) < 0.1;
  return run;
}

int ffplayCmd(const std::string& specPath, const std::string& from, int idx) {
  initWorld(1, "/optimize/floor.xml");
  keyStart(from, idx);
  const std::vector<KeySpec> keys = readKeySpec(specPath);
  const bool frames = std::getenv("DW_FRAMES") != nullptr;
  const KeyRun run = ffPlay(keys, frames, !frames);
  if (!frames) std::printf("cost %.3f chest %.2f %s\n", run.cost, run.chest, run.stood ? "stood" : "did not stand");
  return 0;
}

// dwopt keyplay <spec> <supine|prone|starts> <idx>: plays a key spec; DW_FRAMES draws it.
int keyplayCmd(const std::string& specPath, const std::string& from, int idx) {
  initWorld(1, "/optimize/floor.xml");
  fullMuscles(env("DW_CAP", 1));
  keyStart(from, idx);
  mjData* start = mj_makeData(m);
  mj_copyData(start, m, d);
  const std::vector<KeySpec> keys = readKeySpec(specPath);
  mjData* dd = mj_makeData(m);
  const bool frames = std::getenv("DW_FRAMES") != nullptr;
  if (!frames) {
    // Feature track, every 0.2 s.
    Traj tr;
    const KeyRun run = playKeys(dd, start, keys, &tr);
    if (const char* out = std::getenv("DW_SAVE")) {
      // The state DW_SAVE_AT s in, as a start for the next key search.
      const int s = std::min(tr.steps() - 1, (int)std::lround(env("DW_SAVE_AT", 0) / kDt));
      Start st;
      mju_copy(st.qpos, &tr.qpos[(size_t)s * kNq], kNq);
      mju_copy(st.qvel, &tr.qvel[(size_t)s * kNv], kNv);
      for (double& v : st.strength) v = 1;
      st.tone = 1;
      st.tag = "keys-" + std::to_string(s);
      std::ofstream f(out, std::ios::app);
      writeStart(f, st);
    }
    for (int s = 0; s < tr.steps(); s += 40) {
      mju_copy(dd->qpos + zombies[0].qpos, &tr.qpos[(size_t)s * kNq], kNq);
      mj_kinematics(m, dd);
      mj_comPos(m, dd);
      std::printf("t %.1f chest %.2f pelvis %.2f up %.2f fwd %+.2f bal %.2f\n", s * kDt, keyFeature(dd, kfChest), keyFeature(dd, kfPelvis),
                  keyFeature(dd, kfUp), keyFeature(dd, kfFwd), keyFeature(dd, kfBal));
    }
    std::printf("cost %.3f chest %.2f %s\n", run.cost, run.chest, run.stood ? "stood" : "did not stand");
  } else {
    playKeys(dd, start, keys, nullptr, true);
  }
  return 0;
}

int bench() {
  initWorld(1);
  dw_respawn(0, 4, 0, mjPI);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 2000; i++) mj_step(m, d);
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000;
  std::printf("%.1f us per bare mj_step, nq %d nv %d nu %d\n", us, (int)m->nq, (int)m->nv, (int)m->nu);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "";
  if (cmd == "parity") return parity();
  if (cmd == "bench") return bench();
  if (cmd == "diag") return diagCmd();
  if (cmd == "ik" && argc > 4) {
    // Where the right hand ends up for a target (forward, outward, up) from its shoulder.
    initWorld(1, "/optimize/floor.xml");
    Zombie zz = zombies[0];
    double q[kActCount] = {0}, hand[3], elbow[3], qa[kArmDof];
    armTarget(zz, 0, std::atof(argv[2]), std::atof(argv[3]), std::atof(argv[4]), q);
    for (int k = 0; k < kArmDof; k++) qa[k] = q[kArmActs[0][k]];
    armReach(zz, 0, qa, hand, elbow);
    const double* sh = m->body_pos + 3 * zz.shoulder[0];
    std::printf("hand at %.2f %.2f %.2f, elbow at %.2f %.2f %.2f from the shoulder; joints", hand[0] - sh[0], -(hand[1] - sh[1]), hand[2] - sh[2],
                elbow[0] - sh[0], -(elbow[1] - sh[1]), elbow[2] - sh[2]);
    for (int k = 0; k < kArmDof; k++) std::printf(" %.2f", qa[k]);
    std::printf("\n");
    return 0;
  }
  if (cmd == "keycem" && argc > 5) return keycemCmd(argv[2], argv[3], std::atoi(argv[4]), argv[5]);
  if (cmd == "ffplay" && argc > 3) return ffplayCmd(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 0);
  if (cmd == "keyplay" && argc > 3) return keyplayCmd(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 0);
  if (cmd == "sketch" && argc > 3) return sketchCmd(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 0);
  if (cmd == "tuck" && argc > 6) return tuckCmd(argv[2], std::atoi(argv[3]), std::atof(argv[4]), std::atof(argv[5]), std::atof(argv[6]));
  if (cmd == "gauntlet" && argc > 3) return gauntletCmd(std::atoi(argv[2]), std::atoi(argv[3]));
  if (cmd == "roll" && argc > 3) return rollCmd(argv[2], std::atof(argv[3]));
  if (cmd == "legshot") return legshotCmd();
  if (cmd == "knockdown" && argc > 3) return knockdownCmd(std::atoi(argv[2]), std::atoi(argv[3]));
  if (cmd == "drag" && argc > 3) return dragCmd(argv[2], std::atof(argv[3]));
  if (cmd == "down" && argc > 4) return downCmd(std::atoi(argv[2]), std::atof(argv[3]), std::atof(argv[4]));
  if (cmd == "light" && argc > 3) return knockdownCmd(std::atoi(argv[2]), std::atoi(argv[3]), true);
  if (cmd == "plan" && argc > 5) return planCmd(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]));
  if (cmd == "frames" && argc > 3) return framesCmd(argv[2], std::atof(argv[3]));
  if (cmd == "track" && argc > 5) return trackCmd(argv[2], argv[3], argv[4], argv[5]);
  if (cmd == "pose" && argc > 4) return poseCmd(argv[2], std::atoi(argv[3]), std::atof(argv[4]));
  if (cmd == "keys" && argc > 5) return keysCmd(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]));
  if (cmd == "crouch" && argc > 7)
    return crouchCmd(argv[2], std::atoi(argv[3]), std::atof(argv[4]), std::atof(argv[5]), std::atof(argv[6]), std::atof(argv[7]));
  if (cmd == "trykeys" && argc > 4) return tryKeysCmd(argv[2], std::atoi(argv[3]), argv[4]);
  if (cmd == "export" && argc > 3) return exportCmd(argv[2], argv[3]);
  if (cmd == "harvest" && argc > 4) return harvest(std::atoi(argv[2]), std::atoi(argv[3]), argv[4]);
  std::fprintf(stderr, "usage: dwopt parity|bench\n");
  return 2;
}
