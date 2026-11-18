// Offline get-up optimizer. The game core is compiled into this translation unit, so the optimizer
// plans on the exact model, muscles and damage rules the game runs.
#include "../core/deadweight.cc"

#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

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
  // DW_PHASES=n repeats the cases from n gait phases (walks 0.1 s longer each time), phase 0 being
  // the test's; DW_PHASE0 starts at another, so a search can train on some phases and be judged on
  // others.
  const int phases = (int)env("DW_PHASES", 1), phase0 = (int)env("DW_PHASE0", 0);
  int held = 0, total = 0;
  std::vector<std::array<double, 8>> land;
  for (int ph = phase0; ph < phase0 + phases; ph++)
  for (const Case& c : cases) {
    total++;
    dw_set_player(0, 0, 0);
    dw_respawn(0, 6, 0.3, mjPI);
    dw_step(300 + 20 * ph);
    for (int k = 0; k < c.n; k++) {
      char a[64], b[64];
      std::snprintf(a, sizeof(a), "z0_%s", c.leg);
      std::snprintf(b, sizeof(b), "z0_%s", c.child ? c.child : c.leg);
      const double* pa = d->xpos + 3 * dw_body_id(a);
      const double* pb = d->xpos + 3 * dw_body_id(b);
      dw_shoot(0, 0, kEye, (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2 - kEye, c.impulse * 2.88);
      for (int i = 0; i < 60; i++) {
        dw_step(1);
        const Zombie& z = zombies[0];
        if (std::getenv("DW_FRAMES") && &c == cases + (int)env("DW_CASE", 0) && i % (int)env("DW_FRAMES", 50) == 0) dumpFrame(0.3 * k + i * 0.005);
        if (std::getenv("DW_TRACE") && &c == cases + (int)env("DW_CASE", 0) && i % 4 == 0)
          std::printf("  shot %d +%.2f brain %d stage %d sub %d lead %d pelvis %.2f vz %.2f shins %.2f %.2f feet %d %d knees %.2f %.2f buckle %.2f %.2f\n", k, i * 0.005, (int)z.brain,
                      (int)z.stage, z.sub, z.lead, bodyZ("pelvis"), z.vel[2], bodyZ("shin_right"), bodyZ("shin_left"), z.footDown[0], z.footDown[1], z.strength[kKneeR],
                      z.strength[kKneeL], z.buckle[0], z.buckle[1]);
      }
    }
    double kneel = 0, best = 0, near = 0, nearBest = 0, kneelStage = 0, knelt = 0, leadDown = 0;
    bool landed = false;
    for (int i = 0; i < 1000; i++) {
      dw_step(1);
      const Zombie& zk = zombies[0];
      if (!landed && zk.brain == Brain::GettingUp && zk.stage == Stage::Kneel && zk.sub == 1) {
        // The moment the hurt knee lands: where the COM is against the knee and the good foot, in
        // the hips' heading frame (forward, and out toward the good side).
        landed = true;
        const double* P = d->xmat + 9 * zk.pelvis;
        const double yaw = std::atan2(P[3], P[0]), cy = std::cos(yaw), sy = std::sin(yaw), out = zk.lead == 0 ? -1 : 1;
        double f[3];
        footCenter(zk, zk.lead, f);
        const double* k = d->xpos + 3 * zk.shin[1 - zk.lead];
        auto fw = [&](const double* a, const double* b) { return cy * (a[0] - b[0]) + sy * (a[1] - b[1]); };
        auto lt = [&](const double* a, const double* b) { return out * (-sy * (a[0] - b[0]) + cy * (a[1] - b[1])); };
        const double zero[3] = {0, 0, 0};
        land.push_back({fw(zk.com, k), lt(zk.com, k), fw(f, k), lt(f, k), bodyZ("pelvis"), (double)zk.footDown[zk.lead], fw(zk.vel, zero), lt(zk.vel, zero)});
      }
      if (zk.brain == Brain::GettingUp && zk.stage == Stage::Kneel) {
        kneelStage += 0.005;
        if (zk.sub == 1) knelt += 0.005, leadDown += zk.footDown[zk.lead] * 0.005;
      }
      const double l = bodyZ("shin_left"), r = bodyZ("shin_right"), pelvis = bodyZ("pelvis");
      const bool down = std::fmin(l, r) < 0.15 && std::fmax(l, r) > 0.3 && pelvis > 0.45;
      kneel = down ? kneel + 0.005 : 0;
      best = std::fmax(best, kneel);
      near = std::fmin(l, r) < 0.2 && pelvis > 0.3 ? near + 0.005 : 0;
      nearBest = std::fmax(nearBest, near);
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 50) == 0 && &c == cases + (int)env("DW_CASE", 0)) dumpFrame(0.3 * c.n + i * 0.005);
      if (std::getenv("DW_VERBOSE") && i % (int)env("DW_VERBOSE", 100) == 0 && &c == cases + (int)env("DW_CASE", 0))
        {
          const Zombie& z = zombies[0];
          auto tq = [&](int a) { return d->actuator_force[z.act[a]] * m->actuator_gear[6 * z.act[a]]; };
          auto cap = [&](int a) { return m->actuator_forcerange[2 * z.act[a] + 1] * m->actuator_gear[6 * z.act[a]]; };
          std::printf("  %s t %.2f brain %d stage %d shins %.2f %.2f pelvis %.2f kneeR %.0f/%.0f hipR %.0f/%.0f ankR %.0f/%.0f footDown %d %d\n", c.leg, i * 0.005, (int)z.brain,
                      (int)z.stage, l, r, pelvis, tq(kKneeR), cap(kKneeR), tq(kHipYR), cap(kHipYR), tq(kAnkYR), cap(kAnkYR), z.footDown[0], z.footDown[1]);
        }
    }
    held += best >= 1;
    std::printf("%s x%d: on one knee %.2f s, near %.2f s, kneel stage %.2f s (knelt %.2f s, good foot down %.2f s), brain %d, chest %.2f\n", c.leg, c.n, best, nearBest, kneelStage, knelt, leadDown, (int)zombies[0].brain, d->xpos[3 * zombies[0].torso + 2]);
  }
  if (!land.empty()) {
    std::array<double, 8> mean{};
    for (const auto& l : land)
      for (int k = 0; k < 8; k++) mean[k] += l[k] / land.size();
    std::printf("hurt knee landed in %zu: then the COM %+.2f m ahead of it and %+.2f m out toward the good side, the good foot %+.2f ahead and %+.2f out, pelvis %.2f m, good foot down in %.0f%%, COM moving %+.2f m/s ahead and %+.2f out (means)\n",
                land.size(), mean[0], mean[1], mean[2], mean[3], mean[4], 100 * mean[5], mean[6], mean[7]);
    if (std::getenv("DW_LANDINGS"))
      for (const auto& l : land) std::printf("  landing: com %+.2f %+.2f foot %+.2f %+.2f pelvis %.2f down %.0f vel %+.2f %+.2f\n", l[0], l[1], l[2], l[3], l[4], l[5], l[6], l[7]);
  }
  std::printf("held >= 1 s in %d of %d\n", held, total);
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
    double fellAt = -1, stoodAt = -1, peak = 0, hips = 0, refT = 0;
    int reached = 0, clipTime[2] = {0, 0};
    double tone = -1;  // furthest milestone: 1 face down, 2 hands and knees, 3 bear, 4 squat hands off, 5 handed to the walk
    int stage = -1;
    std::string log;
    int last = -1;
    // DW_COMACC (with a -DWBC_DEBUG_QP build, whose QP prints the COM acceleration it plans): each
    // step's COM acceleration as it happened, over the first DW_COMACC s of the tracked rise.
    const double comAccFor = env("DW_COMACC", 0);
    double comHist[3][3] = {}, trackFrom = -1;
    for (int i = 1; i <= (int)std::lround(12.5 / 0.005); i++) {
      if (comAccFor > 0 && trackFrom >= 0 && i * 0.005 - trackFrom < comAccFor) std::printf("step %d\n", i);
      dw_step(1);
      const double t = i * 0.005;
      if (comAccFor > 0) {
        if (trackFrom < 0 && z.brain == Brain::GettingUp && z.stage == Stage::Track) trackFrom = t;
        std::memmove(comHist[1], comHist[0], sizeof(comHist[0]) * 2);
        mju_copy3(comHist[0], d->subtree_com + 3 * z.torso);
        if (trackFrom >= 0 && t - trackFrom < comAccFor + 0.01)
          std::printf("actual step %d com acc %.2f %.2f %.2f\n", i - 1, (comHist[0][0] - 2 * comHist[1][0] + comHist[2][0]) / (0.005 * 0.005),
                      (comHist[0][1] - 2 * comHist[1][1] + comHist[2][1]) / (0.005 * 0.005), (comHist[0][2] - 2 * comHist[1][2] + comHist[2][2]) / (0.005 * 0.005));
      }
      if (fellAt < 0 && z.brain != Brain::Walk) fellAt = t;
      if (fellAt >= 0 && z.brain == Brain::Walk && z.falls > 0) reached = std::max(reached, 5);
      if (z.brain == Brain::GettingUp) {
        peak = std::fmax(peak, d->xpos[3 * z.torso + 2]);
        hips = std::fmax(hips, d->xpos[3 * z.pelvis + 2]);
        if (z.stage != Stage::Kneel) stage = std::max(stage, (int)z.stage);
        if (z.stage == Stage::Track) refT = std::fmax(refT, z.refT);
        const double pel = d->xpos[3 * z.pelvis + 2];
        const bool hands = touching[z.hand[0]] && touching[z.hand[1]], knee = touching[z.shin[0]] || touching[z.shin[1]];
        const bool feet = z.footDown[0] && z.footDown[1];
        int r = d->xmat[9 * z.torso + 6] < -0.7 ? 1 : 0;
        if (pel > 0.35 && hands && knee) r = 2;
        if (pel > 0.5 && hands && feet && !knee) r = 3;
        if (z.com[2] > 0.4 && feet && !touching[z.hand[0]] && !touching[z.hand[1]] && !knee) r = 4;
        reached = std::max(reached, r);
        if (z.stage == Stage::Track) clipTime[z.refClip]++;
        if (tone < 0) tone = z.tone * std::fmin(z.strength[kKneeR], z.strength[kKneeL]);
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
    std::printf("seed %d %s: %s | peak chest %.2f hips %.2f stage %d ref %.1f reached %d rise/sit %.1f/%.1f s tone*legs %.2f |%s\n", seed, body,
                stoodAt > 0 ? (std::to_string(stoodAt - fellAt) + " s").c_str() : "did not stand", peak, hips, stage, refT, reached, clipTime[0] * 0.005, clipTime[1] * 0.005, tone, log.c_str());
  }
  std::printf("stood within 12 s: %d/%d\n", stood, fell);
  return 0;
}

const char* const kBrainNames[] = {"Walk", "Fallen", "GettingUp", "Dead"};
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


// DW_SLIP: during the drag, how the floor carries the body. For the forearm and hand that is
// pulling, the summed normal load and how fast its contact points slide, binned by that load.
struct SlipMeter {
  double bins[6] = {0, 50, 100, 200, 300, 1e9};
  double n[5] = {}, slip[5] = {}, util[5] = {};
  std::map<std::string, std::array<double, 2>> budget;  // per body: normal share, friction along the heading (share of weight)
  double reachLoad = 0;
  double share[4] = {}, steps = 0, contacts = 0, pullSlip = 0, pullN = 0, loadedSlip = 0, loadedN = 0;
  void sample(const Zombie& z) {
    const int floor = mj_name2id(m, mjOBJ_GEOM, "floor");
    double load[2] = {}, slipW[2] = {}, fric[2] = {}, other = 0, legs = 0, trunk = 0;
    int arms[2] = {0, 0};
    for (int i = 0; i < d->ncon; i++) {
      const mjContact& c = d->contact[i];
      if (c.geom1 != floor && c.geom2 != floor) continue;
      const int g = c.geom1 == floor ? c.geom2 : c.geom1, b = m->geom_bodyid[g];
      double f[6];
      mj_contactForce(m, d, i, f);
      const double N = f[0];
      {
        // Contact frame rows: normal then tangents; the force on geom2's body is +f in that frame.
        double fw[3] = {};
        for (int r = 0; r < 3; r++)
          for (int k = 0; k < 3; k++) fw[k] += f[r] * c.frame[3 * r + k];
        const double sgn = c.geom2 == g ? 1 : -1;
        const double* T = d->xmat + 9 * z.torso;
        const double h = std::atan2(T[5], T[2]);
        std::string nm = mj_id2name(m, mjOBJ_BODY, b) + 3;
        auto& e = budget[nm];
        e[0] += N / (z.mass * kGravity), e[1] += sgn * (fw[0] * std::cos(h) + fw[1] * std::sin(h)) / (z.mass * kGravity);
      }
      int side = -1;
      for (int k = 0; k < 2; k++) if (b == z.hand[k] || b == m->body_parentid[z.hand[k]]) side = k;
      if (side < 0) {
        const char* nm = mj_id2name(m, mjOBJ_BODY, b);
        if (nm && (std::strstr(nm, "thigh") || std::strstr(nm, "shin") || std::strstr(nm, "foot"))) legs += N;
        else if (nm && std::strstr(nm, "upper_arm")) other += N;
        else trunk += N;
        continue;
      }
      double v6[6], r[3], w[3], vp[3];
      mj_objectVelocity(m, d, mjOBJ_BODY, b, v6, 0);
      mju_sub3(r, c.pos, d->xipos + 3 * b);
      mju_copy3(w, v6);
      mju_cross(vp, w, r);
      mju_addTo3(vp, v6 + 3);
      const double vt = std::hypot(vp[0], vp[1]);
      load[side] += N, slipW[side] += N * vt, fric[side] += std::hypot(f[1], f[2]), arms[side]++;
    }
    const double W = z.mass * kGravity;
    const double share_ = tune[kDragReach];
    for (int side = 0; side < 2; side++) {
      const double ph = std::fmod(z.crawlPhase + 0.5 * side, 1);
      if (ph < share_ || !z.crawling) { other += load[side]; reachLoad += load[side] / W; continue; }
      share[0] += load[side] / W;
      pullN++;
      const double v = load[side] > 1 ? slipW[side] / load[side] : 0;
      pullSlip += v;
      if (load[side] > 0.15 * W) loadedSlip += v, loadedN++;
      int k = 0;
      while (k < 4 && load[side] >= bins[k + 1]) k++;
      n[k]++, slip[k] += v, util[k] += load[side] > 1 ? fric[side] / load[side] : 0;
      contacts += arms[side];
    }
    share[1] += trunk / W, share[2] += legs / W, share[3] += other / W;
    steps++;
  }
  void print() const {
    std::printf("pulling arm: load share %.2f of body weight, trunk %.2f, legs %.2f, other %.2f; contacts per pulling arm %.1f\n", share[0] / std::max(1.0, pullN),
                share[1] / std::max(1.0, steps), share[2] / std::max(1.0, steps), share[3] / std::max(1.0, steps), contacts / std::max(1.0, pullN));
    std::printf("reaching arm carries %.2f of body weight\n", reachLoad / std::max(1.0, steps));
    std::printf("pulling arm slip %.1f cm/s mean, %.1f cm/s while it carries > 15%% of the weight (%.0f%% of pull time)\n", 100 * pullSlip / std::max(1.0, pullN),
                100 * loadedSlip / std::max(1.0, loadedN), 100 * loadedN / std::max(1.0, pullN));
    for (const auto& [nm, e] : budget) std::printf("  %-16s carries %.2f, floor pushes it ahead %+.3f of body weight\n", nm.c_str(), e[0] / steps, e[1] / steps);
    for (int k = 0; k < 5; k++)
      std::printf("  load %4.0f-%-4.0f N: %5.0f%% of pull, slip %5.1f cm/s, |Ft|/N %.2f\n", bins[k], std::min(bins[k + 1], 9999.0), 100 * n[k] / std::max(1.0, pullN),
                  100 * slip[k] / std::max(1.0, n[k]), util[k] / std::max(1.0, n[k]));
  }
};

// Army crawl from every harvested start that lies face down, at the start's own strength: the
// player stands 4 m away along the way the head points, and the zombie drags itself for `seconds`.
// Prints the mean speed toward the player and the share that got at least 0.3 m closer.
int dragCmd(const std::string& startsPath, double seconds) {
  initWorld(1, "/optimize/floor.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  Zombie& z = zombies[0];
  int tried = 0, moved = 0, prone = 0;
  double total = 0, onFront = 0, offEnd = 0, travelErr = 0;
  int travelN = 0;
  SlipMeter slipMeter;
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
    // DW_WEAK scales every muscle further, as a body bleeding out loses them.
    for (double& s : z.strength) s *= env("DW_WEAK", 1);
    const double* head = d->xpos + 3 * dw_body_id("z0_head");
    const double* pel = d->xpos + 3 * z.pelvis;
    double dir[2] = {head[0] - pel[0], head[1] - pel[1]};
    const double n = std::hypot(dir[0], dir[1]);
    // DW_ANGLE turns the player off the line the body lies along, in degrees, so the crawl must steer.
    const double turn = env("DW_ANGLE", 0) * mjPI / 180 * (tried & 1 ? 1 : -1);
    const double ux = dir[0] / n, uy = dir[1] / n;
    dir[0] = ux * std::cos(turn) - uy * std::sin(turn), dir[1] = ux * std::sin(turn) + uy * std::cos(turn);
    dw_set_player(pel[0] + 4 * dir[0], pel[1] + 4 * dir[1], 0);
    mj_forward(m, d);
    for (int i = 0; i < 3; i++) z.com[i] = d->subtree_com[3 * z.torso + i];
    const double start = std::hypot(player[0] - z.com[0], player[1] - z.com[1]);
    enter(z, Brain::Fallen);
    enterDown(z, Down::Drag);
    z.downFor = 1e9;
    double last[2] = {d->xpos[3 * z.torso], d->xpos[3 * z.torso + 1]};
    for (int i = 0; i < (int)(seconds / kDt); i++) {
      // Each second, the way the chest travelled against the way to the player (test/floorlife.mjs).
      if (i % (int)(1 / kDt) == 0 && i > 0) {
        const double* p = d->xpos + 3 * z.torso;
        const double dx = p[0] - last[0], dy = p[1] - last[1];
        if (std::hypot(dx, dy) >= 0.02)
          travelErr += std::fabs(std::remainder(std::atan2(dy, dx) - std::atan2(player[1] - last[1], player[0] - last[0]), 2 * mjPI)), travelN++;
        last[0] = p[0], last[1] = p[1];
      }
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 100) == 0 && tried == 1 + (int)env("DW_IDX", 0)) dumpFrame(i * kDt);
      dw_step(1);
      if (std::getenv("DW_SLIP") && i * kDt > 2) slipMeter.sample(z);
      // DW_DUMP: every body's position each step, for offline twitch analysis.
      if (std::getenv("DW_DUMP") && tried <= (int)env("DW_DUMP", 3)) {
        std::printf("P %d", tried);
        for (int b = 1; b < m->nbody; b++) {
          const char* nm = mj_id2name(m, mjOBJ_BODY, b);
          if (nm && std::strncmp(nm, "z0_", 3) == 0) std::printf(" %s %.5f %.5f %.5f", nm + 3, d->xpos[3 * b], d->xpos[3 * b + 1], d->xpos[3 * b + 2]);
        }
        std::printf("\n");
      }
      z.downT = 0;
      onFront += faceDown(z) * kDt / seconds;
      if (z.down != Down::Drag) enterDown(z, Down::Drag), z.downFor = 1e9;
    }
    const double* T = d->xmat + 9 * z.torso;
    offEnd += std::fabs(std::remainder(std::atan2(player[1] - z.com[1], player[0] - z.com[0]) - std::atan2(T[5], T[2]), 2 * mjPI)) * 180 / mjPI;
    const double gain = start - std::hypot(player[0] - z.com[0], player[1] - z.com[1]);
    total += gain;
    moved += gain >= 0.3;
    if (std::getenv("DW_VERBOSE")) std::printf("%s: %.2f m closer, facing %.2f\n", st.tag.c_str(), gain, facing(z));
  }
  if (std::getenv("DW_FRAMES")) return 0;
  std::printf("dragged: %d/%d got >= 0.3 m closer in %.0f s, mean %.1f cm/s, face down %.0f%% of the time, ends %.0f deg off the player\n",
              moved, tried, seconds, 100 * total / std::max(1, tried) / seconds, 100 * onFront / std::max(1, tried),
              offEnd / std::max(1, tried));
  std::printf("travel heading error %.0f deg over %d s of moving\n", travelErr / std::max(1, travelN) * 180 / mjPI, travelN);
  if (std::getenv("DW_SLIP")) slipMeter.print();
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
    if ((int)k % (int)env("DW_EVERY", 1)) continue;
    dw_respawn(0, 0, 0, 0);
    loadStart(d, st);
    // DW_STAGE: start the get-up at that stage instead, and count standing.
    const int stage = (int)env("DW_STAGE", -1);
    if (stage < 0 && faceDown(z)) continue;
    // DW_SUPINE=1 keeps only starts lying on the back.
    if (std::getenv("DW_SUPINE") && facing(z) < 0.5) continue;
    tried++;
    mju_copy(z.strength, st.strength, kActCount);
    z.trauma = (1 / st.tone - 1) / tune[kDrain];
    if (std::getenv("DW_FULL")) {
      for (double& s : z.strength) s = 1;
      z.trauma = 0;
    }
    // DW_TRUNK=<s>: the trunk's muscles at that strength, as after a shotgun blast to it.
    if (std::getenv("DW_TRUNK")) {
      for (int a = 0; a < kActCount; a++) {
        if (kActuators[a].limb == kTorso) z.strength[a] = env("DW_TRUNK", 1);
      }
    }
    if (stage >= 0) {
      armFromPose(z, 0);
      armFromPose(z, 1);
      mj_forward(m, d);
      for (int i = 0; i < 3; i++) z.com[i] = d->subtree_com[3 * z.torso + i];
      enter(z, Brain::GettingUp);
      enterStage(z, (Stage)stage);
    } else {
      // The floor drag's roll, the player out of reach.
      dw_set_player(20, 0, 0);
      enter(z, Brain::Fallen);
      enterDown(z, Down::Drag);
    }
    double at = -1;
    for (int i = 0; i < (int)(seconds / kDt) && at < 0; i++) {
      dw_step(1);
      if (stage < 0 && (z.brain != Brain::Fallen || z.down != Down::Drag)) enter(z, Brain::Fallen), enterDown(z, Down::Drag);
      if (stage < 0) z.downT = 0;
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 40) == 0) dumpFrame(i * kDt);
      if (std::getenv("DW_TRACE") && i % 100 == 0) {
        auto tq = [&](int a) { return d->actuator_force[z.act[a]] * m->actuator_gear[6 * z.act[a]]; };
        std::printf("  t %.1f tone %.2f roll %d brain %d stage %d com %.2f hips %.2f knee %.2f (%.0f) hip %.2f (%.0f) ankle %.2f (%.0f) elbow %.0f\n", i * kDt, z.tone, z.rollSide, (int)z.brain, (int)z.stage,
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


// Muscle strength times tone for the key player, as the game scales its muscles: from a
// harvested start, that start's own; times keyWeak (DW_CAP), the search's weakening.
double keyScale[kActCount];
double keyWeak = 1;

void placePose(const double q[kActCount], const double torso[4], double x, double y, bool trunkAndLegs = false);

// The start for a key search: the canonical lying state, a placed pose, or a harvested one.
void keyStart(const std::string& from, int idx) {
  double q0[kActCount] = {0};
  for (double& k : keyScale) k = 1;
  if (from.rfind("ref:", 0) == 0) {
    // ref:<clip>,<t>: the reference's pose at t, set on the floor at rest.
    int clip = 0;
    double t = 0;
    std::sscanf(from.c_str() + 4, "%d,%lf", &clip, &t);
    RefPose ref;
    refSample(clip, false, t, ref);
    mj_resetData(m, d);
    const int mocap = m->body_mocapid[playerBody];
    d->mocap_pos[3 * mocap] = 50;
    d->mocap_pos[3 * mocap + 1] = 50;
    placePose(ref.q, ref.torso, 0, 0);
    mj_forward(m, d);
  } else if (from == "supine" || from == "prone") {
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
    const Start st = readStarts(from)[idx];
    loadStart(d, st);
    for (int a = 0; a < kActCount; a++) keyScale[a] = env("DW_FULL", 0) ? 1 : st.tone * st.strength[a];
  }
  mj_forward(m, d);
}


// ---- Key poses searched by the cross-entropy method, in few dimensions ----
//
std::vector<KeySpec> readKeySpec(const std::string& path) {
  std::string err;
  std::vector<KeySpec> keys = parseKeys(slurp(path), &err);
  if (keys.empty()) std::fprintf(stderr, "%s: %s\n", path.c_str(), err.empty() ? "no keys" : err.c_str()), std::exit(1);
  return keys;
}

// Joint targets of a key. Joints the key does not name stay at zero, the neutral standing pose.


struct KeyRun {
  double cost;
  double chest;  // at the end
  bool stood;
};





// Support group of a zombie body: 0 hands and forearms, 1 knees (shins and thighs), 2 feet,
// 3 buttocks (pelvis and lower waist), 4 back (chest, head, upper arms).

// Plays keys on the game world's own zombie (global d) with the core's key player, as the game
// does but at full strength. Prints a feature track or, with DW_FRAMES, stick frames. Scores the
// run: goals missed at the ends of keys, and how far from standing the last key's DW_HOLD s are.
KeyRun ffPlay(const std::vector<KeySpec>& keys, bool frames, bool verbose) {
  Zombie& z = zombies[0];
  mj_forward(m, d);
  sense(z);
  const double hold = env("DW_HOLD", 1.0), limit = env("DW_LIMIT", 20);
  KeyPlay kp;
  keyBegin(z, keys, kp);
  KeyRun run{0, 0, false};
  int heldSteps = 0;
  for (int step = 0; heldSteps < (int)std::lround(hold / kDt) && step * kDt < limit; step++) {
    mj_step1(m, d);
    senseFeet();
    sense(z);
    Muscle cmd[kActCount];
    double tau[kActCount] = {0};
    const int was = kp.key;
    if (keyStep(z, kp, cmd, tau))
      for (const KeyGoal& g : keys[was].goals) {
        const double miss = keyMiss(z, g);
        run.cost += 20 * miss * miss + 0.2 * miss;
      }
    for (int a = 0; a < kActCount; a++) {
      // As the game drives a get-up: stiffness scales with the muscle, the statics torque does
      // not, and only the cap holds a weak muscle to what it can give.
      const double scale = keyScale[a] * keyWeak;
      cmd[a].kp *= scale;
      cmd[a].kd *= scale;
      cmd[a].ff = tau[a];
      drive(z.act[a], cmd[a], scale * kActuators[a].maxTorque);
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
    if (std::getenv("DW_PITCH") && step % 40 == 0)
      std::printf("pitch pelvis %.2f thigh %.2f shin %.2f foot %.2f | hip %.2f knee %.2f ankle %.2f\n", bodyPitch(z.pelvis, kp.yaw),
                  bodyPitch(m->body_parentid[z.shin[0]], kp.yaw), bodyPitch(z.shin[0], kp.yaw), bodyPitch(z.foot[0], kp.yaw), jointPos(z, kHipYR),
                  jointPos(z, kKneeR), jointPos(z, kAnkYR));
    if (verbose && step % 40 == 0)
      std::printf("t %.1f key %d chest %.2f pelvis %.2f up %.2f fwd %+.2f bal %.2f | hands %d%d knees %d%d feet %d%d butt %d\n", step * kDt, kp.key,
                  keyFeature(z, kfChest), keyFeature(z, kfPelvis), keyFeature(z, kfUp), keyFeature(z, kfFwd), keyFeature(z, kfBal), touching[z.hand[0]] > 0,
                  touching[z.hand[1]] > 0, touching[z.shin[0]] > 0, touching[z.shin[1]] > 0, touching[z.foot[0]] > 0, touching[z.foot[1]] > 0,
                  touching[z.pelvis] > 0);
    if (kp.key == (int)keys.size()) heldSteps++;
    if (kp.key >= (int)keys.size() - 1 && !std::getenv("DW_PART")) {
      // The last key and its hold: scored on how far from standing it is.
      const double lack = std::fmax(0, 1.15 - keyFeature(z, kfChest)), tip = std::fmax(0, 0.9 - keyFeature(z, kfUp));
      run.cost += kDt * (40 * lack * lack + 10 * tip * tip + 40 * mju_pow(keyFeature(z, kfBal), 2));
    }
  }
  if (kp.key < (int)keys.size()) run.cost += 100;
  run.chest = keyFeature(z, kfChest);
  run.stood = run.chest > 1.1 && keyFeature(z, kfUp) > 0.85 && keyFeature(z, kfBal) < 0.1;
  return run;
}


int ffplayCmd(const std::string& specPath, const std::string& from, int idx) {
  initWorld(1, "/optimize/floor.xml");
  keyStart(from, idx);
  keyWeak = env("DW_CAP", 1);
  const std::vector<KeySpec> keys = readKeySpec(specPath);
  const bool frames = std::getenv("DW_FRAMES") != nullptr;
  const KeyRun run = ffPlay(keys, frames, !frames);
  if (!frames) std::printf("cost %.3f chest %.2f %s\n", run.cost, run.chest, run.stood ? "stood" : "did not stand");
  return 0;
}

void writeFfSpec(const std::string& path, const std::vector<KeySpec>& keys) {
  std::ofstream f(path);
  f.precision(4);
  for (const KeySpec& k : keys) {
    if (k.fixed) f << "! ";
    for (int i = 0; i < kpHandR; i++) f << kKPNames[i] << '=' << k.p[i] << ' ';
    f << "hand_r=" << k.p[kpHandR] << ',' << k.p[kpHandR + 1] << ',' << k.p[kpHandR + 2] << ' ';
    f << "hand_l=" << k.p[kpHandL] << ',' << k.p[kpHandL + 1] << ',' << k.p[kpHandL + 2] << ' ';
    f << "sup=" << k.sup[0] << ',' << k.sup[1] << ',' << k.sup[2] << ',' << k.sup[3] << " com=" << k.comKp << " comto=" << k.comTo
      << " comz=" << k.comZ << " pitch=" << k.pitch << " legs=" << k.legStiff << " arms=" << k.armStiff << " shin=" << k.shin << " foot=" << k.foot;
    if (k.untilBal > 0) f << " until=" << k.untilBal;
    if (!k.goals.empty()) f << " |";
    for (const KeyGoal& g : k.goals) f << ' ' << kKFNames[g.f] << (g.above ? '>' : '<') << g.v;
    f << '\n';
  }
}

// dwopt ffcem <spec> <starts|supine|prone|pose:..> <idx,idx,...> <out spec>: CEM over a statics key
// spec's numbers (poses, supports, lean and height goals), scored on the mean over the starts.
int ffcemCmd(const std::string& specPath, const std::string& from, const std::string& idxs, const std::string& out) {
  initWorld(1, "/optimize/floor.xml");
  // Each start at each strength in DW_STRENGTHS (default full).
  struct KeyTrial {
    mjData* data;
    double scale[kActCount], weak;
  };
  std::vector<KeyTrial> starts;
  std::vector<double> weaks;
  {
    std::istringstream ws(std::getenv("DW_STRENGTHS") ? std::getenv("DW_STRENGTHS") : "1");
    for (std::string tok; std::getline(ws, tok, ',');) weaks.push_back(std::atof(tok.c_str()));
  }
  std::istringstream in(idxs);
  for (std::string tok; std::getline(in, tok, ',');) {
    keyStart(from, std::atoi(tok.c_str()));
    for (double w : weaks) {
      starts.push_back({mj_makeData(m), {}, w});
      mj_copyData(starts.back().data, m, d);
      mju_copy(starts.back().scale, keyScale, kActCount);
    }
  }
  const std::vector<KeySpec> init = readKeySpec(specPath);
  constexpr int kExtra = 11;  // sup h,k,f,b, com, comz, pitch, legs, arms, shin, foot
  const int per = kKP + kExtra, n = (int)init.size() * per;
  std::vector<double> mean(n), sigma(n);
  const double sAng = env("DW_SIGMA", 0.2), sHand = env("DW_SIGMA_HAND", 0.06), sDur = env("DW_SIGMA_T", 0.12);
  for (size_t k = 0; k < init.size(); k++) {
    const KeySpec& K = init[k];
    double* mu = &mean[k * per];
    double* sg = &sigma[k * per];
    for (int i = 0; i < kKP; i++) mu[i] = K.p[i], sg[i] = i == kpDur ? sDur : i >= kpHandR ? sHand : sAng;
    for (int g = 0; g < 4; g++) mu[kKP + g] = K.sup[g], sg[kKP + g] = 0.1;
    mu[kKP + 4] = K.comKp, sg[kKP + 4] = K.comKp > 0 ? 3 : 0;
    mu[kKP + 5] = K.comZ, sg[kKP + 5] = K.comZ > 0 ? 0.04 : 0;
    mu[kKP + 6] = K.pitch, sg[kKP + 6] = K.pitch < 50 ? 0.15 : 0;
    mu[kKP + 7] = K.legStiff, sg[kKP + 7] = 0.1;
    mu[kKP + 8] = K.armStiff, sg[kKP + 8] = 0.1;
    mu[kKP + 9] = K.shin, sg[kKP + 9] = K.shin < 50 ? 0.15 : 0;
    mu[kKP + 10] = K.foot, sg[kKP + 10] = K.foot < 50 ? 0.15 : 0;
    if (K.fixed)
      for (int i = 0; i < per; i++) sg[i] = 0;
  }
  auto unpack = [&](const std::vector<double>& th) {
    std::vector<KeySpec> keys = init;
    for (size_t k = 0; k < keys.size(); k++) {
      const double* t = &th[k * per];
      mju_copy(keys[k].p, t, kKP);
      for (int g = 0; g < 4; g++) keys[k].sup[g] = std::fmax(0, t[kKP + g]);
      keys[k].comKp = std::fmax(0, t[kKP + 4]);
      keys[k].comZ = t[kKP + 5];
      keys[k].pitch = t[kKP + 6];
      keys[k].legStiff = clamp(t[kKP + 7], 0.05, 1.5);
      keys[k].armStiff = clamp(t[kKP + 8], 0.05, 1.5);
      keys[k].shin = t[kKP + 9];
      keys[k].foot = t[kKP + 10];
    }
    return keys;
  };
  auto score = [&](const std::vector<KeySpec>& keys) {
    KeyRun total{0, 0, true};
    for (const KeyTrial& st : starts) {
      mj_copyData(d, m, st.data);
      mju_copy(keyScale, st.scale, kActCount);
      keyWeak = st.weak;
      const KeyRun r = ffPlay(keys, false, false);
      total.cost += r.cost / starts.size();
      total.chest += r.chest / starts.size();
      total.stood = total.stood && r.stood;
    }
    return total;
  };
  const int samples = (int)env("DW_SAMPLES", 40), elites = (int)env("DW_ELITES", 8), iters = (int)env("DW_CEM_ITERS", 40);
  Rng rng{0x5eedull + (uint64_t)env("DW_SEED", 1)};
  std::vector<double> best = mean;
  KeyRun bestRun = score(init);
  std::printf("init cost %.3f chest %.2f\n", bestRun.cost, bestRun.chest);
  for (int it = 0; it < iters; it++) {
    std::vector<std::vector<double>> th(samples, mean);
    for (int i = 1; i < samples; i++)
      for (int j = 0; j < n; j++) th[i][j] += sigma[j] * rng.normal();
    th[std::min(1, samples - 1)] = best;
    std::vector<KeyRun> res(samples);
    // The player runs on the one global world, so the samples are shared out over forked copies.
    const int workers = (int)env("DW_THREADS", 4);
    std::vector<int> pipes(workers);
    std::vector<pid_t> kids(workers);
    for (int w = 0; w < workers; w++) {
      int fd[2];
      if (pipe(fd) != 0) return 1;
      kids[w] = fork();
      if (kids[w] == 0) {
        close(fd[0]);
        for (int i = w; i < samples; i += workers) {
          const KeyRun r = score(unpack(th[i]));
          if (write(fd[1], &r, sizeof r) != (ssize_t)sizeof r) _exit(1);
        }
        _exit(0);
      }
      close(fd[1]);
      pipes[w] = fd[0];
    }
    for (int w = 0; w < workers; w++) {
      for (int i = w; i < samples; i += workers) {
        size_t got = 0;
        while (got < sizeof(KeyRun)) {
          const ssize_t n = read(pipes[w], (char*)&res[i] + got, sizeof(KeyRun) - got);
          if (n <= 0) break;
          got += n;
        }
        if (got < sizeof(KeyRun)) res[i] = {1e9, 0, false};
      }
      close(pipes[w]);
      waitpid(kids[w], nullptr, 0);
    }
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
    writeFfSpec(out, unpack(best));
  }
  return 0;
}


// ---- Get-up references ----

// Puts zombie 0 in a whole-body pose: joints (clamped to their ranges), chest orientation, the
// pelvis over (x, y) and the lowest point of the body on the floor, or with `trunkAndLegs` the
// lowest point of all but the arms: retargeted arms are longer than the person's and may reach
// lower than the trunk they would otherwise lift off the floor.
void placePose(const double q[kActCount], const double torso[4], double x, double y, bool trunkAndLegs) {
  Zombie& z = zombies[0];
  double* qp = d->qpos + z.qpos;
  qp[0] = qp[1] = 0;
  qp[2] = 1;
  mju_copy4(qp + 3, torso);
  mju_normalize4(qp + 3);
  for (int a = 0; a < kActCount; a++) {
    const double* r = m->jnt_range + 2 * z.jnt[a];
    d->qpos[z.jq[a]] = clamp(q[a], r[0], r[1]);
  }
  mju_zero(d->qvel + z.dof, kZombieNv);
  mj_kinematics(m, d);
  qp[0] = x - d->xpos[3 * z.pelvis];
  qp[1] = y - d->xpos[3 * z.pelvis + 1];
  double lowest = 1e9;
  for (int g = 0; g < m->ngeom; g++) {
    const int b = m->geom_bodyid[g];
    if (bodyZombie[b] != 0 || (trunkAndLegs && (bodyLimb[b] == kArmR || bodyLimb[b] == kArmL))) continue;
    double bottom = d->geom_xpos[3 * g + 2] - m->geom_size[3 * g];
    if (m->geom_type[g] == mjGEOM_CAPSULE) bottom -= m->geom_size[3 * g + 1] * std::fabs(d->geom_xmat[9 * g + 8]);
    lowest = std::fmin(lowest, bottom);
  }
  qp[2] -= lowest;
  mj_kinematics(m, d);
  mj_comPos(m, d);
}

// Lowest point of a body's geoms above the floor.
double siteLow(int body) {
  double low = 1e9;
  for (int g = m->body_geomadr[body]; g < m->body_geomadr[body] + m->body_geomnum[body]; g++) {
    double bottom = d->geom_xpos[3 * g + 2] - m->geom_size[3 * g];
    if (m->geom_type[g] == mjGEOM_CAPSULE) bottom -= m->geom_size[3 * g + 1] * std::fabs(d->geom_xmat[9 * g + 8]);
    low = std::fmin(low, bottom);
  }
  return low;
}

struct Pose {
  double t, q[kActCount], torso[4], root[3];
  unsigned touch;  // body parts on the floor (keys only)
};

// A pose file: per line the time, the 21 joints retargeting fits (actuator order), the chest's
// quaternion and the hips' position. Keyed files (DW_KEYED) are sparse and get interpolated.
std::vector<Pose> readPoses(const std::string& path) {
  std::vector<Pose> out;
  std::istringstream in(slurp(path));
  for (std::string line; std::getline(in, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream f(line);
    Pose p{};
    f >> p.t;
    for (int a = 0; a < kClavZR; a++) f >> p.q[a];
    for (double& v : p.torso) f >> v;
    for (double& v : p.root) f >> v;
    out.push_back(p);
  }
  return out;
}

// Bends an authored key as little as it can so that the named body parts all rest on the floor and
// the rest clear it by kClear: Gauss-Newton over the joints, a turn of the chest and the floor
// height, with finite-difference derivatives.
// Parts in `pin` also keep their place on the floor (pinXY, per site), the body moving over them.
void fitKey(Pose& p, unsigned touch, unsigned pin = 0, const double (*pinXY)[2] = nullptr) {
  constexpr int nv = kActCount + 6;  // joints, chest turn, floor height, where the body is
  constexpr double kClear = 0.01, kKeep = 1.0;
  Zombie& z = zombies[0];
  double x[nv] = {0};
  const Pose authored = p;
  auto residual = [&](const double* v, std::vector<double>& r) {
    double q[kActCount], t[4];
    for (int a = 0; a < kActCount; a++) q[a] = authored.q[a] + v[a];
    mju_copy4(t, authored.torso);
    mju_quatIntegrate(t, v + kActCount, 1);
    placePose(q, t, authored.root[0] + v[kActCount + 4], authored.root[1] + v[kActCount + 5]);
    r.clear();
    const double floor = v[kActCount + 3];
    for (int s = 0; s < kSites; s++) {
      const double h = siteLow(z.site[s]) - floor;
      if (touch >> s & 1) r.push_back(10 * h);
      else r.push_back(h < kClear ? 5 * (h - kClear) : 0);
      for (int i = 0; i < 2; i++) r.push_back(pin >> s & 1 ? 10 * (d->xpos[3 * z.site[s] + i] - pinXY[s][i]) : 0);
    }
    // A foot on the floor stands on its sole, heel and toes down.
    for (int s : {6, 9}) {
      const double* R = d->xmat + 9 * z.site[s];
      r.push_back(touch >> s & 1 ? 3 * R[6] : 0);
      r.push_back(touch >> s & 1 ? 3 * R[7] : 0);
    }
    // Up on hands, knees and feet, the pose balances: the COM sits over the middle of what holds it.
    constexpr unsigned kLimbEnds = 1u << 5 | 1u << 6 | 1u << 8 | 1u << 9 | 1u << 12 | 1u << 15;
    double mid[2] = {0, 0}, n = 0;
    for (int s = 0; s < kSites; s++)
      if (touch >> s & 1) mid[0] += d->xpos[3 * z.site[s]], mid[1] += d->xpos[3 * z.site[s] + 1], n++;
    const bool up = touch && !(touch & ~kLimbEnds);
    for (int i = 0; i < 2; i++) r.push_back(up ? 10 * (d->subtree_com[3 * z.torso + i] - mid[i] / n) : 0);
    for (int a = 0; a < kActCount; a++) r.push_back(kKeep * v[a]);
    for (int i = 0; i < 3; i++) r.push_back(kKeep * v[kActCount + i]);
  };
  std::vector<double> r0, r1;
  auto cost = [&](const double* v) {
    std::vector<double> r;
    residual(v, r);
    double c = 0;
    for (double e : r) c += e * e;
    return c;
  };
  // Levenberg-Marquardt: a step is taken only if it lowers the cost.
  double lambda = 1e-2, c0 = cost(x);
  for (int it = 0; it < 60; it++) {
    residual(x, r0);
    const int nr = (int)r0.size();
    std::vector<double> J(nr * nv);
    for (int k = 0; k < nv; k++) {
      double xp[nv];
      mju_copy(xp, x, nv);
      xp[k] += 1e-5;
      residual(xp, r1);
      for (int i = 0; i < nr; i++) J[i * nv + k] = (r1[i] - r0[i]) / 1e-5;
    }
    double JtJ[nv * nv], g[nv];
    for (int a = 0; a < nv; a++) {
      g[a] = 0;
      for (int i = 0; i < nr; i++) g[a] -= J[i * nv + a] * r0[i];
      for (int b = 0; b < nv; b++) {
        double v = 0;
        for (int i = 0; i < nr; i++) v += J[i * nv + a] * J[i * nv + b];
        JtJ[a * nv + b] = v;
      }
    }
    bool stepped = false;
    for (int tries = 0; tries < 8 && !stepped; tries++) {
      double A[nv * nv], dx[nv], xn[nv];
      mju_copy(A, JtJ, nv * nv);
      for (int a = 0; a < nv; a++) A[a * nv + a] += lambda * (1 + JtJ[a * nv + a]);
      mju_cholFactor(A, nv, 0);
      mju_cholSolve(dx, A, g, nv);
      for (int k = 0; k < nv; k++) xn[k] = x[k] + dx[k];
      for (int a = 0; a < kActCount; a++) {
        const double* rg = m->jnt_range + 2 * z.jnt[a];
        xn[a] = clamp(authored.q[a] + xn[a], rg[0], rg[1]) - authored.q[a];
      }
      const double c1 = cost(xn);
      if (c1 < c0) {
        mju_copy(x, xn, nv);
        c0 = c1;
        lambda = std::fmax(1e-6, lambda / 3);
        stepped = true;
      } else {
        lambda *= 10;
      }
    }
    if (!stepped) break;
  }
  for (int a = 0; a < kActCount; a++) p.q[a] = authored.q[a] + x[a];
  mju_quatIntegrate(p.torso, x + kActCount, 1);
  p.root[0] = authored.root[0] + x[kActCount + 4];
  p.root[1] = authored.root[1] + x[kActCount + 5];
  residual(x, r0);
  double worst = 0;
  for (int s = 0; s < kSites; s++) worst = std::fmax(worst, std::fabs(r0[3 * s]) / 10);
  if (worst > 0.01) {
    std::fprintf(stderr, "key at %.2f s: off by", p.t);
    for (int s = 0; s < kSites; s++)
      if (std::fabs(r0[3 * s]) > 0.1) std::fprintf(stderr, " %s %.3f", kBodyLimbs[s].body, r0[3 * s] / 10);
    std::fprintf(stderr, "\n");
  }
}

// A key file: per line a time (s) and what changes from the line before, as name=value. Joints by
// their actuator names in degrees; chest and head (x,y,z) are the world directions the chest's front
// and the head point in (head is made square to chest); handR and handL (fwd,left,up in m from the
// shoulder, chest frame) place a hand by the arm's IK; touch lists the body parts (kBodyLimbs names,
// comma separated) that rest on the floor, and fitKey bends the key until they do.
std::vector<Pose> readKeys(const std::string& path) {
  std::vector<Pose> out;
  double q[kActCount] = {0}, chest[3] = {1, 0, 0}, head[3] = {0, 0, 1};
  double hand[2][3];
  bool handSet[2] = {false, false};
  unsigned touch = 0;
  Zombie& z = zombies[0];
  std::istringstream in(slurp(path));
  for (std::string line; std::getline(in, line);) {
    if (line.find('#') != std::string::npos) line = line.substr(0, line.find('#'));
    std::istringstream f(line);
    Pose p{};
    if (!(f >> p.t)) continue;
    for (std::string kv; f >> kv;) {
      const std::string k = kv.substr(0, kv.find('='));
      const std::string v = kv.substr(kv.find('=') + 1);
      if (k == "chest") std::sscanf(v.c_str(), "%lf,%lf,%lf", &chest[0], &chest[1], &chest[2]);
      else if (k == "head") std::sscanf(v.c_str(), "%lf,%lf,%lf", &head[0], &head[1], &head[2]);
      else if (k == "touch") {
        touch = 0;
        std::istringstream names(v);
        for (std::string nm; std::getline(names, nm, ',');) {
          int sI = 0;
          while (sI < kSites && nm != kBodyLimbs[sI].body) sI++;
          if (sI == kSites) {
            std::fprintf(stderr, "%s: unknown body %s\n", path.c_str(), nm.c_str());
            std::exit(1);
          }
          touch |= 1u << sI;
        }
      } else if (k == "handR" || k == "handL") {
        const int side = k == "handL";
        std::sscanf(v.c_str(), "%lf,%lf,%lf", &hand[side][0], &hand[side][1], &hand[side][2]);
        handSet[side] = true;
      } else {
        int a = 0;
        while (a < kActCount && k != kActuators[a].name) a++;
        if (a == kActCount) {
          std::fprintf(stderr, "%s: unknown key %s\n", path.c_str(), k.c_str());
          std::exit(1);
        }
        q[a] = std::atof(v.c_str()) * mjPI / 180;
      }
    }
    for (int side = 0; side < 2; side++) {
      if (!handSet[side]) continue;
      double target[3];
      fromShoulder(z, side, hand[side], target);
      for (int k = 0; k < kArmDof; k++) z.armQ[side][k] = q[kArmActs[side][k]];
      for (int it = 0; it < 60; it++) armIK(z, side, target);
      for (int k = 0; k < kArmDof; k++) q[kArmActs[side][k]] = z.armQ[side][k];
      double reach[3], elbow[3];
      armReach(z, side, z.armQ[side], reach, elbow);
      if (mju_dist3(reach, target) > 0.02) std::fprintf(stderr, "%s t %.1f: hand %d misses its target by %.2f m\n", path.c_str(), p.t, side, mju_dist3(reach, target));
    }
    double X[3], Y[3], Zb[3], R[9];
    mju_copy3(X, chest);
    mju_normalize3(X);
    mju_addScl3(Zb, head, X, -mju_dot3(head, X));
    mju_normalize3(Zb);
    mju_cross(Y, Zb, X);
    for (int i = 0; i < 3; i++) R[3 * i] = X[i], R[3 * i + 1] = Y[i], R[3 * i + 2] = Zb[i];
    mju_mat2Quat(p.torso, R);
    mju_copy(p.q, q, kActCount);
    p.touch = touch;
    if (touch) fitKey(p, touch);
    out.push_back(p);
  }
  return out;
}

// Each key of a key file placed on the floor: every body part's height above it, and the hands'
// IK miss.
int keyInfoCmd(const std::string& path) {
  initWorld(1, "/optimize/floor.xml");
  Zombie& z = zombies[0];
  for (const Pose& p : readKeys(root() + "/" + path)) {
    placePose(p.q, p.torso, 0, 0);
    if (std::getenv("DW_Q")) {
      for (int a = 0; a < 15; a++) std::printf(" %s %.0f", kActuators[a].name, p.q[a] * 180 / mjPI);
      std::printf("\n");
    }
    std::printf("%.1f com %.2f |", p.t, d->subtree_com[3 * z.torso + 2]);
    for (int s = 0; s < kSites; s++) std::printf(" %s %.0f", kBodyLimbs[s].body, 100 * siteLow(z.site[s]));
    const double* c = d->subtree_com + 3 * z.torso;
    std::printf("\n     xy: com %+.2f %+.2f", c[0], c[1]);
    for (int s : {6, 9, 5, 8, 12, 15}) std::printf(" %s %+.2f %+.2f", kBodyLimbs[s].body, d->xpos[3 * z.site[s]], d->xpos[3 * z.site[s] + 1]);
    std::printf("\n");
  }
  return 0;
}

// dwopt bake <out.h> <Name>=<poses>[,...]: each pose file's frames played through the game's
// model, at kRefRate, as the reference arrays the core's get-up tracks.
int bakeCmd(const std::string& out, int argc, char** argv) {
  initWorld(1, "/optimize/floor.xml");
  Zombie& z = zombies[0];
  {
    // The mirror must reflect every body exactly, or a mirrored get-up is a different motion.
    double q[kActCount], t[4], mq[kActCount], mt[4], pos[kSites][3];
    Rng rng{7};
    for (int a = 0; a < kActCount; a++) q[a] = 0.4 * (rng.uniform() - 0.5);
    const double axis[3] = {0.3, 0.5, 0.8};
    mju_axisAngle2Quat(t, axis, 0.7);
    placePose(q, t, 0, 0);
    for (int k = 0; k < kSites; k++) mju_copy3(pos[k], d->xpos + 3 * z.site[k]);
    mirrorPose(q, t, mq, mt);
    placePose(mq, mt, 0, 0);
    double worst = 0;
    for (int k = 0; k < kSites; k++) {
      const double* p = d->xpos + 3 * z.site[siteMirror(k)];
      worst = std::fmax(worst, std::fabs(p[0] - pos[k][0]) + std::fabs(p[1] + pos[k][1]) + std::fabs(p[2] - pos[k][2]));
    }
    std::printf("mirror check: worst body %.5f m\n", worst);
    if (worst > 1e-3) return 1;
  }
  std::string h = "// Generated by optimize/dwopt bake from get-up poses (scripts/retarget.mjs, CMU mocap.cs.cmu.edu\n"
                  "// subject 140). Do not edit by hand. Per frame: the joints, the chest's orientation, the COM, and\n"
                  "// each kBodyLimbs body's origin in the clip's own frame, and the bodies resting on the floor.\n"
                  "#pragma once\n\nconstexpr int kRefRate = 15;\nstruct RefFrame {\n  float q[30], torso[4], pelvis[4], com[3], site[16][3];\n  unsigned touch;  // kBodyLimbs bits\n};\n"
                  "struct RefClip {\n  const RefFrame* f;\n  int n;\n};\n";
  std::string table;
  char buf[64];
  for (int i = 0; i < argc; i++) {
    const std::string arg = argv[i];
    const std::string name = arg.substr(0, arg.find('=')), path = arg.substr(arg.find('=') + 1);
    const bool keyed = path.size() > 5 && path.substr(path.size() - 5) == ".keys";
    const std::vector<Pose> poses = keyed ? readKeys(root() + "/" + path) : readPoses(root() + "/" + path);
    const double rate = 15, T = poses.back().t;
    unsigned lastTouch = 0, touch = 0;
    double lastXY[kSites][2] = {}, lastRoot[2] = {0, 0};
    const int n = (int)std::floor(T * rate) + 1;
    h += "\nconstexpr RefFrame kRef" + name + "[" + std::to_string(n) + "] = {\n";
    for (int f = 0; f < n; f++) {
      const double t = f / rate;
      size_t k = 0;
      while (k + 2 < poses.size() && poses[k + 1].t <= t) k++;
      const Pose& A = poses[k];
      const Pose& B = poses[std::min(k + 1, poses.size() - 1)];
      const double u = B.t > A.t ? clamp((t - A.t) / (B.t - A.t), 0, 1) : 0;
      // Keys ease in and out; dense mocap frames interpolate linearly.
      const double w = keyed ? u * u * (3 - 2 * u) : u;
      double q[kActCount], torso[4], x, y;
      for (int a = 0; a < kActCount; a++) q[a] = A.q[a] + w * (B.q[a] - A.q[a]);
      slerp(A.torso, B.torso, w, torso);
      x = A.root[0] + w * (B.root[0] - A.root[0]);
      y = A.root[1] + w * (B.root[1] - A.root[1]);
      // What rests on the floor at both keys stays there, and stays where it was the frame before.
      if (keyed) {
        Pose fit{};
        fit.t = t;
        mju_copy(fit.q, q, kActCount);
        mju_copy4(fit.torso, torso);
        fit.root[0] = x = lastRoot[0];
        fit.root[1] = y = lastRoot[1];
        const unsigned both = u > 0 ? A.touch & B.touch : A.touch;
        fitKey(fit, both, both & lastTouch, lastXY);
        // For the tracker a part leaving holds on until a part arriving has landed.
        touch = both | (u < 0.75 ? A.touch : 0) | (u >= 0.5 ? B.touch : 0);
        mju_copy(q, fit.q, kActCount);
        mju_copy4(torso, fit.torso);
        x = lastRoot[0] = fit.root[0];
        y = lastRoot[1] = fit.root[1];
        lastTouch = both;
      }
      placePose(q, torso, x, y, !keyed);
      for (int sI = 0; sI < kSites; sI++)
        for (int i = 0; i < 2; i++) lastXY[sI][i] = d->xpos[3 * z.site[sI] + i];
      h += "    {{";
      for (int a = 0; a < kActCount; a++) std::snprintf(buf, sizeof(buf), "%s%.4f", a ? ", " : "", d->qpos[z.jq[a]]), h += buf;
      h += "}, {";
      for (int i2 = 0; i2 < 4; i2++) std::snprintf(buf, sizeof(buf), "%s%.5f", i2 ? ", " : "", d->qpos[z.qpos + 3 + i2]), h += buf;
      h += "}, {";
      for (int i2 = 0; i2 < 4; i2++) std::snprintf(buf, sizeof(buf), "%s%.5f", i2 ? ", " : "", d->xquat[4 * z.pelvis + i2]), h += buf;
      h += "}, {";
      const double* c = d->subtree_com + 3 * z.torso;
      for (int i2 = 0; i2 < 3; i2++) std::snprintf(buf, sizeof(buf), "%s%.4f", i2 ? ", " : "", c[i2]), h += buf;
      h += "}, {";
      for (int sI = 0; sI < kSites; sI++) {
        const double* p = d->xpos + 3 * z.site[sI];
        std::snprintf(buf, sizeof(buf), "%s{%.4f, %.4f, %.4f}", sI ? ", " : "", p[0], p[1], p[2]);
        h += buf;
      }
      h += "}, ";
      if (!keyed) {
        touch = 0;
        for (int sI = 0; sI < kSites; sI++)
          if (siteLow(z.site[sI]) < 0.05) touch |= 1u << sI;
      }
      std::snprintf(buf, sizeof(buf), "0x%x},\n", touch);
      h += buf;
    }
    h += "};\n";
    table += "    {kRef" + name + ", " + std::to_string(n) + "},\n";
    std::printf("%s: %d frames, %.2f s\n", name.c_str(), n, T);
  }
  h += "\nconstexpr RefClip kRefClips[] = {\n" + table + "};\n";
  std::ofstream(root() + "/" + out) << h;
  return 0;
}

// ---- Whole-body control lab ----

// One physics step with zombie 0 on the whole-body QP toward `goal`; the rest of the world runs
// the game's own control. Returns the QP's contact count and adds its time to *us.
int wbcStep(const WbcGoal& goal, double* us) {
  mj_step1(m, d);
  senseFeet();
  for (size_t i = 1; i < zombies.size(); i++) control(zombies[i]);
  Zombie& z = zombies[0];
  sense(z);
  Muscle cmd[kActCount];
  restPose(cmd);
  const auto t0 = std::chrono::steady_clock::now();
  const int nc = wbc(z, goal, cmd);
  if (us) *us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  for (int a = 0; a < kActCount; a++) {
    const double scale = z.tone * z.strength[a];
    Muscle mu = cmd[a];
    mu.kp *= scale;
    mu.kd *= scale;
    mu.ff *= scale;
    drive(z.act[a], mu, scale * kActuators[a].maxTorque);
  }
  mj_step2(m, d);
  return nc;
}

void uprightQuat(double yaw, double lean, double q[4]) {
  double qy[4], qp[4];
  const double axis[3] = {0, 1, 0};
  yawQuat(qy, yaw);
  mju_axisAngle2Quat(qp, axis, lean);
  mju_mulQuat(q, qy, qp);
}

// Standing on the QP alone: holds the COM over the feet, then takes a shove.
int wbcStandCmd() {
  initWorld(1);
  dw_set_player(0, 0, 0);
  dw_respawn(0, env("X0", 0.9), 0, mjPI);
  dw_step(400);
  Zombie& z = zombies[0];
  WbcGoal g{};
  double fc[2][3];
  footCenter(z, 0, fc[0]);
  footCenter(z, 1, fc[1]);
  for (int i = 0; i < 2; i++) g.com[i] = 0.5 * (fc[0][i] + fc[1][i]);
  g.com[2] = z.com[2];
  g.comW[0] = g.comW[1] = g.comW[2] = env("W_COM", 10);
  g.comKp = env("KP_COM", 20);
  uprightQuat(z.heading, tune[kPelvisPitch], g.pelvis);
  uprightQuat(z.heading, 0.1, g.torso);
  g.torsoW = env("W_ROT", 3);
  g.pelvisW = env("W_ROT", 3);
  g.rotKp = env("KP_ROT", 40);
  standPose(g.q);
  for (double& w : g.postureW) w = env("W_POST", 0.1);
  g.postureKp = env("KP_POST", 30);
  g.load = g.stance = 1u << 6 | 1u << 9;
  double us = 0;
  int steps = 0;
  for (int i = 0; i < 1600; i++) {
    if (i == 600) {
      const double push[3] = {env("PUSH", 40), 0, 0};
      applyImpulse(z.torso, d->xpos + 3 * z.torso, push);
    }
    const double v0[3] = {z.vel[0], z.vel[1], z.vel[2]};
    const int nc = wbcStep(g, &us);
    steps++;
    if (std::getenv("DW_ACC") && i < 40) {
      const double* c = d->subtree_com + 3 * z.torso;
      std::printf("   actual com acc %.2f %.2f %.2f\n", ((c[0] - z.com[0]) / kDt - v0[0]) / kDt, ((c[1] - z.com[1]) / kDt - v0[1]) / kDt, ((c[2] - z.com[2]) / kDt - v0[2]) / kDt);
    }
    if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 100) == 0) dumpFrame(i * kDt);
    if (i % 100 == 0 && !std::getenv("DW_FRAMES"))
      std::printf("t %.1f com %.3f %.3f %.3f (goal %.3f %.3f %.3f) chest %.2f contacts %d  tau knee %.0f hip %.0f ankle %.0f\n", i * kDt, z.com[0], z.com[1], z.com[2], g.com[0], g.com[1],
                  g.com[2], d->xpos[3 * z.torso + 2], nc, z.wbcTau[kKneeR], z.wbcTau[kHipYR], z.wbcTau[kAnkYR]);
  }
  if (!std::getenv("DW_FRAMES")) std::printf("%.0f us per QP\n", us / steps);
  return 0;
}

// The baked reference as frames for view.py, one every `every` s.
int refFramesCmd(int clip, bool mirror, double every) {
  initWorld(1, "/optimize/floor.xml");
  for (double t = 0; t <= refDuration(clip) + 1e-9; t += every) {
    RefPose ref;
    refSample(clip, mirror, t, ref);
    placePose(ref.q, ref.torso, ref.site[3][0], ref.site[3][1]);
    dumpFrame(t);
  }
  return 0;
}

// Zombie 0 tracks a reference from a start (see keyStart) for `seconds`, printing its progress.
int trackRefCmd(int clip, bool mirror, const std::string& from, int idx, double seconds) {
  initWorld(1, "/optimize/floor.xml");
  keyStart(from, idx);
  Zombie& z = zombies[0];
  z.tone = 1;
  for (int a = 0; a < kActCount; a++) z.strength[a] = keyScale[a] * env("DW_CAP", 1);
  mj_forward(m, d);
  sense(z);
  mju_zero3(z.vel);
  trackBegin(z, clip, mirror, env("DW_T0", 0));
  double us = 0;
  const bool frames = std::getenv("DW_FRAMES");
  int steps = 0;
  for (int i = 0; i < (int)(seconds / kDt); i++) {
    mj_step1(m, d);
    senseFeet();
    sense(z);
    Muscle cmd[kActCount];
    restPose(cmd);
    const auto t0 = std::chrono::steady_clock::now();
    const bool going = trackStep(z, cmd);
    us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    steps++;
    for (int a = 0; a < kActCount; a++) {
      const double scale = z.tone * z.strength[a];
      Muscle mu = cmd[a];
      mu.kp *= scale;
      mu.kd *= scale;
      mu.ff *= scale;
      drive(z.act[a], mu, scale * kActuators[a].maxTorque);
    }
    mj_step2(m, d);
    if (std::getenv("DW_TAU") && i < 3) {
      for (int a = 0; a < kActCount; a++) std::printf("%s qp %.1f act %.1f q %.2f ref %.2f | ", kActuators[a].name, z.wbcTau[a], d->actuator_force[z.act[a]] * m->actuator_gear[6 * z.act[a]], jointPos(z, a), 0.0);
      std::printf("\n");
    }
    if (frames && i % (int)env("DW_FRAMES", 100) == 0) dumpFrame(i * kDt);
    if (!frames && i % 50 == 0) {
      RefPose ref;
      refSample(clip, mirror, z.refT, ref);
      std::printf("t %.2f ref %.2f/%.2f com %.2f (ref %.2f) chest %.2f facing %+.2f stall %.1f\n", i * kDt, z.refT, refDuration(clip), z.com[2], ref.com[2],
                  d->xpos[3 * z.torso + 2], d->xmat[9 * z.torso + 6], z.refStall);
    }
    if (!going) {
      if (!frames) std::printf("gave up at %.2f\n", i * kDt);
      break;
    }
  }
  if (!frames) std::printf("%.0f us per tracked step\n", us / steps);
  return 0;
}

// ---- train/getup: the GPU trainer's model, starts and references, from the game's own code ----

// One zombie on train/arena.xml, compiled and set up exactly as the game does it (de Leva masses,
// affine actuators, floor friction), saved as MJCF that any MuJoCo 4 loads, with a .json of the
// addresses and muscle table. MJCF keeps six digits, so .arrays holds every numeric array of the
// game's model at full precision for the trainer to write over its compile (train/getup/model.py).
// Exits 1 if the MJCF does not recompile here to the same model within that rounding.
int exportModelCmd(const std::string& out) {
  const char* arenaPath = "/train/arena.xml";
  initWorld(1, arenaPath);
  const Zombie& z = zombies[0];
  mjSpec* spec = buildWorld(slurp(root() + arenaPath).c_str(), slurp(root() + "/assets/humanoid.xml").c_str(), 1);
  for (int a = 0; a < kActCount; a++) {
    mjsActuator* act = mjs_asActuator(mjs_findElement(spec, mjOBJ_ACTUATOR, (std::string("z0_") + kActuators[a].name).c_str()));
    act->biastype = mjBIAS_AFFINE;
    act->ctrllimited = mjLIMITED_FALSE;
    act->forcelimited = mjLIMITED_TRUE;
    act->forcerange[0] = -kActuators[a].maxTorque / act->gear[0];
    act->forcerange[1] = kActuators[a].maxTorque / act->gear[0];
  }
  mjModel* saved = mj_compile(spec, nullptr);
  std::vector<char> xml(1 << 20);
  char err[512] = "";
  if (!saved || mj_saveXMLString(spec, xml.data(), (int)xml.size(), err, sizeof(err)) != 0) {
    std::fprintf(stderr, "save failed: %s %s\n", err, mjs_getError(spec));
    return 1;
  }
  mj_deleteModel(saved);
  mj_deleteSpec(spec);
  std::ofstream(out + ".xml") << xml.data();
  mjSpec* back = mj_parseXMLString(xml.data(), nullptr, err, sizeof(err));
  mjModel* m2 = back ? mj_compile(back, nullptr) : nullptr;
  if (!m2) {
    std::fprintf(stderr, "reload failed: %s\n", err);
    return 1;
  }
  // Every numeric array of the reloaded model against the game's, but the muscle fields drive()
  // rewrites each step and acc0, which the compiler derives from them.
  const std::set<std::string> perStep = {"actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_acc0"};
  double worst = 0;
  std::string worstName = "-";
  int mismatched = 0;
  {
    MJMODEL_POINTERS_PREAMBLE(m)
#define X(type, name, nr, nc)                                                                        \
  if (perStep.count(#name)) {                                                                        \
  } else if ((std::is_same<type, mjtNum>::value || std::is_same<type, int>::value) && m->nr == m2->nr) { \
    for (long i = 0; i < (long)m->nr * (nc); i++) {                                                  \
      const double gap = std::fabs((double)m->name[i] - (double)m2->name[i]);                       \
      if (gap > worst) worst = gap, worstName = #name;                                              \
    }                                                                                                \
  } else if (m->nr != m2->nr) {                                                                      \
    mismatched++;                                                                                    \
  }
    MJMODEL_POINTERS
#undef X
  }
  std::printf("recompiled MJCF vs game model: worst gap %.3g in %s, %d arrays of another size\n", worst, worstName.c_str(), mismatched);
  mj_deleteModel(m2);
  mj_deleteSpec(back);
  if (worst > 1e-3 || mismatched) return 1;
  {
    std::ofstream bin(out + ".arrays", std::ios::binary);
    auto put = [&](const char* name, char type, long count, const void* data, size_t size) {
      const uint16_t len = (uint16_t)std::strlen(name);
      const int64_t n = count;
      bin.write((const char*)&len, 2).write(name, len).write(&type, 1).write((const char*)&n, 8).write((const char*)data, count * size);
    };
    MJMODEL_POINTERS_PREAMBLE(m)
#define X(type, name, nr, nc)                                                                                         \
  if (std::is_same<type, mjtNum>::value) put(#name, 'd', (long)m->nr * (nc), m->name, sizeof(type));                  \
  else if (std::is_same<type, int>::value) put(#name, 'i', (long)m->nr * (nc), m->name, sizeof(type));
    MJMODEL_POINTERS
#undef X
  }
  std::ofstream j(out + ".json");
  j.precision(9);
  j << "{\n  \"timestep\": " << m->opt.timestep << ", \"integrator\": " << m->opt.integrator << ",\n";
  j << "  \"qpos\": " << z.qpos << ", \"dof\": " << z.dof << ", \"mass\": " << z.mass << ",\n";
  auto body = [&](const char* name, int id) { j << "\"" << name << "\": " << id; };
  j << "  \"body\": {";
  body("torso", z.torso), j << ", ", body("pelvis", z.pelvis), j << ", ";
  body("foot_right", z.foot[0]), j << ", ", body("foot_left", z.foot[1]), j << ", ";
  body("shin_right", z.shin[0]), j << ", ", body("shin_left", z.shin[1]), j << ", ";
  body("hand_right", z.hand[0]), j << ", ", body("hand_left", z.hand[1]), j << ", ";
  body("head", z.site[1]);
  j << "},\n  \"actuators\": [\n";
  for (int a = 0; a < kActCount; a++) {
    const int act = z.act[a];
    const double* r = m->jnt_range + 2 * z.jnt[a];
    j << "    {\"name\": \"" << kActuators[a].name << "\", \"id\": " << act << ", \"qpos\": " << z.jq[a] << ", \"dof\": " << z.jd[a]
      << ", \"gear\": " << m->actuator_gear[6 * act] << ", \"kp\": " << kActuators[a].kp << ", \"kd\": " << kActuators[a].kd
      << ", \"max_torque\": " << kActuators[a].maxTorque << ", \"range\": [" << r[0] << ", " << r[1] << "]}" << (a + 1 < kActCount ? ",\n" : "\n");
  }
  j << "  ]\n}\n";
  std::printf("%s.xml: nq %d nv %d nu %d ngeom %d nbody %d, zombie mass %.2f kg\n", out.c_str(), (int)m->nq, (int)m->nv, (int)m->nu, (int)m->ngeom,
              (int)m->nbody, z.mass);
  return 0;
}

// Which way it lies: the chest's forward axis up is on the back, down is on the front.
const char* lieTag(const Zombie& z) {
  const double fwdZ = d->xmat[9 * z.torso + 6];
  return fwdZ > 0.5 ? "back" : fwdZ < -0.5 ? "front" : "side";
}

// Light knockdowns (test/getup.mjs lightKnockdown) on seeds first..first+n-1; each time the brain
// decides to get up, the state is a start. Use seeds no test or tuning run uses.
int harvestLightCmd(int first, int n, const std::string& out) {
  initWorld(1);
  std::ofstream f(out, std::ios::app);
  const Zombie& z = zombies[0];
  int got = 0, count[3] = {0, 0, 0};
  for (int seed = first; seed < first + n; seed++) {
    uint32_t a = seed;
    auto rnd = [&] { return mulberry(a) / 4294967296.0; };
    const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
    rnd();
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
    dw_step((int)std::lround(walk / 0.005));
    lightKnock(lightPlan(rnd));
    Brain last = z.brain;
    for (int i = 0; i < (int)(12 / 0.005); i++) {
      dw_step(1);
      if (last == Brain::Fallen && z.brain == Brain::GettingUp) {
        const char* lie = lieTag(z);
        char tag[64];
        std::snprintf(tag, sizeof(tag), "%s-%d-%d", lie, seed, i);
        Start st = capture(z, tag);
        st.tone = z.tone;
        writeStart(f, st);
        got++;
        count[lie[0] == 'b' ? 0 : lie[0] == 's' ? 1 : 2]++;
      }
      last = z.brain;
    }
  }
  std::printf("%d starts (back %d, side %d, front %d) from seeds %d..%d appended to %s\n", got, count[0], count[1], count[2], first, first + n - 1, out.c_str());
  return 0;
}

// Replays one harvestlight seed and, when MuJoCo flags the step unstable, prints the zombie's state
// in the steps leading up to it: which joint the DOF is, its angle against its range, velocity,
// actuator torque, and the brain's state, so an instability can be traced to what drove it.
struct UnstableRow {
  double t;
  int brain, stage, down, ncon, nefc;
  double q, v, act, frc, qacc;
};
std::vector<UnstableRow> unstableRows;
int unstableDof = -1;
void unstableWarning(const char* msg) {
  std::fprintf(stderr, "%s\n", msg);
  const char* at = std::strstr(msg, "DOF ");
  if (at) unstableDof = std::atoi(at + 4);
  if (unstableDof < 0) return;
  const int j = m->dof_jntid[unstableDof];
  std::printf("DOF %d is joint %s, range %.1f..%.1f deg, armature %g, damping %g, stiffness %g\n", unstableDof,
              mj_id2name(m, mjOBJ_JOINT, j), m->jnt_range[2 * j] * 180 / mjPI, m->jnt_range[2 * j + 1] * 180 / mjPI,
              m->dof_armature[unstableDof], m->dof_damping[unstableDof], m->jnt_stiffness[j]);
}

int unstableCmd(int seed, int track) {
  initWorld(1);
  mju_user_warning = unstableWarning;
  const Zombie& z = zombies[0];
  uint32_t a = seed;
  auto rnd = [&] { return mulberry(a) / 4294967296.0; };
  const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
  rnd();
  dw_set_player(0, 0, 0);
  dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
  dw_step((int)std::lround(walk / 0.005));
  lightKnock(lightPlan(rnd));
  for (int i = 0; i < (int)(12 / 0.005) && unstableDof < 0; i++) {
    const double t = z.t;
    const int brain = (int)z.brain, stage = (int)z.stage, down = (int)z.down;
    dw_step(1);
    if (unstableDof >= 0) break;
    const int dof = track;
    int act = -1;
    for (int k = 0; k < kActCount; k++) if (z.jd[k] == dof) act = k;
    unstableRows.push_back({t, brain, stage, down, d->ncon, d->nefc, d->qpos[m->jnt_qposadr[m->dof_jntid[dof]]] * 180 / mjPI, d->qvel[dof],
                            act >= 0 ? d->actuator_force[z.act[act]] * m->actuator_gear[6 * z.act[act]] : 0, d->qfrc_constraint[dof], d->qacc[dof]});
  }
  const size_t from = unstableRows.size() > 60 ? unstableRows.size() - 60 : 0;
  std::printf("t brain stage down ncon nefc q(deg) v(rad/s) actuator(Nm) constraint(Nm) qacc\n");
  for (size_t k = from; k < unstableRows.size(); k++) {
    const UnstableRow& r = unstableRows[k];
    std::printf("%.3f %d %d %d %d %d %.2f %.3f %.2f %.2f %.1f\n", r.t, r.brain, r.stage, r.down, r.ncon, r.nefc, r.q, r.v, r.act, r.frc, r.qacc);
  }
  return 0;
}

// Range of motion: every joint's extremes over the brawl gauntlet, shotgun falls, headshot falls and
// light knockdowns, against an adult's passive range (deg, in the joint's own sign; AAOS norms and
// cervical studies, see the r12 rows in progress.tsv). The neck is also judged as one coupled joint:
// its three hinges are the head's flexion, side bend and turn on the chest (Euler y-x-z), and a
// real neck reaches no more than one of them at its end at once, so the sum of squares of each over
// its own limit must stay within 1 (the ellipsoid), and the head's whole turn on the chest within
// the axial limit.
struct HumanRange {
  int act;
  double lo, hi;
  const char* what;
};
constexpr HumanRange kHumanRanges[] = {
    {kNeckY, -70, 60, "neck extension / flexion"},     {kNeckX, -45, 45, "neck side bend"},
    {kNeckZ, -80, 80, "neck turn"},                    {kAbdY, -85, 35, "trunk flexion / extension"},
    {kAbdX, -40, 40, "trunk side bend"},               {kAbdZ, -45, 45, "trunk turn"},
    {kHipYR, -130, 30, "hip flexion / extension R"},   {kHipYL, -130, 30, "hip flexion / extension L"},
    {kHipXR, -45, 30, "hip abduction / adduction R"},  {kHipXL, -45, 30, "hip abduction / adduction L"},
    {kHipZR, -50, 45, "hip external / internal R"},    {kHipZL, -50, 45, "hip external / internal L"},
    {kKneeR, -155, 5, "knee flexion / hyperext R"},    {kKneeL, -155, 5, "knee flexion / hyperext L"},
    {kAnkYR, -25, 50, "ankle dorsi / plantar R"},      {kAnkYL, -25, 50, "ankle dorsi / plantar L"},
    {kAnkXR, -20, 35, "ankle eversion / inversion R"}, {kAnkXL, -20, 35, "ankle eversion / inversion L"},
    {kElbR, -80, 80, "elbow hyperext / flexion R"},    {kElbL, -80, 80, "elbow hyperext / flexion L"},
    {kSh3R, -90, 70, "shoulder twist R"},              {kSh3L, -90, 70, "shoulder twist L"},
};
constexpr double kNeckFlex = 60, kNeckExt = 70, kNeckSide = 45, kNeckTurn = 80;

struct Rom {
  double lo[kActCount], hi[kActCount];
  double neckNorm = 0, neckTotal = 0;
  std::string neckAt;
  double past[kActCount] = {0};  // s spent more than 2 deg past the model's own range
  int overCases[kActCount] = {0};  // cases in which it went more than 5 deg past an adult's range
  double worstPast[kActCount] = {0};
  std::string worstAt[kActCount];
  Rom() {
    for (int a = 0; a < kActCount; a++) lo[a] = 1e9, hi[a] = -1e9;
  }
};
Rom rom;
std::string romLabel, romFlagged;
bool romOver[kActCount];

double neckNorm(const Zombie& z) {
  const double f = jointPos(z, kNeckY) * 180 / mjPI, x = jointPos(z, kNeckX) * 180 / mjPI, t = jointPos(z, kNeckZ) * 180 / mjPI;
  const double uf = f / (f > 0 ? kNeckFlex : kNeckExt), ux = x / kNeckSide, ut = t / kNeckTurn;
  return std::sqrt(uf * uf + ux * ux + ut * ut);
}
double headOnChest(const Zombie& z) {
  const int head = m->jnt_bodyid[z.jnt[kNeckY]];
  double inv[4], rel[4];
  mju_negQuat(inv, d->xquat + 4 * z.torso);
  mju_mulQuat(rel, inv, d->xquat + 4 * head);
  return 2 * std::acos(std::fmin(1, std::fabs(rel[0]))) * 180 / mjPI;
}
void romStep(int n) {
  const Zombie& z = zombies[0];
  for (int i = 0; i < n; i++) {
    dw_step(1);
    if (romLabel != romFlagged) romFlagged = romLabel, std::fill(romOver, romOver + kActCount, false);
    for (const HumanRange& h : kHumanRanges) {
      const double q = jointPos(z, h.act) * 180 / mjPI;
      if (!romOver[h.act] && (q < h.lo - 5 || q > h.hi + 5)) {
        romOver[h.act] = true;
        rom.overCases[h.act]++;
        if (std::getenv("DW_ROM_EVENTS")) std::printf("  %s: %s %.0f deg, t %.3f brain %d down %d v %.1f\n", romLabel.c_str(), h.what, q, z.t, (int)z.brain, (int)z.down, d->qvel[z.jd[h.act]]);
      }
    }
    for (int a = 0; a < kActCount; a++) {
      const double q = jointPos(z, a) * 180 / mjPI;
      rom.lo[a] = std::fmin(rom.lo[a], q);
      rom.hi[a] = std::fmax(rom.hi[a], q);
      const int j = z.jnt[a];
      const double out = std::fmax(m->jnt_range[2 * j] * 180 / mjPI - q, q - m->jnt_range[2 * j + 1] * 180 / mjPI);
      if (out > 2) rom.past[a] += 0.005;
      if (out > rom.worstPast[a]) {
        rom.worstPast[a] = out;
        char at[200];
        std::snprintf(at, sizeof(at), "%s t %.3f brain %d down %d v %.1f", romLabel.c_str(), z.t, (int)z.brain, (int)z.down, d->qvel[z.jd[a]]);
        rom.worstAt[a] = at;
      }
    }
    const double nn = neckNorm(z), tot = headOnChest(z);
    if (nn > rom.neckNorm) rom.neckNorm = nn;
    if (tot > rom.neckTotal) {
      rom.neckTotal = tot;
      char at[160];
      std::snprintf(at, sizeof(at), "%s, brain %d, flex %.0f side %.0f turn %.0f", romLabel.c_str(), (int)z.brain, jointPos(z, kNeckY) * 180 / mjPI,
                    jointPos(z, kNeckX) * 180 / mjPI, jointPos(z, kNeckZ) * 180 / mjPI);
      rom.neckAt = at;
    }
  }
}
void romRun(double sec) { romStep((int)std::lround(sec / 0.005)); }

int romCmd(int seeds) {
  initWorld(1);
  const Zombie& z = zombies[0];
  auto groupDone = [&](const char* name) {
    std::printf("%-22s head on chest up to %5.1f deg, neck ellipsoid %.2f  (%s)\n", name, rom.neckTotal, rom.neckNorm, rom.neckAt.c_str());
  };
  Rom all;
  auto merge = [&] {
    for (int a = 0; a < kActCount; a++) {
      all.lo[a] = std::fmin(all.lo[a], rom.lo[a]), all.hi[a] = std::fmax(all.hi[a], rom.hi[a]);
      all.past[a] += rom.past[a];
      all.overCases[a] += rom.overCases[a];
      if (rom.worstPast[a] > all.worstPast[a]) all.worstPast[a] = rom.worstPast[a], all.worstAt[a] = rom.worstAt[a];
    }
    if (rom.neckTotal > all.neckTotal) all.neckTotal = rom.neckTotal, all.neckAt = rom.neckAt;
    all.neckNorm = std::fmax(all.neckNorm, rom.neckNorm);
    rom = Rom();
  };
  for (int seed = 1; seed <= 10 * seeds; seed++) {
    romLabel = "gauntlet " + std::to_string(seed);
    uint32_t st = seed;
    auto rnd = [&] { return mulberry(st) / 4294967296.0; };
    const double a = rnd() * 2 * mjPI, r = 3 + rnd() * 5;
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(a), r * std::sin(a), std::atan2(-r * std::sin(a), -r * std::cos(a)));
    romRun(0.5 + rnd());
    const int nev = 1 + (int)(rnd() * 4);
    for (int e = 0; e < nev; e++) {
      const double zx = d->xpos[3 * z.torso], zy = d->xpos[3 * z.torso + 1];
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
      romRun(rnd() * 2.5);
    }
    romRun(9);
  }
  groupDone("brawl gauntlet");
  merge();
  for (int seed = 1; seed <= seeds; seed++) {
    for (int blasts = 1; blasts <= 3; blasts += 2) {
      romLabel = "shotgun x" + std::to_string(blasts) + " seed " + std::to_string(seed);
      uint32_t a = seed;
      auto rnd = [&] { return mulberry(a) / 4294967296.0; };
      const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
      const char* body = (const char*[]){"z0_torso", "z0_waist_lower", "z0_torso"}[(int)(rnd() * 3)];
      dw_set_player(0, 0, 0);
      dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
      romRun(walk);
      for (int k = 0; k < blasts; k++) {
        shootAt(body, kShotgun);
        romRun(0.4);
      }
      romRun(12);
    }
  }
  groupDone("shotgun falls");
  merge();
  for (int seed = 1; seed <= seeds; seed++) {
    romLabel = "headshot seed " + std::to_string(seed);
    uint32_t a = seed;
    auto rnd = [&] { return mulberry(a) / 4294967296.0; };
    const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
    romRun(walk);
    if (seed % 2) shootAt("z0_torso", kShotgun), romRun(0.3);
    shootAt("z0_head", 2.88);
    romRun(4);
  }
  groupDone("headshot falls");
  merge();
  for (int seed = 100000; seed < 100000 + seeds; seed++) {
    romLabel = "light " + std::to_string(seed);
    uint32_t a = seed;
    auto rnd = [&] { return mulberry(a) / 4294967296.0; };
    const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
    rnd();
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
    romRun(walk);
    lightKnock(lightPlan(rnd));
    romRun(10);
  }
  groupDone("light knockdowns");
  merge();
  std::printf("\n%-32s %16s %16s %16s %9s\n", "joint", "model range", "reached", "adult range", "cases >5");
  int over = 0;
  for (const HumanRange& h : kHumanRanges) {
    const int j = zombies[0].jnt[h.act];
    const double lo = all.lo[h.act], hi = all.hi[h.act];
    const bool bad = lo < h.lo - 2 || hi > h.hi + 2;
    over += bad;
    std::printf("%-32s %7.0f .. %4.0f %7.0f .. %4.0f %7.0f .. %4.0f %4s %4d  past own range %.2f s, worst %.0f deg (%s)\n", h.what, m->jnt_range[2 * j] * 180 / mjPI,
                m->jnt_range[2 * j + 1] * 180 / mjPI, lo, hi, h.lo, h.hi, bad ? "OVER" : "", all.overCases[h.act], all.past[h.act], all.worstPast[h.act],
                all.worstAt[h.act].c_str());
  }
  const bool neckBad = all.neckTotal > kNeckTurn + 2 || all.neckNorm > 1.05;
  std::printf("%-32s %16s %10.0f deg %13.0f deg %s  (%s)\n", "head on chest, whole turn", "", all.neckTotal, kNeckTurn, all.neckTotal > kNeckTurn + 2 ? "OVER" : "", all.neckAt.c_str());
  std::printf("%-32s %16s %14.2f %16.2f %s\n", "neck ellipsoid", "", all.neckNorm, 1.0, all.neckNorm > 1.05 ? "OVER" : "");
  std::printf("%d joints past an adult's range%s; warnings %d\n", over, neckBad ? ", neck coupled limit exceeded" : "", dw_warnings());
  return 0;
}

// test/reflexes.mjs' bleed-out from a start y0 m to the side: a shotgun blast to the chest, then
// how far the head turns on the neck in any one second of the agony after its first.
int agonyCmd(double y0) {
  initWorld(1);
  const Zombie& z = zombies[0];
  dw_respawn(0, 3, y0, mjPI);
  dw_step(300);
  const double* a = d->xpos + 3 * z.torso;
  const double* b = d->xpos + 3 * dw_body_id("z0_waist_lower");
  dw_shoot(0, 0, kEye, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 - kEye, kShotgun);
  std::vector<double> turn;
  for (int i = 0; i < 320 * 200 && z.brain != Brain::Dead; i++) {
    dw_step(1);
    if (z.brain == Brain::Fallen && z.down == Down::Agonal) turn.push_back(jointPos(z, kNeckZ) * 180 / mjPI);
  }
  double spread = 0;
  for (size_t k = 200; k + 200 <= turn.size(); k += 200)
    spread = std::fmax(spread, *std::max_element(turn.begin() + k, turn.begin() + k + 200) - *std::min_element(turn.begin() + k, turn.begin() + k + 200));
  std::printf("agony %.0f s, neck turn spread in any second after the first %.1f deg\n", turn.size() * 0.005, spread);
  return 0;
}

// test/reflexes.mjs' badly hurt on the floor, over seeds first..first+n-1 (the test runs 1..8):
// how many rolled onto a side, lifted the chest >= 6 cm while straining, stood, or dragged >= 20 cm.
int floorCmd(int first, int n) {
  initWorld(1);
  const Zombie& z = zombies[0];
  int sides = 0, rises = 0, stands = 0, drags = 0;
  double dragged = 0, dragTime = 0;
  for (int seed = first; seed < first + n; seed++) {
    uint32_t a = seed;
    auto rnd = [&] { return mulberry(a) / 4294967296.0; };
    const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
    const char* body = (const char*[]){"z0_torso", "z0_waist_lower", "z0_torso"}[(int)(rnd() * 3)];
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
    dw_step((int)std::lround(walk / 0.005));
    shootAt(body, kShotgun);
    bool side = false, stood = false;
    double rise = 0, floor = 1, dragFrom = -1, closed = 0;
    Down last = Down::kCount;
    auto toPlayer = [&] { return std::hypot(d->xpos[3 * z.torso], d->xpos[3 * z.torso + 1]); };
    for (int i = 0; i < 60 * 200; i++) {
      dw_step(1);
      const Down now = z.brain == Brain::Fallen ? z.down : Down::kCount;
      const double chest = d->xpos[3 * z.torso + 2];
      stood |= z.brain == Brain::Walk && chest > 1.0;
      if (now != last) {
        if (last == Down::Drag && dragFrom >= 0) closed += dragFrom - toPlayer();
        dragFrom = now == Down::Drag ? toPlayer() : -1;
        if (now == Down::Strain) floor = chest;
        last = now;
      }
      if (now == Down::Strain) rise = std::fmax(rise, chest - floor);
      if (now == Down::Drag) dragTime += 0.005;
      if (now == Down::Side && std::fabs(facing(z)) < 0.35) side = true;
    }
    if (last == Down::Drag && dragFrom >= 0) closed += dragFrom - toPlayer();
    sides += side, rises += rise >= 0.06, stands += stood, drags += closed >= 0.2;
    dragged += closed;
  }
  std::printf("floor seeds %d..%d: on a side %d, chest lifted >= 6 cm %d, stood %d, dragged >= 20 cm %d of %d, %.1f cm/s over %.0f s dragging\n", first, first + n - 1, sides, rises,
              stands, drags, n, 100 * dragged / std::fmax(1e-9, dragTime), dragTime);
  return 0;
}

// Blood a body drains after death, over seeds 1..n: shot (pistol or shotgun, chest or belly), killed
// by a round to the head 3 s later, then left 5 min. Prints ml drained in the first minute and in
// all, and how many of its wounds open below the heart.
int drainCmd(int n) {
  initWorld(1);
  const Zombie& z = zombies[0];
  for (int seed = 1; seed <= n; seed++) {
    uint32_t a = seed;
    auto rnd = [&] { return mulberry(a) / 4294967296.0; };
    const double ang = rnd() * 2 * mjPI, r = 3 + rnd() * 3, walk = 1 + rnd();
    const char* body = rnd() < 0.5 ? "z0_torso" : "z0_waist_lower";
    const double impulse = seed % 2 ? kShotgun : 2.88;
    dw_set_player(0, 0, 0);
    dw_respawn(0, r * std::cos(ang), r * std::sin(ang), ang + mjPI);
    dw_step((int)std::lround(walk / 0.005));
    shootAt(body, impulse);
    dw_step(600);
    shootAt("z0_head", 2.88);
    const double atDeath = z.bled;
    double minute = 0;
    for (int i = 0; i < 300 * 200; i++) {
      dw_step(1);
      if (i == 60 * 200) minute = z.bled - atDeath;
    }
    int open = 0, low = 0;
    for (const Wound& w : z.wounds) open += w.body >= 0, low += w.body >= 0 && woundDepth(z, w) > 0;
    std::printf("seed %2d %-7s %-11s brain %d: lost %4.0f ml alive, drained %3.0f ml in 1 min, %3.0f ml in 5 min; %d of %d wounds open below the heart\n", seed,
                impulse > 3 ? "shotgun" : "pistol", body + 3, (int)z.brain, atDeath, minute, z.bled - atDeath, low, open);
  }
  return 0;
}

// Reference poses for the trainer's motion prior, one line each: source, mirrored, time, then qpos
// of the zombie placed on the floor. The baked clips (core/getup.h) at their own rate and the CMU
// subject 140 get-ups (optimize/data) at half theirs, each also mirrored.
int refDumpCmd(const std::string& out) {
  initWorld(1, "/optimize/floor.xml");
  const Zombie& z = zombies[0];
  std::ofstream f(out);
  f.precision(6);
  auto emit = [&](const std::string& src, int mirror, double t) {
    f << src << ' ' << mirror << ' ' << t;
    for (int i = 0; i < kNq; i++) f << ' ' << d->qpos[z.qpos + i];
    f << '\n';
  };
  int lines = 0;
  for (int c = 0; c < kRefClipCount; c++)
    for (int mirror = 0; mirror < 2; mirror++)
      for (int k = 0; k < kRefClips[c].n; k++) {
        RefPose ref;
        refSample(c, mirror, k / (double)kRefRate, ref);
        placePose(ref.q, ref.torso, 0, 0);
        emit("clip" + std::to_string(c), mirror, k / (double)kRefRate), lines++;
      }
  for (const char* trial : {"140_01", "140_08"}) {
    const std::vector<Pose> poses = readPoses(root() + "/optimize/data/getup-" + trial + ".tsv");
    for (size_t k = 0; k < poses.size(); k += 2)
      for (int mirror = 0; mirror < 2; mirror++) {
        double q[kActCount], t[4];
        if (mirror) mirrorPose(poses[k].q, poses[k].torso, q, t);
        else mju_copy(q, poses[k].q, kActCount), mju_copy4(t, poses[k].torso);
        placePose(q, t, 0, 0);
        emit(std::string("cmu") + trial, mirror, poses[k].t), lines++;
      }
  }
  std::printf("%d reference poses to %s\n", lines, out.c_str());
  return 0;
}

// ---- The learned get-up (core/getup_policy.h) on the exact model ----

// Puts start st into zombie 0 with its tone and strength, the network's memory cleared.
void policyStart(const Start& st) {
  Zombie& z = zombies[0];
  loadStart(d, st);
  mju_copy(z.strength, st.strength, kActCount);
  z.tone = st.tone;
  for (float& a : z.getupAct) a = 0;
}

// One physics step with the policy, not the brain, driving zombie 0: what GetupEnv.step does.
void policyPhysics(int i) {
  Zombie& z = zombies[0];
  if (i % kGetupEvery == 0) {
    float obs[kGetupObs];
    getupObserve(z, obs);
    getupForward(obs, z.getupAct);
  }
  mj_step1(m, d);
  senseFeet();
  getupDrive(z);
  mj_step2(m, d);
}

// Observation and command at each of `steps` policy steps from start idx, for train/getup/parity.py.
int policyObsCmd(const std::string& startsPath, int idx, int steps) {
  initWorld(1, "/train/arena.xml");
  policyStart(readStarts(startsPath)[idx]);
  const Zombie& z = zombies[0];
  for (int k = 0; k < steps; k++) {
    float obs[kGetupObs];
    getupObserve(z, obs);
    std::printf("obs");
    for (float v : obs) std::printf(" %.7g", v);
    for (int i = 0; i < kGetupEvery; i++) policyPhysics(k * kGetupEvery + i);
    std::printf("\nact");
    for (float v : z.getupAct) std::printf(" %.7g", v);
    std::printf("\nstand %d\n", (int)getupStands(z));
  }
  return 0;
}

// The policy from starts first..first+n-1 on the game's own physics: stood (hand-off held 0.2 s
// within 5 s, as in training) and when, per start and per way it lay.
int policyEvalCmd(const std::string& startsPath, int first, int n) {
  initWorld(1, "/train/arena.xml");
  const std::vector<Start> starts = readStarts(startsPath);
  const Zombie& z = zombies[0];
  std::map<std::string, std::pair<int, int>> byLie;
  double timeSum = 0;
  int stood = 0, ran = 0;
  for (int s = first; s < first + n && s < (int)starts.size(); s++) {
    policyStart(starts[s]);
    int hold = 0;
    double at = -1, peak = 0;
    for (int i = 0; i < (int)std::lround(5.0 / 0.005) && at < 0; i++) {
      policyPhysics(i);
      peak = std::fmax(peak, d->subtree_com[3 * z.torso + 2]);
      if (std::getenv("DW_FRAMES") && i % (int)env("DW_FRAMES", 100) == 0) dumpFrame(i * 0.005);
      if ((i + 1) % kGetupEvery) continue;
      hold = getupStands(z) ? hold + 1 : 0;
      if (hold >= 8) at = (i + 1) * 0.005;
    }
    const std::string lie = starts[s].tag.substr(0, starts[s].tag.find('-'));
    byLie[lie].second++;
    byLie[lie].first += at > 0;
    stood += at > 0;
    timeSum += at > 0 ? at : 0;
    ran++;
    if (!std::getenv("DW_FRAMES")) std::printf("start %d %s: %s, peak COM %.2f m\n", s, starts[s].tag.c_str(), at > 0 ? (std::to_string(at) + " s").c_str() : "did not stand", peak);
  }
  std::printf("stood %d/%d", stood, ran);
  for (const auto& [lie, c] : byLie) std::printf(", %s %d/%d", lie.c_str(), c.first, c.second);
  std::printf("; mean time to stand %.2f s\n", stood ? timeSum / stood : 0.0);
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
  if (cmd == "drain") return drainCmd(argc > 2 ? std::atoi(argv[2]) : 12);
  if (cmd == "floor" && argc > 3) return floorCmd(std::atoi(argv[2]), std::atoi(argv[3]));
  if (cmd == "agony") return agonyCmd(argc > 2 ? std::atof(argv[2]) : 0.3);
  if (cmd == "rom") return romCmd(argc > 2 ? std::atoi(argv[2]) : 20);
  if (cmd == "unstable" && argc > 3) return unstableCmd(std::atoi(argv[2]), std::atoi(argv[3]));
  if (cmd == "exportmodel" && argc > 2) return exportModelCmd(argv[2]);
  if (cmd == "harvestlight" && argc > 4) return harvestLightCmd(std::atoi(argv[2]), std::atoi(argv[3]), argv[4]);
  if (cmd == "refdump" && argc > 2) return refDumpCmd(argv[2]);
  if (cmd == "policyobs" && argc > 4) return policyObsCmd(argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
  if (cmd == "policyeval" && argc > 4) return policyEvalCmd(argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
  if (cmd == "bench") return bench();
  if (cmd == "wbcstand") return wbcStandCmd();
  if (cmd == "keyinfo" && argc > 2) return keyInfoCmd(argv[2]);
  if (cmd == "refframes" && argc > 4) return refFramesCmd(std::atoi(argv[2]), std::atoi(argv[3]), std::atof(argv[4]));
  if (cmd == "trackref" && argc > 5) return trackRefCmd(std::atoi(argv[2]), std::atoi(argv[3]), argv[4], std::atoi(argv[5]), argc > 6 ? std::atof(argv[6]) : 8);
  if (cmd == "bake" && argc > 3) return bakeCmd(argv[2], argc - 3, argv + 3);
  if (cmd == "diag") return diagCmd();

  if (cmd == "ffcem" && argc > 5) return ffcemCmd(argv[2], argv[3], argv[4], argv[5]);
  if (cmd == "ffplay" && argc > 3) return ffplayCmd(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 0);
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
