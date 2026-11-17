// Offline get-up optimizer. The game core is compiled into this translation unit, so the optimizer
// plans on the exact model, muscles and damage rules the game runs.
#include "../core/deadweight.cc"

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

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

void initWorld(int n) {
  const std::string arena = slurp(root() + "/assets/arena.xml"), body = slurp(root() + "/assets/humanoid.xml");
  if (dw_init(arena.c_str(), body.c_str(), n) < 0) {
    std::fprintf(stderr, "dw_init: %s\n", dw_error());
    std::exit(1);
  }
  dw_set_player(0, 0, 0);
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
constexpr int kNq = 7 + kActCount, kNv = kZombieNv;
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
  if (cmd == "harvest" && argc > 4) return harvest(std::atoi(argv[2]), std::atoi(argv[3]), argv[4]);
  std::fprintf(stderr, "usage: dwopt parity|bench\n");
  return 2;
}
