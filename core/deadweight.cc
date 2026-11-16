// Dead Weight game core: MuJoCo world, active-ragdoll zombie controller, flat C ABI for JS.
#include <emscripten/emscripten.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr double kGravity = 9.81;
constexpr double kStandHeight = 1.27;
constexpr double kFallHeight = 0.85;
constexpr double kFallTilt = 45.0 * mjPI / 180.0;
constexpr double kUprightTilt = 20.0 * mjPI / 180.0;
constexpr double kWalkSpeed = 0.75;
constexpr double kStepHz = 1.1;
constexpr double kLean = 0.12;
constexpr double kFlinchTau = 0.18;
constexpr double kStaggerDecay = 0.7;
constexpr double kSettleTime = 1.5;
constexpr double kSettleSpeed = 0.3;
constexpr double kGetUpRamp = 1.5;
constexpr double kGetUpTimeout = 4.5;

enum Limb : int { kHead, kTorso, kLegR, kLegL, kArmR, kArmL, kLimbCount };

// Order matches the humanoid's <actuator> block; gains are in ctrl units (ctrl = torque / gear).
enum Act : int {
  kAbdZ, kAbdY, kAbdX,
  kHipXR, kHipZR, kHipYR, kKneeR, kAnkYR, kAnkXR,
  kHipXL, kHipZL, kHipYL, kKneeL, kAnkYL, kAnkXL,
  kSh1R, kSh2R, kElbR, kSh1L, kSh2L, kElbL,
  kActCount
};

// maxTorque is an adult male's peak joint torque in N*m, rounded from isometric dynamometry
// (e.g. Anderson et al. 2007, J Biomech 40:3105); the motors can never exceed it.
struct ActuatorSpec {
  const char* name;
  Limb limb;
  double kp, kd;
  double maxTorque;
};

constexpr ActuatorSpec kActuators[kActCount] = {
    {"abdomen_z", kTorso, 4, 0.3, 60},         {"abdomen_y", kTorso, 6, 0.4, 200},
    {"abdomen_x", kTorso, 6, 0.4, 150},        {"hip_x_right", kLegR, 6, 0.4, 150},
    {"hip_z_right", kLegR, 4, 0.3, 60},        {"hip_y_right", kLegR, 5, 0.3, 220},
    {"knee_right", kLegR, 6, 0.3, 200},        {"ankle_y_right", kLegR, 8, 0.3, 150},
    {"ankle_x_right", kLegR, 6, 0.3, 40},      {"hip_x_left", kLegL, 6, 0.4, 150},
    {"hip_z_left", kLegL, 4, 0.3, 60},         {"hip_y_left", kLegL, 5, 0.3, 220},
    {"knee_left", kLegL, 6, 0.3, 200},         {"ankle_y_left", kLegL, 8, 0.3, 150},
    {"ankle_x_left", kLegL, 6, 0.3, 40},       {"shoulder1_right", kArmR, 3, 0.15, 70},
    {"shoulder2_right", kArmR, 3, 0.15, 70},   {"elbow_right", kArmR, 3, 0.15, 60},
    {"shoulder1_left", kArmL, 3, 0.15, 70},    {"shoulder2_left", kArmL, 3, 0.15, 70},
    {"elbow_left", kArmL, 3, 0.15, 60},
};

constexpr double kBodyMass = 75.0;

// massFraction is the segment's share of total body mass for an adult male (de Leva 1996,
// J Biomech 29:1223); trunk thirds map to torso, waist_lower and pelvis.
struct BodyLimb {
  const char* body;
  Limb limb;
  double massFraction;
};

constexpr BodyLimb kBodyLimbs[] = {
    {"torso", kTorso, 0.1596},          {"head", kHead, 0.0694},
    {"waist_lower", kTorso, 0.1633},    {"pelvis", kTorso, 0.1117},
    {"thigh_right", kLegR, 0.1416},     {"shin_right", kLegR, 0.0433},
    {"foot_right", kLegR, 0.0137},      {"thigh_left", kLegL, 0.1416},
    {"shin_left", kLegL, 0.0433},       {"foot_left", kLegL, 0.0137},
    {"upper_arm_right", kArmR, 0.0271}, {"lower_arm_right", kArmR, 0.0162},
    {"hand_right", kArmR, 0.0061},      {"upper_arm_left", kArmL, 0.0271},
    {"lower_arm_left", kArmL, 0.0162},  {"hand_left", kArmL, 0.0061},
};

// strengthMult permanently scales every actuator in the limb per hit. stagger is added per N*s of
// impulse; a zombie goes down when its decaying stagger reaches 1, so it reels from single shots
// and falls from a burst. flinch briefly drops the hit limb's motors so the impulse visibly throws it.
struct LimbDamage {
  double strengthMult;
  double stagger;
  double flinch;
  bool lethal;
};

constexpr LimbDamage kLimbDamage[kLimbCount] = {
    {0.0, 0.0, 1.0, true},       // head
    {0.85, 0.022, 0.9, false},   // torso
    {0.3, 0.02, 1.0, false},     // right leg
    {0.3, 0.02, 1.0, false},     // left leg
    {0.5, 0.008, 1.0, false},    // right arm
    {0.5, 0.008, 1.0, false},    // left arm
};

enum class Brain : int { Walk, Fallen, GettingUp, Dead };

// Fixed per-zombie export block, read by JS as Float32Array slices.
enum StateField : int {
  kSfBrain, kSfTime, kSfX, kSfY, kSfHeight, kSfSpeed, kSfTiltDeg, kSfBalance,
  kSfLimbStrength,
  kSfFalls = kSfLimbStrength + kLimbCount, kSfGetUps,
  kSfStride = 16
};
static_assert(kSfGetUps < kSfStride, "state block overflow");

struct Zombie {
  int torso, pelvis;
  int qpos, dof;
  int jq[kActCount], jd[kActCount], act[kActCount];
  double strength[kActCount];
  double flinch[kLimbCount];
  double stagger;
  double mass;
  Brain brain;
  double t;
  double phase;
  double balance;
  int falls, getups;
};

constexpr int kZombieNv = 6 + kActCount;

mjModel* m = nullptr;
mjData* d = nullptr;
std::vector<Zombie> zombies;
std::vector<int> bodyZombie, bodyLimb;
std::vector<float> geomInfo, pose, zombieState;
int playerBody = -1;
double player[3] = {0, 0, 0};
char error[1024] = "";

constexpr int kGeomInfoStride = 10;
constexpr int kPoseStride = 7;

double clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

double limbStrength(const Zombie& z, Limb limb) {
  if (limb == kHead) return z.brain == Brain::Dead ? 0 : 1;
  double sum = 0;
  int n = 0;
  for (int a = 0; a < kActCount; a++) {
    if (kActuators[a].limb == limb) {
      sum += z.strength[a];
      n++;
    }
  }
  return sum / n;
}

void enter(Zombie& z, Brain b) {
  if (b == Brain::Fallen && z.brain != Brain::Fallen) z.falls++;
  if (b == Brain::Walk && z.brain == Brain::GettingUp) z.getups++;
  z.brain = b;
  z.t = 0;
}

void yawQuat(double q[4], double yaw) {
  q[0] = std::cos(yaw / 2);
  q[1] = 0;
  q[2] = 0;
  q[3] = std::sin(yaw / 2);
}

void standPose(double q[kActCount]) {
  for (int a = 0; a < kActCount; a++) q[a] = 0;
  for (int s = 0; s < 2; s++) {
    int o = s * (kHipXL - kHipXR);
    q[kHipYR + o] = -0.15;
    q[kKneeR + o] = -0.25;
    q[kAnkYR + o] = q[kKneeR + o] - q[kHipYR + o];
  }
}

void gaitPose(const Zombie& z, double q[kActCount]) {
  standPose(q);
  for (int s = 0; s < 2; s++) {
    int o = s * (kHipXL - kHipXR);
    double legStrength = limbStrength(z, s == 0 ? kLegR : kLegL);
    double amp = 0.35 + 0.65 * legStrength;
    double ph = z.phase + s * mjPI;
    q[kHipYR + o] = -0.1 + 0.45 * amp * std::sin(ph);
    q[kKneeR + o] = -0.15 - 0.9 * amp * std::fmax(0, -std::cos(ph));
    q[kAnkYR + o] = clamp(q[kKneeR + o] - q[kHipYR + o], -0.8, 0.8);
  }
}

// Arms reaching forward at shoulder height with a slight elbow bend (solved offline from the
// humanoid's shoulder axes; the left side's mirrored axes take the same angles).
void zombieArms(double q[kActCount]) {
  q[kSh1R] = q[kSh1L] = -0.05;
  q[kSh2R] = q[kSh2L] = 0.79;
  q[kElbR] = q[kElbL] = -1.4;
}

// tau = gear * scale * clamp(kp*(target - q) - kd*qdot, -1, 1), written as an affine actuator bias
// so implicitfast integrates the damping term. Explicit kd in ctrl chattered bang-bang at dt = 5 ms.
void setServo(int act, const ActuatorSpec& s, double scale, double target) {
  double gear = m->actuator_gear[6 * act];
  m->actuator_gainprm[mjNGAIN * act] = scale * s.kp;
  m->actuator_biasprm[mjNBIAS * act + 1] = -scale * s.kp / gear;
  m->actuator_biasprm[mjNBIAS * act + 2] = -scale * s.kd / gear;
  m->actuator_forcerange[2 * act] = -scale * s.maxTorque / gear;
  m->actuator_forcerange[2 * act + 1] = scale * s.maxTorque / gear;
  d->ctrl[act] = target;
}

// PD torque turning a body toward upright at the given heading and forward lean; scale is in kg.
void uprightTorque(int body, double yaw, double lean, double scale, double torque[3]) {
  double qYaw[4], qPitch[4], qDes[4], qInv[4], qErr[4], err[3];
  const double pitchAxis[3] = {0, 1, 0};
  yawQuat(qYaw, yaw);
  mju_axisAngle2Quat(qPitch, pitchAxis, lean);
  mju_mulQuat(qDes, qYaw, qPitch);
  mju_negQuat(qInv, d->xquat + 4 * body);
  mju_mulQuat(qErr, qDes, qInv);
  if (qErr[0] < 0) mju_scl(qErr, qErr, -1, 4);
  mju_quat2Vel(err, qErr, 1);
  err[2] *= 0.4;
  const double* omega = d->cvel + 6 * body;
  for (int i = 0; i < 3; i++) torque[i] = scale * clamp(12 * err[i] - 2 * omega[i], -15, 15);
}

void control(Zombie& z) {
  const double dt = m->opt.timestep;
  const double* R = d->xmat + 9 * z.torso;
  const double* p = d->xpos + 3 * z.torso;
  const double* v = d->qvel + z.dof;
  const double tilt = std::acos(clamp(R[8], -1, 1));
  const double speed = std::hypot(v[0], v[1]);
  const double legs = std::fmin(limbStrength(z, kLegR), limbStrength(z, kLegL));
  z.t += dt;
  for (double& f : z.flinch) f *= std::exp(-dt / kFlinchTau);
  z.stagger = std::fmax(0, z.stagger - kStaggerDecay * dt);
  const double reel = std::fmin(1, z.stagger);

  switch (z.brain) {
    case Brain::Walk:
      if (tilt > kFallTilt || p[2] < kFallHeight) enter(z, Brain::Fallen);
      break;
    case Brain::Fallen:
      if (z.t > kSettleTime && speed < kSettleSpeed) enter(z, Brain::GettingUp);
      break;
    case Brain::GettingUp:
      if (z.t > kGetUpRamp && tilt < kUprightTilt && p[2] > kStandHeight - 0.15) {
        enter(z, Brain::Walk);
      } else if (z.t > kGetUpTimeout) {
        enter(z, Brain::Fallen);
      }
      break;
    case Brain::Dead:
      break;
  }

  double target[kActCount];
  double gain = 1;
  switch (z.brain) {
    case Brain::Walk:
      z.phase = std::fmod(z.phase + 2 * mjPI * kStepHz * (0.5 + 0.5 * legs) * dt, 2 * mjPI);
      z.balance = 1 - 0.7 * reel;
      gaitPose(z, target);
      break;
    case Brain::Fallen:
      z.balance = 0;
      gain = 0.15;
      standPose(target);
      break;
    case Brain::GettingUp:
      z.balance = std::fmin(1, z.t / kGetUpRamp);
      gain = 0.3 + 0.7 * z.balance;
      standPose(target);
      break;
    case Brain::Dead:
      z.balance = 0;
      gain = 0;
      standPose(target);
      break;
  }
  zombieArms(target);

  for (int a = 0; a < kActCount; a++) {
    double limp = 1 - 0.85 * z.flinch[kActuators[a].limb];
    setServo(z.act[a], kActuators[a], gain * z.strength[a] * limp, target[a]);
  }

  // Hand-of-god assist: external wrenches on torso and pelvis stand in for the balance and foot
  // placement the procedural gait does not model. Scaled by balance, so a fallen zombie is a ragdoll.
  double* xfTorso = d->xfrc_applied + 6 * z.torso;
  double* xfPelvis = d->xfrc_applied + 6 * z.pelvis;
  mju_zero(xfTorso, 6);
  mju_zero(xfPelvis, 6);
  if (z.balance <= 0) return;

  const double mg = z.mass * kGravity;
  double dx = player[0] - p[0], dy = player[1] - p[1];
  double dist = std::hypot(dx, dy);
  double vDes[2] = {0, 0};
  if (z.brain == Brain::Walk && dist > 0.9) {
    double s = kWalkSpeed * (0.35 + 0.65 * legs) * (1 - reel);
    vDes[0] = s * dx / dist;
    vDes[1] = s * dy / dist;
  }
  double f[3] = {z.mass * 4 * (vDes[0] - v[0]), z.mass * 4 * (vDes[1] - v[1]), 0};
  double fn = std::hypot(f[0], f[1]), fmax = 0.35 * mg;
  if (fn > fmax) mju_scl3(f, f, fmax / fn);
  const bool rising = z.brain == Brain::GettingUp;
  double lift = z.mass * (40 * (kStandHeight - p[2]) - 8 * v[2]) + (rising ? 0.9 : 0.3) * mg;
  f[2] = clamp(lift, 0, (rising ? 1.3 : 0.5) * mg);
  for (int i = 0; i < 3; i++) xfTorso[i] = xfPelvis[i] = 0.5 * z.balance * f[i];

  double yaw = std::atan2(dy, dx);
  uprightTorque(z.torso, yaw, kLean, z.balance * 0.6 * z.mass, xfTorso + 3);
  uprightTorque(z.pelvis, yaw, 0, z.balance * 0.4 * z.mass, xfPelvis + 3);
}

void writeOutputs() {
  for (int g = 0; g < m->ngeom; g++) {
    float* o = pose.data() + kPoseStride * g;
    double q[4];
    mju_mat2Quat(q, d->geom_xmat + 9 * g);
    for (int i = 0; i < 3; i++) o[i] = (float)d->geom_xpos[3 * g + i];
    for (int i = 0; i < 4; i++) o[3 + i] = (float)q[i];
  }
  for (size_t i = 0; i < zombies.size(); i++) {
    const Zombie& z = zombies[i];
    float* o = zombieState.data() + kSfStride * i;
    const double* p = d->xpos + 3 * z.torso;
    const double* v = d->qvel + z.dof;
    o[kSfBrain] = (float)z.brain;
    o[kSfTime] = (float)z.t;
    o[kSfX] = (float)p[0];
    o[kSfY] = (float)p[1];
    o[kSfHeight] = (float)p[2];
    o[kSfSpeed] = (float)std::hypot(v[0], v[1]);
    o[kSfTiltDeg] = (float)(std::acos(clamp(d->xmat[9 * z.torso + 8], -1, 1)) * 180 / mjPI);
    o[kSfBalance] = (float)z.balance;
    for (int l = 0; l < kLimbCount; l++) o[kSfLimbStrength + l] = (float)limbStrength(z, (Limb)l);
    o[kSfFalls] = (float)z.falls;
    o[kSfGetUps] = (float)z.getups;
  }
}

// Velocity change from an impulse at a world point on a body: dqvel = M^-1 J^T impulse.
void applyImpulse(int body, const double point[3], const double impulse[3]) {
  mj_forward(m, d);
  mj_markStack(d);
  mjtNum* jacp = mj_stackAllocNum(d, 3 * m->nv);
  mjtNum* qfrc = mj_stackAllocNum(d, m->nv);
  mjtNum* dq = mj_stackAllocNum(d, m->nv);
  mj_jac(m, d, jacp, nullptr, point, body);
  mju_mulMatTVec(qfrc, jacp, impulse, 3, m->nv);
  mj_solveM(m, d, dq, qfrc, 1);
  mju_addTo(d->qvel, dq, m->nv);
  mj_freeStack(d);
}

enum HitFlag : int { kHitZombie = 1, kHitKilled = 2, kHitKnockdown = 4 };

int hit(int zi, Limb limb, double impulseMag) {
  Zombie& z = zombies[zi];
  if (z.brain == Brain::Dead) return kHitZombie;
  const LimbDamage& dmg = kLimbDamage[limb];
  z.flinch[limb] = std::fmax(z.flinch[limb], dmg.flinch);
  if (dmg.lethal) {
    for (double& s : z.strength) s = 0;
    enter(z, Brain::Dead);
    return kHitZombie | kHitKilled;
  }
  for (int a = 0; a < kActCount; a++) {
    if (kActuators[a].limb == limb) z.strength[a] *= dmg.strengthMult;
  }
  z.stagger += impulseMag * dmg.stagger;
  if (z.stagger >= 1 && z.brain == Brain::Walk) {
    enter(z, Brain::Fallen);
    return kHitZombie | kHitKnockdown;
  }
  return kHitZombie;
}

// Last shot, read by JS after dw_shoot: point[3], normal[3], body, zombie, limb, HitFlag bits.
float lastHit[10];

void placeZombie(Zombie& z, double x, double y, double yaw) {
  double* q = d->qpos + z.qpos;
  q[0] = x;
  q[1] = y;
  q[2] = kStandHeight + 0.02;
  yawQuat(q + 3, yaw);
  for (int a = 0; a < kActCount; a++) d->qpos[z.jq[a]] = m->qpos0[z.jq[a]];
  mju_zero(d->qvel + z.dof, kZombieNv);
  mju_zero(d->xfrc_applied + 6 * z.torso, 6);
  mju_zero(d->xfrc_applied + 6 * z.pelvis, 6);
  for (double& s : z.strength) s = 1;
  for (double& f : z.flinch) f = 0;
  z.stagger = 0;
  z.brain = Brain::Walk;
  z.t = 0;
  z.phase = 0;
  z.balance = 1;
  z.falls = 0;
  z.getups = 0;
}

int resolve(const char* prefix, const char* name, mjtObj type) {
  char full[128];
  std::snprintf(full, sizeof(full), "%s%s", prefix, name);
  return mj_name2id(m, type, full);
}

// Rescales each segment's geom density so segment masses follow kBodyLimbs; geometry and the
// shape of each inertia tensor are unchanged.
bool scaleToHumanMass(mjSpec* body) {
  mjModel* ref = mj_compile(body, nullptr);
  if (!ref) {
    std::snprintf(error, sizeof(error), "humanoid compile failed: %s", mjs_getError(body));
    return false;
  }
  for (mjsElement* el = mjs_firstElement(body, mjOBJ_GEOM); el; el = mjs_nextElement(body, el)) {
    mjsGeom* geom = mjs_asGeom(el);
    mjsBody* parent = mjs_getParent(el);
    const std::string& name = *static_cast<std::string*>(mjs_getName(parent->element));
    for (const BodyLimb& bl : kBodyLimbs) {
      if (name != bl.body) continue;
      int b = mj_name2id(ref, mjOBJ_BODY, bl.body);
      geom->density *= bl.massFraction * kBodyMass / ref->body_mass[b];
    }
  }
  mj_deleteModel(ref);
  return true;
}

void destroy() {
  if (d) mj_deleteData(d);
  if (m) mj_deleteModel(m);
  d = nullptr;
  m = nullptr;
  zombies.clear();
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* dw_error() { return error; }

// Returns ngeom, or -1 with dw_error() set.
EMSCRIPTEN_KEEPALIVE int dw_init(const char* arenaXml, const char* zombieXml, int nzombies) {
  destroy();
  error[0] = 0;
  mjSpec* world = mj_parseXMLString(arenaXml, nullptr, error, sizeof(error));
  if (!world) return -1;
  mjSpec* body = mj_parseXMLString(zombieXml, nullptr, error, sizeof(error));
  if (!body) {
    mj_deleteSpec(world);
    return -1;
  }
  mjsMaterial* skin = mjs_asMaterial(mjs_findElement(body, mjOBJ_MATERIAL, "body"));
  if (skin) {
    const float rgba[4] = {0.42f, 0.5f, 0.38f, 1};
    std::memcpy(skin->rgba, rgba, sizeof(rgba));
  }
  while (mjsElement* key = mjs_firstElement(body, mjOBJ_KEY)) mjs_delete(body, key);
  if (!scaleToHumanMass(body)) {
    mj_deleteSpec(world);
    mj_deleteSpec(body);
    return -1;
  }

  mjs_setDeepCopy(world, 1);
  mjsBody* worldBody = mjs_findBody(world, "world");
  mjsBody* torso = mjs_findBody(body, "torso");
  for (int i = 0; i < nzombies; i++) {
    double r = 6 + 1.5 * (i / 10), a = 2 * mjPI * (i % 10) / 10 + 0.3 * (i / 10);
    mjsFrame* frame = mjs_addFrame(worldBody, nullptr);
    frame->pos[0] = r * std::cos(a);
    frame->pos[1] = r * std::sin(a);
    yawQuat(frame->quat, a + mjPI);
    char prefix[16];
    std::snprintf(prefix, sizeof(prefix), "z%d_", i);
    if (!mjs_attach(frame->element, torso->element, prefix, "")) {
      std::snprintf(error, sizeof(error), "attach failed: %s", mjs_getError(world));
      mj_deleteSpec(world);
      mj_deleteSpec(body);
      return -1;
    }
  }
  world->memory = (16 + 4 * (mjtSize)nzombies) << 20;
  m = mj_compile(world, nullptr);
  if (!m) std::snprintf(error, sizeof(error), "compile failed: %s", mjs_getError(world));
  mj_deleteSpec(world);
  mj_deleteSpec(body);
  if (!m) return -1;
  d = mj_makeData(m);

  playerBody = mj_name2id(m, mjOBJ_BODY, "player");
  bodyZombie.assign(m->nbody, -1);
  bodyLimb.assign(m->nbody, -1);
  zombies.assign(nzombies, Zombie{});
  for (int i = 0; i < nzombies; i++) {
    Zombie& z = zombies[i];
    char prefix[16];
    std::snprintf(prefix, sizeof(prefix), "z%d_", i);
    z.torso = resolve(prefix, "torso", mjOBJ_BODY);
    z.pelvis = resolve(prefix, "pelvis", mjOBJ_BODY);
    z.qpos = m->jnt_qposadr[m->body_jntadr[z.torso]];
    z.dof = m->jnt_dofadr[m->body_jntadr[z.torso]];
    z.mass = m->body_subtreemass[z.torso];
    for (int a = 0; a < kActCount; a++) {
      z.act[a] = resolve(prefix, kActuators[a].name, mjOBJ_ACTUATOR);
      int j = m->actuator_trnid[2 * z.act[a]];
      z.jq[a] = m->jnt_qposadr[j];
      z.jd[a] = m->jnt_dofadr[j];
      z.strength[a] = 1;
      m->actuator_biastype[z.act[a]] = mjBIAS_AFFINE;
      m->actuator_ctrllimited[z.act[a]] = 0;
      m->actuator_forcelimited[z.act[a]] = 1;
    }
    for (const BodyLimb& bl : kBodyLimbs) {
      int b = resolve(prefix, bl.body, mjOBJ_BODY);
      bodyZombie[b] = i;
      bodyLimb[b] = bl.limb;
    }
    z.brain = Brain::Walk;
    z.balance = 1;
  }
  mj_forward(m, d);

  geomInfo.assign(kGeomInfoStride * m->ngeom, 0);
  for (int g = 0; g < m->ngeom; g++) {
    float* o = geomInfo.data() + kGeomInfoStride * g;
    const float* rgba = m->geom_matid[g] >= 0 ? m->mat_rgba + 4 * m->geom_matid[g] : m->geom_rgba + 4 * g;
    o[0] = (float)m->geom_type[g];
    for (int i = 0; i < 3; i++) o[1 + i] = (float)m->geom_size[3 * g + i];
    for (int i = 0; i < 4; i++) o[4 + i] = rgba[i];
    o[8] = (float)m->geom_bodyid[g];
    o[9] = (float)m->geom_group[g];
  }
  pose.assign(kPoseStride * m->ngeom, 0);
  zombieState.assign(kSfStride * nzombies, 0);
  writeOutputs();
  return m->ngeom;
}

EMSCRIPTEN_KEEPALIVE void dw_set_player(double x, double y, double yaw) {
  player[0] = x;
  player[1] = y;
  player[2] = yaw;
  int mocap = m->body_mocapid[playerBody];
  d->mocap_pos[3 * mocap] = x;
  d->mocap_pos[3 * mocap + 1] = y;
  yawQuat(d->mocap_quat + 4 * mocap, yaw);
}

EMSCRIPTEN_KEEPALIVE void dw_step(int n) {
  for (int i = 0; i < n; i++) {
    for (Zombie& z : zombies) control(z);
    mj_step(m, d);
  }
  writeOutputs();
}

// Hitscan; returns the hit body id or -1. Walls and crates stop the ray.
EMSCRIPTEN_KEEPALIVE int dw_shoot(double ox, double oy, double oz, double dx, double dy, double dz,
                                  double impulse) {
  double origin[3] = {ox, oy, oz}, dir[3] = {dx, dy, dz}, normal[3] = {0, 0, 1};
  mju_normalize3(dir);
  int geom = -1;
  double dist = mj_ray(m, d, origin, dir, nullptr, 1, playerBody, &geom, normal);
  std::fill(lastHit, lastHit + 10, -1.0f);
  if (geom < 0) return -1;
  int b = m->geom_bodyid[geom];
  double point[3];
  mju_addScl3(point, origin, dir, dist);
  for (int i = 0; i < 3; i++) {
    lastHit[i] = (float)point[i];
    lastHit[3 + i] = (float)normal[i];
  }
  lastHit[6] = (float)b;
  lastHit[9] = 0;
  if (m->body_weldid[b] == 0) return b;
  double j[3];
  mju_scl3(j, dir, impulse);
  applyImpulse(b, point, j);
  if (bodyZombie[b] >= 0) {
    lastHit[7] = (float)bodyZombie[b];
    lastHit[8] = (float)bodyLimb[b];
    lastHit[9] = (float)hit(bodyZombie[b], (Limb)bodyLimb[b], impulse);
  }
  writeOutputs();
  return b;
}

// Horizontal push on the nearest living zombie torso within range and in front of the player.
// Returns the zombie index or -1.
EMSCRIPTEN_KEEPALIVE int dw_shove(double impulse, double range) {
  double fx = std::cos(player[2]), fy = std::sin(player[2]);
  int best = -1;
  double bestDist = range;
  for (size_t i = 0; i < zombies.size(); i++) {
    if (zombies[i].brain == Brain::Dead) continue;
    const double* p = d->xpos + 3 * zombies[i].torso;
    double dx = p[0] - player[0], dy = p[1] - player[1];
    double dist = std::hypot(dx, dy);
    if (dist < bestDist && dx * fx + dy * fy > 0.5 * dist) {
      best = (int)i;
      bestDist = dist;
    }
  }
  if (best < 0) return -1;
  const Zombie& z = zombies[best];
  double j[3] = {impulse * fx, impulse * fy, 0.15 * impulse};
  applyImpulse(z.torso, d->xipos + 3 * z.torso, j);
  hit(best, kTorso, impulse);
  if (zombies[best].brain == Brain::Walk) enter(zombies[best], Brain::Fallen);
  writeOutputs();
  return best;
}

EMSCRIPTEN_KEEPALIVE void dw_respawn(int zi, double x, double y, double yaw) {
  placeZombie(zombies[zi], x, y, yaw);
  mj_forward(m, d);
  writeOutputs();
}

// Largest external force or torque on any zombie body this step; nonzero means a hidden hand.
EMSCRIPTEN_KEEPALIVE double dw_zombie_external_wrench() {
  double worst = 0;
  for (int b = 0; b < m->nbody; b++) {
    if (bodyZombie[b] < 0) continue;
    for (int i = 0; i < 6; i++) worst = std::fmax(worst, std::fabs(d->xfrc_applied[6 * b + i]));
  }
  return worst;
}

EMSCRIPTEN_KEEPALIVE double dw_zombie_mass(int zi) { return zombies[zi].mass; }

EMSCRIPTEN_KEEPALIVE const float* dw_last_hit() { return lastHit; }
EMSCRIPTEN_KEEPALIVE int dw_ngeom() { return m->ngeom; }
EMSCRIPTEN_KEEPALIVE int dw_nzombie() { return (int)zombies.size(); }
EMSCRIPTEN_KEEPALIVE int dw_geom_info_stride() { return kGeomInfoStride; }
EMSCRIPTEN_KEEPALIVE int dw_pose_stride() { return kPoseStride; }
EMSCRIPTEN_KEEPALIVE int dw_state_stride() { return kSfStride; }
EMSCRIPTEN_KEEPALIVE const float* dw_geom_info() { return geomInfo.data(); }
EMSCRIPTEN_KEEPALIVE const float* dw_pose() { return pose.data(); }
EMSCRIPTEN_KEEPALIVE const float* dw_zombie_state() { return zombieState.data(); }
EMSCRIPTEN_KEEPALIVE const double* dw_xpos() { return d->xpos; }
EMSCRIPTEN_KEEPALIVE int dw_body_id(const char* name) { return mj_name2id(m, mjOBJ_BODY, name); }
EMSCRIPTEN_KEEPALIVE double dw_time() { return d->time; }

EMSCRIPTEN_KEEPALIVE int dw_warnings() {
  int n = 0;
  for (int i = 0; i < mjNWARNING; i++) n += d->warning[i].number;
  return n;
}

EMSCRIPTEN_KEEPALIVE int dw_nonfinite() {
  for (int i = 0; i < m->nq; i++) if (!std::isfinite(d->qpos[i])) return 1;
  for (int i = 0; i < m->nv; i++) if (!std::isfinite(d->qvel[i])) return 1;
  return 0;
}

}  // extern "C"
