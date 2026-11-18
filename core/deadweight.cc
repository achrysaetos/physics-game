// Dead Weight game core: MuJoCo world, active-ragdoll zombie controller, flat C ABI for JS.
#include <emscripten/emscripten.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "clips.h"
#include "getup.h"

namespace {

constexpr double kStandHeight = 1.27;
constexpr double kFallHeight = 0.8;
constexpr double kFallTilt = 55.0 * mjPI / 180.0;
constexpr double kStaggerDecay = 0.7;
constexpr double kSettleTime = 1.0;
constexpr double kSettleSpeed = 0.3;

enum Limb : int { kHead, kTorso, kLegR, kLegL, kArmR, kArmL, kLimbCount };

// The humanoid's <actuator> block, then the neck and shoulder girdle the core adds at load. Right
// leg first, the left leg is the same block shifted by kLegStride.
enum Act : int {
  kAbdZ, kAbdY, kAbdX,
  kHipXR, kHipZR, kHipYR, kKneeR, kAnkYR, kAnkXR,
  kHipXL, kHipZL, kHipYL, kKneeL, kAnkYL, kAnkXL,
  kSh1R, kSh2R, kElbR, kSh1L, kSh2L, kElbL,
  kClavZR, kClavXR, kClavZL, kClavXL, kSh3R, kSh3L,
  kNeckY, kNeckX, kNeckZ,
  kActCount
};
constexpr int kLegStride = kHipXL - kHipXR;
// Each arm's joints from the sternum out: clavicle protraction and elevation, the shoulder's two
// hinges and its twist about the upper arm, the elbow.
constexpr int kArmDof = 6;
constexpr int kArmActs[2][kArmDof] = {{kClavZR, kClavXR, kSh1R, kSh2R, kSh3R, kElbR}, {kClavZL, kClavXL, kSh1L, kSh2L, kSh3L, kElbL}};

// maxTorque is an adult male's peak joint torque in N*m, rounded from isometric dynamometry
// (e.g. Anderson et al. 2007, J Biomech 40:3105); the motors can never exceed it.
// kp (N*m/rad) and kd (N*m*s/rad) are the default muscle stiffness and damping.
struct ActuatorSpec {
  const char* name;
  Limb limb;
  double kp, kd;
  double maxTorque;
};

constexpr ActuatorSpec kActuators[kActCount] = {
    {"abdomen_z", kTorso, 150, 10, 60},        {"abdomen_y", kTorso, 500, 40, 200},
    {"abdomen_x", kTorso, 400, 30, 150},       {"hip_x_right", kLegR, 400, 30, 150},
    {"hip_z_right", kLegR, 150, 10, 60},       {"hip_y_right", kLegR, 500, 40, 220},
    {"knee_right", kLegR, 450, 30, 200},       {"ankle_y_right", kLegR, 200, 15, 150},
    {"ankle_x_right", kLegR, 100, 8, 40},      {"hip_x_left", kLegL, 400, 30, 150},
    {"hip_z_left", kLegL, 150, 10, 60},        {"hip_y_left", kLegL, 500, 40, 220},
    {"knee_left", kLegL, 450, 30, 200},        {"ankle_y_left", kLegL, 200, 15, 150},
    {"ankle_x_left", kLegL, 100, 8, 40},       {"shoulder1_right", kArmR, 60, 4, 70},
    {"shoulder2_right", kArmR, 60, 4, 70},     {"elbow_right", kArmR, 40, 3, 60},
    {"shoulder1_left", kArmL, 60, 4, 70},      {"shoulder2_left", kArmL, 60, 4, 70},
    {"elbow_left", kArmL, 40, 3, 60},
    {"clavicle_z_right", kArmR, 80, 5, 40},    {"clavicle_x_right", kArmR, 80, 5, 40},
    {"clavicle_z_left", kArmL, 80, 5, 40},     {"clavicle_x_left", kArmL, 80, 5, 40},
    {"shoulder3_right", kArmR, 40, 3, 45},     {"shoulder3_left", kArmL, 40, 3, 45},
    {"neck_y", kHead, 40, 2, 30},              {"neck_x", kHead, 30, 2, 25},
    {"neck_z", kHead, 15, 1, 15},
};

constexpr double kBodyMass = 75.0;

// massFraction is the segment's share of total body mass for an adult male (de Leva 1996,
// J Biomech 29:1223); trunk thirds map to torso, waist_lower and pelvis.
// bleed is the blood a wound there loses in ml/s at normal blood pressure per kRoundImpulse of
// impulse, and clot the time constant in s over which it stops on its own (0: it does not; chest
// and belly wounds bleed inside, where nothing presses them shut). Chosen so an untreated shotgun
// blast to the chest kills in about three minutes, a 9mm round to it in about a quarter of an
// hour, and a round through a limb clots before it costs a fifth of the blood.
// friction is its sliding friction on the floor: clothes on concrete about 0.45, bare skin about
// 0.8, palms and shoe soles about 1. MuJoCo takes the larger of the two surfaces' values, so the
// floor is set to kFloorFriction, the lowest of them.
struct BodyLimb {
  const char* body;
  Limb limb;
  double massFraction;
  double bleed, clot;
  double friction;
};

constexpr BodyLimb kBodyLimbs[] = {
    {"torso", kTorso, 0.1596, 4.0, 0, 0.45},            {"head", kHead, 0.0694, 2.0, 0, 0.8},
    {"waist_lower", kTorso, 0.1633, 3.0, 0, 0.45},      {"pelvis", kTorso, 0.1117, 2.5, 0, 0.45},
    {"thigh_right", kLegR, 0.1416, 1.5, 300, 0.45},     {"shin_right", kLegR, 0.0433, 0.6, 180, 0.7},
    {"foot_right", kLegR, 0.0137, 0.3, 120, 1.0},      {"thigh_left", kLegL, 0.1416, 1.5, 300, 0.45},
    {"shin_left", kLegL, 0.0433, 0.6, 180, 0.7},       {"foot_left", kLegL, 0.0137, 0.3, 120, 1.0},
    {"upper_arm_right", kArmR, 0.0271, 1.0, 240, 0.45}, {"lower_arm_right", kArmR, 0.0162, 0.5, 180, 0.8},
    {"hand_right", kArmR, 0.0061, 0.3, 120, 1.0},      {"upper_arm_left", kArmL, 0.0271, 1.0, 240, 0.45},
    {"lower_arm_left", kArmL, 0.0162, 0.5, 180, 0.8},  {"hand_left", kArmL, 0.0061, 0.3, 120, 1.0},
};

constexpr int kSites = sizeof(kBodyLimbs) / sizeof(kBodyLimbs[0]);

// Blood volume of a 75 kg man, about 70 ml/kg. Thresholds on the share lost follow the ATLS
// hemorrhage classes: past 15% the muscles start to fail, past 30% the mind clouds, by 40% it is
// unconscious, and at half it dies. A wound bleeds in proportion to the blood left, as the
// pressure falls with the volume.
constexpr double kFloorFriction = 0.45;

constexpr double kBloodVolume = 5000;
constexpr double kWeakensAt = 0.15, kFadesAt = 0.30, kAgonalAt = 0.375, kOutAt = 0.40, kDiesAt = 0.5;
// A hand pressed on a wound slows its bleeding by this share.
constexpr double kPressure = 0.4;

// strengthMult permanently scales every actuator in the limb per kRoundImpulse of impulse, so nine
// pellets cost what one blast of the same total does. stagger is added per N*s of impulse; when the decaying stagger reaches 1 the zombie's muscles give out and it collapses.
// pain is added to the wound per N*s; the reflexes read it.
constexpr double kRoundImpulse = 0.008 * 360;  // a 9mm round, N*s
struct LimbDamage {
  double strengthMult;
  double stagger;
  double pain;
  bool lethal;
};

constexpr LimbDamage kLimbDamage[kLimbCount] = {
    {0.0, 0.0, 0.0, true},       // head
    {0.85, 0.12, 0.35, false},   // torso
    {0.6, 0.06, 0.3, false},     // right leg
    {0.6, 0.06, 0.3, false},     // left leg
    {0.5, 0.03, 0.25, false},    // right arm
    {0.5, 0.03, 0.25, false},    // left arm
};

// Pain fades over tens of seconds; the startle and a buckling knee are over in a fraction of one.
constexpr double kPainTau = 8.0, kStartleTau = 0.2, kBuckleTau = 0.25;
// A hand stays on a wound while it hurts more than kHurts, and leaves for it kReachDelay after the
// hit, once the startle has passed (simple reaction time).
constexpr double kHurts = 0.25, kReachDelay = 0.12;
constexpr double kHandRadius = 0.04;
constexpr double kStumbleTime = 0.7;
constexpr int kMaxWounds = 6;

// A wound stays where it was made on the body, so a hand can follow it as the body moves.
struct Wound {
  int body;                     // -1: free slot
  double local[3], normal[3];   // hit point and outward normal in the body's frame
  double pain, age;
  double bleed;                 // ml/s at full blood pressure, before it clots
  bool through;                 // the round left the body again, at exit
  double exit[3];               // where it left, in the body's frame
};

// What each arm is doing; the reflexes pick one per step, later reflexes in the table win.
enum class Arm : int { Reach, Guard, Clutch, Brace, Limp };

enum class Brain : int { Walk, Fallen, GettingUp, Dead };
enum class Stage : int { Kneel, Track };
// What it is doing while it lies on the floor (Brain::Fallen); see kDownSpecs.
enum class Down : int { Writhe, Curl, Rest, Strain, Side, Reach, Grab, Drag, Agonal, kCount };
constexpr int kDownCount = (int)Down::kCount;

// Balance and gait gains. Lengths in m, angles in rad.
enum Tune : int {
  kStepTime,      // nominal swing duration, s; the walk clip is time-scaled to it
  kStepOffset,    // foot lands this far behind the capture point, so the body keeps going
  kStepWidth,     // foot lands this far outside the capture point
  kSagCv,         // extra step length per m/s above the target speed
  kLatCv,         // extra step width per m/s of sideways COM velocity
  kStanceKnee,
  kPelvisPitch,   // pelvis forward lean held by the loaded hip(s)
  kHunch,         // abdomen flexion
  kTrunkKp,       // N*m/rad of pelvis orientation error, delivered by the loaded hip(s)
  kTrunkKd,
  kSpeed,         // target walking speed, m/s
  kSwingStiff,    // swing leg PD stiffness relative to the table
  kStanceStiff,   // loaded leg PD stiffness relative to the table
  kSpeedGain,     // virtual COM force per kg per m/s of speed error while stepping
  kStandKp,       // virtual COM force per kg per m of offset from the feet while standing
  kStandKd,
  kComHeight,
  kHeightKp,
  kCaptureMargin, // capture point distance from the feet's midpoint that triggers a step
  kArmStiff,      // arm PD stiffness on all fours relative to the table
  kCurlHunch,     // abdomen flexion at full trunk pain
  kCurlLean,      // extra pelvis lean at full trunk pain
  kStumbleSpeed,  // m/s backing away from a trunk shot, at its start
  kSpareGive,     // share of a spared stance leg's muscle force held back
  kSpareKnee,     // extra knee bend on a spared leg
  kSpareDrag,     // share of the swing clearance lost on a spared leg
  kSpareCatch,    // m further ahead the good foot lands while a spared leg is loaded
  kSpareDamage,   // how much a leg is spared per unit of strength it has lost
  kStartleNod,    // rad the neck ducks the head on a startle
  kStumbleSpin,   // rad the chest turns per m a trunk round lands off the spine
  kSpareSlow,     // share of walking speed given up per unit of strength a leg has lost
  kRiseRate,      // m/s the COM goal climbs at
  kDrain,         // muscle force lost per unit of pain ever taken
  kRollPeriod,    // s per attempt at rolling over
  kRollHipY,      // far hip flexion bringing the knee up
  kRollHipY2,     // far hip flexion as the knee drops across
  kRollHipX,      // far hip ab/adduction as the knee drops across
  kRollHipZ,      // far hip rotation as the knee drops across
  kRollKnee,      // far knee flexion
  kTuckHip,       // hip flexion drawing the knees in under the hips, face down
  kPressFwd,      // m the hands stay ahead of the shoulders, arms straight
  kPressWide,     // m the hands go out from the shoulders, arms straight
  kKneelTime,     // s to go down onto the hurt knee
  kKneelCom,      // COM height kneeling
  kKneelRearHip,  // hurt hip angle kneeling
  kKneelRearKnee, // hurt knee flexion kneeling
  kKneelLeadStiff, // good leg's share of its table stiffness while it lowers
  kKneelBack,     // m behind the good foot that the COM goes down over
  kKneelKp,       // virtual COM spring per kg kneeling
  kKneelTrunk,    // pelvis orientation gain kneeling, relative to the walk's
  kKneelLean,     // pelvis forward lean kneeling, rad
  kKneelLeadHip,  // good hip and knee flexion once knelt
  kKneelHoldMix,  // share of the way from the hurt knee to the good foot the COM sits knelt
  kBearOver,      // m from the feet the COM must be to let go of the floor
  kBearRise,      // s the walk's COM goal takes to climb to standing
  kKneelHold,     // s it stays down on the knee before it rises
  kDragPeriod,    // s per army-crawl cycle (both arms)
  kDragReach,     // share of a cycle an arm spends reaching forward
  kDragAhead,     // m ahead of the shoulder the elbow plants
  kDragBehind,    // m behind the shoulder the elbow is dragged to
  kDragHand,      // m the hand lies ahead of the elbow
  kDragPull,      // pull on a planted forearm, share of body weight
  kDragPress,     // press of a planted forearm into the floor, share of body weight
  kDragShove,     // backward shove of a pushing knee, share of body weight
  kDragKneePress, // press of a pushing knee into the floor, share of body weight
  kDragHipX,      // hip ab/adduction with the knee drawn up
  kDragHipY,      // hip flexion with the knee drawn up
  kDragHipZ,      // hip rotation with the knee drawn up
  kDragKnee,      // knee flexion with the knee drawn up
  kDragTurn,      // rad a stroke may point off the line of the body, toward the player
  kDragDriveHz,   // Hz of the lag the drag's commands reach the muscles through
  kWbcContactW,   // whole-body QP: weight that holds loaded contacts still
  kWbcContactKd,  // 1/s, how fast a sliding contact is braked
  kWbcPointKp,    // 1/s^2, stiffness of point tasks
  kWbcTorqueReg,  // cost of a torque at its joint's cap
  kWbcForceReg,   // cost of a contact force of the body's weight
  kWbcDamp,       // share of each muscle's damping kept as implicit damping under the QP
  kWbcSlideReg,   // how much more a force on a part that is not planted costs
  kWbcLiftReg,    // x the force cost on a hand, knee or foot the motion lifts
  kWbcTol,        // box QP stop: unclamped gradient norm as a share of the starting one
  kWbcIters,      // box QP iteration cap
  kWbcFlatW,      // weight that keeps a planted foot on its sole
  kWbcFlatKp,     // 1/s^2
  kTrackComW,     // tracked get-up: weight of the COM goal
  kTrackComZW,    // weight of its height
  kTrackRiseStep, // m of height asked for beyond where it is
  kTrackComKp,    // 1/s^2
  kTrackRotW,     // weight of the chest's orientation while lying
  kTrackRotUpW,   // ...once the COM is up
  kTrackLowCom,   // m of reference COM height below which the trunk weight is the lying one
  kTrackPelvisW,  // weight of the pelvis's orientation
  kTrackRotKp,    // 1/s^2
  kTrackPostureW, // weight of the joint posture
  kTrackPostureKp,
  kTrackPointW,   // weight of hands, knees and feet not yet planted
  kTrackSlow,     // the reference plays this many times slower than the person moved
  kTrackRotLag,   // rad the chest may lag the reference before the reference waits
  kTrackGiveUp,   // s of tracking before it gives the attempt up
  kTrackAhead,    // s ahead at which a part still holding the body counts as support
  kTrackMargin,   // m the COM goal keeps inside the support
  kTrackCentre,   // share of the way the COM goal moves to the middle of the support
  kTrackEase,     // s over which the COM goal eases to a new spot over the floor
  kTrackLand,     // s a part may be due on the floor before the reference waits for it
  kTrackArmW,     // posture weight of an arm that holds nothing up
  kTrackHandover, // s the reference waits for the COM to move over the next support
  kTrackPlaced,   // m from its spot within which a hand, knee or foot on the floor counts as placed
  kTrackStepUp,   // m a hand, knee or foot down in the wrong spot lifts to move
  kTrackResync,   // rad the chest may lag the reference there before the reference goes back to the body
  kTrackRolled,   // s into the reference after which a trunk far behind sends it another way
  kTrackStuck,    // s a handover may hold still before it takes another way
  kTrackReplace,  // kBodyLimbs bits that move to their spot even before the bear
  kTrackSlip,     // m a planted hand or foot may lag its spot past the bear before it moves
  kTrackEvery,    // steps per whole-body solve while tracking
  kTrackSlots,    // zombies that may run the tracked rise at once
  kGrabProp,      // share of body weight the free forearm pushes down with while the other grabs
  kStrainArms,    // how far toward straight arms a push-up off the floor goes, at full effort
  kDragSweep,     // share by which the arm on the side of a turn reaches further and pulls harder
  kTuneCount
};

double tune[kTuneCount] = {
    0.3,   // kStepTime
    0.11,  // kStepOffset
    0.14,  // kStepWidth
    0.1,   // kSagCv
    0.1,   // kLatCv
    -0.35, // kStanceKnee
    0.05,  // kPelvisPitch
    0.25,  // kHunch
    1000,  // kTrunkKp
    80,    // kTrunkKd
    0.6,   // kSpeed
    1.0,   // kSwingStiff
    0.3,   // kStanceStiff
    2.0,   // kSpeedGain
    9.0,   // kStandKp
    6.0,   // kStandKd
    0.83,  // kComHeight
    60,    // kHeightKp
    0.15,  // kCaptureMargin
    3.0,   // kArmStiff
    0.35,  // kCurlHunch
    0.15,  // kCurlLean
    0.8,   // kStumbleSpeed
    0.5,   // kSpareGive
    0.4,   // kSpareKnee
    0.7,   // kSpareDrag
    0.3,   // kSpareCatch
    0.25,  // kSpareDamage
    0.6,   // kStartleNod
    10.0,  // kStumbleSpin
    0.8,   // kSpareSlow
    0.4,   // kRiseRate
    0.08,  // kDrain
    1.5,   // kRollPeriod
    1.5,   // kRollHipY
    0.5,   // kRollHipY2
    -0.5,  // kRollHipX
    -0.6,  // kRollHipZ
    1.4,   // kRollKnee
    1.45,  // kTuckHip
    0.15,  // kPressFwd
    0.06,  // kPressWide
    0.2421,   // kKneelTime
    0.6721,  // kKneelCom
    0.8801,  // kKneelRearHip
    2.295,   // kKneelRearKnee
    0.3802,   // kKneelLeadStiff
    0.1009,  // kKneelBack
    16.62,    // kKneelKp
    0.6455,   // kKneelTrunk
    0.021,   // kKneelLean
    1.329,   // kKneelLeadHip
    0.4517,   // kKneelHoldMix
    0.15,  // kBearOver
    3.0,   // kBearRise
    2.5,   // kKneelHold
    1.182,   // kDragPeriod
    0.3802,   // kDragReach
    0.4358,  // kDragAhead
    0.2892,   // kDragBehind
    0.1607,  // kDragHand
    0.1452,  // kDragPull
    0.3117,   // kDragPress
    0.05598,   // kDragShove
    0,  // kDragKneePress
    -0.9,  // kDragHipX
    1.16,   // kDragHipY
    -1,  // kDragHipZ
    2.063,   // kDragKnee
    1.2,   // kDragTurn
    4,     // kDragDriveHz
    100,    // kWbcContactW
    20,     // kWbcContactKd
    100,    // kWbcPointKp
    1e-2,   // kWbcTorqueReg
    1e-3,   // kWbcForceReg
    0.3,    // kWbcDamp
    30,     // kWbcSlideReg
    100,    // kWbcLiftReg
    1e-3,   // kWbcTol
    100,    // kWbcIters
    10,     // kWbcFlatW
    100,    // kWbcFlatKp
    10,     // kTrackComW
    3,      // kTrackComZW
    0.05,   // kTrackRiseStep
    25,     // kTrackComKp
    30,     // kTrackRotW
    3,      // kTrackRotUpW
    0.3,    // kTrackLowCom
    3,      // kTrackPelvisW
    40,     // kTrackRotKp
    0.3,    // kTrackPostureW
    40,     // kTrackPostureKp
    3,      // kTrackPointW
    1,      // kTrackSlow
    1,      // kTrackRotLag
    10,     // kTrackGiveUp
    0.3,    // kTrackAhead
    0.04,   // kTrackMargin
    0.5,    // kTrackCentre
    0.2,    // kTrackEase
    0.15,   // kTrackLand
    3,      // kTrackArmW
    0.5,    // kTrackHandover
    0.2,    // kTrackPlaced
    0.08,   // kTrackStepUp
    1.0,    // kTrackResync
    1.6,    // kTrackRolled
    0.3,    // kTrackStuck
    288,    // kTrackReplace
    0.25,   // kTrackSlip
    4,      // kTrackEvery
    3,      // kTrackSlots
    0.25,   // kGrabProp
    0.3,    // kStrainArms
    0.55,   // kDragSweep
};

// Fixed per-zombie export block, read by JS as Float32Array slices.
enum StateField : int {
  kSfBrain, kSfTime, kSfX, kSfY, kSfHeight, kSfSpeed, kSfTiltDeg, kSfTone,
  kSfLimbStrength,
  kSfFalls = kSfLimbStrength + kLimbCount, kSfGetUps,
  kSfStage,  // get-up stage while GettingUp, else -1
  kSfFacing, // z component of the chest's forward axis: -1 face down, 1 face up
  kSfStep,   // step within the get-up stage
  kSfBlood,  // share of the blood volume lost
  kSfBleed,  // ml/s it is bleeding now; once dead, ml/s its wounds drain
  kSfAware,  // consciousness: 1 alert, 0 out
  kSfDown,   // what it does on the floor (Down) while Fallen, else -1
  kSfGrip,   // hands on the player's leg
  kSfSevere, // 1: hurt too badly to get up, it stays down; 0: it can rise
  kSfStride = 28
};
static_assert(kSfSevere < kSfStride, "state block overflow");

struct Gait {
  bool stepping;   // false: both feet planted
  int stance;      // 0 right, 1 left
  double t;        // time since the last foot switch
  double lift[2];  // where the swing foot's sole center left the ground
};

constexpr int kWbcContacts = 14, kWbcEdges = 4;  // whole-body QP: floor contacts, friction pyramid edges

// One muscle's command for this step: PD toward target plus a feedforward torque (N*m).
struct Muscle {
  double target, kp, kd, ff;
};

struct Zombie {
  int torso, pelvis, foot[2], shin[2], shoulder[2], hand[2];
  int site[kSites];  // body id of each kBodyLimbs entry
  int qpos, dof;
  int jnt[kActCount], jq[kActCount], jd[kActCount], act[kActCount];
  double strength[kActCount];
  float getupAct[kActCount];  // the learned get-up's last command, -1..1 over each joint's range
  double stagger;
  Wound wounds[kMaxWounds];
  double startle;     // 1 at a hit, then fades
  double buckle[2];   // per leg, 1 when that leg is hit, then fades
  double trauma;      // all pain ever inflicted; it drains the muscles
  double stumble;     // s left of backing away from the shot
  double away[2];     // horizontal direction the last trunk shot travelled
  double spin;        // rad the chest turns, struck side back, while it stumbles
  double thrash[4];   // slow random drives of the writhing: trunk rock, right leg, left leg, curl
  double wander[4];   // the random walks under them
  double bled;        // ml of blood lost
  double ooze;        // ml/s at full pressure from wounds that lost their slot to newer ones
  uint32_t noise;     // state of the zombie's own random sequence
  int clutch[2];      // wound slot each hand presses on, -1 none
  Arm arm[2];         // what each arm did last step
  double mass;
  Brain brain;
  double t;
  double tone;  // overall muscle activation, 0 limp to 1 fully driven
  Gait gait;
  bool footDown[2];
  double com[3], vel[3];
  double heading;
  double crawlPhase;
  int rollSide;  // side lying lowest when a roll began, held until the chest faces down; -1 none
  double rollAt, rollBest;  // z.t when the roll last got further over, and how far over that was
  bool crawling;  // in the drag: face down and crawling, not rolling over
  double armQ[2][kArmDof];  // arm IK solution, warm start for the next step
  Down down;
  double downT, downFor;     // s at it, and s it means to keep at it
  double mood[kDownCount];   // this zombie's own leaning toward each activity
  double energy;             // strength it has left to spend, 0 to stamina()
  double restTo;             // energy at which a rest ends
  double riseAfter;          // z.t before which it will not try to get up again
  int strains;               // failed attempts to rise since it went down
  int reaches;               // times it has reached out for the player since it went down
  double reachAfter;         // z.t before which it does not reach out again
  double effort, build;      // how far, and over how many s, this attempt pushes
  double breath;             // phase of the breathing cycle
  double stare[3];           // neck angles the head stays at once it is dying
  bool bledOut;              // died of blood loss: no death spasm, it is already still
  int falls, getups;
  int attempts;  // get-up attempts since it last walked
  double risePeak;  // m, highest the pelvis got in this get-up
  double grabbedAt;  // z.t at which it last held the player's leg
  Stage stage;     // while GettingUp
  double stageT;   // s in this stage
  double stageCom; // COM height when the stage began
  int lead;        // leg that steps forward to stand up
  int sub;         // step within the stage
  double subAt;    // stageT when that step began
  double riseT;    // s since it came up off its hands into the walk's balance
  double riseFrom; // COM height then
  double wbcTau[kActCount];  // last whole-body torques, warm start for the next solve
  int wbcN, wbcBody[kWbcContacts];  // ...and its contacts and their pyramid weights
  double wbcAt[kWbcContacts][2], wbcBeta[kWbcContacts * kWbcEdges];
  int refClip;      // get-up reference it tracks (kRefClips), mirrored left for right
  bool refMirror;
  double refT;      // s into the reference
  double refStall;  // s the reference has waited for the body
  unsigned refStance;  // kBodyLimbs bits planted last step
  double refHand;   // s the COM has been short of the support it is to move onto
  double refGoal[2];  // COM goal over the floor, eased toward where the reference puts it
  int refHold;      // steps left on which the last solve's torques are held instead of solving again
  bool refWaiting;  // the reference waited on the last solve
  Muscle sent[kActCount];     // the command the muscles last got
  double sentRate[kActCount][2];  // how fast its target and its feedforward torque are changing
  bool smoothing;   // the floor's commands go through smoothDrive
};

// What the brain sees of its own body, in world frame unless named otherwise.
struct Sense {
  double tilt, height;   // pelvis tilt from vertical and chest height
  double pitch, roll;    // pelvis lean in the heading frame
  double dist;           // to the player
};

// What the reflexes ask of the body this step. The balance controller turns the gait goals into
// leg torques; each arm goes where its mode says.
struct Intent {
  double speed;      // walking speed, m/s
  double lean;       // pelvis forward lean, rad
  double hunch;      // abdomen flexion, rad
  double height;     // COM height, m
  double drift[2];   // world velocity added to the walk, m/s
  double spare[2];   // per leg, 0 normal to 1 favored as much as it can be
  Arm arm[2];
  double hand[2][3]; // world target for a Guard, Clutch or Brace hand
  double writhe;     // 0 still to 1 thrashing, on the ground
  double nod;        // neck flexion, rad
  double twist;      // chest turned on the hips, rad, counterclockwise from above
};

constexpr int kZombieNv = 6 + kActCount;

mjModel* m = nullptr;
mjData* d = nullptr;
std::vector<Zombie> zombies;
std::vector<int> bodyZombie, bodyLimb, bodyFoot, bodySite;  // bodySite: index in kBodyLimbs
// Per body: steps left in which it counts as touching something outside its own zombie. Contacts
// flicker step to step under load; holding them keeps support weights from chattering.
std::vector<unsigned char> touching;
constexpr unsigned char kTouchHold = 20;
std::vector<float> geomInfo, pose, zombieState;
int playerBody = -1;
double player[3] = {0, 0, 0};
char error[1024] = "";

constexpr int kGeomInfoStride = 10;
constexpr int kPoseStride = 7;

double clamp(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

double limbStrength(const Zombie& z, Limb limb) {
  if (z.brain == Brain::Dead) return 0;
  if (limb == kHead) return 1;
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

void enterDown(Zombie& z, Down a);

void rest(Zombie& z, const Sense&);
double uniform(Zombie& z);

constexpr double kRoseTo = 0.6;
void enter(Zombie& z, Brain b) {
  if (b == Brain::Fallen && z.brain != Brain::Fallen) {
    z.falls++;
    if (z.brain == Brain::Walk) z.strains = 0, z.reaches = 0;
    z.reachAfter = 0;
    // A get-up that failed, or a crawl it is too tired to go on with, leaves it spent, not hurt: it
    // lies there, and tries to rise again later if at all.
    if (z.brain == Brain::GettingUp) {
      rest(z, Sense{});
      z.riseAfter = 15 * z.attempts * (0.7 + 0.6 * uniform(z));
      // Its hips never got off the floor as far as a kneel: it does not try again, it crawls.
      if (z.risePeak < kRoseTo) z.attempts = 3;
    } else {
      enterDown(z, Down::Writhe);
      z.riseAfter = 0;
    }
  }
  if (b == Brain::Walk && z.brain == Brain::GettingUp) z.getups++;
  if (b == Brain::Walk) z.attempts = 0;
  if (b == Brain::GettingUp) z.attempts++, z.risePeak = 0;
  if (b == Brain::Fallen && z.brain != Brain::Fallen) z.grabbedAt = -1e9;
  z.brain = b;
  z.t = 0;
  // A roll's clock runs on z.t: one carried across brains would never see itself stall.
  z.rollSide = -1;
}

void yawQuat(double q[4], double yaw) {
  q[0] = std::cos(yaw / 2);
  q[1] = 0;
  q[2] = 0;
  q[3] = std::sin(yaw / 2);
}

double jointPos(const Zombie& z, int a) { return d->qpos[z.jq[a]]; }

// torque = clamp(kp*(target - q) - kd*qdot + ff, -maxTorque, maxTorque), written as an affine
// actuator so implicitfast integrates the damping term. Explicit kd chattered at dt = 5 ms. The
// target stays inside the joint's stops: a muscle that shortens past where the joint can go loses
// its force rather than driving the joint through its ligaments (a walk aiming the swing ankle at
// 166 degrees of dorsiflexion swung it into its stop at 30 rad/s).
void drive(int act, const Muscle& mu, double maxTorque) {
  const double gear = m->actuator_gear[6 * act];
  m->actuator_gainprm[mjNGAIN * act] = mu.kp / gear;
  m->actuator_biasprm[mjNBIAS * act] = mu.ff / gear;
  m->actuator_biasprm[mjNBIAS * act + 1] = -mu.kp / (gear * gear);
  m->actuator_biasprm[mjNBIAS * act + 2] = -mu.kd / (gear * gear);
  m->actuator_forcerange[2 * act] = -maxTorque / gear;
  m->actuator_forcerange[2 * act + 1] = maxTorque / gear;
  const double* range = m->jnt_range + 2 * m->actuator_trnid[2 * act];
  d->ctrl[act] = clamp(mu.target, range[0], range[1]);
}

// Rotation vector taking body's orientation to upright at the given heading and forward lean.
void orientationError(int body, double yaw, double lean, double err[3]) {
  double qYaw[4], qPitch[4], qDes[4], qInv[4], qErr[4];
  const double pitchAxis[3] = {0, 1, 0};
  yawQuat(qYaw, yaw);
  mju_axisAngle2Quat(qPitch, pitchAxis, lean);
  mju_mulQuat(qDes, qYaw, qPitch);
  mju_negQuat(qInv, d->xquat + 4 * body);
  mju_mulQuat(qErr, qDes, qInv);
  if (qErr[0] < 0) mju_scl(qErr, qErr, -1, 4);
  mju_quat2Vel(err, qErr, 1);
}

// Solves A x = b for a 3x3 A given by columns.
bool solve3(const double* c0, const double* c1, const double* c2, const double b[3], double x[3]) {
  double c12[3], c20[3], c01[3];
  mju_cross(c12, c1, c2);
  mju_cross(c20, c2, c0);
  mju_cross(c01, c0, c1);
  double det = mju_dot3(c0, c12);
  if (std::fabs(det) < 1e-6) return false;
  x[0] = mju_dot3(b, c12) / det;
  x[1] = mju_dot3(b, c20) / det;
  x[2] = mju_dot3(b, c01) / det;
  return true;
}

void restPose(Muscle cmd[kActCount]) {
  for (int a = 0; a < kActCount; a++) cmd[a] = {0, kActuators[a].kp, kActuators[a].kd, 0};
}

// The zombie's standing posture: hunched trunk, soft knees, flat feet under a pelvis leaning
// kPelvisPitch, arms reaching forward at shoulder height with a slight elbow bend (arm angles
// solved offline from the humanoid's shoulder axes; the left side's mirrored axes take the same
// angles).
void standPose(double q[kActCount]) {
  for (int a = 0; a < kActCount; a++) q[a] = 0;
  q[kAbdY] = -tune[kHunch];
  for (int o : {0, kLegStride}) {
    q[kHipYR + o] = -0.1;
    q[kKneeR + o] = tune[kStanceKnee];
    q[kAnkYR + o] = q[kKneeR + o] - q[kHipYR + o] - tune[kPelvisPitch];
  }
  q[kSh1R] = q[kSh1L] = -0.05;
  q[kSh2R] = q[kSh2L] = 0.79;
  q[kElbR] = q[kElbL] = -1.3;
}

void posture(const Intent& in, Muscle cmd[kActCount]) {
  double q[kActCount];
  standPose(q);
  q[kAbdY] = -in.hunch;
  q[kAbdZ] = -in.twist;
  q[kNeckY] = in.nod;
  for (int a = 0; a < kActCount; a++) cmd[a].target = q[a];
}

Sense sense(Zombie& z) {
  const double dt = m->opt.timestep;
  const double* c = d->subtree_com + 3 * z.torso;
  for (int i = 0; i < 3; i++) {
    z.vel[i] = (c[i] - z.com[i]) / dt;
    z.com[i] = c[i];
  }
  Sense s;
  // The pelvis, not the chest: a hurt zombie curls its trunk on purpose, and only a fall tips the
  // pelvis that far.
  s.tilt = std::acos(clamp(d->xmat[9 * z.pelvis + 8], -1, 1));
  s.height = d->xpos[3 * z.torso + 2];
  double dx = player[0] - c[0], dy = player[1] - c[1];
  s.dist = std::hypot(dx, dy);
  if (s.dist > 0.6) z.heading = std::atan2(dy, dx);
  const double* P = d->xmat + 9 * z.pelvis;
  const double ch = std::cos(z.heading), sh = std::sin(z.heading);
  double zx = ch * P[2] + sh * P[5], zy = -sh * P[2] + ch * P[5];
  s.pitch = std::atan2(zx, P[8]);
  s.roll = std::atan2(-zy, P[8]);
  return s;
}

constexpr double kGravity = 9.81;

bool inLeg(int a, int side) { return a >= kHipXR + side * kLegStride && a < kHipXR + (side + 1) * kLegStride; }

// True when the joint's child subtree holds the support body, so the joint lies between the
// support and the rest of the body. The torso is the tree root, so its joints are on no path.
bool onPath(const Zombie& z, int a, int support) {
  const int b = m->jnt_bodyid[z.jnt[a]];
  for (int s = support; s != z.torso; s = m->body_parentid[s]) {
    if (s == b) return true;
  }
  return false;
}

// Joint torque from a virtual force F at world point p acting on the part of the body that the
// joint separates from the support body; the ground pays for it through that support.
double virtualTorque(const Zombie& z, int a, int support, const double p[3], const double F[3]) {
  const int j = z.jnt[a];
  double r[3], moment[3];
  mju_sub3(r, p, d->xanchor + 3 * j);
  mju_cross(moment, r, F);
  const double t = mju_dot3(d->xaxis + 3 * j, moment);
  return onPath(z, a, support) ? -t : t;
}

// Torque that holds up whatever the joint carries when the support body bears the weight.
double gravityTorque(const Zombie& z, int a, int support) {
  const int b = m->jnt_bodyid[z.jnt[a]];
  const double sub = m->body_subtreemass[b];
  const double* csub = d->subtree_com + 3 * b;
  double c[3], F[3] = {0, 0, 0};
  if (onPath(z, a, support)) {
    const double far = z.mass - sub;
    for (int i = 0; i < 3; i++) c[i] = (z.mass * z.com[i] - sub * csub[i]) / far;
    F[2] = far * kGravity;
  } else {
    mju_copy3(c, csub);
    F[2] = sub * kGravity;
  }
  return virtualTorque(z, a, support, c, F);
}

// Center of the sole's support area, a little ahead of the ankle.
void footCenter(const Zombie& z, int side, double c[3]) {
  const double* R = d->xmat + 9 * z.foot[side];
  const double* p = d->xpos + 3 * z.foot[side];
  for (int i = 0; i < 3; i++) c[i] = p[i] + 0.035 * R[3 * i];
}

// Clip frames hold the humanoid's own joints in actuator order (those before kClavZR), then root data.
// Hip to knee and knee to ankle pivot, and ankle pivot height above the sole.
constexpr double kThigh = 0.38, kShin = 0.33, kAnkleHeight = 0.107;
// One frame of a clip at time t (s), linearly interpolated; looped clips wrap.
template <int N>
void sampleClip(const float (&clip)[N][kClipWidth], double t, bool loop, double out[kClipWidth]) {
  double f = t * kClipRate;
  f = loop ? std::fmod(std::fmod(f, N) + N, N) : clamp(f, 0, N - 1);
  const int i = (int)f, j = loop ? (i + 1) % N : std::min(i + 1, N - 1);
  const double u = f - i;
  for (int k = 0; k < kClipWidth; k++) out[k] = (1 - u) * clip[i][k] + u * clip[j][k];
}
constexpr double kGetUpLegs = 0.5;  // weaker legs than this only crawl
constexpr double kWalkCycle = (double)(sizeof(kClipWalk) / sizeof(kClipWalk[0])) / kClipRate;

// Hip to sole at full stretch, and how far the COM sits above the hip joints.
constexpr double kLegReach = 0.8, kHipBelowCom = 0.07;
// Walks up to this far from the player, slowing down over the kSlowDistance before it.
constexpr double kStopDistance = 1.0, kSlowDistance = 1.0;
// Share of the swing by which the foot is over its landing spot.
constexpr double kSwingReach = 0.7;

// Joint angles that put the swing ankle pivot at world point `ankle`, solved in the pelvis frame
// so a tilted pelvis is accounted for. Unreachable targets stretch the leg toward them.
void legIK(const Zombie& z, int side, const double ankle[3], double* hipX, double* hipY, double* knee) {
  const int o = side * kLegStride;
  const double* hip = d->xanchor + 3 * z.jnt[kHipYR + o];
  const double* R = d->xmat + 9 * z.pelvis;
  double w[3], r[3];
  mju_sub3(w, ankle, hip);
  mju_mulMatTVec3(r, R, w);
  const double sgn = side == 0 ? 1 : -1;
  *hipX = sgn * std::atan2(r[1], -r[2]);
  const double down = std::hypot(r[1], r[2]);
  const double D = clamp(mju_norm3(r), 0.3, kThigh + kShin - 0.002);
  const double interior = std::acos(clamp((kThigh * kThigh + kShin * kShin - D * D) / (2 * kThigh * kShin), -1, 1));
  const double gamma = std::acos(clamp((kThigh * kThigh + D * D - kShin * kShin) / (2 * kThigh * D), -1, 1));
  *knee = -(mjPI - interior);
  *hipY = -(std::atan2(r[0], down) + gamma);
}

// Balance in the style of Coros, Beaudoin, van de Panne 2009 ("Generalized biped walking
// control"): gravity compensation and a virtual force on the COM delivered through the loaded
// leg(s), trunk orientation through the loaded hip(s), joint PD on top for posture. Standing
// shares weight between both feet; stepping is SIMBICON (Yin, Loken, van de Panne 2007): the
// swing thigh's world angle gets feedback from the COM's offset and velocity relative to the
// stance foot, so a push that moves the COM puts the next foot under it. The motion-capture walk
// cycle sets the stance knee and the swing foot's clearance.
void walk(Zombie& z, const Sense& s, const Intent& in, Muscle cmd[kActCount]) {
  const double dt = m->opt.timestep;
  const double T = tune[kStepTime];
  Gait& g = z.gait;
  const double ch = std::cos(z.heading), sh = std::sin(z.heading);
  const double vSag = ch * z.vel[0] + sh * z.vel[1], vLat = -sh * z.vel[0] + ch * z.vel[1];
  double fc[2][3];
  footCenter(z, 0, fc[0]);
  footCenter(z, 1, fc[1]);

  const double omega0 = std::sqrt(kGravity / std::fmax(0.5, z.com[2]));
  double capture[2], mid[2];
  for (int i = 0; i < 2; i++) {
    capture[i] = z.com[i] + z.vel[i] / omega0;
    mid[i] = 0.5 * (fc[0][i] + fc[1][i]);
  }
  const bool wantsToWalk = s.dist > kStopDistance;
  const bool drifting = std::hypot(in.drift[0], in.drift[1]) > 0.05;
  const bool captureOutside = std::hypot(capture[0] - mid[0], capture[1] - mid[1]) > tune[kCaptureMargin];
  if (!g.stepping && (wantsToWalk || captureOutside || drifting)) {
    // Step with the foot carrying less weight; the other one is already loaded.
    double ab[2] = {fc[1][0] - fc[0][0], fc[1][1] - fc[0][1]};
    double u = ((capture[0] - fc[0][0]) * ab[0] + (capture[1] - fc[0][1]) * ab[1]) / std::fmax(1e-6, ab[0] * ab[0] + ab[1] * ab[1]);
    g.stance = u > 0.5 ? 1 : 0;
    g.stepping = true;
    g.t = 0;
    mju_copy(g.lift, fc[1 - g.stance], 2);
  } else if (g.stepping) {
    g.t += dt;
    if ((z.footDown[1 - g.stance] && g.t > 0.5 * T) || g.t > 1.6 * T) {
      g.stance = 1 - g.stance;
      g.t = 0;
      mju_copy(g.lift, fc[1 - g.stance], 2);
      if (!wantsToWalk && !captureOutside && !drifting && std::hypot(vSag, vLat) < 0.25) g.stepping = false;
    }
  }

  double w[2];
  if (g.stepping) {
    w[g.stance] = 1;
    w[1 - g.stance] = 0;
  } else {
    double ab[2] = {fc[1][0] - fc[0][0], fc[1][1] - fc[0][1]};
    double u = ((z.com[0] - fc[0][0]) * ab[0] + (z.com[1] - fc[0][1]) * ab[1]) / std::fmax(1e-6, ab[0] * ab[0] + ab[1] * ab[1]);
    w[1] = clamp(u, 0, 1);
    w[0] = 1 - w[1];
  }

  // Virtual force on the COM: hold height, and either track walking speed or sit over the feet.
  double F[3];
  // Slows over the last stretch, as people do walking up to someone, instead of arriving at full
  // speed and stumbling into them.
  const double speed = in.speed * clamp((s.dist - kStopDistance) / kSlowDistance, 0, 1);
  const double wantSag = speed + ch * in.drift[0] + sh * in.drift[1], wantLat = -sh * in.drift[0] + ch * in.drift[1];
  // Where the swing foot should land, relative to the COM in the heading frame: just behind the
  // capture point to keep walking, outside it for the lateral sway.
  const double outward = g.stance == 0 ? 1 : -1;
  // Off a hurt leg the good foot is planted early and well ahead, which brakes; people limp slower.
  const double sag = vSag / omega0 - tune[kStepOffset] + tune[kSagCv] * (vSag - wantSag) + tune[kSpareCatch] * in.spare[g.stance];
  const double lat = vLat / omega0 + outward * tune[kStepWidth] + tune[kLatCv] * (vLat - wantLat);
  // A long catching step needs the hips lower to reach; people lunge.
  double height = in.height;
  if (g.stepping) height = std::fmin(height, std::sqrt(std::fmax(0, kLegReach * kLegReach - sag * sag - lat * lat)) + kHipBelowCom);
  if (g.stepping) {
    const double fSag = tune[kSpeedGain] * z.mass * (wantSag - vSag), fLat = tune[kSpeedGain] * z.mass * (wantLat - vLat);
    F[0] = ch * fSag - sh * fLat;
    F[1] = sh * fSag + ch * fLat;
  } else {
    for (int i = 0; i < 2; i++) F[i] = z.mass * (tune[kStandKp] * (mid[i] - z.com[i]) - tune[kStandKd] * z.vel[i]);
  }
  F[2] = z.mass * (tune[kHeightKp] * (height - z.com[2]) - 2 * std::sqrt(tune[kHeightKp]) * z.vel[2]);

  // Leg extensors push as hard as the sole tells them it is loaded: a stance foot knocked off the
  // floor stops getting the support torque, which whipped its knee straight at 30 to 55 rad/s.
  double tau[kActCount] = {0};
  for (int side = 0; side < 2; side++) {
    if (w[side] <= 0 || !z.footDown[side]) continue;
    for (int a = 0; a <= kAnkXL; a++) {
      double t = gravityTorque(z, a, z.foot[side]);
      if (inLeg(a, side)) t += virtualTorque(z, a, z.foot[side], z.com, F);
      tau[a] += w[side] * t;
    }
  }
  for (int a = kSh1R; a < kActCount; a++) tau[a] = gravityTorque(z, a, z.foot[0]);

  double err[3], want[3];
  orientationError(z.pelvis, z.heading, in.lean, err);
  const double* spin = d->cvel + 6 * z.pelvis;
  for (int i = 0; i < 3; i++) want[i] = -(tune[kTrunkKp] * err[i] - tune[kTrunkKd] * spin[i]);
  for (int side = 0; side < 2; side++) {
    if (w[side] <= 0) continue;
    const int o = side * kLegStride;
    double hip[3];
    if (!solve3(d->xaxis + 3 * z.jnt[kHipXR + o], d->xaxis + 3 * z.jnt[kHipZR + o], d->xaxis + 3 * z.jnt[kHipYR + o], want, hip)) continue;
    tau[kHipXR + o] += w[side] * hip[0];
    tau[kHipZR + o] += w[side] * hip[1];
    tau[kHipYR + o] += w[side] * hip[2];
  }

  // A planted foot can only push its center of pressure to its toe or heel before it tips.
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    const double load = w[side] * z.mass * kGravity;
    tau[kAnkYR + o] = clamp(tau[kAnkYR + o], -0.08 * load, 0.13 * load);
    tau[kAnkXR + o] = clamp(tau[kAnkXR + o], -0.05 * load, 0.05 * load);
  }

  // A leg that hurts gives under load: its muscles hold back and the knee bends.
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    const double give = 1 - tune[kSpareGive] * in.spare[side];
    if (w[side] > 0) {
      for (int a = kHipXR; a <= kAnkXR; a++) {
        cmd[a + o].kp *= tune[kStanceStiff] * give;
        cmd[a + o].kd *= tune[kStanceStiff] * give;
        tau[a + o] *= give;
      }
    }
    cmd[kKneeR + o].target -= tune[kSpareKnee] * in.spare[side];
  }
  if (g.stepping) {
    const int st = g.stance, sw = 1 - st;
    const int oW = sw * kLegStride, oS = st * kLegStride;
    const double phi = std::fmin(1, g.t / T);
    // The clip's cycle starts at a right heel strike, so its first half has the right leg loaded.
    double clip[kClipWidth];
    sampleClip(kClipWalk, 0.5 * kWalkCycle * (st + phi), true, clip);
    cmd[kKneeR + oS].target = clip[kKneeR + oS] - tune[kSpareKnee] * in.spare[st];
    // Foot clearance as the clip has it: how much higher the swing ankle is than the stance one.
    const auto drop = [&](int o) {
      const double thigh = -clip[kHipYR + o], shin = thigh + clip[kKneeR + o];
      return kThigh * std::cos(thigh) + kShin * std::cos(shin);
    };
    // A hurt leg is dragged rather than lifted.
    const double clearance = std::fmax(0, drop(oS) - drop(oW)) * (1 - tune[kSpareDrag] * in.spare[sw]);
    const double land[2] = {z.com[0] + ch * sag - sh * lat, z.com[1] + sh * sag + ch * lat};
    // The foot gets over its landing spot before it descends, so an early touchdown still lands
    // where balance needs it.
    const double reach = std::fmin(1, phi / kSwingReach);
    const double blend = reach * reach * (3 - 2 * reach);
    double ankle[3];
    for (int i = 0; i < 2; i++) ankle[i] = g.lift[i] + blend * (land[i] - g.lift[i]);
    ankle[0] -= 0.035 * ch;
    ankle[1] -= 0.035 * sh;
    ankle[2] = kAnkleHeight + clearance - 0.03 * phi * phi;
    double hipX, hipY, knee;
    legIK(z, sw, ankle, &hipX, &hipY, &knee);
    cmd[kHipXR + oW].target = hipX;
    cmd[kHipYR + oW].target = hipY;
    cmd[kHipZR + oW].target = 0;
    cmd[kKneeR + oW].target = knee;
    for (int a = kHipXR; a <= kKneeR; a++) {
      cmd[a + oW].kp *= tune[kSwingStiff] * (1 - 0.4 * in.spare[sw]);
      cmd[a + oW].kd *= tune[kSwingStiff] * (1 - 0.4 * in.spare[sw]);
    }
    const double sgnW = sw == 0 ? 1 : -1;
    cmd[kAnkYR + oW].target = jointPos(z, kKneeR + oW) - jointPos(z, kHipYR + oW) - s.pitch;
    cmd[kAnkXR + oW].target = -(sgnW * s.roll + jointPos(z, kHipXR + oW));
  }
  for (int a = 0; a < kActCount; a++) cmd[a].ff += tau[a];
}

// Torque on joint `a` that pushes world point p, on the joint's child side, with force F.
double pushTorque(const Zombie& z, int a, const double p[3], const double F[3]) {
  const int j = z.jnt[a];
  double r[3], moment[3];
  mju_sub3(r, p, d->xanchor + 3 * j);
  mju_cross(moment, r, F);
  return mju_dot3(d->xaxis + 3 * j, moment);
}

// Torso-frame point `rel` away from the shoulder's rest position.
void fromShoulder(const Zombie& z, int side, const double rel[3], double local[3]) {
  mju_add3(local, m->body_pos + 3 * z.shoulder[side], rel);
}

// Hand and elbow positions in the torso frame for arm joint angles q (kArmActs order): each hinge
// turns everything outboard of it about its own anchor. With Jh and Je, also their Jacobians
// (3 x kArmDof, row-major): a hinge moves a point at axis x (point - anchor).
void armReach(const Zombie& z, int side, const double q[kArmDof], double hand[3], double elbow[3], double* Jh = nullptr,
              double* Je = nullptr) {
  double pos[3], rot[4], axis[kArmDof][3], anchor[kArmDof][3];
  int body = z.shoulder[side], beforeElbow = 0;
  mju_copy3(pos, m->body_pos + 3 * body);
  mju_copy4(rot, m->body_quat + 4 * body);
  for (int k = 0; k < kArmDof; k++) {
    const int j = z.jnt[kArmActs[side][k]];
    if (m->jnt_bodyid[j] != body) {
      double off[3], tmp[4];
      body = m->jnt_bodyid[j];
      mju_rotVecQuat(off, m->body_pos + 3 * body, rot);
      mju_addTo3(pos, off);
      mju_mulQuat(tmp, rot, m->body_quat + 4 * body);
      mju_copy4(rot, tmp);
      mju_copy3(elbow, pos);
      beforeElbow = k;
    }
    double step[4], tmp[4], back[3];
    mju_rotVecQuat(anchor[k], m->jnt_pos + 3 * j, rot);
    mju_addTo3(anchor[k], pos);
    mju_rotVecQuat(axis[k], m->jnt_axis + 3 * j, rot);
    mju_axisAngle2Quat(step, m->jnt_axis + 3 * j, q[k]);
    mju_mulQuat(tmp, rot, step);
    mju_copy4(rot, tmp);
    mju_rotVecQuat(back, m->jnt_pos + 3 * j, rot);
    mju_sub3(pos, anchor[k], back);
  }
  mju_rotVecQuat(hand, m->body_pos + 3 * z.hand[side], rot);
  mju_addTo3(hand, pos);
  if (!Jh) return;
  for (int k = 0; k < kArmDof; k++) {
    double r[3], c[3];
    mju_sub3(r, hand, anchor[k]);
    mju_cross(c, axis[k], r);
    for (int i = 0; i < 3; i++) Jh[kArmDof * i + k] = c[i];
    mju_zero3(c);
    if (k < beforeElbow) {
      mju_sub3(r, elbow, anchor[k]);
      mju_cross(c, axis[k], r);
    }
    for (int i = 0; i < 3; i++) Je[kArmDof * i + k] = c[i];
  }
}

// Two steps toward putting the hand at `target` (torso frame), warm-started from last step's
// answer and kept inside the joint ranges. The arm has two joints more than the hand needs; that
// freedom keeps the elbow down at the side, where people hold it, so the forearm comes at the
// body from outside instead of through it, and keeps the shoulder girdle near neutral unless the
// hand cannot get there without it.
void armIK(Zombie& z, int side, const double target[3], const double* elbowAt = nullptr) {
  constexpr int n = kArmDof;
  constexpr double kDamp = 1e-4, kElbowPull = 2, kGirdlePull = 0.3;
  const double out = side == 0 ? -1 : 1;
  double elbowRest[3];
  const double drop[3] = {0.15, 0.1 * out, -0.24};
  fromShoulder(z, side, elbowAt ? elbowAt : drop, elbowRest);
  double* q = z.armQ[side];
  for (int it = 0; it < 2; it++) {
    double f[3], e[3], J[3 * n], Je[3 * n];
    armReach(z, side, q, f, e, J, Je);
    mju_subFrom3(f, target);
    mju_subFrom3(e, elbowRest);
    // Secondary motion: elbow toward its rest spot, girdle toward neutral.
    double s[n];
    mju_mulMatTVec(s, Je, e, 3, n);
    mju_scl(s, s, -kElbowPull, n);
    for (int k = 0; k < 2; k++) s[k] -= kGirdlePull * q[k];
    // A joint at its limit that the step would push further is held there and the others solve
    // for what is left, so one stopped joint does not stall the whole arm.
    bool held[n] = {false};
    double dq[n];
    for (int pass = 0; pass < n; pass++) {
      double Jp[3 * n], A[9], y[3], r[3];
      mju_copy(Jp, J, 3 * n);
      for (int k = 0; k < n; k++) {
        if (held[k]) Jp[k] = Jp[n + k] = Jp[2 * n + k] = 0;
      }
      // Least-norm hand step plus the secondary motion projected into what the hand leaves free.
      mju_mulMatMatT(A, Jp, Jp, 3, n, 3);
      for (int i = 0; i < 3; i++) A[4 * i] += kDamp;
      double sp[n];
      for (int k = 0; k < n; k++) sp[k] = held[k] ? 0 : s[k];
      mju_mulMatVec(r, Jp, sp, 3, n);
      mju_addTo3(r, f);
      if (!solve3(A, A + 3, A + 6, r, y)) return;
      mju_mulMatTVec(dq, Jp, y, 3, n);
      for (int k = 0; k < n; k++) dq[k] = sp[k] - dq[k];
      bool changed = false;
      for (int k = 0; k < n; k++) {
        const double* range = m->jnt_range + 2 * z.jnt[kArmActs[side][k]];
        const double next = q[k] + dq[k];
        if (!held[k] && ((q[k] <= range[0] && next < range[0]) || (q[k] >= range[1] && next > range[1]))) {
          held[k] = changed = true;
        }
      }
      if (!changed) break;
    }
    for (int k = 0; k < n; k++) {
      const double* range = m->jnt_range + 2 * z.jnt[kArmActs[side][k]];
      q[k] = clamp(q[k] + clamp(dq[k], -0.2, 0.2), range[0], range[1]);
    }
  }
}

// Torso-frame target for arm IK from a world point.
void torsoLocal(const Zombie& z, const double world[3], double local[3]) {
  double rel[3];
  mju_sub3(rel, world, d->xpos + 3 * z.torso);
  mju_mulMatTVec3(local, d->xmat + 9 * z.torso, rel);
}

// Arm muscles track the IK solution at `stiff` times their table stiffness.
void holdArm(const Zombie& z, int side, double stiff, Muscle cmd[kActCount]) {
  for (int k = 0; k < kArmDof; k++) {
    const int a = kArmActs[side][k];
    cmd[a] = {z.armQ[side][k], stiff * kActuators[a].kp, stiff * kActuators[a].kd, cmd[a].ff};
  }
}

void armFromPose(Zombie& z, int side) {
  for (int k = 0; k < kArmDof; k++) z.armQ[side][k] = jointPos(z, kArmActs[side][k]);
}

bool faceDown(const Zombie& z) { return d->xmat[9 * z.torso + 6] < -0.5; }

// Not face down: roll onto the front the way people are taught to from lying on the back. Both
// knees come up with the feet flat and drop together to one side, turning the hips; the far arm
// reaches across the chest to the floor past the near shoulder and the head turns that way, and the
// near arm goes up past the head, out of the way. Each part follows how far over the body already
// is. If the body has not turned further in kRollStall s, the knees swing back to the other side,
// and the swing carries it over: from the back it nearly always takes that rock (dwopt roll: 152 of
// 152 lying starts face down, median 1.4 s; the old alternation of one leg rolled 14% in 8 s).
constexpr double kRollStall = 0.8;
void rollOver(Zombie& z, Muscle cmd[kActCount]) {
  const double* T = d->xmat + 9 * z.torso;
  for (int a = 0; a < kActCount; a++) cmd[a].target = 0;
  if (z.rollSide < 0) {
    // Already well over on a side, it goes on over that way; otherwise it rolls toward the player,
    // so the roll itself gains ground.
    const double toward = T[1] * (player[0] - z.com[0]) + T[4] * (player[1] - z.com[1]);
    z.rollSide = (std::fabs(T[7]) > 0.5 ? -T[7] : toward) > 0 ? 1 : 0;
    z.rollAt = z.t;
    z.rollBest = 0;
  }
  // 0 flat on the back, 0.5 on the side, 1 on the front.
  const double over = clamp(0.5 - 0.5 * T[6], 0, 1);
  if (over > z.rollBest + 0.05) z.rollBest = over, z.rollAt = z.t;
  // Most of the way onto the front it lets go and settles flat: held, the roll's own pose (near
  // knee drawn up, near arm past the head) propped it three quarters over for good.
  if (over > 0.72) {
    for (int side = 0; side < 2; side++) {
      armFromPose(z, side);
      holdArm(z, side, 0.3, cmd);
    }
    return;
  }
  if (z.t - z.rollAt > kRollStall) {
    z.rollSide = 1 - z.rollSide;
    z.rollAt = z.t;
    z.rollBest = over;
  }
  const int low = z.rollSide, high = 1 - low;
  const double across = low == 1 ? 1 : -1;
  const double tip = clamp((over - 0.35) / 0.3, 0, 1), turn = tip * tip * (3 - 2 * tip);
  const auto mix = [turn](double back, double side) { return back + turn * (side - back); };
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    const bool far = side == high;
    // Knees up and dropped to the low side; then the far leg reaches back, the near one stays bent.
    cmd[kHipYR + o].target = far ? -mix(tune[kRollHipY], -0.2) : -mix(tune[kRollHipY], tune[kRollHipY2]);
    cmd[kKneeR + o].target = far ? -mix(tune[kRollKnee], 0.3) : -tune[kRollKnee];
    cmd[kHipXR + o].target = far ? mix(tune[kRollHipX], 0) : -tune[kRollHipX];
    cmd[kHipZR + o].target = far ? mix(tune[kRollHipZ], 0) : -tune[kRollHipZ];
    cmd[kAnkYR + o].target = 0.3;
  }
  // The far hand across the chest to the floor past the near shoulder, then pressing beside it.
  const double reach[3] = {mix(0.35, 0.1), across * mix(0.4, 0.15), mix(-0.05, -0.2)};
  double local[3];
  fromShoulder(z, high, reach, local);
  armIK(z, high, local);
  holdArm(z, high, tune[kArmStiff], cmd);
  const double clear[3] = {0.3, -across * 0.1, 0.25};
  fromShoulder(z, low, clear, local);
  armIK(z, low, local);
  holdArm(z, low, 1, cmd);
  cmd[kAbdZ].target = -across * mix(0.6, 0.2);
  cmd[kAbdY].target = mix(-0.3, 0.2);
  cmd[kNeckZ].target = -across * mix(0.8, 0.3);
}

// Getting up off the floor the way people are taught to after a fall: roll onto the front, push up
// onto hands and knees, bring one foot forward beside the hands, push the trunk up over it into a
// half kneel, and stand up off the front leg. Each stage carries the body on whatever supports it
// has on the ground and steers the COM over them; when a stage loses the pose it was working from,
// the zombie starts again from the stage that matches the pose it is in now.

struct Support {
  int body;
  double w;  // share of the body's weight
};

double siteLowNow(int body);

// Joint torques that carry the body on its supports: each support on the floor takes its share of
// the weight, and of the virtual force F on the COM, through the joints between it and the trunk.
// The share comes on over the last kSupportNear of the way down, not at the first contact: switched
// by contact, it goes as the hand lifts, the hand drops back, takes it and lifts again, and the arm
// shakes at that relay's rate (6 Hz, 15 deg at the shoulder, in a push-up).
constexpr double kSupportNear = 0.03, kSupportOn = 0.01;
void carry(const Zombie& z, Support* sup, int n, const double F[3], double tau[kActCount]) {
  double total = 0;
  for (int i = 0; i < n; i++) {
    sup[i].w *= clamp((kSupportNear - siteLowNow(sup[i].body)) / (kSupportNear - kSupportOn), 0, 1);
    total += sup[i].w;
  }
  if (total <= 0) return;
  for (int i = 0; i < n; i++) sup[i].w /= total;
  for (int a = 0; a < kActCount; a++) {
    for (int i = 0; i < n; i++) {
      if (sup[i].w <= 0) continue;
      double t = gravityTorque(z, a, sup[i].body);
      if (a > kAbdX && onPath(z, a, sup[i].body)) t += virtualTorque(z, a, sup[i].body, z.com, F);
      tau[a] += sup[i].w * t;
    }
  }
}

// Whole-body statics on the floor contacts the body has now. carry() treats each support as if it
// were clamped to the floor, which a hand or a knee is not: they touch at a point and cannot hold a
// moment, so the torques it asks of the elbow fold the arm about the hand. Here the floor's forces
// are found first: the ones nearest the asked shares of the weight that balance the whole body (six
// equations, since nothing drives the root), then each joint's torque is what gravity, the virtual
// force F on the COM and those floor forces leave for it: tau = bias + J_com' F - sum J_i' f_i.
constexpr int kMaxContacts = 16;
struct FloorContact {
  int body;
  double p[3];   // mean contact point
  double share;  // asked share of the weight
  double f[3];   // the floor's force found for it
};

// The zombie's geoms touching anything welded to the world, one entry per geom: a foot's toe and
// heel are separate points, so the floor can hold the moment a flat foot can.
int floorContacts(const Zombie& z, FloorContact* out) {
  int n = 0, count[kMaxContacts] = {0}, geom[kMaxContacts];
  const int self = (int)(&z - zombies.data());
  for (int i = 0; i < d->ncon; i++) {
    const mjContact& c = d->contact[i];
    int g1 = c.geom[0], g2 = c.geom[1];
    if (bodyZombie[m->geom_bodyid[g1]] != self) std::swap(g1, g2);
    if (bodyZombie[m->geom_bodyid[g1]] != self || m->body_weldid[m->geom_bodyid[g2]] != 0) continue;
    int k = 0;
    while (k < n && geom[k] != g1) k++;
    if (k == n) {
      if (n == kMaxContacts) continue;
      geom[n] = g1;
      out[n++] = {m->geom_bodyid[g1], {0, 0, 0}, 0, {0, 0, 0}};
    }
    for (int j = 0; j < 3; j++) out[k].p[j] += c.pos[j];
    count[k]++;
  }
  for (int k = 0; k < n; k++)
    for (int j = 0; j < 3; j++) out[k].p[j] /= count[k];
  return n;
}

// share(body) gives each touching body's asked share (normalized here). Adds to tau. Returns the
// number of contacts used, 0 if the body is not on the floor.
template <class Share>
int statics(const Zombie& z, Share share, const double F[3], double tau[kActCount], FloorContact* used = nullptr, const double* M = nullptr) {
  FloorContact c[kMaxContacts];
  int n = floorContacts(z, c);
  if (n == 0) return 0;
  constexpr int nz = kZombieNv;
  mj_markStack(d);
  mjtNum* jac = mj_stackAllocNum(d, 3 * m->nv);
  mjtNum* Jc = mj_stackAllocNum(d, (size_t)kMaxContacts * 3 * nz);  // per contact, 3 x nz
  double v[nz];
  mj_jacSubtreeCom(m, d, jac, z.torso);
  // What the root and joints must be given: gravity and the velocity terms, less the joints' own
  // springs, plus the virtual force pushing the COM (J_com' F on every coordinate).
  for (int j = 0; j < nz; j++) {
    v[j] = d->qfrc_bias[z.dof + j] - d->qfrc_passive[z.dof + j];
    for (int i = 0; i < 3; i++) v[j] += jac[i * m->nv + z.dof + j] * F[i];
  }
  // A virtual torque M on the chest, the root: it turns the whole trunk on its supports, where on
  // the pelvis it would only bend the waist.
  if (M) {
    mj_jacBody(m, d, nullptr, jac, z.torso);
    for (int j = 0; j < nz; j++)
      for (int i = 0; i < 3; i++) v[j] += jac[i * m->nv + z.dof + j] * M[i];
  }
  double total = 0;
  for (int k = 0; k < n; k++) total += c[k].share = std::fmax(0, share(c[k].body));
  for (int k = 0; k < n; k++) {
    mj_jac(m, d, jac, nullptr, c[k].p, c[k].body);
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < nz; j++) Jc[(k * 3 + i) * nz + j] = jac[i * m->nv + z.dof + j];
  }
  // Floor forces nearest the asked ones (vertical, by share) that balance the root's six rows:
  // f = fd + A'(AA')^-1 (b - A fd), A = root rows of the J_i'. A contact asked to pull is dropped.
  bool active[kMaxContacts];
  for (int k = 0; k < n; k++) active[k] = true;
  for (int pass = 0; pass < 3; pass++) {
    double fd[3 * kMaxContacts], r[6], AAt[36];
    for (int k = 0; k < n; k++) {
      fd[3 * k] = fd[3 * k + 1] = 0;
      fd[3 * k + 2] = active[k] && total > 0 ? c[k].share / total * z.mass * kGravity : 0;
    }
    for (int row = 0; row < 6; row++) {
      r[row] = v[row];
      for (int k = 0; k < n; k++)
        for (int i = 0; i < 3; i++) r[row] -= Jc[(k * 3 + i) * nz + row] * fd[3 * k + i];
    }
    for (int a = 0; a < 6; a++)
      for (int b = 0; b < 6; b++) {
        double s = a == b ? 1e-6 : 0;
        for (int k = 0; k < n; k++)
          if (active[k])
            for (int i = 0; i < 3; i++) s += Jc[(k * 3 + i) * nz + a] * Jc[(k * 3 + i) * nz + b];
        AAt[6 * a + b] = s;
      }
    double y[6];
    mju_cholFactor(AAt, 6, 1e-9);
    mju_cholSolve(y, AAt, r, 6);
    bool changed = false;
    for (int k = 0; k < n; k++) {
      for (int i = 0; i < 3; i++) {
        double f = fd[3 * k + i];
        if (active[k])
          for (int row = 0; row < 6; row++) f += Jc[(k * 3 + i) * nz + row] * y[row];
        c[k].f[i] = f;
      }
      if (active[k] && c[k].f[2] < 0) active[k] = false, changed = true;
    }
    if (!changed) break;
  }
  for (int a = 0; a < kActCount; a++) {
    const int j = z.jd[a] - z.dof;
    double t = v[j];
    for (int k = 0; k < n; k++)
      for (int i = 0; i < 3; i++) t -= Jc[(k * 3 + i) * nz + j] * c[k].f[i];
    tau[a] += t;
  }
  mj_freeStack(d);
  if (used)
    for (int k = 0; k < n; k++) used[k] = c[k];
  return n;
}

// Turns the pelvis toward lean (forward pitch, rad) at heading yaw through the hips of the legs
// that bear weight, the way the walk holds the trunk.
void steerPelvis(const Zombie& z, double yaw, double lean, const double legW[2], double gain, double tau[kActCount]) {
  double err[3], want[3];
  orientationError(z.pelvis, yaw, lean, err);
  const double* spin = d->cvel + 6 * z.pelvis;
  for (int i = 0; i < 3; i++) want[i] = -gain * (tune[kTrunkKp] * err[i] - tune[kTrunkKd] * spin[i]);
  for (int side = 0; side < 2; side++) {
    if (legW[side] <= 0) continue;
    const int o = side * kLegStride;
    double hip[3];
    if (!solve3(d->xaxis + 3 * z.jnt[kHipXR + o], d->xaxis + 3 * z.jnt[kHipZR + o], d->xaxis + 3 * z.jnt[kHipYR + o], want, hip)) continue;
    tau[kHipXR + o] += legW[side] * hip[0];
    tau[kHipZR + o] += legW[side] * hip[1];
    tau[kHipYR + o] += legW[side] * hip[2];
  }
}

// Virtual force on the COM toward goal, as a spring and damper per kg.
void comForce(const Zombie& z, const double goal[3], double kp, double F[3]) {
  const double kd = 2 * std::sqrt(kp);
  for (int i = 0; i < 3; i++) F[i] = z.mass * (kp * (goal[i] - z.com[i]) - kd * z.vel[i]);
}

// ---- Whole-body control ----
// Inverse dynamics as one small dense QP per step, in the line of Feng et al. 2015 and Kuindersma
// et al. 2016. The unknowns are the joint torques and the floor's force at each contact, written
// as nonnegative weights on the edges of the contact's friction pyramid, so every bound is a box
// and mju_boxQP solves it. The body's acceleration follows from them through its own dynamics,
// qacc = M^-1 (S' tau + Jc' f - bias), so the root moves only as the floor pushes it. The cost
// tracks the accelerations the tasks ask for (COM, chest and pelvis orientation, joint posture,
// points on the body) and keeps loaded contacts from sliding. The torques go out through the
// muscles, each within its cap at the zombie's tone and strength.
constexpr int kWbcVars = kActCount + kWbcContacts * kWbcEdges;
constexpr int kWbcPoints = 6;

// A point fixed on a body, to be brought to p moving at v.
struct WbcPoint {
  int site;          // index in kBodyLimbs
  double local[3];   // in the body's frame
  double p[3], v[3];
  double w;
};

struct WbcGoal {
  double com[3], comVel[3], comW[3], comKp;
  double torso[4], torsoW, pelvis[4], pelvisW, rotKp;  // world orientations
  double q[kActCount], qd[kActCount], postureW[kActCount], postureKp;
  unsigned load;    // bit per kBodyLimbs index: sites the floor may push on
  unsigned stance;  // of those, the ones planted: friction holds them and they must not slide
  unsigned lift;    // of those, the ones on their way up: the floor pushes on them only as a last resort
  unsigned flat;    // feet to keep flat on their soles
  WbcPoint pts[kWbcPoints];
  int npts;
};

struct WbcContact {
  int body;
  double p[3], n[3], t[2][3], mu;
  bool stance, lift;
};

// Where the floor can push on the zombie's loadable sites: the lower end of each capsule and the
// bottom of each sphere within kWbcNear of the floor plane. Capsule ends rather than the contacts
// MuJoCo found this step, since a flat foot or forearm touches along its length and the support it
// gives spans both ends. Nearby points on one body merge until they fit.
constexpr double kWbcNear = 0.006;
int wbcContacts(const Zombie& z, unsigned load, unsigned stance, WbcContact* out, double near = kWbcNear, unsigned lift = 0) {
  constexpr int kRaw = 64;
  WbcContact c[kRaw];
  int count[kRaw], n = 0;
  for (int s = 0; s < kSites; s++) {
    if (!(load >> s & 1)) continue;
    const int b = z.site[s];
    for (int gi = m->body_geomadr[b]; gi < m->body_geomadr[b] + m->body_geomnum[b] && n < kRaw - 1; gi++) {
      const double* p = d->geom_xpos + 3 * gi;
      const double r = m->geom_size[3 * gi];
      double ends[2][3];
      int ne = 1;
      mju_copy3(ends[0], p);
      if (m->geom_type[gi] == mjGEOM_CAPSULE) {
        const double* R = d->geom_xmat + 9 * gi;
        const double half = m->geom_size[3 * gi + 1];
        for (int i = 0; i < 3; i++) {
          ends[0][i] = p[i] + half * R[3 * i + 2];
          ends[1][i] = p[i] - half * R[3 * i + 2];
        }
        ne = 2;
      } else if (m->geom_type[gi] != mjGEOM_SPHERE) {
        continue;
      }
      for (int e = 0; e < ne; e++) {
        if (ends[e][2] - r > near) continue;
        WbcContact& k = c[n];
        k.body = b;
        k.p[0] = ends[e][0];
        k.p[1] = ends[e][1];
        k.p[2] = ends[e][2] - r;
        const double nrm[3] = {0, 0, 1}, t0[3] = {1, 0, 0}, t1[3] = {0, 1, 0};
        mju_copy3(k.n, nrm);
        mju_copy3(k.t[0], t0);
        mju_copy3(k.t[1], t1);
        k.mu = std::fmax(m->geom_friction[3 * gi], kFloorFriction);
        k.stance = stance >> s & 1;
        k.lift = lift >> s & 1;
        count[n++] = 1;
      }
    }
  }
  while (n > kWbcContacts) {
    int bi = 0, bj = 1;
    double best = 1e9;
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) {
        const double dd = mju_dist3(c[i].p, c[j].p) + (c[i].body == c[j].body ? 0 : 10);
        if (dd < best) best = dd, bi = i, bj = j;
      }
    const double wi = count[bi], wj = count[bj];
    for (int k = 0; k < 3; k++) c[bi].p[k] = (wi * c[bi].p[k] + wj * c[bj].p[k]) / (wi + wj);
    count[bi] += count[bj];
    c[bj] = c[n - 1];
    count[bj] = count[n - 1];
    n--;
  }
  for (int i = 0; i < n; i++) out[i] = c[i];
  return n;
}

void quatError(const double want[4], const double have[4], double err[3]) {
  double inv[4], q[4];
  mju_negQuat(inv, have);
  mju_mulQuat(q, want, inv);
  if (q[0] < 0) mju_scl(q, q, -1, 4);
  mju_quat2Vel(err, q, 1);
}

// MuJoCo's box QP with its options; the public mju_boxQP fixes 100 iterations and a 1e-16 stop.
extern "C" int mju_boxQPoption(mjtNum* res, mjtNum* R, int* index, const mjtNum* H, const mjtNum* g, int n, const mjtNum* lower,
                               const mjtNum* upper, int maxiter, mjtNum mingrad, mjtNum backtrack, mjtNum minstep, mjtNum armijo,
                               char* log, int logsz);

// Solves the goal's QP and writes the torques into cmd as feedforward. Returns the contacts used.
int wbc(Zombie& z, const WbcGoal& g, Muscle cmd[kActCount]) {
  constexpr int nz = kZombieNv;
  WbcContact con[kWbcContacts];
  const int nc = wbcContacts(z, g.load, g.stance, con, kWbcNear, g.lift);
  const int n = kActCount + kWbcEdges * nc;
  mj_markStack(d);
  mjtNum* M = mj_stackAllocNum(d, nz * nz);
  mjtNum* B = mj_stackAllocNum(d, nz * kWbcVars);    // B' row-major: column k of B is B[k*nz..]
  mjtNum* G = mj_stackAllocNum(d, kWbcVars * nz);    // (M^-1 B)' likewise
  mjtNum* Q = mj_stackAllocNum(d, nz * nz);
  mjtNum* QG = mj_stackAllocNum(d, kWbcVars * nz);
  mjtNum* H = mj_stackAllocNum(d, kWbcVars * kWbcVars);
  mjtNum* R = mj_stackAllocNum(d, kWbcVars * (kWbcVars + 7));
  mjtNum* jac = mj_stackAllocNum(d, 3 * m->nv);
  mjtNum* jacr = mj_stackAllocNum(d, 3 * m->nv);
  double h[nz], g0[nz], r[nz], qv[nz];
  mju_zero(M, nz * nz);
  for (int i = 0; i < nz; i++) {
    const int row = z.dof + i;
    for (int k = m->M_rowadr[row]; k < m->M_rowadr[row] + m->M_rownnz[row]; k++) {
      const int j = m->M_colind[k] - z.dof;
      M[i * nz + j] = M[j * nz + i] = d->M[k];
    }
    h[i] = d->qfrc_bias[row] - d->qfrc_passive[row];
    qv[i] = d->qvel[row];
  }
  mju_cholFactor(M, nz, 0);

  mju_zero(B, n * nz);
  for (int a = 0; a < kActCount; a++) B[a * nz + z.jd[a] - z.dof] = 1;
  for (int k = 0; k < nc; k++) {
    mj_jac(m, d, jac, nullptr, con[k].p, con[k].body);
    for (int e = 0; e < kWbcEdges; e++) {
      double dir[3];
      const double s = e % 2 ? -1 : 1, mu = con[k].stance ? 0.8 * con[k].mu : 0;
      for (int i = 0; i < 3; i++) dir[i] = con[k].n[i] + s * mu * con[k].t[e / 2][i];
      mjtNum* col = B + (kActCount + kWbcEdges * k + e) * nz;
      for (int j = 0; j < nz; j++) col[j] = jac[j + z.dof] * dir[0] + jac[m->nv + j + z.dof] * dir[1] + jac[2 * m->nv + j + z.dof] * dir[2];
    }
  }
  for (int k = 0; k < n; k++) mju_cholSolve(G + k * nz, M, B + k * nz, nz);
  mju_cholSolve(g0, M, h, nz);
  mju_scl(g0, g0, -1, nz);

  // Q and r accumulate the tasks, sum of w (J qacc - a)^2 = qacc' Q qacc - 2 r' qacc + const.
  mju_zero(Q, nz * nz);
  mju_zero(r, nz);
  auto task = [&](const mjtNum* J, int stride, const double a[3], const double w[3], int rows) {
    for (int i = 0; i < rows; i++) {
      if (w[i] <= 0) continue;
      const mjtNum* Ji = J + i * stride;
      for (int p = 0; p < nz; p++) {
        if (Ji[p] == 0) continue;
        r[p] += w[i] * Ji[p] * a[i];
        for (int q = 0; q < nz; q++) Q[p * nz + q] += w[i] * Ji[p] * Ji[q];
      }
    }
  };
  double Jz[3 * nz];
  auto local = [&](const mjtNum* J) {
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < nz; j++) Jz[i * nz + j] = J[i * m->nv + z.dof + j];
  };
  auto rate = [&](double* v) {
    for (int i = 0; i < 3; i++) v[i] = mju_dot(Jz + i * nz, qv, nz);
  };
  // Planted contacts stay put; others may slide or lift, the floor only holding them up.
  for (int k = 0; k < nc; k++) {
    if (!con[k].stance) continue;
    mj_jac(m, d, jac, nullptr, con[k].p, con[k].body);
    local(jac);
    double v[3], a[3];
    rate(v);
    for (int i = 0; i < 3; i++) a[i] = -tune[kWbcContactKd] * v[i];
    const double w[3] = {tune[kWbcContactW], tune[kWbcContactW], tune[kWbcContactW]};
    task(Jz, nz, a, w, 3);
  }
  {
    mj_jacSubtreeCom(m, d, jac, z.torso);
    local(jac);
    double v[3], a[3];
    rate(v);
    const double kd = 2 * std::sqrt(g.comKp);
    for (int i = 0; i < 3; i++) a[i] = g.comKp * (g.com[i] - z.com[i]) + kd * (g.comVel[i] - v[i]);
    task(Jz, nz, a, g.comW, 3);
  }
  const int bodies[2] = {z.torso, z.pelvis};
  const double* want[2] = {g.torso, g.pelvis};
  const double wRot[2] = {g.torsoW, g.pelvisW};
  for (int b = 0; b < 2; b++) {
    if (wRot[b] <= 0) continue;
    mj_jacBody(m, d, nullptr, jacr, bodies[b]);
    local(jacr);
    double e[3], v[3], a[3];
    quatError(want[b], d->xquat + 4 * bodies[b], e);
    rate(v);
    const double kd = 2 * std::sqrt(g.rotKp);
    for (int i = 0; i < 3; i++) a[i] = g.rotKp * e[i] - kd * v[i];
    const double w[3] = {wRot[b], wRot[b], wRot[b]};
    task(Jz, nz, a, w, 3);
  }
  for (int s : {6, 9}) {
    if (!(g.flat >> s & 1)) continue;
    const int body = z.site[s];
    mj_jacBody(m, d, nullptr, jacr, body);
    local(jacr);
    const double* R = d->xmat + 9 * body;
    const double up[3] = {R[2], R[5], R[8]}, world[3] = {0, 0, 1};
    double e[3], v[3], a[3];
    mju_cross(e, up, world);
    rate(v);
    const double kd = 2 * std::sqrt(tune[kWbcFlatKp]);
    for (int i = 0; i < 3; i++) a[i] = tune[kWbcFlatKp] * e[i] - kd * v[i];
    const double w[3] = {tune[kWbcFlatW], tune[kWbcFlatW], 0};
    task(Jz, nz, a, w, 3);
  }
  for (int k = 0; k < g.npts; k++) {
    const WbcPoint& pt = g.pts[k];
    const int body = z.site[pt.site];
    double p[3];
    mju_mulMatVec3(p, d->xmat + 9 * body, pt.local);
    mju_addTo3(p, d->xpos + 3 * body);
    mj_jac(m, d, jac, nullptr, p, body);
    local(jac);
    double v[3], a[3];
    rate(v);
    const double kd = 2 * std::sqrt(tune[kWbcPointKp]);
    for (int i = 0; i < 3; i++) a[i] = tune[kWbcPointKp] * (pt.p[i] - p[i]) + kd * (pt.v[i] - v[i]);
    const double w[3] = {pt.w, pt.w, pt.w};
    task(Jz, nz, a, w, 3);
  }
  {
    const double kd = 2 * std::sqrt(g.postureKp);
    for (int a = 0; a < kActCount; a++) {
      const int j = z.jd[a] - z.dof;
      const double acc = g.postureKp * (g.q[a] - jointPos(z, a)) + kd * (g.qd[a] - qv[j]);
      Q[j * nz + j] += g.postureW[a];
      r[j] += g.postureW[a] * acc;
    }
  }

  // With qacc = G' x + g0: H = G Q G' + reg, and the linear term G (Q g0 - r).
  double Qg[nz], lin[nz];
  mju_mulMatVec(Qg, Q, g0, nz, nz);
  mju_sub(lin, Qg, r, nz);
  for (int k = 0; k < n; k++) mju_mulMatVec(QG + k * nz, Q, G + k * nz, nz, nz);
  double c[kWbcVars], lo[kWbcVars], hi[kWbcVars], x[kWbcVars];
  for (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++) H[i * n + j] = H[j * n + i] = mju_dot(G + i * nz, QG + j * nz, nz);
    c[i] = mju_dot(G + i * nz, lin, nz);
  }
  for (int a = 0; a < kActCount; a++) {
    const double cap = z.tone * z.strength[a] * kActuators[a].maxTorque;
    H[a * n + a] += tune[kWbcTorqueReg] / (kActuators[a].maxTorque * kActuators[a].maxTorque);
    lo[a] = -cap;
    hi[a] = cap;
    x[a] = clamp(z.wbcTau[a], lo[a], hi[a]);
  }
  // Each contact starts from the weights the same spot carried last solve.
  int prev[kWbcContacts];
  for (int k = 0; k < nc; k++) {
    prev[k] = -1;
    double best = 0.05;
    for (int j = 0; j < z.wbcN; j++) {
      const double dist = std::hypot(con[k].p[0] - z.wbcAt[j][0], con[k].p[1] - z.wbcAt[j][1]);
      if (z.wbcBody[j] == con[k].body && dist < best) best = dist, prev[k] = j;
    }
  }
  for (int i = kActCount; i < n; i++) {
    const WbcContact& k = con[(i - kActCount) / kWbcEdges];
    const int was = prev[(i - kActCount) / kWbcEdges];
    H[i * n + i] += (k.stance ? 1 : tune[kWbcSlideReg]) * (k.lift ? tune[kWbcLiftReg] : 1) * tune[kWbcForceReg] / (z.mass * z.mass * kGravity * kGravity);
    lo[i] = 0;
    hi[i] = 2 * z.mass * kGravity;
    x[i] = was >= 0 ? z.wbcBeta[was * kWbcEdges + (i - kActCount) % kWbcEdges] : 0;
  }
  // A loose stop: the torques only need to be good to a fraction of a percent of the gradient.
  const double tol = tune[kWbcTol] * mju_norm(c, n);
  const int ok = mju_boxQPoption(x, R, nullptr, H, c, n, lo, hi, (int)tune[kWbcIters], tol * tol, 0.5, 1e-22, 0.1, nullptr, 0);
#ifdef WBC_DEBUG_QP
  {
    double qa[nz], fz = 0, fsum[3] = {0, 0, 0};
    mju_copy(qa, g0, nz);
    for (int k = 0; k < n; k++) mju_addToScl(qa, G + k * nz, x[k], nz);
    for (int k = 0; k < nc; k++)
      for (int e = 0; e < kWbcEdges; e++) {
        const double s = e % 2 ? -1 : 1, mu = con[k].stance ? 0.8 * con[k].mu : 0;
        for (int i = 0; i < 3; i++) fsum[i] += x[kActCount + kWbcEdges * k + e] * (con[k].n[i] + s * mu * con[k].t[e / 2][i]);
      }
    fz = fsum[2];
    mj_jacSubtreeCom(m, d, jac, z.torso);
    double ca[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) for (int j = 0; j < nz; j++) ca[i] += jac[i * m->nv + z.dof + j] * qa[j];
    std::printf("  qp ok %d nc %d floor force %.0f %.0f %.0f (mg %.0f) com acc %.2f %.2f %.2f root acc %.2f %.2f %.2f\n", ok, nc, fsum[0], fsum[1], fz, z.mass * kGravity, ca[0], ca[1], ca[2], qa[0], qa[1], qa[2]);
  }
#endif
  mj_freeStack(d);
  if (ok < 0) return -1;
  z.wbcN = nc;
  for (int k = 0; k < nc; k++) {
    z.wbcBody[k] = con[k].body;
    z.wbcAt[k][0] = con[k].p[0];
    z.wbcAt[k][1] = con[k].p[1];
  }
  mju_copy(z.wbcBeta, x + kActCount, nc * kWbcEdges);
  for (int a = 0; a < kActCount; a++) {
    z.wbcTau[a] = x[a];
    const double scale = std::fmax(1e-3, z.tone * z.strength[a]);
    const double kd = tune[kWbcDamp] * kActuators[a].kd;
    cmd[a] = {jointPos(z, a), 0, kd, x[a] / scale + kd * d->qvel[z.jd[a]]};
  }
  return nc;
}

// Direction the body faces along the floor: from the hips toward the chest while the trunk is low,
// the chest's front once it is upright.
double bodyYaw(const Zombie& z) {
  double v[2] = {d->xpos[3 * z.torso] - d->xpos[3 * z.pelvis], d->xpos[3 * z.torso + 1] - d->xpos[3 * z.pelvis + 1]};
  if (std::hypot(v[0], v[1]) < 0.15) {
    const double* T = d->xmat + 9 * z.torso;
    v[0] = T[0];
    v[1] = T[3];
  }
  return std::atan2(v[1], v[0]);
}

// World point at (fwd, left, up) from p in the frame of yaw.
void offset(const double p[3], double yaw, double fwd, double left, double up, double out[3]) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  out[0] = p[0] + c * fwd - s * left;
  out[1] = p[1] + s * fwd + c * left;
  out[2] = p[2] + up;
}

// The arms take up poses relative to the chest, not spots on the floor: an elbow or hand that
// meets the floor on its way there pushes the chest up. u = 0 is up on the forearms with the
// elbows under the shoulders; u = 1 is arms straight under the shoulders.
void pushArm(Zombie& z, int side, double u, Muscle cmd[kActCount]) {
  const double out = side == 0 ? -1 : 1;
  const double ahead = tune[kPressFwd];
  const double sphinx[3] = {0.28, out * 0.12, 0.22}, straight[3] = {std::sqrt(0.3 - ahead * ahead), out * tune[kPressWide], ahead};
  const double elbow[3] = {0.28, out * 0.14, -0.02 * (1 - u) + 0.1 * u};
  double rel[3], local[3];
  for (int i = 0; i < 3; i++) rel[i] = sphinx[i] + u * (straight[i] - sphinx[i]);
  fromShoulder(z, side, rel, local);
  armIK(z, side, local, elbow);
  holdArm(z, side, tune[kArmStiff], cmd);
}

void legPose(int side, double hipX, double hipY, double knee, double ankle, Muscle cmd[kActCount]) {
  const int o = side * kLegStride;
  cmd[kHipXR + o].target = hipX;
  cmd[kHipZR + o].target = 0;
  cmd[kHipYR + o].target = hipY;
  cmd[kKneeR + o].target = knee;
  cmd[kAnkYR + o].target = ankle;
  cmd[kAnkXR + o].target = 0;
}






// Get-ups played from keys. Each key is a whole-body pose from a few numbers: its duration; per leg
// hip flexion, knee, ankle and hip spread; abdomen flexion, twist and side bend, neck flexion; and
// where each hand goes from its shoulder (forward, outward, up in the chest's frame, by IK). The
// muscles carry the body on the key's supports by whole-body statics (statics()), so the pose
// follows the keys instead of sagging, and a few servos act through those statics: the COM over
// the supports, its height, and the pelvis lean. A spec holds one key per line as name=value, a
// name without _r or _l setting both sides (hand=f,o,u), values carried from the key before:
//   sup=h,k,f,b[,t]  weight shares on hands, knees, feet, buttocks, trunk
//   com=kp comto=g   spring per kg pulling the COM over the supports (comto: one group only)
//   comz=z pitch=r   COM height and pelvis lean goals (pitch=99: none)
//   legs=s           leg stiffness share; until=b: hold the key, up to 2 s more, until bal < b
// then optional goals after `|` the pose must meet when the key ends: chest>0.3, pelvis>0.4,
// up>0.5, fwd<0.2, bal<0.05 (COM to the middle of the feet). A line starting with `!` is played
// but not searched (optimize/dwopt ffcem).
enum KeyParam : int {
  kpDur, kpHipYR, kpKneeR, kpAnkleR, kpHipXR, kpHipYL, kpKneeL, kpAnkleL, kpHipXL,
  kpAbdY, kpAbdZ, kpAbdX, kpNeckY, kpHipZR, kpHipZL, kpHandR, kpHandL = kpHandR + 3, kKP = kpHandL + 3
};
const char* const kKPNames[kKP] = {"dur", "hip_y_r", "knee_r", "ankle_y_r", "hip_x_r", "hip_y_l", "knee_l", "ankle_y_l", "hip_x_l", "abdomen_y",
                                   "abdomen_z", "abdomen_x", "neck_y", "hip_z_r", "hip_z_l", "hf_r", "ho_r", "hu_r", "hf_l", "ho_l", "hu_l"};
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
  double sup[5] = {0, 0, 0, 0, 0};
  double comKp = 0;
  double comZ = 0;
  double pitch = 99;
  double turn = 0;  // with pitch: the trunk turned about its own length, rad (turn=; supine pi/2 is on the left side)
  double legStiff = 1;
  int comTo = -1;
  double untilBal = 0;
  double shin = 99, foot = 99;  // shin and foot pitch goals the knee and ankle follow (99: none)
  double armStiff = 1;          // arm muscles' share of their table stiffness (arms=)
};

int keyParam(const std::string& name) {
  for (int i = 0; i < kKP; i++)
    if (name == kKPNames[i]) return i;
  return -1;
}

// Parses a spec; returns an empty list and names the problem in *err when it cannot.
std::vector<KeySpec> parseKeys(const std::string& text, std::string* err = nullptr) {
  std::vector<KeySpec> keys;
  double p[kKP] = {0.6};
  for (int i = kpHandR; i < kKP; i += 3) p[i] = 0.1, p[i + 1] = 0.1, p[i + 2] = -0.4;
  KeySpec carried;
  size_t at = 0;
  while (at < text.size()) {
    size_t end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(at, end - at);
    at = end + 1;
    line = line.substr(0, line.find('#'));
    const size_t first = line.find_first_not_of(" \t");
    if (first == std::string::npos) continue;
    KeySpec k = carried;
    k.goals.clear();
    k.fixed = false;
    k.untilBal = 0;
    if (line[first] == '!') k.fixed = true, line[first] = ' ';
    const size_t bar = line.find('|');
    const std::string pose = line.substr(0, bar), goals = bar == std::string::npos ? "" : line.substr(bar + 1);
    auto words = [](const std::string& s) {
      std::vector<std::string> out;
      size_t i = 0;
      while (true) {
        i = s.find_first_not_of(" \t\r", i);
        if (i == std::string::npos) break;
        const size_t j = s.find_first_of(" \t\r", i);
        out.push_back(s.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j;
      }
      return out;
    };
    for (const std::string& item : words(pose)) {
      const std::string name = item.substr(0, item.find('=')), val = item.substr(item.find('=') + 1);
      const double x = std::atof(val.c_str());
      if (name == "sup") {
        for (double& s : k.sup) s = 0;
        std::sscanf(val.c_str(), "%lf,%lf,%lf,%lf,%lf", &k.sup[0], &k.sup[1], &k.sup[2], &k.sup[3], &k.sup[4]);
      } else if (name == "com") {
        k.comKp = x;
      } else if (name == "comto") {
        k.comTo = (int)x;
      } else if (name == "comz") {
        k.comZ = x;
      } else if (name == "turn") {
        k.turn = x;
      } else if (name == "pitch") {
        k.pitch = x;
      } else if (name == "legs") {
        k.legStiff = x;
      } else if (name == "until") {
        k.untilBal = x;
      } else if (name == "arms") {
        k.armStiff = x;
      } else if (name == "shin") {
        k.shin = x;
      } else if (name == "foot") {
        k.foot = x;
      } else if (name == "hand" || name == "hand_r" || name == "hand_l") {
        for (int i : {kpHandR, kpHandL}) {
          if ((name == "hand_r" && i != kpHandR) || (name == "hand_l" && i != kpHandL)) continue;
          std::sscanf(val.c_str(), "%lf,%lf,%lf", &p[i], &p[i + 1], &p[i + 2]);
        }
      } else if (keyParam(name) >= 0) {
        p[keyParam(name)] = x;
      } else if (keyParam(name + "_r") >= 0) {
        p[keyParam(name + "_r")] = p[keyParam(name + "_l")] = x;
      } else {
        if (err) *err = "unknown key value " + name;
        return {};
      }
    }
    for (int i = 0; i < kKP; i++) k.p[i] = p[i];
    for (const std::string& g : words(goals)) {
      const size_t op = g.find_first_of("<>");
      int fi = 0;
      while (fi < kfCount && g.substr(0, op) != kKFNames[fi]) fi++;
      if (op == std::string::npos || fi == kfCount) {
        if (err) *err = "unknown goal " + g;
        return {};
      }
      k.goals.push_back({fi, g[op] == '>', std::atof(g.c_str() + op + 1)});
    }
    carried = k;
    keys.push_back(k);
  }
  return keys;
}

void keyPose(const Zombie& z, const double p[kKP], double q[kActCount]) {
  for (int a = 0; a < kActCount; a++) q[a] = 0;
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride, b = side * 4;
    q[kHipYR + o] = p[kpHipYR + b];
    q[kKneeR + o] = p[kpKneeR + b];
    q[kAnkYR + o] = p[kpAnkleR + b];
    q[kHipXR + o] = p[kpHipXR + b];
    q[kHipZR + o] = p[kpHipZR + side];
  }
  q[kAbdY] = p[kpAbdY];
  q[kAbdZ] = p[kpAbdZ];
  q[kAbdX] = p[kpAbdX];
  q[kNeckY] = p[kpNeckY];
  Zombie zz = z;
  for (int side = 0; side < 2; side++) {
    for (int k = 0; k < kArmDof; k++) zz.armQ[side][k] = 0;
    const double* h = p + (side == 0 ? kpHandR : kpHandL);
    const double rel[3] = {h[0], side == 0 ? -h[1] : h[1], h[2]};
    double local[3];
    fromShoulder(zz, side, rel, local);
    for (int it = 0; it < 40; it++) armIK(zz, side, local);
    for (int k = 0; k < kArmDof; k++) q[kArmActs[side][k]] = zz.armQ[side][k];
  }
}

// Support group of a body: 0 hands and forearms, 1 knees (shins, thighs), 2 feet, 3 buttocks
// (pelvis, waist), 4 the rest of the trunk, head and upper arms.
int supGroup(int body) {
  static const int kGroup[] = {4, 4, 3, 3, 1, 1, 2, 1, 1, 2, 4, 0, 0, 4, 0, 0};
  return kGroup[bodySite[body]];
}

double feetMiddle(const Zombie& z, int i) {
  double c = 0;
  for (int side = 0; side < 2; side++) c += 0.5 * (d->xpos[3 * z.foot[side] + i] + 0.035 * d->xmat[9 * z.foot[side] + 3 * i]);
  return c;
}

double keyFeature(const Zombie& z, int f) {
  switch (f) {
    case kfChest: return d->xpos[3 * z.torso + 2];
    case kfPelvis: return d->xpos[3 * z.pelvis + 2];
    case kfUp: return d->xmat[9 * z.torso + 8];
    case kfFwd: return d->xmat[9 * z.torso + 6];
    default: return std::hypot(z.com[0] - feetMiddle(z, 0), z.com[1] - feetMiddle(z, 1));
  }
}

// How far the pose is from meeting a goal, 0 when it does.
double keyMiss(const Zombie& z, const KeyGoal& g) {
  const double v = keyFeature(z, g.f);
  return std::fmax(0, g.above ? g.v - v : v - g.v);
}

void slerp(const double a[4], const double b[4], double t, double out[4]) {
  double dot = 0, bb[4];
  for (int i = 0; i < 4; i++) dot += a[i] * b[i];
  for (int i = 0; i < 4; i++) bb[i] = dot < 0 ? -b[i] : b[i];
  dot = std::fabs(dot);
  if (dot > 0.9995) {
    for (int i = 0; i < 4; i++) out[i] = a[i] + t * (bb[i] - a[i]);
  } else {
    const double th = std::acos(dot), sa = std::sin((1 - t) * th) / std::sin(th), sb = std::sin(t * th) / std::sin(th);
    for (int i = 0; i < 4; i++) out[i] = sa * a[i] + sb * bb[i];
  }
  mju_normalize4(out);
}

struct KeyPlay {
  const std::vector<KeySpec>* keys;
  int key;   // keys->size() once the last key is being held
  int step;  // control steps into the key
  double prev[kActCount], to[kActCount], prevSup[5];
  double comZ0, yaw;
  double trunk0[4];  // pelvis orientation as the key began
  double shin0[2], foot0[2];
};

// Forward tilt of a body's frame toward heading yaw: for the legs, the joint angles summed down
// the chain from the pelvis (thigh = pelvis + hip_y, shin = thigh - knee, foot = shin + ankle_y).
double bodyPitch(int body, double yaw) {
  const double* P = d->xmat + 9 * body;
  return std::atan2(P[2] * std::cos(yaw) + P[5] * std::sin(yaw), P[8]);
}
double pelvisPitch(const Zombie& z, double yaw) { return bodyPitch(z.pelvis, yaw); }

void keyEnter(const Zombie& z, KeyPlay& kp, int key) {
  const std::vector<KeySpec>& keys = *kp.keys;
  if (key > 0) {
    for (int a = 0; a < kActCount; a++) kp.prev[a] = kp.to[a];
    for (int g = 0; g < 5; g++) kp.prevSup[g] = keys[key - 1].sup[g];
  }
  kp.key = key;
  kp.step = 0;
  keyPose(z, keys[std::min(key, (int)keys.size() - 1)].p, kp.to);
  kp.comZ0 = z.com[2];
  mju_copy4(kp.trunk0, d->xquat + 4 * z.pelvis);
  for (int side = 0; side < 2; side++) {
    kp.shin0[side] = bodyPitch(z.shin[side], kp.yaw);
    kp.foot0[side] = bodyPitch(z.foot[side], kp.yaw);
  }
}

void keyBegin(const Zombie& z, const std::vector<KeySpec>& keys, KeyPlay& kp) {
  kp.keys = &keys;
  for (int a = 0; a < kActCount; a++) kp.prev[a] = jointPos(z, a);
  for (int g = 0; g < 5; g++) kp.prevSup[g] = keys[0].sup[g];
  kp.yaw = bodyYaw(z);
  keyEnter(z, kp, 0);
}

// One control step of the keys: joint targets and the statics torques. Returns true when this step
// finished a key (kp.key has moved on; the key before it is the one whose goals are due).
bool keyStep(const Zombie& z, KeyPlay& kp, Muscle cmd[kActCount], double tau[kActCount]) {
  const std::vector<KeySpec>& keys = *kp.keys;
  const bool held = kp.key >= (int)keys.size();
  const KeySpec& key = keys[held ? keys.size() - 1 : kp.key];
  const double dur = clamp(key.p[kpDur], 0.2, 3);
  const int steps = (int)std::lround(dur / m->opt.timestep);
  const double x = held ? 1 : std::fmin(1.0, (kp.step + 1) * m->opt.timestep / dur), w = x * x * (3 - 2 * x);
  for (int a = 0; a < kActCount; a++) cmd[a] = {kp.prev[a] + w * (kp.to[a] - kp.prev[a]), kActuators[a].kp, kActuators[a].kd, 0};
  // A shin or foot held at a lean: the knee or ankle follows whatever the segment above does.
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    if (key.shin < 50) {
      const double goal = kp.shin0[side] + w * (key.shin - kp.shin0[side]);
      cmd[kKneeR + o].target = bodyPitch(m->body_parentid[z.shin[side]], kp.yaw) - goal;
    }
    if (key.foot < 50) {
      const double goal = kp.foot0[side] + w * (key.foot - kp.foot0[side]);
      cmd[kAnkYR + o].target = goal - bodyPitch(z.shin[side], kp.yaw);
    }
  }
  double sw[5], F[3] = {0, 0, 0}, M[3] = {0, 0, 0};
  for (int g = 0; g < 5; g++) sw[g] = held ? key.sup[g] : kp.prevSup[g] + w * (key.sup[g] - kp.prevSup[g]);
  auto share = [&](int body) { return sw[supGroup(body)]; };
  if (key.comKp > 0) {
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
      // No more than the floor's grip can give: a fifth of the weight sideways.
      const double most = 0.2 * z.mass * kGravity, now = std::hypot(F[0], F[1]);
      if (now > most) F[0] *= most / now, F[1] *= most / now;
    }
  }
  if (key.comZ > 0) {
    constexpr double kz = 30;
    const double goal = kp.comZ0 + w * (key.comZ - kp.comZ0);
    F[2] = z.mass * (kz * (goal - z.com[2]) - 2 * std::sqrt(kz) * z.vel[2]);
  }
  if (key.pitch < 50) {
    // The pelvis turns from how it lay as the key began to the key's lean and turn.
    constexpr double kr = 300;
    double qYaw[4], qPitch[4], qTurn[4], qGoal[4], q[4], qWant[4], qInv[4], qErr[4], err[3];
    const double yAxis[3] = {0, 1, 0}, zAxis[3] = {0, 0, 1};
    yawQuat(qYaw, kp.yaw);
    mju_axisAngle2Quat(qPitch, yAxis, key.pitch);
    mju_axisAngle2Quat(qTurn, zAxis, key.turn);
    mju_mulQuat(q, qYaw, qPitch);
    mju_mulQuat(qGoal, q, qTurn);
    slerp(kp.trunk0, qGoal, w, qWant);
    mju_negQuat(qInv, d->xquat + 4 * z.pelvis);
    mju_mulQuat(qErr, qWant, qInv);
    if (qErr[0] < 0) mju_scl(qErr, qErr, -1, 4);
    mju_quat2Vel(err, qErr, 1);
    const double* spin = d->cvel + 6 * z.pelvis;
    // A torque on the pelvis itself (steerPelvis asks it of the hips, which turn the pelvis the other way).
    for (int i = 0; i < 3; i++) M[i] = kr * err[i] - 0.15 * kr * spin[i];
  }
  statics(z, share, F, tau, nullptr, M);
  if (key.sup[2] > 0.5) {
    // On its feet: the shins lean back as the COM drifts ahead of them (the ankle strategy).
    const double c = std::cos(kp.yaw), s = std::sin(kp.yaw);
    const double e = (z.com[0] - feetMiddle(z, 0)) * c + (z.com[1] - feetMiddle(z, 1)) * s, ev = z.vel[0] * c + z.vel[1] * s;
    for (int side = 0; side < 2; side++) cmd[kAnkYR + side * kLegStride].target += 3 * e + ev;
  }
  for (int side = 0; side < 2; side++)
    for (int a = kHipXR + side * kLegStride; a <= kAnkXR + side * kLegStride; a++) cmd[a].kp *= key.legStiff, cmd[a].kd *= key.legStiff;
  for (int side = 0; side < 2; side++)
    for (int a : kArmActs[side]) cmd[a].kp *= key.armStiff, cmd[a].kd *= key.armStiff;
  if (held) return false;
  kp.step++;
  const bool late = kp.step >= steps;
  const bool waited = key.untilBal <= 0 || keyFeature(z, kfBal) < key.untilBal || kp.step >= steps + (int)std::lround(2 / m->opt.timestep);
  if (late && waited) {
    keyEnter(z, kp, kp.key + 1);
    return true;
  }
  return false;
}

// The stage that matches the pose the body is in now.
// ---- Get-up by tracking a human reference ----
// The reference (core/getup.h, baked by `dwopt bake` from keys authored against CMU motion capture) gives at each moment a
// whole-body pose: joints, chest orientation, COM and where each body part is. The whole-body QP
// tracks it: the COM and the trunk's orientation as tasks, the hands, feet and knees as points,
// the joints as posture. Horizontal goals are carried over from the reference relative to the
// body parts that bear weight in both, and the reference's heading turns to match the body's, so
// a start that lies elsewhere or faces another way follows the same motion. The reference's clock
// runs only as fast as the body keeps up with it: a body that lags slows it, as a hurt person
// pauses and gathers before the next push, and a body that cannot follow gives the attempt up.

// Left-right mirror of a pose: sides swap, and the joints whose axes lie in the mirror plane turn
// the other way.
void mirrorPose(const double q[kActCount], const double torso[4], double mq[kActCount], double mt[4]) {
  for (int a = 0; a < kActCount; a++) mq[a] = q[a];
  for (int a = kHipXR; a < kHipXL; a++) std::swap(mq[a], mq[a + kLegStride]);
  for (int k = 0; k < kArmDof; k++) std::swap(mq[kArmActs[0][k]], mq[kArmActs[1][k]]);
  for (int a : {kAbdZ, kAbdX, kSh3R, kSh3L, kNeckX, kNeckZ}) mq[a] = -mq[a];
  mt[0] = torso[0];
  mt[1] = -torso[1];
  mt[2] = torso[2];
  mt[3] = -torso[3];
}

int siteMirror(int s) {
  const std::string name = kBodyLimbs[s].body;
  std::string other = name;
  if (name.find("right") != std::string::npos) other.replace(name.find("right"), 5, "left");
  else if (name.find("left") != std::string::npos) other.replace(name.find("left"), 4, "right");
  for (int k = 0; k < kSites; k++)
    if (other == kBodyLimbs[k].body) return k;
  return s;
}

struct RefPose {
  double q[kActCount], qd[kActCount], torso[4], pelvis[4], com[3], site[kSites][3];
  unsigned touch;
};

double refDuration(int clip) { return (kRefClips[clip].n - 1) / (double)kRefRate; }
constexpr int kRefClipCount = sizeof(kRefClips) / sizeof(kRefClips[0]);

// The reference at t s, mirrored if asked; qd is the joints' rate at the reference's own pace.
void refSample(int clip, bool mirror, double t, RefPose& out) {
  const RefClip& c = kRefClips[clip];
  const double f = clamp(t * kRefRate, 0, c.n - 1);
  const int i = std::min((int)f, c.n - 2 < 0 ? 0 : c.n - 2), j = std::min(i + 1, c.n - 1);
  const double u = f - i;
  const RefFrame &A = c.f[i], &B = c.f[j];
  double q[kActCount], ta[4], tb[4], torso[4];
  for (int a = 0; a < kActCount; a++) {
    q[a] = A.q[a] + u * (B.q[a] - A.q[a]);
    out.qd[a] = (B.q[a] - A.q[a]) * kRefRate;
  }
  for (int k = 0; k < 4; k++) ta[k] = A.torso[k], tb[k] = B.torso[k];
  slerp(ta, tb, u, torso);
  for (int k = 0; k < 4; k++) ta[k] = A.pelvis[k], tb[k] = B.pelvis[k];
  slerp(ta, tb, u, out.pelvis);
  for (int k = 0; k < 3; k++) out.com[k] = A.com[k] + u * (B.com[k] - A.com[k]);
  for (int s = 0; s < kSites; s++)
    for (int k = 0; k < 3; k++) out.site[s][k] = A.site[s][k] + u * (B.site[s][k] - A.site[s][k]);
  out.touch = u > 0 ? A.touch & B.touch : A.touch;
  if (!mirror) {
    mju_copy(out.q, q, kActCount);
    mju_copy4(out.torso, torso);
    return;
  }
  double qd[kActCount], unused[4];
  mirrorPose(q, torso, out.q, out.torso);
  mirrorPose(out.qd, torso, qd, unused);
  mju_copy(out.qd, qd, kActCount);
  out.pelvis[1] = -out.pelvis[1];
  out.pelvis[3] = -out.pelvis[3];
  out.com[1] = -out.com[1];
  double site[kSites][3];
  unsigned touch = 0;
  for (int s = 0; s < kSites; s++) {
    const int o = siteMirror(s);
    site[o][0] = out.site[s][0];
    site[o][1] = -out.site[s][1];
    site[o][2] = out.site[s][2];
    if (out.touch >> s & 1) touch |= 1u << o;
  }
  std::memcpy(out.site, site, sizeof(site));
  out.touch = touch;
}

// Turn about the vertical that best lays the reference's trunk onto the body's.
// The turn about the vertical that best carries the reference's `want` orientation onto the body's.
double refHeading(const double want[4], int body) {
  double R[9], N[4];
  mju_quat2Mat(R, want);
  const double* A = d->xmat + 9 * body;
  // N = R_ref R_act' restricted to the xy block.
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      double v = 0;
      for (int k = 0; k < 3; k++) v += R[3 * i + k] * A[3 * j + k];
      N[2 * i + j] = v;
    }
  return std::atan2(N[1] - N[2], N[0] + N[3]);
}

void rotateZ(double yaw, const double v[3], double out[3]) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  const double x = c * v[0] - s * v[1], y = s * v[0] + c * v[1];
  out[0] = x;
  out[1] = y;
  out[2] = v[2];
}

double siteLowNow(int body) {
  double low = 1e9;
  for (int g = m->body_geomadr[body]; g < m->body_geomadr[body] + m->body_geomnum[body]; g++) {
    double bottom = d->geom_xpos[3 * g + 2] - m->geom_size[3 * g];
    if (m->geom_type[g] == mjGEOM_CAPSULE) bottom -= m->geom_size[3 * g + 1] * std::fabs(d->geom_xmat[9 * g + 8]);
    low = std::fmin(low, bottom);
  }
  return low;
}

// Pulls a point (xy) into the convex hull of the support points, then `margin` further toward their
// middle, so a COM goal never asks the body to balance outside what holds it.
void intoSupport(const double (*pts)[2], int n, double margin, double p[2]) {
  if (n == 0) return;
  double c[2] = {0, 0};
  for (int i = 0; i < n; i++) c[0] += pts[i][0] / n, c[1] += pts[i][1] / n;
  // Gift-wrapped hull, counterclockwise.
  int hull[64], h = 0, start = 0;
  for (int i = 1; i < n; i++)
    if (pts[i][0] < pts[start][0] || (pts[i][0] == pts[start][0] && pts[i][1] < pts[start][1])) start = i;
  int cur = start;
  do {
    hull[h++] = cur;
    int next = (cur + 1) % n;
    for (int i = 0; i < n; i++) {
      const double cross = (pts[next][0] - pts[cur][0]) * (pts[i][1] - pts[cur][1]) - (pts[next][1] - pts[cur][1]) * (pts[i][0] - pts[cur][0]);
      if (cross < 0) next = i;
    }
    cur = next;
  } while (cur != start && h < 64);
  bool inside = h >= 3;
  for (int k = 0; k < h && inside; k++) {
    const double* a = pts[hull[k]];
    const double* b = pts[hull[(k + 1) % h]];
    if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0) inside = false;
  }
  if (!inside) {
    double best = 1e9, q[2] = {p[0], p[1]};
    for (int k = 0; k < h; k++) {
      const double* a = pts[hull[k]];
      const double* b = pts[hull[(k + 1) % h]];
      const double ab[2] = {b[0] - a[0], b[1] - a[1]}, len = ab[0] * ab[0] + ab[1] * ab[1];
      const double u = len > 0 ? clamp(((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len, 0, 1) : 0;
      const double x = a[0] + u * ab[0], y = a[1] + u * ab[1], dd = std::hypot(p[0] - x, p[1] - y);
      if (dd < best) best = dd, q[0] = x, q[1] = y;
    }
    p[0] = q[0];
    p[1] = q[1];
  }
  double edge = 0;
  if (inside) {
    edge = 1e9;
    for (int k = 0; k < h; k++) {
      const double* a = pts[hull[k]];
      const double* b = pts[hull[(k + 1) % h]];
      const double len = std::hypot(b[0] - a[0], b[1] - a[1]);
      if (len > 0) edge = std::fmin(edge, ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / len);
    }
  }
  const double toward = std::hypot(c[0] - p[0], c[1] - p[1]);
  if (edge < margin && toward > 0) {
    const double k = std::fmin(margin - edge, toward) / toward;
    p[0] += k * (c[0] - p[0]);
    p[1] += k * (c[1] - p[1]);
  }
}

constexpr double kRefContact = 0.05;  // a body part this near the floor can bear weight
constexpr double kRefReach = 0.12;  // a reference part on the floor that is this low is put down, not just leaving
constexpr int kRefPointSites[kWbcPoints] = {12, 15, 5, 8, 6, 9};  // hands, shins (knees), feet

void trackBegin(Zombie& z, int clip, bool mirror, double t0) {
  z.refClip = clip;
  z.refMirror = mirror;
  z.refT = t0;
  z.refStall = 0;
  z.refStance = 0;
  z.refHand = 0;
  z.refGoal[0] = z.com[0];
  z.refGoal[1] = z.com[1];
  z.refHold = (int)(&z - zombies.data()) % (int)tune[kTrackEvery];  // spreads the solves over steps
  z.refWaiting = false;
  for (double& t : z.wbcTau) t = 0;
  z.wbcN = 0;
}

// The support polygon of the given parts as the floor sees them now.
int supportPoints(const Zombie& z, unsigned parts, double (*pts)[2]) {
  WbcContact sup[kWbcContacts];
  const int n = wbcContacts(z, parts, parts, sup, kRefContact);
  for (int k = 0; k < n; k++) pts[k][0] = sup[k].p[0], pts[k][1] = sup[k].p[1];
  return n;
}

// The moment from `from` to `to` in a reference whose trunk lies most like the body's; returns how
// unlike.
double refSeek(const Zombie& z, int clip, bool mirror, double from, double to, double& at) {
  double best = 1e9;
  at = from;
  for (double t = from; t <= to; t += 0.1) {
    RefPose ref;
    refSample(clip, mirror, t, ref);
    double qy[4], q[4], e[3];
    yawQuat(qy, refHeading(ref.torso, z.torso));
    mju_mulQuat(q, qy, ref.torso);
    quatError(q, d->xquat + 4 * z.torso, e);
    const double cost = mju_norm3(e) + 2 * std::fabs(ref.com[2] - z.com[2]);
    if (cost < best) best = cost, at = t;
  }
  return best;
}

constexpr unsigned kFeetTouch = 1u << 6 | 1u << 9, kBearTouch = kFeetTouch | 1u << 12 | 1u << 15;

// When a reference first has the body on exactly these parts.
double refMark(int clip, unsigned touch) {
  const RefClip& c = kRefClips[clip];
  for (int i = 0; i < c.n; i++)
    if (c.f[i].touch == touch) return i / (double)kRefRate;
  return refDuration(clip);
}

// Picks the reference, side and moment that match the body now, up to the bear. With `onward`, the
// route it is on may only go forward: a body that fell behind takes another way up rather than
// replaying the same move.
void trackRoute(Zombie& z, bool onward) {
  double best = 1e9, t0 = 0;
  int clip = 0;
  bool mirror = false;
  for (int c = 0; c < kRefClipCount; c++)
    for (int mi = 0; mi < 2; mi++) {
      const bool same = onward && c == z.refClip && mi == z.refMirror;
      double t;
      const double cost = refSeek(z, c, mi, same ? z.refT : 0, refMark(c, kBearTouch), t);
      if (cost < best) best = cost, t0 = t, clip = c, mirror = mi;
    }
  if (onward && clip == z.refClip && mirror == z.refMirror) {
    z.refT = t0;
    return;
  }
  trackBegin(z, clip, mirror, t0);
}

// One step of the tracked get-up; false when the solve fails.
//
// The reference gives the joints' posture and the chest's orientation. Where the hands, knees and
// feet go is read off the body itself: each goes where the reference puts it relative to the hips
// (legs) or chest (arms), past the bear the feet under the COM, so a body lying a little differently
// reaches from where it is. The COM goes where the support allows. On the floor the clock runs on
// time, so rolls and pushes keep their momentum; past the bear it waits at a handover (a part the
// motion needs is not down yet, or weight is about to come off a part while the COM is not over what
// stays), and a wait longer than kTrackStuck, or a trunk far behind, takes another route.
bool trackStep(Zombie& z, Muscle cmd[kActCount]) {
  const double dt = m->opt.timestep;
  // The solve runs every few steps; between solves the joints keep its torques.
  if (z.refHold > 0) {
    z.refHold--;
    for (int a = 0; a < kActCount; a++) {
      const double scale = std::fmax(1e-3, z.tone * z.strength[a]);
      const double kd = tune[kWbcDamp] * kActuators[a].kd;
      cmd[a] = {jointPos(z, a), 0, kd, z.wbcTau[a] / scale + kd * d->qvel[z.jd[a]]};
    }
    if (!z.refWaiting) z.refT += dt / tune[kTrackSlow];
    z.refStall = z.refWaiting ? z.refStall + dt : 0;
    return true;
  }
  z.refHold = (int)tune[kTrackEvery] - 1;
  RefPose ref, soon, landed, earlier;
  refSample(z.refClip, z.refMirror, z.refT, ref);
  refSample(z.refClip, z.refMirror, z.refT + tune[kTrackAhead], soon);
  refSample(z.refClip, z.refMirror, z.refT - tune[kTrackLand], landed);
  refSample(z.refClip, z.refMirror, z.refT - 4 * tune[kTrackLand], earlier);
  // The arms reach where the chest faces, the legs where the hips face: either may twist.
  const double bear = refMark(z.refClip, kBearTouch);
  const double yaw = refHeading(ref.torso, z.torso), hipYaw = refHeading(ref.pelvis, z.pelvis);
  double site[kSites][3];
  for (int s = 0; s < kSites; s++) rotateZ(yaw, ref.site[s], site[s]);
  double low[kSites], goal[kSites][3];
  unsigned down = 0;
  for (int s = 0; s < kSites; s++) {
    low[s] = siteLowNow(z.site[s]);
    if (low[s] < kRefContact) down |= 1u << s;
    const int anchor = s >= 10 ? 0 : 3;  // arms from the chest, the rest from the pelvis
    const double* at = d->xpos + 3 * z.site[anchor];
    double rel[3];
    mju_sub3(rel, ref.site[s], ref.site[anchor]);
    // Off the hands, the feet step in under where the COM has to end up, not under the hips.
    if ((s == 6 || s == 9) && z.refT >= bear) {
      at = z.com;
      mju_sub3(rel, ref.site[s], ref.com);
    }
    rotateZ(anchor ? hipYaw : yaw, rel, rel);
    for (int i = 0; i < 2; i++) goal[s][i] = at[i] + rel[i];
    goal[s][2] = site[s][2];
  }
  // A part landing far from where the body would put it is in the wrong spot: it lifts and moves.
  unsigned misplaced = 0;
  int slip = -1;
  double worst = 0;
  for (int s : kRefPointSites) {
    const double* p = d->xpos + 3 * z.site[s];
    const double off = std::hypot(p[0] - goal[s][0], p[1] - goal[s][1]);
    const bool latched = z.refStance >> s & 1;
    if (!(z.refT >= bear || ((unsigned)tune[kTrackReplace] >> s & 1))) continue;
    // Planted, it stays unless the body has moved on so far that it no longer reaches: then it steps
    // (a foot) or walks in (a hand).
    if (!latched && off > tune[kTrackPlaced]) misplaced |= 1u << s;
    if (latched && z.refT >= bear && off - tune[kTrackSlip] > worst) worst = off - tune[kTrackSlip], slip = s;
  }
  // One at a time, and not while another is moving.
  if (slip >= 0 && !(misplaced & down & ref.touch)) misplaced |= 1u << slip;
  // The hands come off only once the COM is over the feet; until then they stay down and the
  // reference waits for the body to shift back.
  unsigned held = 0;
  if (z.refT >= bear && (down & kFeetTouch) == kFeetTouch) {
    double feet[kWbcContacts][2], over[2] = {z.com[0], z.com[1]};
    const int nf = supportPoints(z, kFeetTouch, feet);
    intoSupport(feet, nf, tune[kTrackMargin], over);
    if (std::hypot(over[0] - z.com[0], over[1] - z.com[1]) > 1e-3) held = down & (1u << 12 | 1u << 15) & ~ref.touch & ~misplaced;
  }
  ref.touch |= held;
  // Once planted it stays planted while the reference has it down: the body moves over it.
  const unsigned stance = down & ref.touch & ~misplaced;
  z.refStance = stance;

  WbcGoal g{};
  // The COM over what will hold it a moment from now, but not before that is down.
  double pts[kWbcContacts][2];
  const unsigned ready = down & ~misplaced, next = soon.touch & ~ready ? stance : ready & soon.touch;
  const int ns = supportPoints(z, next ? next : stance, pts);
  double over[2] = {z.com[0], z.com[1]};
  intoSupport(pts, ns, 0, over);
  const double outside = std::hypot(over[0] - z.com[0], over[1] - z.com[1]);
  g.com[0] = z.com[0];
  g.com[1] = z.com[1];
  intoSupport(pts, ns, tune[kTrackMargin], g.com);
  // ...and toward its middle, where a push either way still has room.
  if (ns > 0) {
    double mid[2] = {0, 0};
    for (int k = 0; k < ns; k++) mid[0] += pts[k][0] / ns, mid[1] += pts[k][1] / ns;
    for (int i = 0; i < 2; i++) g.com[i] += tune[kTrackCentre] * (mid[i] - g.com[i]);
  }
  const double ease = clamp(dt / tune[kTrackEase], 0, 1);
  for (int i = 0; i < 2; i++) g.com[i] = z.refGoal[i] += ease * (g.com[i] - z.refGoal[i]);
  // Height is asked for a little at a time: a big height error would otherwise outweigh balance.
  g.com[2] = z.com[2] + clamp(ref.com[2] - z.com[2], -tune[kTrackRiseStep], tune[kTrackRiseStep]);
  g.comW[0] = g.comW[1] = tune[kTrackComW];
  g.comW[2] = tune[kTrackComZW];
  g.comKp = tune[kTrackComKp];
  double qy[4];
  yawQuat(qy, yaw);
  mju_mulQuat(g.torso, qy, ref.torso);
  mju_mulQuat(g.pelvis, qy, ref.pelvis);
  // Strong on the floor, where turning the trunk is what rolls the body; light once up on its limbs.
  g.torsoW = ref.com[2] < tune[kTrackLowCom] ? tune[kTrackRotW] : tune[kTrackRotUpW];
  g.pelvisW = tune[kTrackPelvisW];
  g.rotKp = tune[kTrackRotKp];
  for (int a = 0; a < kActCount; a++) {
    g.q[a] = ref.q[a];
    g.postureW[a] = tune[kTrackPostureW];
  }
  // An arm that is not holding the body up keeps to the reference's pose instead of drifting.
  for (int side = 0; side < 2; side++)
    if (!(ref.touch >> (side ? 15 : 12) & 1))
      for (int a : kArmActs[side]) g.postureW[a] = tune[kTrackArmW];
  g.postureKp = tune[kTrackPostureKp];
  for (int s = 0; s < kSites; s++)
    if (low[s] < kWbcNear) g.load |= 1u << s;
  g.stance = stance;
  g.flat = stance & (1u << 6 | 1u << 9);
  for (int s : kRefPointSites) {
    if (stance >> s & 1) continue;
    WbcPoint& pt = g.pts[g.npts++];
    pt.site = s;
    mju_copy3(pt.p, goal[s]);
    pt.w = tune[kTrackPointW];
    // Off the floor in the reference, or down in the wrong spot: its weight comes off, and a
    // misplaced one lifts clear to move rather than drag.
    if (!(ref.touch >> s & 1)) {
      g.lift |= 1u << s;
    } else if (down >> s & 1) {
      g.lift |= 1u << s;
      pt.p[2] += tune[kTrackStepUp];
    } else {
      pt.p[2] -= kRefContact;  // reach for the floor, not for a spot above it
    }
  }
  if (wbc(z, g, cmd) < 0) return false;

  // The clock waits at a handover.
  bool wait = false;
  // Only a part just put down is waited for; one that should have been down all along is not news.
  const unsigned needed = landed.touch & ref.touch & ~earlier.touch & ~stance;
  for (int s : kRefPointSites)
    if (needed >> s & 1 && site[s][2] < kRefReach) wait = true;
  // Weight comes off a part once the COM is over what stays, or once it has tried a while.
  if (held) wait = true;
  if (ref.touch & ~soon.touch & stance && outside > tune[kTrackMargin]) {
    z.refHand += dt;
    if (z.refHand < tune[kTrackHandover]) wait = true;
  } else {
    z.refHand = 0;
  }
  double e[3];
  quatError(g.torso, d->xquat + 4 * z.torso, e);
  if (mju_norm3(e) > tune[kTrackRotLag]) wait = true;
#ifdef WBC_DEBUG
  static int tick = 0;
  if (++tick % 25 == 0) {
    std::printf("    sat:");
    for (int a = 0; a < kActCount; a++)
      if (std::fabs(z.wbcTau[a]) > 0.9 * z.tone * z.strength[a] * kActuators[a].maxTorque) std::printf(" %s", kActuators[a].name);
    std::printf("\n");
    {
      WbcContact cc[kWbcContacts];
      const int nc = wbcContacts(z, g.load, g.stance, cc);
      std::printf("    contacts:");
      for (int k = 0; k < nc; k++) std::printf(" %s(%.2f,%.2f,%.3f)", m->names + m->name_bodyadr[cc[k].body], cc[k].p[0], cc[k].p[1], cc[k].p[2]);
      std::printf("\n");
    }
    std::printf("    clip %d%c facing %+.2f ref %.2f com goal %.2f %.2f %.2f have %.2f %.2f %.2f out %.2f rot %.2f down %x stance %x needed %x wait %d\n", z.refClip, z.refMirror ? 'm' : ' ', d->xmat[9 * z.torso + 6], z.refT, g.com[0], g.com[1],
                g.com[2], z.com[0], z.com[1], z.com[2], outside, mju_norm3(e), down, stance, needed, wait);
    for (int s : kRefPointSites) {
      const double* p = d->xpos + 3 * z.site[s];
      std::printf("      %s %s want %.2f %.2f %.2f have %.2f %.2f %.2f\n", stance >> s & 1 ? "st" : "pt", kBodyLimbs[s].body, goal[s][0], goal[s][1], goal[s][2], p[0], p[1], p[2]);
    }
  }
#endif
  // The roll and push-up run on time; when the trunk has fallen too far behind (a roll that fell
  // back, a push-up that sagged) the reference goes back to where the body is and tries again.
  if (z.refT < bear) wait = false;
  // A body that falls well behind on the floor, or holds still at a handover, takes another route.
  const bool behind = z.refT > tune[kTrackRolled] && z.refT < bear && mju_norm3(e) > tune[kTrackResync];
  if (behind || (wait && z.refStall > tune[kTrackStuck])) {
    trackRoute(z, true);
    wait = false;
  }
  z.refWaiting = wait;
  if (!wait) z.refT += dt / tune[kTrackSlow];
  z.refStall = wait ? z.refStall + dt : 0;
  return true;
}

// A rise whose hips are not yet off the floor as far as a crawl this long into it is not going to
// stand: it gives that one up rather than heave for the full kTrackGiveUp.
constexpr double kTrackClearT = 4, kTrackClearHips = 0.4;
void stageTrack(Zombie& z, const Sense&, Muscle cmd[kActCount], double tau[kActCount]) {
  const bool hopeless = z.stageT > kTrackClearT && z.risePeak < kTrackClearHips;
  if (!trackStep(z, cmd) || z.stageT > tune[kTrackGiveUp] || hopeless) z.stageT = 1e9;  // gives the attempt up
  for (int a = 0; a < kActCount; a++) tau[a] = 0;
}


// A leg shot out from under it while standing: the hurt knee goes to the floor and the good leg
// takes the weight, foot planted, trunk upright. It stays down a while before it rises.
constexpr double kKneelLegs = 0.45;
void stageKneel(Zombie& z, const Sense&, Muscle cmd[kActCount], double tau[kActCount]) {
  const int lead = z.lead, rear = 1 - lead;
  const double u = clamp(z.stageT / tune[kKneelTime], 0, 1);
  // Down the way the hips already face: a shot may have turned them off the line to the player.
  const double* P = d->xmat + 9 * z.pelvis;
  const double yaw = std::atan2(P[3], P[0]);
  if (z.sub == 0 && touching[z.shin[rear]]) z.sub = 1, z.subAt = z.stageT;
  for (int side = 0; side < 2; side++) armFromPose(z, side);
  const int o = lead * kLegStride;
  if (z.sub == 1) {
    // Knelt: hurt thigh upright over its knee, shin flat behind; good shin upright, foot flat.
    legPose(rear, 0.05, 0, -mjPI / 2, 0.6, cmd);
    legPose(lead, 0.08, -tune[kKneelLeadHip], -tune[kKneelLeadHip], 0, cmd);
    cmd[kAbdY].target = 0;
  } else {
    // The hurt leg reaches back and folds so its knee lands behind the hip; the good leg lowers
    // the body over a point between its foot and that knee.
    legPose(rear, 0.05, tune[kKneelRearHip] * u, -0.35 - (tune[kKneelRearKnee] - 0.35) * u, 0.6 * u, cmd);
    for (int a = kHipXR + o; a <= kAnkXR + o; a++) {
      cmd[a].target = jointPos(z, a);
      cmd[a].kp *= tune[kKneelLeadStiff];
    }
    cmd[kAbdY].target = -0.15;
  }
  double foot[3], goal[3];
  footCenter(z, lead, foot);
  offset(foot, yaw, -tune[kKneelBack], 0, 0, goal);
  goal[2] = z.stageCom + (tune[kKneelCom] - z.stageCom) * u;
  if (z.sub == 1) {
    const double* knee = d->xpos + 3 * z.shin[rear];
    for (int i = 0; i < 2; i++) goal[i] = knee[i] + tune[kKneelHoldMix] * (foot[i] - knee[i]);
  }
  double F[3];
  comForce(z, goal, tune[kKneelKp], F);
  const bool knelt = touching[z.shin[rear]];
  Support sup[2] = {{z.foot[lead], knelt ? 0.6 : 1.0}, {z.shin[rear], knelt ? 0.4 : 0.0}};
  carry(z, sup, 2, F, tau);
  double legW[2];
  legW[lead] = sup[0].w;
  legW[rear] = sup[1].w;
  steerPelvis(z, yaw, tune[kKneelLean], legW, tune[kKneelTrunk], tau);
  // A planted foot can only push its center of pressure to its toe or heel before it tips.
  const double load = legW[lead] * z.mass * kGravity;
  tau[kAnkYR + o] = clamp(tau[kAnkYR + o], -0.08 * load, 0.13 * load);
  tau[kAnkXR + o] = clamp(tau[kAnkXR + o], -0.05 * load, 0.05 * load);
}


using StageFn = void (*)(Zombie&, const Sense&, Muscle*, double*);
struct StageSpec {
  StageFn control;
  double timeout;  // s before it gives this attempt up
};
const StageSpec kStages[] = {
    {stageKneel, 9},
    {stageTrack, 1e8},
};

void enterStage(Zombie& z, Stage st) {
  z.stage = st;
  z.stageT = 0;
  z.stageCom = z.com[2];
  z.sub = 0;
  z.subAt = 0;
}

// Advances the stage when its goal pose is reached; returns false when the attempt is over and it
// should give up for now.
bool advance(Zombie& z, const Sense&) {
  switch (z.stage) {
    case Stage::Track: {
      // Squatting on its feet with the hands off the floor: the walk's balance stands it up.
      double feet[2];
      for (int i = 0; i < 2; i++) feet[i] = 0.5 * (d->xpos[3 * z.foot[0] + i] + d->xpos[3 * z.foot[1] + i]);
      const bool over = std::hypot(z.com[0] - feet[0], z.com[1] - feet[1]) < tune[kBearOver];
      if (z.refT >= refMark(z.refClip, kFeetTouch) && over && z.footDown[0] && z.footDown[1]) {
        z.gait = {false, 0, 0, {0, 0}};
        z.riseT = 0;
        z.riseFrom = z.com[2];
        enter(z, Brain::Walk);
        return true;
      }
      return z.stageT < 1e8;
    }
    case Stage::Kneel:
      if (z.stageT > tune[kKneelTime] + tune[kKneelHold]) {
        // Up off the good foot: the walk's balance raises the body from the kneel.
        z.gait = {false, 0, 0, {0, 0}};
        z.riseT = 0;
        z.riseFrom = z.com[2];
        enter(z, Brain::Walk);
        return true;
      }
      break;
  }
  return z.stageT < kStages[(int)z.stage].timeout;
}

// Pain behavior. Reflexes read the wounds and write an Intent; nothing here pushes the body except
// through the joint motors. In the spirit of NaturalMotion's behavior layer: each reflex is a small
// rule that sets goals and joint targets, and several run at once.

void woundPoint(const Wound& w, double p[3], double n[3]) {
  const double* R = d->xmat + 9 * w.body;
  mju_mulMatVec3(p, R, w.local);
  mju_addTo3(p, d->xpos + 3 * w.body);
  mju_mulMatVec3(n, R, w.normal);
}

double limbPain(const Zombie& z, Limb limb) {
  double sum = 0;
  for (const Wound& w : z.wounds) {
    if (w.body >= 0 && bodyLimb[w.body] == limb) sum += w.pain;
  }
  return sum;
}

// 0 to 1: how hard it writhes on the ground, and how long it lies there before trying to move on.
double anguish(const Zombie& z) {
  double sum = 0;
  for (const Wound& w : z.wounds) {
    if (w.body >= 0) sum += w.pain;
  }
  return sum / (1 + sum);
}

// Share of muscle force left after all the pain it has taken: the shock of the wounds themselves.
double vitality(const Zombie& z) { return 1 / (1 + tune[kDrain] * z.trauma); }

double bloodLost(const Zombie& z) { return z.bled / kBloodVolume; }

// Share of muscle force the remaining blood can feed: all of it until kWeakensAt is gone, a
// quarter of it by the time it passes out.
double perfusion(const Zombie& z) { return clamp(1 - 3 * (bloodLost(z) - kWeakensAt), 0.25, 1); }

// 1 alert, 0 unconscious.
double consciousness(const Zombie& z) { return clamp((kOutAt - bloodLost(z)) / (kOutAt - kFadesAt), 0, 1); }

// ml/s wound slot wi bleeds now: less as it clots, as blood pressure falls, and under a hand.
double woundBleed(const Zombie& z, int wi) {
  const Wound& w = z.wounds[wi];
  const double clot = kBodyLimbs[bodySite[w.body]].clot;
  const bool pressed = z.clutch[0] == wi || z.clutch[1] == wi;
  return w.bleed * (clot > 0 ? std::exp(-w.age / clot) : 1) * (pressed ? 1 - kPressure : 1) * (1 - bloodLost(z));
}

double bleedRate(const Zombie& z) {
  double sum = z.ooze * (1 - bloodLost(z));
  for (int wi = 0; wi < kMaxWounds; wi++) {
    if (z.wounds[wi].body >= 0) sum += woundBleed(z, wi);
  }
  return sum;
}

double armStrength(const Zombie& z, int side) { return limbStrength(z, side == 0 ? kArmR : kArmL); }

// World point at `local` in the torso frame.
void torsoPoint(const Zombie& z, const double local[3], double p[3]) {
  mju_mulMatVec3(p, d->xmat + 9 * z.torso, local);
  mju_addTo3(p, d->xpos + 3 * z.torso);
}

// Once the heart stops, blood leaves a wound only by its own weight: the column from the heart down
// to the wound's lowest opening, the entry or, for a round that went through, the exit. Flow scales
// with the pressure driving it, so a wound drains at its living rate times that column's pressure
// over the mean arterial pressure (93 mmHg): 13% for an opening 15 cm below the heart, nothing for
// one above it. It slows as the blood above the opening runs down, over kDrainTau: blood settles
// through a corpse over tens of minutes (livor mortis shows within half an hour).
constexpr double kMeanPressure = 12400, kBloodWeight = 1060 * kGravity;  // Pa, Pa per m of blood
constexpr double kDrainTau = 300;
constexpr double kHeart[3] = {0, 0.03, -0.08};  // in the torso frame, behind the sternum, left of it

// Height in m of a wound's lowest opening below the heart; 0 when it is at or above it.
double woundDepth(const Zombie& z, const Wound& w) {
  const double* R = d->xmat + 9 * w.body;
  double p[3], heart[3];
  mju_mulMatVec3(p, R, w.local);
  double low = p[2];
  if (w.through) {
    mju_mulMatVec3(p, R, w.exit);
    low = std::fmin(low, p[2]);
  }
  low += d->xpos[3 * w.body + 2];
  torsoPoint(z, kHeart, heart);
  return std::fmax(0, heart[2] - low);
}

// ml/s the dead body drains: z.t is the time since its heart stopped.
double drainRate(const Zombie& z) {
  double sum = 0;
  for (const Wound& w : z.wounds) {
    if (w.body < 0) continue;
    const double clot = kBodyLimbs[bodySite[w.body]].clot;
    sum += w.bleed * (clot > 0 ? std::exp(-w.age / clot) : 1) * kBloodWeight * woundDepth(z, w) / kMeanPressure;
  }
  return sum * std::exp(-z.t / kDrainTau) * (1 - bloodLost(z));
}

// Startle: within a tenth of a second of any hit the head ducks, the knees dip and both hands come
// up in front of the face.
void startle(Zombie& z, const Sense&, Intent& in) {
  const double k = z.startle;
  in.hunch += 0.3 * k;
  in.nod += tune[kStartleNod] * k;
  in.height -= 0.08 * k;
  if (k < 0.35) return;
  for (int side = 0; side < 2; side++) {
    const double guard[3] = {0.3, side == 0 ? -0.06 : 0.06, 0.12};
    in.arm[side] = Arm::Guard;
    torsoPoint(z, guard, in.hand[side]);
  }
}

// A trunk wound folds the body around it: the abdomen curls, the hips flex, and it comes on slower.
void doubleOver(Zombie& z, const Sense&, Intent& in) {
  const double p = limbPain(z, kTorso);
  const double curl = p / (0.6 + p);
  in.hunch += tune[kCurlHunch] * curl;
  in.lean += tune[kCurlLean] * curl;
  in.nod += 0.4 * curl;
  in.height -= 0.06 * curl;
  in.speed /= 1 + 0.8 * p;
}

// Blood loss and shock wear it down: the more it has been hurt, the slower it comes on. The walk
// holds the speed it is asked for since the joint stops, so the slowing has to be asked for here:
// three gut rounds (vitality 0.84) halve it.
void flag(Zombie& z, const Sense&, Intent& in) {
  const double v = vitality(z);
  in.speed *= v * v * v * v;
}

// A trunk hit drives a step or two back and off line, away from the shot.
void stumble(Zombie& z, const Sense&, Intent& in) {
  if (z.stumble <= 0) return;
  const double k = tune[kStumbleSpeed] * z.stumble / kStumbleTime;
  in.drift[0] += k * z.away[0];
  in.drift[1] += k * z.away[1];
  in.twist += z.spin * z.stumble / kStumbleTime;
}

// A leg hit buckles the knee at once, and the leg is spared while it hurts and for as long as it is
// damaged.
void spareLeg(Zombie& z, const Sense&, Intent& in) {
  for (int side = 0; side < 2; side++) {
    const Limb leg = side == 0 ? kLegR : kLegL;
    const double p = limbPain(z, leg);
    in.spare[side] = clamp(z.buckle[side] + p / (0.8 + p) + tune[kSpareDamage] * (1 - limbStrength(z, leg)), 0, 1);
  }
  // People pick a slower pace on a damaged leg.
  in.speed *= 1 - tune[kSpareSlow] * (1 - std::fmin(limbStrength(z, kLegR), limbStrength(z, kLegL)));
}

// Collapsing, the arms go out toward where the body is falling.
void brace(Zombie& z, const Sense&, Intent& in) {
  if (z.t > 0.8) return;
  double dir[3] = {z.vel[0], z.vel[1], -0.8};
  mju_normalize3(dir);
  for (int side = 0; side < 2; side++) {
    in.arm[side] = Arm::Brace;
    mju_addScl3(in.hand[side], d->xpos + 3 * z.shoulder[side], dir, 0.55);
  }
}

// On the ground it curls up and rocks while the pain is fresh.
void writhe(Zombie& z, const Sense&, Intent& in) { in.writhe = anguish(z); }

// A free hand goes to the worst wound it can reach and presses on it while it hurts. A hand never
// clutches its own arm, and a hand already on a wound stays there. While a wound is fresh and bad,
// the other hand comes to it too.
void clutch(Zombie& z, const Sense&, Intent& in) {
  constexpr double kReach = 0.8, kBothHands = 0.6;
  double p[3], n[3];
  const auto reachable = [&](int side, int wi) {
    const Wound& w = z.wounds[wi];
    if (w.body < 0 || w.pain < kHurts || w.age < kReachDelay) return false;
    if (bodyLimb[w.body] == (side == 0 ? kArmR : kArmL) || armStrength(z, side) < 0.75) return false;
    woundPoint(w, p, n);
    return mju_dist3(p, d->xpos + 3 * z.shoulder[side]) < kReach;
  };
  for (int side = 0; side < 2; side++) {
    if (z.clutch[side] >= 0 && !reachable(side, z.clutch[side])) z.clutch[side] = -1;
  }
  for (int wi = 0; wi < kMaxWounds; wi++) {
    if (z.clutch[0] == wi || z.clutch[1] == wi) continue;
    int best = -1;
    double bestDist = kReach;
    for (int side = 0; side < 2; side++) {
      if (z.clutch[side] >= 0 && z.wounds[z.clutch[side]].pain >= z.wounds[wi].pain) continue;
      if (!reachable(side, wi)) continue;
      const double dist = mju_dist3(p, d->xpos + 3 * z.shoulder[side]);
      if (dist < bestDist) {
        best = side;
        bestDist = dist;
      }
    }
    if (best >= 0) z.clutch[best] = wi;
  }
  for (int side = 0; side < 2; side++) {
    int wi = z.clutch[side];
    const int other = z.clutch[1 - side];
    const bool onTop = wi < 0 && other >= 0 && z.wounds[other].pain > kBothHands && reachable(side, other);
    if (onTop) wi = other;
    if (wi < 0) continue;
    woundPoint(z.wounds[wi], p, n);
    in.arm[side] = Arm::Clutch;
    // Aimed a centimeter into the skin so contact presses the palm onto it; the second hand
    // presses on the back of the first.
    mju_addScl3(in.hand[side], p, n, kHandRadius - 0.01 + (onTop ? 2 * kHandRadius : 0));
  }
}

// A shot arm hangs; nothing drives it.
void limpArm(Zombie& z, const Sense&, Intent& in) {
  for (int side = 0; side < 2; side++) {
    if (armStrength(z, side) < 0.75) in.arm[side] = Arm::Limp;
  }
}

constexpr unsigned kUp = 1u << (int)Brain::Walk, kDown = 1u << (int)Brain::Fallen;
struct Reflex {
  unsigned brains;
  void (*apply)(Zombie&, const Sense&, Intent&);
};
constexpr Reflex kReflexes[] = {
    {kUp, startle},         {kUp, doubleOver}, {kUp, flag},             {kUp, stumble},          {kUp, spareLeg},
    {kUp | kDown, clutch},  {kDown, brace},    {kDown, writhe},         {kUp | kDown, limpArm},
};

Intent baseIntent() {
  Intent in{};
  in.speed = tune[kSpeed];
  in.lean = tune[kPelvisPitch];
  in.hunch = tune[kHunch];
  in.height = tune[kComHeight];
  return in;
}

// Puts each arm where its mode says: IK onto the hand target for Guard, Clutch and Brace, slack for
// Limp, and the controller's own posture for Reach.
void arms(Zombie& z, const Intent& in, Muscle cmd[kActCount]) {
  for (int side = 0; side < 2; side++) {
    const Arm mode = in.arm[side];
    if (mode != z.arm[side]) armFromPose(z, side);
    z.arm[side] = mode;
    if (mode == Arm::Reach) continue;
    if (mode == Arm::Limp) {
      for (int a : kArmActs[side]) cmd[a] = {jointPos(z, a), 0, 0.3 * kActuators[a].kd, 0};
      continue;
    }
    double local[3];
    torsoLocal(z, in.hand[side], local);
    armIK(z, side, local);
    holdArm(z, side, tune[kArmStiff], cmd);
  }
}

// Down and hurting: legs drawn up, trunk curled, rocking side to side. The rest of the body is slack,
// slumped rather than straight, so the knees fold as it goes down.
// A standard normal sample from the zombie's own sequence (xorshift, four uniforms summed).
double gauss(Zombie& z) {
  double sum = 0;
  for (int k = 0; k < 4; k++) {
    z.noise ^= z.noise << 13;
    z.noise ^= z.noise >> 17;
    z.noise ^= z.noise << 5;
    sum += z.noise / 4294967296.0;
  }
  return (sum - 2) * std::sqrt(3.0);
}

void fallen(Zombie& z, const Intent& in, Muscle cmd[kActCount]) {
  constexpr double kSlack = 0.15;
  for (int a = 0; a < kActCount; a++) {
    cmd[a].kp *= kSlack;
    cmd[a].kd *= kSlack;
  }
  for (int o : {0, kLegStride}) {
    cmd[kHipYR + o].target = -0.6;
    cmd[kKneeR + o].target = -1.2;
  }
  // People in pain thrash without a beat: each drive wanders on its own, so the legs kick and
  // the trunk rocks at no steady rhythm and rarely together. Each is a random walk pulled back to
  // rest, followed with a lag of half its time: the walk alone changes pace with every step's
  // noise, and the limbs it drives buzz. The gain keeps the drive's spread at 1.
  constexpr double kWander[4] = {0.35, 0.25, 0.25, 0.8}, kFollow = 0.5;
  const double dt = m->opt.timestep;
  for (int k = 0; k < 4; k++) {
    z.wander[k] += -z.wander[k] * dt / kWander[k] + std::sqrt(2 * dt / kWander[k]) * gauss(z);
    z.thrash[k] += (std::sqrt(1 + kFollow) * z.wander[k] - z.thrash[k]) * dt / (kFollow * kWander[k]);
  }
  const double w = in.writhe;
  if (w <= 0) return;
  const double rock = clamp(z.thrash[0], -1.5, 1.5);
  const double gain = kSlack + 0.6 * w;
  const auto set = [&](int a, double target) {
    cmd[a] = {target, gain * kActuators[a].kp, gain * kActuators[a].kd, 0};
  };
  set(kAbdY, -0.7 * w * clamp(1 + 0.3 * z.thrash[3], 0.4, 1.4));
  set(kAbdX, 0.35 * w * rock);
  set(kAbdZ, 0.4 * w * rock);
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    const double draw = clamp(0.5 + 0.5 * z.thrash[1 + side], 0, 1);
    set(kHipYR + o, -1.3 * w * draw);
    set(kKneeR + o, -1.6 * w * draw);
  }
}

// Dying is not a switch: a brief stiffening, then the muscles let go over a second and the knees fold.
constexpr double kSpasm = 0.25, kAgony = 1.2;
double agonal(const Zombie& z, Muscle cmd[kActCount]) {
  if (z.bledOut) return 0;
  const double t = z.t;
  if (t < kSpasm) {
    for (int a = 0; a < kActCount; a++) cmd[a].target = 0;
    cmd[kAbdY].target = 0.4;
    for (int a : {kElbR, kElbL}) cmd[a].target = -0.2;
    return 0.8;
  }
  if (t > kAgony) return 0;
  const double u = (t - kSpasm) / (kAgony - kSpasm);
  cmd[kAbdY].target = -0.6;
  for (int o : {0, kLegStride}) {
    cmd[kHipYR + o].target = -0.9;
    cmd[kKneeR + o].target = -1.8;
  }
  for (int a : {kElbR, kElbL}) cmd[a].target = -1.0;
  return 0.45 * (1 - u) * (1 - u);
}

// Down and conscious, it does one thing at a time, for a reason: the pain, the player, getting up.
// What it can do is paid for out of its strength (z.energy): each activity spends at its own rate,
// and lying still or on its side earns it back, slower as the blood runs out. Spent, it rests
// until it has enough back to go on, so the pauses grow as it weakens and nothing runs on a fixed
// beat. What it wants most is the player: it drags itself toward them, rolling onto its front
// first, and grabs a leg in reach. The writhing and the clutching come with the pain: the first
// seconds, and a new wound.
struct DownSpec {
  double minTime, maxTime;  // s it keeps at it
  bool arms[2];             // the activity drives both arms itself (the reflexes do not)
  double spend;             // share of a full store of strength it spends per s; < 0 earns it back
};
constexpr DownSpec kDownSpecs[kDownCount] = {
    {0.8, 2.5, {false, false}, 0.06},   // Writhe: set by the pain, see enterDown
    {2.0, 5.0, {false, false}, 0.01},   // Curl
    {2.0, 4.0, {false, false}, -1},     // Rest: until it has the strength it rests for
    {2.6, 4.2, {true, true}, 0.12},     // Strain
    {2.0, 4.0, {true, true}, -1},       // Side: rests on its side
    {1.5, 3.5, {true, true}, 0.02},     // Reach
    {2.5, 6.0, {true, true}, 0.02},     // Grab: until the grip tires, or 0.5 s after the player leaves reach
    {4.0, 9.0, {true, true}, 0.035},    // Drag: on until it tires
    {1e9, 1e9, {false, false}, 0},      // Agonal: until it dies
};
// Spent below kTired it rests, and only until it has kWind more: a hurt body's store is smaller
// and comes back slower in step, so it drags for shorter spells but its rests stay short.
constexpr double kTired = 0.12, kRecover = 0.08, kGetUpSpend = 0.04, kWind = 0.25;
constexpr double kFirstStrain = 5;  // s down before a badly hurt body first tries to push itself up
constexpr double kNear = 1.2;  // m to the player within which it reaches out rather than drags, unless it faces the player

double uniform(Zombie& z) {
  z.noise ^= z.noise << 13;
  z.noise ^= z.noise >> 17;
  z.noise ^= z.noise << 5;
  return z.noise / 4294967296.0;
}

// Where a hand would close on the player's leg: the near side of its capsule, just above the floor.
constexpr double kPlayerRadius = 0.3, kAnkle = 0.15, kArmReach = 0.6;
void playerAnkle(const double from[3], double out[3], double height = kAnkle) {
  double dx = from[0] - player[0], dy = from[1] - player[1];
  const double n = std::fmax(1e-6, std::hypot(dx, dy));
  const double r = std::sqrt(kPlayerRadius * kPlayerRadius - (kPlayerRadius - height) * (kPlayerRadius - height));
  out[0] = player[0] + r * dx / n;
  out[1] = player[1] + r * dy / n;
  out[2] = height;
}

// Distance from p to the surface of the player's capsule (its axis runs from kPlayerRadius to
// 1.8 - kPlayerRadius above the floor).
double playerGap(const double p[3]) {
  const double zc = clamp(p[2], kPlayerRadius, 1.8 - kPlayerRadius);
  return std::hypot(p[0] - player[0], p[1] - player[1], p[2] - zc) - kPlayerRadius;
}

// The arm whose hand can reach the player's ankle, nearest first; -1 if neither can.
// A grip once taken holds a little past where it could be taken, or a body rocking at the edge of
// reach lets go and grabs again.
constexpr double kHoldReach = kArmReach + 0.15;
int grabbingArm(const Zombie& z, int skip = -1, double reach = kArmReach) {
  // Of the arms whose shoulder is in reach, the one whose hand is nearer: a hand pinned under the
  // chest cannot get there.
  int best = -1;
  double bestHand = 1e9;
  for (int side = 0; side < 2; side++) {
    if (side == skip || armStrength(z, side) < 0.75) continue;
    const double* sh = d->xpos + 3 * z.shoulder[side];
    double a[3];
    playerAnkle(sh, a);
    const double hand = mju_dist3(d->xpos + 3 * z.hand[side], a);
    if (mju_dist3(sh, a) < reach && hand < bestHand) best = side, bestHand = hand;
  }
  return best;
}

bool fitToRise(const Zombie& z) {
  return consciousness(z) >= 1 && vitality(z) * perfusion(z) >= 0.75 && limbStrength(z, kTorso) >= 0.6 &&
         std::fmax(armStrength(z, 0), armStrength(z, 1)) >= 0.6;
}

double facing(const Zombie& z) { return d->xmat[9 * z.torso + 6]; }

void enterDown(Zombie& z, Down a) {
  const DownSpec& spec = kDownSpecs[(int)a];
  z.down = a;
  z.downT = 0;
  z.downFor = spec.minTime + (spec.maxTime - spec.minTime) * uniform(z);
  if (a == Down::Writhe) z.downFor *= 0.5 + 2 * anguish(z);
  if (a == Down::Reach) z.reachAfter = z.t + 10 * ++z.reaches * (0.7 + 0.6 * uniform(z));
  if (a == Down::Strain) {
    z.strains++;
    z.riseAfter = z.t + 15 * z.strains * (0.7 + 0.6 * uniform(z));
    // The first try is its hardest; each after it has less in it.
    z.effort = (0.75 + 0.25 * uniform(z)) * (1.15 - 0.15 * z.strains);
    z.build = 0.8 + 0.8 * uniform(z);
  }
  if (a == Down::Agonal) {
    for (int k = 0; k < 3; k++) z.stare[k] = jointPos(z, kNeckY + k);
  }
  z.rollSide = -1;
  if (a == Down::Drag) z.crawling = false;
  for (int side = 0; side < 2; side++) {
    if (spec.arms[side]) armFromPose(z, side);
  }
}

// The most strength it can have now: the blood loss and the wounds take it.
double stamina(const Zombie& z) { return vitality(z) * perfusion(z); }

// Spends or earns back strength at what it is doing.
void exert(Zombie& z, double spend) {
  const double cap = stamina(z), dt = m->opt.timestep;
  z.energy = clamp(z.energy + (spend < 0 ? -spend * kRecover * cap : -spend) * dt, 0, cap);
}

// Rests to catch its breath, a little longer or shorter each time.
void rest(Zombie& z, const Sense&) {
  enterDown(z, std::fabs(facing(z)) > 0.4 && uniform(z) < 0.5 ? Down::Side : Down::Rest);
  z.restTo = std::fmin(stamina(z), kTired + kWind * (0.6 + 0.8 * uniform(z)) * stamina(z));
}

// What it does next, down and awake.
void chooseDown(Zombie& z, const Sense& s) {
  const double c = consciousness(z), pain = anguish(z);
  const bool armsWork = std::fmax(armStrength(z, 0), armStrength(z, 1)) >= 0.75;
  if (z.energy <= kTired || c < 1 - uniform(z)) return rest(z, s);
  // With a leg in reach it grips it, rests when it must, and now and then tries to rise; nothing
  // else. Letting go, it judges reach as the hold does, or it would drag a few centimeters only to
  // grab again.
  const bool atLeg = grabbingArm(z, -1, z.down == Down::Grab ? kHoldReach : kArmReach) >= 0;
  // Getting to the player is what it wants; fresh pain doubles it up first, and arms too weak to
  // drag it leave it straining or lying on its side.
  double w[kDownCount] = {0};
  // Face down it does not curl up: that buries its arms under it, out of reach of anything. Nor
  // does it without the pain to double it up.
  w[(int)Down::Curl] = faceDown(z) || pain < 0.2 ? 0 : 2 * pain * pain;
  // It tries to push itself up once or twice, each time later than the last, rested for it, and
  // from its front or its back: lying on its side, a push-up only props it on one arm.
  w[(int)Down::Strain] = z.strains < 3 && z.t >= std::fmax(z.riseAfter, kFirstStrain) && z.energy >= kTired + kWind * stamina(z) &&
                                 std::fabs(facing(z)) > 0.65
                             ? 3
                             : 0;
  // Now and then it reaches out for the player rather than dragging on.
  w[(int)Down::Reach] = !armsWork || z.t < z.reachAfter ? 0 : s.dist < kNear ? 1 : s.dist < 6 ? 0.6 : 0;
  // Close by it drags only toward a player ahead of it, a stroke off to one side at arm's length
  // carries it past; and not for a while after losing its grip, when it reaches for the leg again.
  const double* T = d->xmat + 9 * z.torso;
  const double ahead = std::remainder(std::atan2(player[1] - z.com[1], player[0] - z.com[0]) - std::atan2(T[5], T[2]), 2 * mjPI);
  const bool lostGrip = z.t < z.grabbedAt + 10;
  w[(int)Down::Drag] = armsWork && (lostGrip ? s.dist >= 2 : s.dist >= kNear || std::fabs(ahead) < 0.6) ? 1 : 0;
  w[(int)Down::Side] = !armsWork && std::fabs(facing(z)) > 0.4 ? 0.5 : 0;
  w[(int)Down::Rest] = armsWork ? 0 : 1;
  double total = 0;
  for (int k = 0; k < kDownCount; k++) total += w[k] *= atLeg && k != (int)Down::Strain ? 0 : z.mood[k];
  // Nothing to do (the player in reach, too soon to grip again): it lies and waits.
  if (total <= 0) return rest(z, s);
  double pick = total * uniform(z);
  int k = 0;
  while (k < kDownCount - 1 && (pick -= w[k]) > 0) k++;
  while (w[k] <= 0) k = (k + 1) % kDownCount;
  if ((Down)k == Down::Rest || (Down)k == Down::Side) return rest(z, s);
  // Still at it: it keeps going rather than starting over.
  if ((Down)k == z.down) {
    z.downFor = z.downT + kDownSpecs[k].minTime + (kDownSpecs[k].maxTime - kDownSpecs[k].minTime) * uniform(z);
    return;
  }
  enterDown(z, (Down)k);
}

// Breathing, felt in the belly and the shoulders: quick and shallow as the blood runs low, then
// the slow, catching gasps of the dying. `gasp` is 0 for breathing, 1 for agonal gasps.
void breathe(Zombie& z, double rate, double depth, bool gasp, Muscle cmd[kActCount]) {
  z.breath = std::fmod(z.breath + rate * m->opt.timestep, 1);
  const double ph = z.breath;
  const double pulse = gasp ? (ph < 0.2 ? std::pow(std::sin(mjPI * ph / 0.2), 2) : 0) : std::pow(std::sin(mjPI * ph), 2);
  cmd[kAbdY].target -= (gasp ? 0.5 : 0.15) * depth * pulse;
  // Face down the gasp heaves the back; jerking the neck there scrubs the face round on the floor.
  if (facing(z) > -0.5) cmd[kNeckY].target -= 0.3 * depth * pulse;
  for (int a : {kClavXR, kClavXL}) cmd[a].target += 0.25 * depth * pulse;
  for (int a : {kAbdY, kNeckY, kClavXR, kClavXL}) {
    cmd[a].kp = std::fmax(cmd[a].kp, 0.5 * kActuators[a].kp);
    cmd[a].kd = std::fmax(cmd[a].kd, 0.5 * kActuators[a].kd);
  }
}

// Turns the head toward the player.
void lookAtPlayer(const Zombie& z, double lift, Muscle cmd[kActCount]) {
  const double target[3] = {player[0], player[1], 0.5};
  double local[3];
  torsoLocal(z, target, local);
  const auto set = [&](int a, double q) { cmd[a] = {q, 0.8 * kActuators[a].kp, 0.8 * kActuators[a].kd, 0}; };
  set(kNeckZ, clamp(std::atan2(local[1], local[0]), -1.2, 1.2));
  set(kNeckY, -lift);
  set(kNeckX, 0);
}

// Full muscle stiffness back, over the slack body the floor activities start from.
void firm(Muscle cmd[kActCount]) {
  for (int a = 0; a < kActCount; a++) cmd[a] = {cmd[a].target, kActuators[a].kp, kActuators[a].kd, 0};
}

void downCurl(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  const double rock = clamp(z.thrash[0], -1.5, 1.5);
  const auto set = [&](int a, double q, double g) { cmd[a] = {q, g * kActuators[a].kp, g * kActuators[a].kd, 0}; };
  set(kAbdY, -0.9, 0.5);
  set(kAbdX, 0.15 * rock, 0.3);
  set(kAbdZ, 0.2 * rock, 0.3);
  set(kNeckY, 0.7, 0.6);
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    set(kHipYR + o, -1.4 - 0.1 * z.thrash[1 + side], 0.45);
    set(kKneeR + o, -1.9, 0.45);
    set(kHipXR + o, -0.1, 0.3);
  }
  breathe(z, 0.3 + 0.6 * clamp(bloodLost(z) / kFadesAt, 0, 1), 0.6, false, cmd);
}

void downRest(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  breathe(z, 0.3 + 0.6 * clamp(bloodLost(z) / kFadesAt, 0, 1), 1.0, false, cmd);
}

// Tries to get up and cannot: the arms press, the head comes up and the body
// lifts partway off the floor and then it gives out and drops back. Face down it pushes up on its
// hands, face up it curls up onto its elbows, on its side it props up on the arm underneath.
constexpr double kStrainHold = 0.9;
void downStrain(Zombie& z, const Sense&, Muscle cmd[kActCount], double tau[kActCount]) {
  const double t = z.downT;
  if (t > z.build + kStrainHold) {
    for (int a = 0; a < kActCount; a++) cmd[a].kp *= 0.3, cmd[a].kd *= 0.5;
    for (int side = 0; side < 2; side++) armFromPose(z, side);
    return;
  }
  const double u = std::fmin(1, t / z.build);
  const double effort = z.effort * u * u * (3 - 2 * u);
  const double face = facing(z);
  const double* T = d->xmat + 9 * z.torso;
  // The arm on the floor side when lying on the side: gravity in the torso frame points to it.
  const int low = -T[7] > 0 ? 1 : 0;
  double F[3], goal[3] = {z.com[0], z.com[1], z.com[2] + 0.3};
  comForce(z, goal, 20, F);
  firm(cmd);
  if (face < 0.3) {
    const bool prone = face < -0.4;
    for (int side = 0; side < 2; side++) {
      const double reach = prone || side == low ? effort : 0.2;
      pushArm(z, side, clamp(reach * tune[kStrainArms], 0, 1), cmd);
      legPose(side, 0.2, -0.7 * effort, -1.3 * effort, 0.6, cmd);
    }
    cmd[kNeckY].target = -0.6 * effort;
    cmd[kAbdY].target = 0.1 * effort;
    Support sup[4] = {{z.hand[0], prone || low == 0 ? 0.3 : 0}, {z.hand[1], prone || low == 1 ? 0.3 : 0}, {z.shin[0], 0.2}, {z.shin[1], 0.2}};
    carry(z, sup, 4, F, tau);
  } else {
    // On its back: chin to chest, belly curls, elbows dig in beside the ribs.
    for (int side = 0; side < 2; side++) {
      const double out = side == 0 ? -1 : 1;
      const double elbow[3] = {-0.05, out * 0.2, -0.22}, hand[3] = {0.05, out * 0.25, -0.38};
      double local[3];
      fromShoulder(z, side, hand, local);
      armIK(z, side, local, elbow);
      holdArm(z, side, tune[kArmStiff], cmd);
      legPose(side, 0.1, -0.9, -1.4, 0.4, cmd);
    }
    cmd[kAbdY].target = -1.1 * effort;
    cmd[kNeckY].target = 0.8 * effort;
    // Only the belly and neck carry the lift; the legs stay on the floor as the anchor.
    Support sup[1] = {{z.pelvis, 1}};
    double up[3] = {0, 0, 0};
    carry(z, sup, 1, up, tau);
    for (int a = kHipXR; a < kActCount; a++) tau[a] = a >= kNeckY ? tau[a] : 0;
  }
  for (int a = 0; a < kActCount; a++) tau[a] *= effort;
}

// Off its back onto its side, and stays there, top knee drawn forward, lower arm under the head.
void downSide(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  firm(cmd);
  if (facing(z) > 0.35) {
    rollOver(z, cmd);
    return;
  }
  if (facing(z) < -0.35) {
    // Off the front: one arm presses the floor and that side's knee draws up, tipping the body
    // onto its other side.
    if (z.rollSide < 0) z.rollSide = uniform(z) < 0.5 ? 0 : 1;
    const int push = z.rollSide;
    pushArm(z, push, 1, cmd);
    armFromPose(z, 1 - push);
    holdArm(z, 1 - push, 0.5, cmd);
    legPose(push, -0.5, -1.4, -1.6, 0.3, cmd);
    cmd[kHipZR + push * kLegStride].target = -0.6;
    cmd[kAbdZ].target = (push == 0 ? -1 : 1) * 0.5;
    return;
  }
  z.rollSide = -1;
  const double* T = d->xmat + 9 * z.torso;
  const int low = -T[7] > 0 ? 1 : 0, high = 1 - low;
  legPose(low, 0, -0.5, -0.8, 0.3, cmd);
  legPose(high, 0, -1.3, -1.6, 0.3, cmd);
  const double pillow[3] = {0.25, 0, 0.3}, front[3] = {0.35, (low == 0 ? 0.2 : -0.2), 0};
  double local[3];
  fromShoulder(z, low, pillow, local);
  armIK(z, low, local);
  holdArm(z, low, 1, cmd);
  fromShoulder(z, high, front, local);
  armIK(z, high, local);
  holdArm(z, high, 1, cmd);
  cmd[kAbdY].target = -0.4;
  breathe(z, 0.4, 0.6, false, cmd);
}

// One arm reaches out along the floor toward the player, lifted, the head up and
// turned to watch.
void downReach(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  int side = 0;
  double best = 1e9;
  for (int k = 0; k < 2; k++) {
    const double* sh = d->xpos + 3 * z.shoulder[k];
    const double gap = std::hypot(player[0] - sh[0], player[1] - sh[1]);
    if (armStrength(z, k) >= 0.75 && gap < best) side = k, best = gap;
  }
  const double* sh = d->xpos + 3 * z.shoulder[side];
  const double lift = 0.05 + 0.1 * std::fmin(1, z.downT / 0.8);
  double target[3] = {player[0] - sh[0], player[1] - sh[1], 0};
  mju_scl3(target, target, kArmReach / std::fmax(1e-6, std::hypot(target[0], target[1])));
  mju_addTo3(target, sh);
  target[2] = std::fmax(0.06, sh[2] - 0.05) + lift;
  double local[3];
  torsoLocal(z, target, local);
  armIK(z, side, local);
  holdArm(z, side, tune[kArmStiff], cmd);
  armFromPose(z, 1 - side);
  holdArm(z, 1 - side, 0.3, cmd);
  lookAtPlayer(z, 0.5, cmd);
}

// The player's foot within reach: the hand closes on the ankle. A hand pressed against the leg's
// surface is all there is; no constraint holds it there.
void downGrab(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  const int first = grabbingArm(z, -1, kHoldReach), second = grabbingArm(z, first);
  const double* T = d->xmat + 9 * z.torso;
  const double along = std::atan2(T[5], T[2]);
  for (int side = 0; side < 2; side++) {
    if (side != first && side != second) {
      // Face down, the free forearm presses on the floor, taking the chest's weight off an arm
      // caught under it.
      if (facing(z) > -0.5) {
        armFromPose(z, side);
        holdArm(z, side, 0.3, cmd);
        continue;
      }
      const double out = side == 0 ? -1 : 1;
      const double* sh = d->xpos + 3 * z.shoulder[side];
      double elbow[3], hand[3], local[3], elbowLocal[3], rel[3];
      offset(sh, along, 0.05, out * 0.08, 0, elbow);
      elbow[2] = 0;
      offset(elbow, along, 0.25, -out * 0.08, 0, hand);
      torsoLocal(z, hand, local);
      torsoLocal(z, elbow, elbowLocal);
      mju_sub3(rel, elbowLocal, m->body_pos + 3 * z.shoulder[side]);
      armIK(z, side, local, rel);
      holdArm(z, side, tune[kArmStiff], cmd);
      const double F[3] = {0, 0, -tune[kGrabProp] * z.mass * kGravity};
      for (int a : kArmActs[side]) cmd[a].ff += pushTorque(z, a, d->xpos + 3 * z.hand[side], F);
      continue;
    }
    double a[3], local[3];
    const double* sh = d->xpos + 3 * z.shoulder[side];
    // A shoulder down on the floor cannot lift the hand to the ankle: it takes the foot lower.
    playerAnkle(sh, a, clamp(sh[2] + 0.04, 0.06, kAnkle));
    // Two centimeters inside the leg, so the palm presses on it; then it tugs back toward itself
    // and claws in again, each arm on its own wandering beat. It tugs only once the palm is on the
    // leg: tugging on the way there held the hand short of it.
    const bool on = playerGap(d->xpos + 3 * z.hand[side]) < kHandRadius + 0.03;
    const double tug = on ? clamp(0.5 + 0.6 * z.thrash[side == 0 ? 3 : 0], 0, 1) : 0;
    double back[3] = {sh[0] - a[0], sh[1] - a[1], 0};
    mju_scl3(back, back, 1 / std::fmax(1e-6, mju_norm3(back)));
    a[0] += 0.02 * (player[0] - a[0]) / kPlayerRadius + 0.18 * tug * back[0];
    a[1] += 0.02 * (player[1] - a[1]) / kPlayerRadius + 0.18 * tug * back[1];
    a[2] += (side == second ? 0.12 : 0) + 0.05 * tug;
    torsoLocal(z, a, local);
    armIK(z, side, local);
    holdArm(z, side, tune[kArmStiff], cmd);
  }
  lookAtPlayer(z, 0.6, cmd);
}

// Army crawl, face down. One forearm reaches ahead toward the player and plants, pressed into the
// floor so it grips, then drags back to the ribs and pulls the body up to it; meanwhile the other
// leg draws its knee up and out along the floor, then shoves back against it. Then the other side.
// Clothes slide on the floor and palms, forearms and knees grip, which is all that moves it.
void downDrag(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  firm(cmd);
  // It rolls until it is face down and crawls until it is turned well off its front: one threshold
  // for both flipped it between them every time a stroke lifted the chest.
  z.crawling = z.crawling ? facing(z) < -0.3 : facing(z) < -0.75;
  if (!z.crawling) {
    rollOver(z, cmd);
    return;
  }
  z.rollSide = -1;
  const double period = tune[kDragPeriod] * (0.8 + 0.3 * z.mood[(int)Down::Drag]);
  z.crawlPhase = std::fmod(z.crawlPhase + m->opt.timestep / period, 1);
  // Strokes go at most kDragTurn off the line of the body, so with the player off to the side or
  // behind it pivots round over a few strokes rather than reaching back over its head.
  const double* T = d->xmat + 9 * z.torso;
  const double along = std::atan2(T[5], T[2]), want = std::atan2(player[1] - z.com[1], player[0] - z.com[0]);
  const double err = std::remainder(want - along, 2 * mjPI);
  const double yaw = along + clamp(err, -tune[kDragTurn], tune[kDragTurn]);
  const double back[3] = {-std::cos(yaw), -std::sin(yaw), 0};
  // The legs drive it along its length and the strokes only bend that, like a car's front
  // wheels: it turned at a fixed radius and circled a player inside it. The arm on the side of
  // the turn sweeps the shoulders round: it reaches further and pulls harder, the other less.
  const double turn = clamp(err, -1, 1);
  for (int side = 0; side < 2; side++) {
    const double ph = std::fmod(z.crawlPhase + 0.5 * side, 1);
    const double out = side == 0 ? -1 : 1;
    const double row = 1 + out * tune[kDragSweep] * turn;
    const double* sh = d->xpos + 3 * z.shoulder[side];
    const double share = tune[kDragReach];
    const bool reaching = ph < share;
    const double v = reaching ? ph / share : (ph - share) / (1 - share);
    // Each stroke eases in and out (a minimum-jerk profile) and the forces swell and fade over it,
    // as a person's do: linear strokes turned back at once and forces switched on and off jerked
    // the limbs at every turn. The force's peak is pi / 2 of its share so a stroke pushes as much.
    const double ease = v * v * v * (10 - 15 * v + 6 * v * v), swell = 0.5 * mjPI * std::sin(mjPI * v);
    // Elbow from beside the ribs to well ahead of the shoulder and back; the hand lies ahead of it.
    const double span = row * (tune[kDragAhead] + tune[kDragBehind]);
    const double fwd = -tune[kDragBehind] + span * (reaching ? ease : 1 - ease);
    double elbow[3], hand[3], local[3], elbowLocal[3];
    offset(sh, yaw, fwd, out * 0.12, 0, elbow);
    elbow[2] = reaching ? 0.12 * std::sin(mjPI * v) : 0.0;
    offset(elbow, yaw, tune[kDragHand], -out * 0.05, 0, hand);
    torsoLocal(z, hand, local);
    torsoLocal(z, elbow, elbowLocal);
    double rel[3];
    mju_sub3(rel, elbowLocal, m->body_pos + 3 * z.shoulder[side]);
    armIK(z, side, local, rel);
    holdArm(z, side, tune[kArmStiff], cmd);
    if (!reaching) {
      // Press the forearm down to grip, and drag it back.
      const double* fore = d->xpos + 3 * z.hand[side];
      double F[3];
      mju_scl3(F, back, row * swell * tune[kDragPull] * z.mass * kGravity);
      F[2] = -swell * tune[kDragPress] * z.mass * kGravity;
      for (int a : kArmActs[side]) cmd[a].ff += pushTorque(z, a, fore, F);
    }
    // A leg that still works shoves with the opposite arm's pull; a hurt one trails.
    const int leg = 1 - side;
    if (limbStrength(z, leg == 0 ? kLegR : kLegL) < 0.4) {
      legPose(leg, 0, 0, -0.2, 0.6, cmd);
      continue;
    }
    // Knee up and out while this arm reaches, shoving back against the floor while it pulls.
    const double draw = reaching ? ease : 1 - ease;
    legPose(leg, tune[kDragHipX] * draw, -tune[kDragHipY] * draw, -tune[kDragKnee] * draw, 0.4, cmd);
    const int o = leg * kLegStride;
    cmd[kHipZR + o].target = tune[kDragHipZ] * draw;
    if (!reaching) {
      double F[3];
      mju_scl3(F, back, swell * tune[kDragShove] * z.mass * kGravity);
      F[2] = -swell * tune[kDragKneePress] * z.mass * kGravity;
      const double* knee = d->xanchor + 3 * z.jnt[kKneeR + o];
      for (int a = kHipXR + o; a <= kHipYR + o; a++) cmd[a].ff += pushTorque(z, a, knee, F);
    }
  }
  cmd[kAbdY].target = 0;
  cmd[kAbdZ].target = 0.2 * std::sin(2 * mjPI * z.crawlPhase);
  lookAtPlayer(z, 0.6, cmd);
}

// Dying of blood loss: the gasps come further apart and weaker, the limbs twitch less, the eyes
// fix and the head stops following anything, and then nothing moves.
void downAgonal(Zombie& z, const Sense&, Muscle cmd[kActCount], double*) {
  const double u = clamp((bloodLost(z) - kAgonalAt) / (kDiesAt - kAgonalAt), 0, 1);
  for (int k = 0; k < 3; k++) cmd[kNeckY + k] = {z.stare[k], 0.5 * kActuators[kNeckY + k].kp, kActuators[kNeckY + k].kd, 0};
  const double twitch = 0.4 * (1 - u) * (1 - u);
  for (int side = 0; side < 2; side++) {
    const int o = side * kLegStride;
    cmd[kHipYR + o].target += twitch * clamp(z.thrash[1 + side], -1, 1);
    cmd[kElbR + 3 * side].target += twitch * clamp(z.thrash[2 - side], -1, 1);
  }
  breathe(z, 1 / (1.5 + 10 * u), 1.6 * (1 - 0.4 * u), true, cmd);
}

// Muscle drive for actuator a: the body's tone, except that a dying body's gasps come from the
// brainstem and drive the breathing muscles, and the neck the gasps jerk, harder than the limbs
// have left. Agonal gasps stay abrupt to the last; it is their spacing that grows.
double toneFor(const Zombie& z, int a) {
  if (z.brain != Brain::Fallen || z.down != Down::Agonal || (a != kAbdY && a != kNeckY && a != kNeckX && a != kNeckZ && a != kClavXR && a != kClavXL)) return z.tone;
  return std::fmax(z.tone, 0.8);
}

// A person on the floor moves smoothly, below about 3 Hz. The floor activities' commands step:
// one activity hands over to the next, a roll alternates push and pull, a slack body firms up. So
// they reach the muscles through a critically damped lag at kDriveHz on each target and
// feedforward torque, and a first-order one on the stiffness, picking up from where each joint is
// and what the muscles last got. The agonal gasps are left out, which are abrupt. The drag and its
// roll get a faster lag: their strokes ease in and out already, and at kDriveHz the lag ate half of
// each stroke and the roll's swing.
constexpr double kDriveHz = 2.5;
void smoothDrive(Zombie& z, double hz, Muscle cmd[kActCount]) {
  const bool on = hz > 0;
  if (on && !z.smoothing) {
    for (int a = 0; a < kActCount; a++) {
      z.sent[a].target = jointPos(z, a);
      z.sentRate[a][0] = d->qvel[z.jd[a]];
      z.sentRate[a][1] = 0;
    }
  }
  z.smoothing = on;
  if (on) {
    const double w = 2 * mjPI * hz, dt = m->opt.timestep;
    for (int a = 0; a < kActCount; a++) {
      Muscle& y = z.sent[a];
      double* rate = z.sentRate[a];
      rate[0] += (w * w * (cmd[a].target - y.target) - 2 * w * rate[0]) * dt;
      rate[1] += (w * w * (cmd[a].ff - y.ff) - 2 * w * rate[1]) * dt;
      y.target += rate[0] * dt;
      y.ff += rate[1] * dt;
      y.kp += (cmd[a].kp - y.kp) * w * dt;
      y.kd += (cmd[a].kd - y.kd) * w * dt;
    }
  }
  for (int a = 0; a < kActCount; a++) {
    if (on) cmd[a] = z.sent[a];
    else z.sent[a] = cmd[a];
  }
}

using DownFn = void (*)(Zombie&, const Sense&, Muscle*, double*);
constexpr DownFn kDownControl[kDownCount] = {nullptr, downCurl, downRest, downStrain, downSide, downReach, downGrab, downDrag, downAgonal};

void control(Zombie& z) {
  const double dt = m->opt.timestep;
  const Sense s = sense(z);
  z.t += dt;
  z.stagger = std::fmax(0, z.stagger - kStaggerDecay * dt);
  z.startle *= std::exp(-dt / kStartleTau);
  for (double& b : z.buckle) b *= std::exp(-dt / kBuckleTau);
  z.stumble = std::fmax(0, z.stumble - dt);
  for (Wound& w : z.wounds) {
    w.pain *= std::exp(-dt / kPainTau);
    w.age += dt;
  }
  if (z.brain != Brain::Dead) {
    z.bled += bleedRate(z) * dt;
    if (bloodLost(z) >= kDiesAt) {
      z.bledOut = true;
      enter(z, Brain::Dead);
    }
  } else {
    z.bled += drainRate(z) * dt;
  }

  const bool down = s.tilt > kFallTilt || s.height < kFallHeight;
  // Past this it cannot stay on its feet or keep crawling: it faints.
  const bool fainting = consciousness(z) < 0.5;
  if (fainting && (z.brain == Brain::Walk || z.brain == Brain::GettingUp)) enter(z, Brain::Fallen);
  switch (z.brain) {
    case Brain::Walk:
      exert(z, -1);
      if (std::fmin(z.strength[kKneeR], z.strength[kKneeL]) < kKneelLegs && !down && std::fmax(z.buckle[0], z.buckle[1]) > 0.2 &&
          z.footDown[z.strength[kKneeL] > z.strength[kKneeR] ? 1 : 0]) {
        enter(z, Brain::GettingUp);
        enterStage(z, Stage::Kneel);
        z.lead = z.strength[kKneeL] > z.strength[kKneeR] ? 1 : 0;
      } else if (down) {
        enter(z, Brain::Fallen);
      }
      break;
    case Brain::Fallen: {
      z.downT += dt;
      if (z.down == Down::Agonal) break;
      if (consciousness(z) < (kOutAt - kAgonalAt) / (kOutAt - kFadesAt)) {
        enterDown(z, Down::Agonal);
        break;
      }
      exert(z, kDownSpecs[(int)z.down].spend);
      const bool resting = kDownSpecs[(int)z.down].spend < 0;
      // A grip is taken fresh and held until it tires; a rest is not cut short to take one.
      const bool fresh = z.energy >= (resting ? z.restTo : kTired + 0.5 * kWind * stamina(z));
      // A roll is finished before it grabs: grabbing from three quarters over, it rolled back away.
      const bool inReach = grabbingArm(z, -1, z.down == Down::Grab ? kHoldReach : kArmReach) >= 0 && z.down != Down::Writhe && z.down != Down::Strain &&
                           !(z.down == Down::Drag && !z.crawling) &&
                           (z.down == Down::Grab ? z.energy > kTired : fresh);
      if (z.down == Down::Grab) z.grabbedAt = z.t;
      if (inReach && z.down != Down::Grab) {
        enterDown(z, Down::Grab);
      } else if (z.down == Down::Grab && !inReach) {
        z.downFor = std::fmin(z.downFor, z.downT + 0.5);
      }
      if (kDownSpecs[(int)z.down].spend < 0 ? z.downT > z.downFor && z.energy >= z.restTo : z.downT > z.downFor || z.energy <= kTired) {
        // Half way over, it finishes the roll before it rests: let go, it falls back flat.
        if (z.down == Down::Drag && !z.crawling && z.energy > 0) break;
        // A push-up, once begun, is pushed to the top before it gives out.
        if (z.down == Down::Strain && z.downT < z.build + kStrainHold && z.energy > 0) break;
        // Fit enough and rested, it gets up once it has stopped tumbling, each try after a longer
        // rest than the last. With legs that will not hold it, or after three tries, it stays down
        // and drags itself.
        const bool legs = std::fmin(z.strength[kKneeR], z.strength[kKneeL]) >= kGetUpLegs;
        if (fitToRise(z) && legs && z.attempts < 3 && z.t >= z.riseAfter && z.energy >= kTired + kWind * stamina(z)) {
          if (z.t < kSettleTime || mju_norm3(z.vel) > kSettleSpeed) break;
          // The tracked rise solves a whole-body QP; only so many run at once, the rest lie a while longer.
          int tracking = 0;
          for (const Zombie& o : zombies) tracking += o.brain == Brain::GettingUp && o.stage == Stage::Track;
          if (tracking >= (int)tune[kTrackSlots]) break;
          armFromPose(z, 0);
          armFromPose(z, 1);
          enter(z, Brain::GettingUp);
          enterStage(z, Stage::Track);
          trackRoute(z, false);
          break;
        }
        chooseDown(z, s);
      }
      break;
    }
    case Brain::GettingUp:
      exert(z, kGetUpSpend);
      z.risePeak = std::fmax(z.risePeak, d->xpos[3 * z.pelvis + 2]);
      z.stageT += dt;
      if (z.stage == Stage::Kneel && d->xpos[3 * z.pelvis + 2] < 0.3) {
        // It did not catch itself on the knee: it is down, and lies there first like any fall.
        enter(z, Brain::Fallen);
      } else if (!advance(z, s)) {
        enter(z, Brain::Fallen);
      }
      break;
    case Brain::Dead:
      break;
  }

  Intent in = baseIntent();
  for (const Reflex& r : kReflexes) {
    if (r.brains & (1u << (int)z.brain)) r.apply(z, s, in);
  }
  // Just up off its hands: the COM goal climbs from where it was, standing up slowly.
  if (z.brain == Brain::Walk && z.riseT < tune[kBearRise]) {
    const double x = z.riseT / tune[kBearRise];
    in.height = z.riseFrom + (in.height - z.riseFrom) * x * x * (3 - 2 * x);
    in.speed = 0;
    z.riseT += dt;
  }

  Muscle cmd[kActCount];
  restPose(cmd);
  switch (z.brain) {
    case Brain::Walk:
      z.tone = vitality(z) * perfusion(z);
      posture(in, cmd);
      walk(z, s, in, cmd);
      arms(z, in, cmd);
      break;
    case Brain::Fallen: {
      z.tone = vitality(z) * perfusion(z);
      if (z.down != Down::Writhe) in.writhe = 0;
      fallen(z, in, cmd);
      for (int side = 0; side < 2; side++) {
        if (kDownSpecs[(int)z.down].arms[side]) in.arm[side] = Arm::Reach;
      }
      arms(z, in, cmd);
      double tau[kActCount] = {0};
      if (kDownControl[(int)z.down]) kDownControl[(int)z.down](z, s, cmd, tau);
      for (int a = 0; a < kActCount; a++) cmd[a].ff += tau[a];
      break;
    }
    case Brain::GettingUp: {
      z.tone = vitality(z) * perfusion(z);
      double tau[kActCount] = {0};
      kStages[(int)z.stage].control(z, s, cmd, tau);
      for (int a = 0; a < kActCount; a++) cmd[a].ff += tau[a];
      break;
    }
    case Brain::Dead:
      z.tone = agonal(z, cmd);
      break;
  }
  const bool floor = z.brain == Brain::Fallen && z.down != Down::Agonal;
  smoothDrive(z, !floor ? 0 : z.down == Down::Drag ? tune[kDragDriveHz] : kDriveHz, cmd);

  for (int a = 0; a < kActCount; a++) {
    const double scale = toneFor(z, a) * z.strength[a];
    Muscle mu = cmd[a];
    mu.kp *= scale;
    mu.kd *= scale;
    mu.ff *= scale;
    drive(z.act[a], mu, scale * kActuators[a].maxTorque);
  }
}

// Marks which zombie feet touch anything that is not part of the same zombie.
void senseFeet() {
  for (Zombie& z : zombies) z.footDown[0] = z.footDown[1] = false;
  for (auto& t : touching) t -= t > 0;
  for (int i = 0; i < d->ncon; i++) {
    const int b1 = m->geom_bodyid[d->contact[i].geom[0]], b2 = m->geom_bodyid[d->contact[i].geom[1]];
    if (bodyZombie[b1] == bodyZombie[b2]) continue;
    touching[b1] = touching[b2] = kTouchHold;
    if (bodyFoot[b1] >= 0) zombies[bodyZombie[b1]].footDown[bodyFoot[b1]] = true;
    if (bodyFoot[b2] >= 0) zombies[bodyZombie[b2]].footDown[bodyFoot[b2]] = true;
  }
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
    o[kSfBrain] = (float)z.brain;
    o[kSfTime] = (float)z.t;
    o[kSfX] = (float)p[0];
    o[kSfY] = (float)p[1];
    o[kSfHeight] = (float)p[2];
    o[kSfSpeed] = (float)std::hypot(z.vel[0], z.vel[1]);
    o[kSfTiltDeg] = (float)(std::acos(clamp(d->xmat[9 * z.torso + 8], -1, 1)) * 180 / mjPI);
    o[kSfTone] = (float)z.tone;
    for (int l = 0; l < kLimbCount; l++) o[kSfLimbStrength + l] = (float)limbStrength(z, (Limb)l);
    o[kSfFalls] = (float)z.falls;
    o[kSfGetUps] = (float)z.getups;
    o[kSfStage] = z.brain == Brain::GettingUp ? (float)z.stage : -1;
    o[kSfFacing] = (float)d->xmat[9 * z.torso + 6];
    o[kSfStep] = (float)z.sub;
    o[kSfBlood] = (float)bloodLost(z);
    o[kSfBleed] = (float)(z.brain == Brain::Dead ? drainRate(z) : bleedRate(z));
    o[kSfAware] = (float)(z.brain == Brain::Dead ? 0 : consciousness(z));
    o[kSfDown] = z.brain == Brain::Fallen ? (float)z.down : -1;
    int grip = 0;
    for (int side = 0; side < 2; side++) grip += playerGap(d->xpos + 3 * z.hand[side]) < kHandRadius + 0.03;
    o[kSfGrip] = (float)grip;
    o[kSfSevere] = z.brain == Brain::Dead || !fitToRise(z) ? 1 : 0;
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

// Where a round along dir through point leaves the body: the first of its geoms met coming back
// along the line from 0.7 m beyond. A pellet (under kPelletSize rounds of impulse) stops in a
// segment as thick as a thigh or the trunk, as buckshot does, though not in the head.
constexpr double kPelletSize = 0.75, kStopsPellet = 0.05;
bool exitPoint(int body, const double point[3], const double dir[3], double size, double out[3]) {
  const int g0 = m->body_geomadr[body], g1 = g0 + m->body_geomnum[body];
  double thick = 0;
  for (int g = g0; g < g1; g++) thick = std::fmax(thick, m->geom_size[3 * g]);
  if (size < kPelletSize && thick >= kStopsPellet && bodyLimb[body] != kHead) return false;
  double back[3], from[3];
  mju_scl3(back, dir, -1 / mju_norm3(dir));
  mju_addScl3(from, point, back, -0.7);
  double best = -1;
  for (int g = g0; g < g1; g++) {
    const double t = mju_rayGeom(d->geom_xpos + 3 * g, d->geom_xmat + 9 * g, m->geom_size + 3 * g, from, back, m->geom_type[g], nullptr);
    if (t >= 0 && (best < 0 || t < best)) best = t;
  }
  if (best < 0 || best > 0.69) return false;
  mju_addScl3(out, from, back, best);
  return true;
}

// Records the wound where the round went in and sets off the reflexes that answer it.
// A round landing close to an open wound on the same body, as shotgun pellets do, deepens it.
// size is the round's impulse in units of kRoundImpulse.
void wound(Zombie& z, int body, const double point[3], const double normal[3], const double dir[3], double pain, double size) {
  constexpr double kSameWound = 0.1;
  const double* R = d->xmat + 9 * body;
  double rel[3], local[3];
  mju_sub3(rel, point, d->xpos + 3 * body);
  mju_mulMatTVec3(local, R, rel);
  int slot = -1;
  for (int i = 0; i < kMaxWounds && slot < 0; i++) {
    if (z.wounds[i].body == body && mju_dist3(z.wounds[i].local, local) < kSameWound) slot = i;
  }
  const double bleed = kBodyLimbs[bodySite[body]].bleed * size;
  if (slot >= 0) {
    Wound& w = z.wounds[slot];
    w.pain += pain;
    w.bleed += bleed;
    double exitAt[3];
    if (!w.through && exitPoint(body, point, dir, size, exitAt)) {
      w.through = true;
      mju_sub3(rel, exitAt, d->xpos + 3 * body);
      mju_mulMatTVec3(w.exit, R, rel);
    }
  } else {
    slot = 0;
    for (int i = 0; i < kMaxWounds; i++) {
      if (z.wounds[i].body < 0) {
        slot = i;
        break;
      }
      if (z.wounds[i].pain < z.wounds[slot].pain) slot = i;
    }
    Wound& w = z.wounds[slot];
    if (w.body >= 0) z.ooze += woundBleed(z, slot) / (1 - bloodLost(z));
    double out[3];
    mju_copy3(w.local, local);
    // Facing back along the shot, whichever way the ray reported it.
    mju_scl3(out, normal, mju_dot3(normal, dir) > 0 ? -1 : 1);
    mju_mulMatTVec3(w.normal, R, out);
    w.body = body;
    w.pain = pain;
    w.age = 0;
    w.bleed = bleed;
    double exitAt[3];
    w.through = exitPoint(body, point, dir, size, exitAt);
    if (w.through) {
      mju_sub3(rel, exitAt, d->xpos + 3 * body);
      mju_mulMatTVec3(w.exit, R, rel);
    }
    for (int side = 0; side < 2; side++) {
      if (z.clutch[side] == slot) z.clutch[side] = -1;
    }
  }
  z.trauma += pain;
  z.startle = 1;
  const Limb limb = (Limb)bodyLimb[body];
  if (limb == kLegR || limb == kLegL) z.buckle[limb == kLegR ? 0 : 1] = 1;
  const double flat = std::hypot(dir[0], dir[1]);
  if (limb == kTorso && flat > 1e-6) {
    z.stumble = kStumbleTime;
    z.away[0] = dir[0] / flat;
    z.away[1] = dir[1] / flat;
    // Off the midline the round turns the chest about the spine, struck side back, and the trunk
    // goes with it rather than fighting it.
    const double* c = d->xpos + 3 * z.torso;
    const double turn = ((point[0] - c[0]) * dir[1] - (point[1] - c[1]) * dir[0]) / mju_norm3(dir);
    z.spin = clamp(tune[kStumbleSpin] * turn, -0.7, 0.7);
  }
}

int hit(int zi, int body, const double point[3], const double normal[3], const double dir[3], double impulseMag) {
  Zombie& z = zombies[zi];
  const Limb limb = (Limb)bodyLimb[body];
  const LimbDamage& dmg = kLimbDamage[limb];
  // A corpse takes its wounds too: they drain like any other.
  if (z.brain == Brain::Dead || dmg.lethal) {
    wound(z, body, point, normal, dir, 0, impulseMag / kRoundImpulse);
    if (z.brain == Brain::Dead) return kHitZombie;
    enter(z, Brain::Dead);
    return kHitZombie | kHitKilled;
  }
  wound(z, body, point, normal, dir, impulseMag * dmg.pain, impulseMag / kRoundImpulse);
  for (int a = 0; a < kActCount; a++) {
    if (kActuators[a].limb == limb) z.strength[a] *= std::pow(dmg.strengthMult, impulseMag / kRoundImpulse);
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
  q[2] = kStandHeight;
  double qYaw[4], qPitch[4];
  const double pitchAxis[3] = {0, 1, 0};
  yawQuat(qYaw, yaw);
  mju_axisAngle2Quat(qPitch, pitchAxis, tune[kHunch] + tune[kPelvisPitch]);
  mju_mulQuat(q + 3, qYaw, qPitch);
  double pose[kActCount];
  standPose(pose);
  for (int a = 0; a < kActCount; a++) d->qpos[z.jq[a]] = pose[a];
  mju_zero(d->qvel + z.dof, kZombieNv);
  for (double& s : z.strength) s = 1;
  z.stagger = 0;
  for (Wound& w : z.wounds) w = {-1, {0, 0, 0}, {0, 0, 0}, 0, 0, 0, false, {0, 0, 0}};
  z.bled = 0;
  z.ooze = 0;
  z.startle = 0;
  z.buckle[0] = z.buckle[1] = 0;
  z.trauma = 0;
  z.stumble = 0;
  z.spin = 0;
  for (double& v : z.thrash) v = 0;
  for (double& v : z.wander) v = 0;
  // Seeded from where it was put, so every zombie, and every life of one, writhes its own way.
  z.noise = 0x9e3779b9u * (uint32_t)(&z - zombies.data() + 1) ^ (uint32_t)(int32_t)(1000 * x) * 0x85ebca6bu ^ (uint32_t)(int32_t)(1000 * y) * 0xc2b2ae35u;
  if (z.noise == 0) z.noise = 1;
  z.clutch[0] = z.clutch[1] = -1;
  z.arm[0] = z.arm[1] = Arm::Reach;
  z.brain = Brain::Walk;
  z.t = 0;
  z.tone = 1;
  z.gait = {false, 0, 0, {0, 0}};
  z.heading = yaw;
  z.crawlPhase = 0;
  z.rollSide = -1;
  z.falls = 0;
  z.getups = 0;
  z.attempts = 0;
  z.stage = Stage::Kneel;
  z.stageT = 0;
  z.riseT = 1e9;
  z.down = Down::Writhe;
  z.energy = 1;
  z.restTo = 0;
  z.riseAfter = 0;
  z.downT = z.downFor = 0;
  z.strains = 0;
  z.reaches = 0;
  z.reachAfter = 0;
  z.breath = 0;
  z.bledOut = false;
  for (double& w : z.mood) w = std::exp(0.5 * gauss(z));
}

// Call after mj_forward: drops the zombie so its soles touch the floor, and starts the COM
// tracker at rest.
void settle(Zombie& z) {
  const double sole = std::fmin(d->xpos[3 * z.foot[0] + 2], d->xpos[3 * z.foot[1] + 2]) - 0.027;
  d->qpos[z.qpos + 2] -= sole - 0.001;
  mj_kinematics(m, d);
  mj_comPos(m, d);
  mju_copy3(z.com, d->subtree_com + 3 * z.torso);
  mju_zero3(z.vel);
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
      geom->friction[0] = bl.friction;
    }
  }
  mj_deleteModel(ref);
  return true;
}

mjsJoint* addHinge(mjSpec* spec, mjsBody* body, const char* name, const double pos[3], const double axis[3], double lo, double hi) {
  mjsJoint* j = mjs_addJoint(body, mjs_findDefault(spec, "body"));
  mjs_setName(j->element, name);
  j->type = mjJNT_HINGE;
  mju_copy3(j->pos, pos);
  mju_copy3(j->axis, axis);
  j->limited = mjLIMITED_TRUE;
  j->range[0] = lo;
  j->range[1] = hi;
  return j;
}

// Re-adds a joint at the end of its body's joint list, so joints added before it sit closer to
// the parent in the kinematic chain.
void moveJointLast(mjSpec* spec, mjsBody* body, const char* name) {
  mjsJoint* old = mjs_asJoint(mjs_findElement(spec, mjOBJ_JOINT, name));
  const mjsJoint copy = *old;
  mjs_delete(spec, old->element);
  mjsJoint* j = mjs_addJoint(body, nullptr);
  mjsElement* el = j->element;
  mjDoubleVec* userdata = j->userdata;
  mjString* info = j->info;
  *j = copy;
  j->element = el;
  j->userdata = userdata;
  j->info = info;
  mjs_setName(el, name);
}

// The cervical spine as three hinges: the head's flexion (+) and extension, side bend and turn on
// the chest, stopping at an adult's passive range in degrees (flexion 55, extension 65, side bend 40,
// turn 78). Ligaments and capsules stiffen over the last kNeckRamp before each stop rather than at it,
// so each limit acts from kNeckRamp short of its stop, its impedance rising from nothing there to full
// at the stop. The motions are coupled: a neck turned to its end cannot also bend to its end. Fixed
// tendons bound each pair of angles and all three together, each angle measured against its stop:
// |a| + |b| <= kNeckPair and |a| + |b| + |c| <= kNeckAll, a polytope near the ellipsoid on which a
// real neck's combined motion ends. Tissue damping (N*m*s/rad) keeps a limp head from rolling about
// under a dying body's gasps; at a quarter of it the head turned up to 14 degrees a second.
constexpr double kNeckStop[3][2] = {{-65, 55}, {-40, 40}, {-78, 78}};
constexpr double kNeckRamp = 12 * mjPI / 180, kNeckPair = 1.3, kNeckAll = 1.5, kNeckRampShare = 0.15;
constexpr double kNeckDamping = 2, kNeckStiffness = 1, kNeckArmature = 0.01;

void addNeck(mjSpec* spec) {
  mjsBody* head = mjs_findBody(spec, "head");
  const double pivot[3] = {0, 0, -0.11};
  const char* names[3] = {"neck_y", "neck_x", "neck_z"};
  const double axes[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}};
  double scale[3];
  for (int k = 0; k < 3; k++) {
    mjsJoint* j = addHinge(spec, head, names[k], pivot, axes[k], kNeckStop[k][0], kNeckStop[k][1]);
    j->margin = kNeckRamp;
    j->solimp_limit[0] = 0;
    j->solimp_limit[1] = 0.99;
    j->solimp_limit[2] = kNeckRamp;
    j->damping[0] = kNeckDamping;
    j->stiffness[0] = kNeckStiffness;
    j->armature = kNeckArmature;
    scale[k] = 180 / mjPI / (0.5 * (kNeckStop[k][1] - kNeckStop[k][0]));
  }
  auto tendon = [&](const double sign[3], double bound) {
    mjsTendon* t = mjs_addTendon(spec, nullptr);
    for (int k = 0; k < 3; k++) {
      if (sign[k] != 0) mjs_wrapJoint(t, names[k], sign[k] * scale[k]);
    }
    t->limited = mjLIMITED_TRUE;
    t->range[0] = -bound;
    t->range[1] = bound;
    t->margin = kNeckRampShare;
    t->solimp_limit[0] = 0;
    t->solimp_limit[1] = 0.99;
    t->solimp_limit[2] = kNeckRampShare;
  };
  for (int a = 0; a < 3; a++) {
    for (int b = a + 1; b < 3; b++) {
      for (double s : {1.0, -1.0}) {
        double sign[3] = {0, 0, 0};
        sign[a] = 1;
        sign[b] = s;
        tendon(sign, kNeckPair);
      }
    }
  }
  for (double sx : {1.0, -1.0}) {
    for (double sz : {1.0, -1.0}) {
      const double sign[3] = {1, sx, sz};
      tendon(sign, kNeckAll);
    }
  }
}

// Every limb and trunk joint's passive stops in degrees, in the joint's own sign, at an adult's
// range (AAOS norms; the r12 and r13 rows in optimize/progress.tsv). Capsules and ligaments take up
// over the last `ramp` degrees before each stop, so each limit acts from that far short of its stop,
// its impedance rising from nothing there to full at it: a limb that arrives fast or a muscle that
// pushes on decelerates into the stop instead of passing it, which a limit acting only at the stop
// did by 10 to 50 degrees. The humanoid's own stops were wider than an adult's at the ankle (50 each
// way), the hip's flexion and outward turn and the knee's flexion, and narrower at the hip's spread;
// its elbow hyperextended 30 degrees, and its first shoulder hinge stopped at 60 degrees one way,
// short of how far a human arm crosses the chest. Its elbow sits at 70.5 degrees of flexion at zero;
// a human elbow goes from 10 degrees past straight to about 145. The humanoid has no shoulder
// girdle: the clavicle swings the shoulder forward and up about the sternum, and the third shoulder
// hinge twists the upper arm.
struct JointStop {
  const char* joint;
  bool paired;  // one per side, named <joint>_right and <joint>_left
  double lo, hi, ramp;
};
constexpr JointStop kJointStops[] = {
    {"abdomen_z", false, -45, 45, 12},  {"abdomen_y", false, -75, 30, 12}, {"abdomen_x", false, -35, 35, 12},
    {"hip_x", true, -40, 25, 12},       {"hip_z", true, -50, 35, 12},      {"hip_y", true, -130, 20, 12},
    {"knee", true, -155, 2, 8},         {"ankle_y", true, -30, 50, 12},    {"ankle_x", true, -20, 35, 12},
    {"shoulder1", true, -85, 85, 12},   {"shoulder2", true, -85, 60, 12},  {"elbow", true, -80, 75, 12},
    {"clavicle_z", true, -15, 25, 8},   {"clavicle_x", true, -10, 35, 8},  {"shoulder3", true, -70, 70, 12},
};

void humanize(mjSpec* spec) {
  for (int side = 0; side < 2; side++) {
    const double s = side == 0 ? 1 : -1;
    mjsBody* arm = mjs_findBody(spec, side == 0 ? "upper_arm_right" : "upper_arm_left");
    const double sternum[3] = {0.04, 0.15 * s, 0.01};
    const double zAxis[3] = {0, 0, s}, xAxis[3] = {-s, 0, 0};
    addHinge(spec, arm, side == 0 ? "clavicle_z_right" : "clavicle_z_left", sternum, zAxis, 0, 0);
    addHinge(spec, arm, side == 0 ? "clavicle_x_right" : "clavicle_x_left", sternum, xAxis, 0, 0);
    moveJointLast(spec, arm, side == 0 ? "shoulder1_right" : "shoulder1_left");
    moveJointLast(spec, arm, side == 0 ? "shoulder2_right" : "shoulder2_left");
    const double origin[3] = {0, 0, 0}, along[3] = {1, -s, -1};
    addHinge(spec, arm, side == 0 ? "shoulder3_right" : "shoulder3_left", origin, along, 0, 0);
  }
  addNeck(spec);
  for (const JointStop& s : kJointStops) {
    for (const char* side : {"_right", "_left"}) {
      const std::string name = std::string(s.joint) + (s.paired ? side : "");
      mjsJoint* j = mjs_asJoint(mjs_findElement(spec, mjOBJ_JOINT, name.c_str()));
      j->range[0] = s.lo;
      j->range[1] = s.hi;
      const double ramp = s.ramp * mjPI / 180;
      j->margin = ramp;
      j->solimp_limit[0] = 0;
      j->solimp_limit[1] = 0.99;
      j->solimp_limit[2] = ramp;
      if (!s.paired) break;
    }
  }
  for (int a = kClavZR; a < kActCount; a++) {
    mjsActuator* act = mjs_addActuator(spec, nullptr);
    mjs_setName(act->element, kActuators[a].name);
    mjs_setToMotor(act);
    act->trntype = mjTRN_JOINT;
    act->gear[0] = 20;
    mjs_setString(act->target, kActuators[a].name);
  }
}

void destroy() {
  if (d) mj_deleteData(d);
  if (m) mj_deleteModel(m);
  d = nullptr;
  m = nullptr;
  zombies.clear();
}

#include "getup_policy.h"

// The arena with nzombies copies of the body, as a spec the caller compiles and deletes; null with
// `error` set when the XML is bad.
mjSpec* buildWorld(const char* arenaXml, const char* zombieXml, int nzombies) {
  mjSpec* world = mj_parseXMLString(arenaXml, nullptr, error, sizeof(error));
  if (!world) return nullptr;
  mjSpec* body = mj_parseXMLString(zombieXml, nullptr, error, sizeof(error));
  if (!body) {
    mj_deleteSpec(world);
    return nullptr;
  }
  mjsMaterial* skin = mjs_asMaterial(mjs_findElement(body, mjOBJ_MATERIAL, "body"));
  if (skin) {
    const float rgba[4] = {0.42f, 0.5f, 0.38f, 1};
    std::memcpy(skin->rgba, rgba, sizeof(rgba));
  }
  while (mjsElement* key = mjs_firstElement(body, mjOBJ_KEY)) mjs_delete(body, key);
  humanize(body);
  if (!scaleToHumanMass(body)) {
    mj_deleteSpec(world);
    mj_deleteSpec(body);
    return nullptr;
  }

  if (mjsElement* floor = mjs_findElement(world, mjOBJ_GEOM, "floor")) mjs_asGeom(floor)->friction[0] = kFloorFriction;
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
      return nullptr;
    }
  }
  mj_deleteSpec(body);
  world->memory = (16 + 4 * (mjtSize)nzombies) << 20;
  return world;
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* dw_error() { return error; }

// Returns ngeom, or -1 with dw_error() set.
EMSCRIPTEN_KEEPALIVE int dw_init(const char* arenaXml, const char* zombieXml, int nzombies) {
  destroy();
  error[0] = 0;
  mjSpec* world = buildWorld(arenaXml, zombieXml, nzombies);
  if (!world) return -1;
  m = mj_compile(world, nullptr);
  if (!m) std::snprintf(error, sizeof(error), "compile failed: %s", mjs_getError(world));
  mj_deleteSpec(world);
  if (!m) return -1;
  d = mj_makeData(m);

  playerBody = mj_name2id(m, mjOBJ_BODY, "player");
  bodyZombie.assign(m->nbody, -1);
  bodyLimb.assign(m->nbody, -1);
  bodyFoot.assign(m->nbody, -1);
  bodySite.assign(m->nbody, -1);
  touching.assign(m->nbody, 0);
  zombies.assign(nzombies, Zombie{});
  for (int i = 0; i < nzombies; i++) {
    Zombie& z = zombies[i];
    char prefix[16];
    std::snprintf(prefix, sizeof(prefix), "z%d_", i);
    z.torso = resolve(prefix, "torso", mjOBJ_BODY);
    z.pelvis = resolve(prefix, "pelvis", mjOBJ_BODY);
    z.foot[0] = resolve(prefix, "foot_right", mjOBJ_BODY);
    z.foot[1] = resolve(prefix, "foot_left", mjOBJ_BODY);
    z.shin[0] = resolve(prefix, "shin_right", mjOBJ_BODY);
    z.shin[1] = resolve(prefix, "shin_left", mjOBJ_BODY);
    z.shoulder[0] = resolve(prefix, "upper_arm_right", mjOBJ_BODY);
    z.shoulder[1] = resolve(prefix, "upper_arm_left", mjOBJ_BODY);
    z.hand[0] = resolve(prefix, "hand_right", mjOBJ_BODY);
    z.hand[1] = resolve(prefix, "hand_left", mjOBJ_BODY);
    bodyFoot[z.foot[0]] = 0;
    bodyFoot[z.foot[1]] = 1;
    z.qpos = m->jnt_qposadr[m->body_jntadr[z.torso]];
    z.dof = m->jnt_dofadr[m->body_jntadr[z.torso]];
    z.mass = m->body_subtreemass[z.torso];
    for (int a = 0; a < kActCount; a++) {
      z.act[a] = resolve(prefix, kActuators[a].name, mjOBJ_ACTUATOR);
      z.jnt[a] = m->actuator_trnid[2 * z.act[a]];
      z.jq[a] = m->jnt_qposadr[z.jnt[a]];
      z.jd[a] = m->jnt_dofadr[z.jnt[a]];
      m->actuator_biastype[z.act[a]] = mjBIAS_AFFINE;
      m->actuator_ctrllimited[z.act[a]] = 0;
      m->actuator_forcelimited[z.act[a]] = 1;
    }
    for (const BodyLimb& bl : kBodyLimbs) {
      int b = resolve(prefix, bl.body, mjOBJ_BODY);
      bodyZombie[b] = i;
      bodyLimb[b] = bl.limb;
      bodySite[b] = &bl - kBodyLimbs;
      z.site[&bl - kBodyLimbs] = b;
    }
    const double* q = m->qpos0 + z.qpos;
    placeZombie(z, q[0], q[1], 2 * std::atan2(q[6], q[3]));
  }
  mj_forward(m, d);
  for (Zombie& z : zombies) settle(z);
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

// Split step so the controller reads this step's kinematics and contacts, not last step's.
EMSCRIPTEN_KEEPALIVE void dw_step(int n) {
  for (int i = 0; i < n; i++) {
    mj_step1(m, d);
    senseFeet();
    for (Zombie& z : zombies) control(z);
    mj_step2(m, d);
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
    lastHit[9] = (float)hit(bodyZombie[b], b, point, normal, dir, impulse);
  }
  writeOutputs();
  return b;
}

// Horizontal push on the nearest living zombie torso within range and in front of the player.
// Whether it falls is up to its stepping response. Returns the zombie index or -1.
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
  writeOutputs();
  return best;
}

// Whether zombie zi's body overlaps anything but the floor: a wall, a crate, another body.
bool overlaps(int zi) {
  const int floor = mj_name2id(m, mjOBJ_GEOM, "floor");
  for (int i = 0; i < d->ncon; i++) {
    const mjContact& c = d->contact[i];
    if (c.dist >= 0 || c.geom[0] == floor || c.geom[1] == floor) continue;
    const int z0 = bodyZombie[m->geom_bodyid[c.geom[0]]], z1 = bodyZombie[m->geom_bodyid[c.geom[1]]];
    if ((z0 == zi) != (z1 == zi)) return true;
  }
  return false;
}

// A body put down inside a wall is pushed out by its contacts in one step, fast enough to blow the
// simulation up, so the zombie goes to the nearest clear spot round the one asked for.
EMSCRIPTEN_KEEPALIVE void dw_respawn(int zi, double x, double y, double yaw) {
  for (int ring = 0; ring <= 12; ring++) {
    const int around = ring == 0 ? 1 : 8 * ring;
    for (int k = 0; k < around; k++) {
      const double a = 2 * mjPI * k / around, r = 0.25 * ring;
      placeZombie(zombies[zi], x + r * std::cos(a), y + r * std::sin(a), yaw);
      mj_forward(m, d);
      settle(zombies[zi]);
      mj_forward(m, d);
      if (!overlaps(zi)) {
        writeOutputs();
        return;
      }
    }
  }
  placeZombie(zombies[zi], x, y, yaw);
  mj_forward(m, d);
  settle(zombies[zi]);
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

// Zombie zi's joint angles in rad, in kActuators order.
EMSCRIPTEN_KEEPALIVE const double* dw_joints(int zi) {
  static double q[kActCount];
  for (int a = 0; a < kActCount; a++) q[a] = jointPos(zombies[zi], a);
  return q;
}

// One step of the learned get-up for zombie zi (observe, run the network, set its muscles). Not
// called by the brain yet, whose next control() overrides the muscles; test/policycost.mjs prices it.
EMSCRIPTEN_KEEPALIVE void dw_getup_policy(int zi) { getupStep(zombies[zi]); }

// Dev lever: overrides one walking gain (see Tune) so tuning sweeps need no rebuild.
EMSCRIPTEN_KEEPALIVE void dw_tune(int i, double v) {
  if (i >= 0 && i < kTuneCount) tune[i] = v;
}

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
