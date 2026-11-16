"""ctypes binding to the native build of core/deadweight.cc (train/build-native.sh)."""
import ctypes as C
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BRAINS = ['Walk', 'Fallen', 'GettingUp', 'Dead']
SF = dict(brain=0, time=1, x=2, y=3, height=4, speed=5, tilt_deg=6, limb_strength=7, falls=13, getups=14)
LIMBS = ['head', 'torso', 'legR', 'legL', 'armR', 'armL']
PISTOL, SHOTGUN, SHOVE, SHOVE_RANGE = 0.008 * 360, 9 * 0.0035 * 400, 35.0, 1.6

D, I, F = C.c_double, C.c_int, C.POINTER(C.c_float)
SIGNATURES = {
    'dw_init': (I, [C.c_char_p, C.c_char_p, I]),
    'dw_error': (C.c_char_p, []),
    'dw_set_player': (None, [D, D, D]),
    'dw_step': (None, [I]),
    'dw_shoot': (I, [D, D, D, D, D, D, D]),
    'dw_shove': (I, [D, D]),
    'dw_respawn': (None, [I, D, D, D]),
    'dw_zombie_state': (F, []),
    'dw_state_stride': (I, []),
    'dw_xpos': (C.POINTER(C.c_double), []),
    'dw_body_id': (I, [C.c_char_p]),
    'dw_nonfinite': (I, []),
    'dw_zombie_external_wrench': (D, []),
    'dw_obs_size': (I, []),
    'dw_act_size': (I, []),
    'dw_set_external_policy': (None, [I]),
    'dw_observe': (None, [I, F]),
    'dw_act': (None, [I, F]),
    'dw_pin_goal': (None, [I, D, D]),
    'dw_set_strength': (None, [I, I, D]),
}


class Core:
    def __init__(self, nzombies, arena='train/arena.xml'):
        self.lib = lib = C.CDLL(str(ROOT / 'train' / 'native' / 'libdeadweight.so'))
        for name, (res, args) in SIGNATURES.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, args
        arena_xml = (ROOT / arena).read_bytes()
        body_xml = (ROOT / 'assets' / 'humanoid.xml').read_bytes()
        if lib.dw_init(arena_xml, body_xml, nzombies) < 0:
            raise RuntimeError(lib.dw_error().decode())
        self.n = nzombies
        self.obs_size, self.act_size = lib.dw_obs_size(), lib.dw_act_size()
        self.stride = lib.dw_state_stride()
        self._obs = np.zeros((nzombies, self.obs_size), np.float32)
        self.ids = {}

    def state(self):
        p = self.lib.dw_zombie_state()
        return np.ctypeslib.as_array(p, (self.n, self.stride)).copy()

    def observe(self):
        for i in range(self.n):
            self.lib.dw_observe(i, self._obs[i].ctypes.data_as(F))
        return self._obs.copy()

    def act(self, actions):
        a = np.ascontiguousarray(actions, np.float32)
        for i in range(self.n):
            self.lib.dw_act(i, a[i].ctypes.data_as(F))

    def body_id(self, name):
        if name not in self.ids:
            self.ids[name] = self.lib.dw_body_id(name.encode())
        return self.ids[name]

    def body_pos(self, name):
        p = self.lib.dw_xpos()
        b = self.body_id(name)
        return np.array([p[3 * b + k] for k in range(3)])

    def __getattr__(self, name):
        return getattr(self.lib, f'dw_{name}')
