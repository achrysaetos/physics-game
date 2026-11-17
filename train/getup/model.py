"""The game's zombie model and muscle table, as `dwopt exportmodel` wrote them to data/."""
import json
import os
import struct

import mujoco
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def read_arrays(path):
  out = {}
  with open(path, 'rb') as f:
    raw = f.read()
  at = 0
  while at < len(raw):
    (n,) = struct.unpack_from('<H', raw, at)
    name = raw[at + 2:at + 2 + n].decode()
    kind = chr(raw[at + 2 + n])
    (count,) = struct.unpack_from('<q', raw, at + 3 + n)
    at += 11 + n
    dtype = np.float64 if kind == 'd' else np.int32
    out[name] = np.frombuffer(raw, dtype, count, at)
    at += count * dtype().itemsize
  return out


def load(data=DATA):
  """MjModel equal to the game's: the MJCF for structure, every numeric array from the game itself."""
  model = mujoco.MjModel.from_xml_path(os.path.join(data, 'zombie.xml'))
  exact = read_arrays(os.path.join(data, 'zombie.arrays'))
  copied = 0
  for name, values in exact.items():
    field = getattr(model, name, None)
    if not isinstance(field, np.ndarray) or field.size != values.size:
      continue
    field.reshape(-1)[:] = values
    copied += 1
  with open(os.path.join(data, 'zombie.json')) as f:
    meta = json.load(f)
  return model, meta, copied
