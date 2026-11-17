"""PPO in plain JAX for GetupEnv: a Gaussian policy over joint targets and a separate value net.

The policy is the network core/getup_policy.h runs: normalized observation, two tanh layers of
HIDDEN, a linear output clipped to [-1, 1]. export.py writes it out.
"""
import dataclasses

import jax
import jax.numpy as jp
import optax

HIDDEN = 128
VALUE_HIDDEN = 256


@dataclasses.dataclass(frozen=True)
class Config:
  envs: int = 4096
  unroll: int = 32  # policy steps per env per iteration
  epochs: int = 4
  minibatches: int = 8
  lr: float = 3e-4
  gamma: float = 0.99
  lam: float = 0.95
  clip: float = 0.2
  entropy: float = 1e-3
  value_coef: float = 0.5
  max_grad: float = 1.0
  init_log_std: float = -0.7


def dense(key, n_in, n_out, scale=1.0):
  w = jax.random.normal(key, (n_in, n_out)) * scale / jp.sqrt(n_in)
  return {'w': w, 'b': jp.zeros(n_out)}


def init(key, obs, act, cfg):
  k = jax.random.split(key, 6)
  return {
      'pi': [dense(k[0], obs, HIDDEN), dense(k[1], HIDDEN, HIDDEN), dense(k[2], HIDDEN, act, 0.01)],
      'log_std': jp.full(act, cfg.init_log_std, jp.float32),
      'v': [dense(k[3], obs, VALUE_HIDDEN), dense(k[4], VALUE_HIDDEN, VALUE_HIDDEN), dense(k[5], VALUE_HIDDEN, 1)],
  }


def mlp(layers, x):
  for layer in layers[:-1]:
    x = jp.tanh(x @ layer['w'] + layer['b'])
  return x @ layers[-1]['w'] + layers[-1]['b']


# Running observation statistics, frozen into the exported policy.
def norm_init(obs):
  return {'mean': jp.zeros(obs), 'var': jp.ones(obs), 'count': jp.array(1e-4)}


def norm_update(n, batch):
  b_mean, b_var, b_count = batch.mean(0), batch.var(0), batch.shape[0]
  delta = b_mean - n['mean']
  total = n['count'] + b_count
  mean = n['mean'] + delta * b_count / total
  m2 = n['var'] * n['count'] + b_var * b_count + delta**2 * n['count'] * b_count / total
  return {'mean': mean, 'var': m2 / total, 'count': total}


def normalize(n, obs):
  return jp.clip((obs - n['mean']) / jp.sqrt(n['var'] + 1e-8), -5, 5)


def log_prob(mean, log_std, a):
  return jp.sum(-0.5 * ((a - mean) / jp.exp(log_std))**2 - log_std - 0.5 * jp.log(2 * jp.pi), -1)


class PPO:

  def __init__(self, env, cfg):
    self.env, self.cfg = env, cfg
    self.opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad), optax.adam(cfg.lr))
    self.vreset = jax.vmap(env.reset)
    self.vstep = jax.vmap(env.step)
    self.iterate = jax.jit(self._iterate)
    # Built under jit too: an eagerly built first state misses iterate's compile cache once.
    self.start = jax.jit(self._start)

  def _start(self, key):
    from env import ACT, OBS  # noqa: PLC0415
    k1, k2 = jax.random.split(key)
    params = init(k1, OBS, ACT, self.cfg)
    return {
        'params': params,
        'opt': self.opt.init(params),
        'norm': norm_init(OBS),
        'env': self._staggered(k2),
        'key': key,
    }

  def _staggered(self, key):
    """Fresh envs at random points of the episode clock, so timeouts do not all land together."""
    k1, k2 = jax.random.split(key)
    s = self.vreset(jax.random.split(k1, self.cfg.envs))
    return dataclasses.replace(s, steps=jax.random.randint(k2, (self.cfg.envs,), 0, self.env.episode_steps // 2))

  def _rollout(self, params, norm, env_state, key):

    def one(carry, _):
      s, key = carry
      key, k = jax.random.split(key)
      o = normalize(norm, s.obs)
      mean = mlp(params['pi'], o)
      a = mean + jp.exp(params['log_std']) * jax.random.normal(k, mean.shape)
      nxt, r, done, info = self.vstep(s, a)
      out = dict(obs=s.obs, act=a, logp=log_prob(mean, params['log_std'], a), value=mlp(params['v'], o)[:, 0], reward=r, done=done,
                 truncated=info['truncated'], final_obs=info['final_obs'], success=info['success'], com=info['com'],
                 progress=info['progress'], prior=info['prior'], effort=info['effort'])
      return (nxt, key), out

    (env_state, key), traj = jax.lax.scan(one, (env_state, key), None, length=self.cfg.unroll)
    return env_state, traj

  def _iterate(self, ts):
    cfg = self.cfg
    key, k_roll, k_perm = jax.random.split(ts['key'], 3)
    params, norm = ts['params'], ts['norm']
    env_state, traj = self._rollout(params, norm, ts['env'], k_roll)
    value_of = lambda obs: mlp(params['v'], normalize(norm, obs))[..., 0]
    # A timeout is not a terminal state: bootstrap from where it was.
    reward = traj['reward'] + cfg.gamma * value_of(traj['final_obs']) * traj['truncated']
    last = value_of(env_state.obs)

    def gae(carry, t):
      adv, nxt_v = carry
      r, v, d = t
      delta = r + cfg.gamma * nxt_v * (1 - d) - v
      adv = delta + cfg.gamma * cfg.lam * (1 - d) * adv
      return (adv, v), adv

    _, adv = jax.lax.scan(gae, (jp.zeros_like(last), last), (reward, traj['value'], traj['done']), reverse=True)
    ret = adv + traj['value']
    flat = lambda x: x.reshape((-1,) + x.shape[2:])
    batch = dict(obs=flat(traj['obs']), act=flat(traj['act']), logp=flat(traj['logp']), adv=flat(adv), ret=flat(ret))

    def loss_fn(p, mb):
      o = normalize(norm, mb['obs'])
      mean = mlp(p['pi'], o)
      logp = log_prob(mean, p['log_std'], mb['act'])
      ratio = jp.exp(logp - mb['logp'])
      a = (mb['adv'] - mb['adv'].mean()) / (mb['adv'].std() + 1e-8)
      pg = -jp.mean(jp.minimum(ratio * a, jp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * a))
      v = mlp(p['v'], o)[:, 0]
      vf = jp.mean((v - mb['ret'])**2)
      ent = jp.sum(p['log_std'] + 0.5 * jp.log(2 * jp.pi * jp.e))
      return pg + cfg.value_coef * vf - cfg.entropy * ent, (pg, vf)

    n = batch['obs'].shape[0]
    size = n // cfg.minibatches

    def epoch(carry, k):
      p, o = carry
      perm = jax.random.permutation(k, n)

      def mini(carry, i):
        p, o = carry
        idx = jax.lax.dynamic_slice_in_dim(perm, i * size, size)
        mb = jax.tree.map(lambda x: x[idx], batch)
        (loss, (pg, vf)), g = jax.value_and_grad(loss_fn, has_aux=True)(p, mb)
        upd, o = self.opt.update(g, o, p)
        return (optax.apply_updates(p, upd), o), (loss, pg, vf)

      (p, o), stats = jax.lax.scan(mini, (p, o), jp.arange(cfg.minibatches))
      return (p, o), stats

    (params, opt), stats = jax.lax.scan(epoch, (params, ts['opt']), jax.random.split(k_perm, cfg.epochs))
    norm = norm_update(norm, batch['obs'])
    metrics = dict(
        reward=traj['reward'].mean(), episodes=traj['done'].sum(), stands=traj['success'].sum(), com=traj['com'].mean(),
        progress=traj['progress'].mean(), prior=traj['prior'].mean(), effort=traj['effort'].mean(),
        loss=stats[0].mean(), value_loss=stats[2].mean(), std=jp.exp(params['log_std']).mean())
    return dict(params=params, opt=opt, norm=norm, env=env_state, key=key), metrics
