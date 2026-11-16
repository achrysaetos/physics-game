"""PPO for the zombie walk policy: python3 train/ppo.py --run walk1 --minutes 150."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from envs import VecEnv

RUNS = Path(__file__).resolve().parent / 'runs'


def mlp(inp, out):
    return nn.Sequential(nn.Linear(inp, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, out))


class RunningNorm:
    def __init__(self, n):
        self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-4

    def update(self, x):
        m, v, n = x.mean(0), x.var(0), len(x)
        delta, tot = m - self.mean, self.count + n
        self.mean = self.mean + delta * n / tot
        self.var = (self.var * self.count + v * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--task', default='walk')
    ap.add_argument('--minutes', type=float, default=150)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--horizon', type=int, default=128)
    ap.add_argument('--resume')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--ramp', type=float, default=0.3, help='fraction of the run over which perturbations ramp in')
    args = ap.parse_args()
    out = RUNS / args.run
    out.mkdir(parents=True, exist_ok=True)
    env = VecEnv(args.task, args.workers, args.k, seed=int(time.time()))
    n_env = args.workers * args.k
    obs_dim, act_dim = env.obs.shape[1], 21
    actor, critic = mlp(obs_dim, act_dim), mlp(obs_dim, 1)
    with torch.no_grad():
        actor[4].weight.mul_(0.01)
        actor[4].bias.zero_()
    log_std = nn.Parameter(torch.full((act_dim,), -1.0))
    norm = RunningNorm(obs_dim)
    start_iter = 0
    if args.resume:
        c = torch.load(args.resume, weights_only=False)
        actor.load_state_dict(c['actor'])
        critic.load_state_dict(c['critic'])
        log_std.data.copy_(c['log_std'])
        norm.mean, norm.var, norm.count = c['obs_mean'].astype(float), c['obs_var'].astype(float), c['count']
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), log_std], lr=3e-4)

    gamma, lam, clip, epochs, mb = 0.99, 0.95, 0.2, 5, 4096
    T = args.horizon
    obs, active = env.obs, env.active
    t0 = time.time()
    it = samples = 0
    ep_ret, ep_len = np.zeros(n_env), np.zeros(n_env)
    done_ret, done_len, falls = [], [], 0
    log = open(out / 'log.jsonl', 'a')
    while time.time() - t0 < args.minutes * 60:
        frac = (time.time() - t0) / (args.minutes * 60)
        env.set_difficulty(float(min(1.0, 0.2 + frac / max(args.ramp, 1e-6))))
        if active.any():
            norm.update(obs[active])
        buf_o = np.zeros((T, n_env, obs_dim), np.float32)
        buf_a = np.zeros((T, n_env, act_dim), np.float32)
        buf_lp = np.zeros((T, n_env), np.float32)
        buf_r = np.zeros((T, n_env), np.float32)
        buf_d = np.zeros((T, n_env), np.float32)
        buf_v = np.zeros((T + 1, n_env), np.float32)
        buf_m = np.zeros((T, n_env), bool)
        torch.set_num_threads(1)
        t_roll = time.time()
        for t in range(T):
            o = norm(obs)
            with torch.no_grad():
                ot = torch.from_numpy(o)
                mu = actor(ot)
                std = log_std.exp()
                a = mu + std * torch.randn_like(mu)
                lp = torch.distributions.Normal(mu, std).log_prob(a).sum(-1)
                v = critic(ot).squeeze(-1)
            nxt, r, term, trunc, final, nxt_active = env.step(a.numpy())
            r = np.nan_to_num(r)
            if trunc.any():
                with torch.no_grad():
                    vf = critic(torch.from_numpy(norm(final))).squeeze(-1).numpy()
                r = r + gamma * vf * trunc
            buf_o[t], buf_a[t], buf_lp[t], buf_r[t], buf_v[t] = o, a.numpy(), lp.numpy(), r, v.numpy()
            buf_d[t] = term | trunc
            buf_m[t] = active
            ep_ret += r
            ep_len += active
            for i in np.flatnonzero(term | trunc):
                done_ret.append(ep_ret[i])
                done_len.append(ep_len[i])
                falls += int(term[i])
                ep_ret[i] = ep_len[i] = 0
            obs, active = nxt, nxt_active
        with torch.no_grad():
            buf_v[T] = critic(torch.from_numpy(norm(obs))).squeeze(-1).numpy()
        # Steps where the zombie was not under policy control (falling, settling) are skipped, so
        # GAE links each acting step to the next acting step.
        adv = np.zeros((T, n_env), np.float32)
        last, next_v = np.zeros(n_env, np.float32), buf_v[T]
        for t in reversed(range(T)):
            m = buf_m[t]
            nonterm = 1 - buf_d[t]
            delta = buf_r[t] + gamma * next_v * nonterm - buf_v[t]
            step = delta + gamma * lam * nonterm * last
            adv[t] = np.where(m, step, 0)
            last = np.where(m, step, last)
            next_v = np.where(m, buf_v[t], next_v)
        ret = adv + buf_v[:T]
        sel = buf_m.reshape(-1)
        torch.set_num_threads(args.threads)
        t_upd = time.time()
        t_roll = t_upd - t_roll
        O = torch.from_numpy(buf_o.reshape(-1, obs_dim)[sel])
        A = torch.from_numpy(buf_a.reshape(-1, act_dim)[sel])
        LP = torch.from_numpy(buf_lp.reshape(-1)[sel])
        ADV = torch.from_numpy(adv.reshape(-1)[sel])
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = torch.from_numpy(ret.reshape(-1)[sel])
        n = len(O)
        samples += n
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                idx = perm[s:s + mb]
                mu = actor(O[idx])
                dist = torch.distributions.Normal(mu, log_std.exp())
                lp = dist.log_prob(A[idx]).sum(-1)
                ratio = (lp - LP[idx]).exp()
                pg = -torch.min(ratio * ADV[idx], ratio.clamp(1 - clip, 1 + clip) * ADV[idx]).mean()
                vl = ((critic(O[idx]).squeeze(-1) - RET[idx]) ** 2).mean()
                bound = 0.1 * ((mu.abs() - 1.5).clamp(min=0) ** 2).mean()
                loss = pg + 0.5 * vl + bound
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), log_std], 1.0)
                opt.step()
        with torch.no_grad():
            log_std.clamp_(-2.5, 0.0)
        it += 1
        t_upd = time.time() - t_upd
        rec = dict(it=start_iter + it, min=round((time.time() - t0) / 60, 1), samples=samples,
                   ret=float(np.mean(done_ret[-200:])) if done_ret else 0, len=float(np.mean(done_len[-200:])) if done_len else 0,
                   fall_rate=falls / max(1, len(done_ret)), std=float(log_std.exp().mean()), rew=float(buf_r.mean()), vl=float(vl.detach()), t_roll=round(t_roll, 2), t_upd=round(t_upd, 2))
        done_ret, done_len, falls = done_ret[-200:], done_len[-200:], 0 if len(done_ret) > 400 else falls
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if it % 10 == 0:
            print(rec, flush=True)
            ckpt = dict(actor=actor.state_dict(), critic=critic.state_dict(), log_std=log_std.data,
                        obs_mean=norm.mean.astype(np.float32), obs_var=norm.var.astype(np.float32), count=norm.count,
                        it=start_iter + it)
            torch.save(ckpt, out / 'latest.pt')
            if it % 100 == 0:
                torch.save(ckpt, out / f'it{start_iter + it:05d}.pt')
    env.close()


if __name__ == '__main__':
    main()
