"""CMA-ES over the core's get-up gains, scored on native knockdowns (dwopt knockdown).

Each candidate is a set of DW_TUNE overrides; it is scored over training knockdown seeds that the
tests never use, so the tests' seeds 1-12 stay held out. State is checkpointed every generation and
a rerun resumes from it.
CMA_LAB=legshot scores the one-knee drop after leg shots instead; CMA_LAB=roll scores rolling onto
the front from the harvested starts; CMA_LAB=drag scores army-crawl speed on half the prone starts;
CMA_LAB=light scores standing up after light knockdowns (dwopt light).
usage: python3 optimize/cma.py <params file> <run dir> [generations] [seed0] [seeds]
"""
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LAB = os.environ.get('CMA_LAB', 'knockdown')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINE = re.compile(r'seed (\d+) \S+: (did not stand|([\d.]+) s) \| peak chest ([\d.]+) hips ([\d.]+) stage (-?\d+)')


def load_params(path):
    names, init, sigma, lo, hi = [], [], [], [], []
    for line in open(path):
        f = line.split('#')[0].split()
        if not f:
            continue
        names.append(f[0])
        init.append(float(f[1]))
        sigma.append(float(f[2]))
        lo.append(float(f[3]))
        hi.append(float(f[4]))
    return names, *map(np.array, (init, sigma, lo, hi))


KNEEL = re.compile(r'on one knee ([\d.]+) s, near ([\d.]+) s')


def evaluate(binary, spec, seed0, n):
    env = dict(os.environ, DW_ROOT=ROOT, DW_TUNE=spec)
    if LAB == 'legshot':
        out = subprocess.run([binary, 'legshot'], env=env, capture_output=True, text=True).stdout
        held = [(float(a), float(b)) for a, b in KNEEL.findall(out)]
        return -sum(min(a, 2) + 0.3 * min(b, 2) for a, b in held), sum(a >= 1 for a, _ in held)
    if LAB == 'drag':
        # Hurt and at full strength, with the player ahead and off to one side, so it must steer.
        speed, moved = 0.0, 0
        for extra in ({}, {'DW_FULL': '1'}, {'DW_ANGLE': '75'}):
            out = subprocess.run([binary, 'drag', f'{ROOT}/optimize/data/starts.txt', '15'], env=dict(env, DW_SPLIT='0', **extra), capture_output=True, text=True).stdout
            m = re.search(r'dragged: (\d+)/(\d+) got >= 0.3 m closer in \d+ s, mean (-?[\d.]+) cm/s', out)
            speed += float(m.group(3))
            moved += int(m.group(1))
        return -speed / 3, moved
    if LAB == 'roll':
        out = subprocess.run([binary, 'roll', f'{ROOT}/optimize/data/starts.txt', '5'], env=env, capture_output=True, text=True).stdout
        m = re.search(r'rolled face down: (\d+)/(\d+), mean time ([\d.]+)', out)
        return -(int(m.group(1)) + (5 - float(m.group(3))) / 5), int(m.group(1))
    if LAB == 'light':
        out = subprocess.run([binary, 'light', str(seed0), str(n)], env=env, capture_output=True, text=True).stdout
        score, stood = 0.0, 0
        for m in LINE.finditer(out):
            up = m.group(3) is not None
            stood += up
            score += float(m.group(4)) + float(m.group(5)) + (10 + (12 - float(m.group(3))) / 4 if up else 0)
        return -score, stood
    out = subprocess.run([binary, 'knockdown', str(seed0), str(n)], env=env, capture_output=True, text=True).stdout
    score, stood = 0.0, 0
    for m in LINE.finditer(out):
        up = m.group(3) is not None
        stood += up
        score += 2 * (int(m.group(6)) + 1) + float(m.group(4)) + float(m.group(5))
        if up:
            score += 10 + (12 - float(m.group(3))) / 12
    return -score, stood


def main():
    params, run = sys.argv[1], sys.argv[2]
    gens = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 1001
    nseeds = int(sys.argv[5]) if len(sys.argv) > 5 else 32
    names, init, sigma, lo, hi = load_params(params)
    dim = len(names)
    os.makedirs(run, exist_ok=True)
    # A private copy, so rebuilding optimize/dwopt mid-run cannot change what is being scored.
    binary = f'{run}/dwopt'
    if not os.path.exists(binary):
        shutil.copy2(f'{ROOT}/optimize/dwopt', binary)
    ck = f'{run}/state.json'
    lam = 4 + int(3 * np.log(dim))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc = (4 + mueff / dim) / (dim + 4 + 2 * mueff / dim)
    cs = (mueff + 2) / (dim + mueff + 5)
    c1 = 2 / ((dim + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((dim + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (dim + 1)) - 1) + cs
    chin = np.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim ** 2))
    if os.path.exists(ck):
        s = json.load(open(ck))
        mean, step, C, pc, ps, gen = np.array(s['mean']), s['step'], np.array(s['C']), np.array(s['pc']), np.array(s['ps']), s['gen']
        best = s['best']
    else:
        mean, step, C, pc, ps, gen = np.zeros(dim), 1.0, np.eye(dim), np.zeros(dim), np.zeros(dim), 0
        best = {'f': 0, 'spec': '', 'stood': 0}
    rng = np.random.default_rng(gen + 7)

    def spec(x):
        v = np.clip(init + sigma * x, lo, hi)
        return ','.join(f'{n}={val:.4g}' for n, val in zip(names, v))

    if gen == 0:
        f0, st0 = evaluate(binary, spec(mean), seed0, nseeds)
        print(f'start: f {f0:.1f} stood {st0}/{nseeds}', flush=True)
        best = {'f': f0, 'spec': spec(mean), 'stood': st0}
    while gen < gens:
        vals, vecs = np.linalg.eigh(C)
        B, D = vecs, np.sqrt(np.maximum(vals, 1e-20))
        z = rng.standard_normal((lam, dim))
        y = z @ np.diag(D) @ B.T
        xs = mean + step * y
        with ThreadPoolExecutor(int(os.environ.get('CMA_JOBS', 4))) as ex:
            res = list(ex.map(lambda x: evaluate(binary, spec(x), seed0, nseeds), xs))
        fs = np.array([r[0] for r in res])
        order = np.argsort(fs)
        if fs[order[0]] < best['f']:
            best = {'f': float(fs[order[0]]), 'spec': spec(xs[order[0]]), 'stood': res[order[0]][1]}
        old = mean
        mean = (w[:, None] * xs[order[:mu]]).sum(0)
        yw = (mean - old) / step
        invsqrt = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsqrt @ yw
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chin < 1.4 + 2 / (dim + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        ys = (xs[order[:mu]] - old) / step
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) + cmu * (ys.T * w) @ ys
        step *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        gen += 1
        stoods = [r[1] for r in res]
        line = f'{gen}\t{fs[order[0]]:.1f}\t{np.median(fs):.1f}\t{max(stoods)}/{nseeds}\t{step:.3f}\t{best["f"]:.1f}\t{best["stood"]}\t{best["spec"]}'
        print(line, flush=True)
        with open(f'{run}/log.tsv', 'a') as f:
            f.write(line + '\n')
        json.dump({'mean': mean.tolist(), 'step': step, 'C': C.tolist(), 'pc': pc.tolist(), 'ps': ps.tolist(), 'gen': gen, 'best': best}, open(ck, 'w'))
    print(f'best: f {best["f"]:.1f} stood {best["stood"]}/{nseeds}\nDW_TUNE={best["spec"]}')


main()
