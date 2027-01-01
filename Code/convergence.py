from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Config:
    M: int = 6
    N: int = 6
    K: int = 2
    n_rf: int = 3
    area: float = 100.0
    power_dbm: float = 20.0
    noise_dbm: float = -90.0
    frequency: float = 30e9
    n_eff: float = 1.44
    population_factor: int = 10
    elite_fraction: float = 0.2
    generations: int = 50
    memory: int = 10
    height: float = 5.0
    eta_over_lambda: float = 1 / (4 * np.pi)
    max_inner: int = 1500
    inner_rtol: float = 1e-10
    gradient_tol: float = 1e-6

    def __post_init__(self):
        if self.M < 2 or self.N < 1 or not 1 <= self.K <= self.n_rf <= self.M:
            raise ValueError("Require M >= 2, N >= 1 and 1 <= K <= n_rf <= M")
        if min(self.area, self.height, self.frequency) <= 0:
            raise ValueError("Invalid physical parameters")
        if self.length < (self.N - 1) * self.spacing:
            raise ValueError("Infeasible spacing")
        if min(self.max_inner, self.memory, self.generations) < 1:
            raise ValueError("Iteration limits and memory must be positive")
        if self.population < 4 or not 0 < self.elite_fraction <= 1:
            raise ValueError("Invalid SHADE parameters")

    @property
    def length(self):
        return np.sqrt(self.area)

    @property
    def wavelength(self):
        return 3e8 / self.frequency

    @property
    def spacing(self):
        return self.wavelength / 2

    @property
    def power(self):
        return 10 ** ((self.power_dbm - 30) / 10)

    @property
    def noise(self):
        return 10 ** ((self.noise_dbm - 30) / 10)

    @property
    def population(self):
        return self.population_factor * self.M * self.N


class Channel:
    def __init__(self, cfg, users):
        self.cfg = cfg
        self.users = np.asarray(users, dtype=float)
        if self.users.shape != (cfg.K, 2) or not np.isfinite(self.users).all():
            raise ValueError("Expected a finite K by 2 array of user positions")
        self.k0 = 2 * np.pi / cfg.wavelength
        self.eta = cfg.eta_over_lambda * cfg.wavelength
        self.y = np.linspace(0, cfg.length, cfg.M)
        self.dy2 = (self.users[:, 1, None] - self.y) ** 2 + cfg.height ** 2

    def __call__(self, x):
        c = self.cfg
        dx = x[..., None, :, :] - self.users[:, 0, None, None]
        d = np.sqrt(dx * dx + self.dy2[..., None])
        phase = -self.k0 * (d + c.n_eff * x[..., None, :, :])
        return (self.eta / np.sqrt(c.N)) * np.sum(np.exp(1j * phase) / d, axis=-1)


def wsr(g, w, noise):
    y = g @ w
    signal = np.abs(y.diagonal()) ** 2
    np.fill_diagonal(y, 0)
    interference = np.sum(np.abs(y) ** 2, axis=1)
    return float(np.log2(1 + signal / (noise + interference)).mean())


def shade(c, fitness, rng):
    p = c.population
    elite = max(1, int(np.ceil(c.elite_fraction * p)))
    offset = np.arange(c.N) * c.spacing
    span = c.length - offset[-1]
    shape = (p, c.M, c.N)
    pop = np.sort(rng.random(shape), axis=-1) * span + offset
    score = fitness(pop)
    archive = np.empty((0, c.M, c.N))
    mem_f = np.full(c.memory, 0.5)
    mem_cr = np.full(c.memory, 0.5)
    indices = np.arange(p)

    for generation in range(1, c.generations + 1):
        slots = rng.integers(c.memory, size=p)
        f = mem_f[slots] + 0.1 * rng.standard_cauchy(p)
        while np.any(f <= 0):
            bad = f <= 0
            f[bad] = mem_f[slots[bad]] + 0.1 * rng.standard_cauchy(bad.sum())
        f = np.minimum(f, 1)
        cr = np.clip(rng.normal(mem_cr[slots], 0.1), np.finfo(float).eps, 1)
        best = rng.choice(np.argsort(-score)[:elite], size=p)
        pool = np.concatenate((pop, archive))
        r1 = (indices + rng.integers(1, p, size=p)) % p
        r2 = rng.integers(len(pool), size=p)
        bad = (r2 == indices) | (r2 == r1)
        while bad.any():
            r2[bad] = rng.integers(len(pool), size=bad.sum())
            bad = (r2 == indices) | (r2 == r1)

        mutant = pop + f[:, None, None] * (pop[best] - pop + pop[r1] - pool[r2])
        crossover = rng.random(shape) < cr[:, None, None]
        crossover.reshape(p, -1)[indices, rng.integers(c.M * c.N, size=p)] = True
        trial = np.where(crossover, mutant, pop)
        trial.sort(axis=-1)
        gaps = np.maximum.accumulate(trial - offset, axis=-1)
        trial = np.clip(gaps, 0, span) + offset
        values = fitness(trial)
        won = values > score
        if not won.any():
            continue
        delta = values[won] - score[won]
        if np.isinf(delta).any():
            delta = np.isinf(delta).astype(float)
        weights = delta / delta.sum()
        h = generation % c.memory
        mem_f[h] = (weights @ (f[won] ** 2)) / (weights @ f[won])
        mem_cr[h] = weights @ cr[won]
        archive = np.concatenate((archive, pop[won]))
        pop[won] = trial[won]
        score[won] = values[won]
        if len(archive) > p:
            archive = archive[rng.choice(len(archive), size=p, replace=False)]

    i = score.argmax()
    if not np.isfinite(score[i]):
        raise ValueError("No feasible candidate")
    return pop[i].copy()


def rf_cg(u, a, b, q, c):
    def inner(x, y):
        return np.vdot(x, y).real

    def project(x, v):
        return v - (x.conj() * v).real * x

    def cost(x):
        return inner(x, b @ x @ q - 2 * a)

    def gradient(x):
        return project(x, 2 * (b @ x @ q - a))

    g = gradient(u)
    direction = -g
    value = cost(u)
    step = 1 / max(np.linalg.norm(g), 1e-16)
    for i in range(c.max_inner):
        if np.linalg.norm(g) <= c.gradient_tol:
            return u, i, True
        slope = inner(g, direction)
        if slope >= 0:
            direction = -g
            slope = -inner(g, g)
        for _ in range(50):
            v = np.exp(1j * np.angle(u + step * direction))
            new_value = cost(v)
            if new_value <= value + 1e-4 * step * slope:
                break
            step *= 0.5
        else:
            return u, i, False
        if abs(value - new_value) <= c.inner_rtol * max(abs(value), 1e-16):
            return v, i + 1, True
        new_g = gradient(v)
        beta = max(0.0, inner(new_g, new_g - project(v, g)) / inner(g, g))
        direction = -new_g + beta * project(v, direction)
        u, g, value = v, new_g, new_value
        step *= 2
    return u, c.max_inner, np.linalg.norm(g) <= c.gradient_tol


def waterfill_zf(g, return_target=False):
    k = g.shape[-2]
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    valid = s[..., -1] > np.finfo(float).eps * max(g.shape[-2:]) * s[..., 0]
    s = np.where(valid[..., None], s, 1.0)
    floors = np.sum(np.abs(u / s[..., None, :]) ** 2, axis=-1)
    levels = (1 + np.cumsum(np.sort(floors, axis=-1), axis=-1)) / np.arange(1, k + 1)
    power = np.maximum(levels.min(axis=-1, keepdims=True) - floors, 0)
    score = np.log2(1 + power / floors).mean(axis=-1)
    if not return_target:
        return np.where(valid, score, -np.inf)
    if g.ndim != 2 or not valid:
        raise ValueError("ZF requires a full row rank matrix")
    inverse = (vh.conj().T / s) @ u.conj().T
    return float(score), inverse * np.sqrt(power / floors)


def digital_model(u, mu, alpha):
    left, singular, vh = np.linalg.svd(u, full_matrices=False)
    keep = singular > np.finfo(float).eps * max(u.shape) * singular[0]
    basis = left[:, keep]
    inverse = vh[keep].conj().T / singular[keep]
    reg = np.vdot(mu, mu).real
    eye = np.eye(len(mu))

    def evaluate(g, *, precoder=False):
        s = mu.conj()[:, None] * g
        t = s @ basis
        cov = t @ t.conj().swapaxes(-2, -1) + reg * eye
        dual = np.linalg.inv(cov) * alpha
        value = np.sum(alpha * dual.diagonal(axis1=-2, axis2=-1).real, axis=-1)
        if not precoder:
            return value
        d = inverse @ (t.conj().T @ dual)
        gradient = (u @ d - s.conj().T @ dual) @ d.conj().T
        return value, d, gradient

    return evaluate


def update_rf(g, u, mu, alpha):
    model = digital_model(u, mu, alpha)
    for _ in range(3):
        value, _, grad = model(g, precoder=True)
        slope = (u.conj() * grad).imag
        norm = np.linalg.norm(slope)
        if norm < 1e-10:
            break
        step = 1.0
        for _ in range(14):
            trial = u * np.exp(-1j * step * slope / norm)
            candidate = digital_model(trial, mu, alpha)
            if candidate(g) < value - 1e-4 * step * norm:
                u, model = trial, candidate
                break
            step *= 0.5
        else:
            break
    return u


def update_positions(x, channel, scale, model, rng, index):
    c = channel.cfg
    x = x.copy()
    g = scale * channel(x)
    offsets = c.wavelength * np.exp2(np.arange(-12, 2, dtype=float))
    for m in rng.permutation(c.M):
        i = index[m]
        origin = x[m, i]
        near = rng.choice(channel.users[:, 0], 32) + rng.normal(0, 0.1 * c.length, 32)
        tests = np.clip(np.r_[origin, origin + offsets, origin - offsets,
                              rng.uniform(0, c.length, 64), near], 0, c.length)
        k = np.arange(64) % c.K
        probes = tests[-64:]
        dx = probes - channel.users[k, 0]
        dist = np.sqrt(dx * dx + channel.dy2[k, m])
        phase = -channel.k0 * (dist + c.n_eff * probes)
        offset = np.angle(np.exp(1j * phase) * g[k, m].conj())
        probes += offset / (channel.k0 * (c.n_eff + dx / dist))
        np.clip(probes, 0, c.length, out=probes)
        other = np.delete(x[m], i)
        valid = (np.abs(tests[:, None] - other) >= c.spacing - 1e-12).all(axis=1)
        tests = tests[valid]
        dx = tests[:, None] - channel.users[:, 0]
        dist = np.sqrt(dx * dx + channel.dy2[:, m])
        phase = -channel.k0 * (dist + c.n_eff * tests[:, None])
        fields = scale * channel.eta * np.exp(1j * phase) / (np.sqrt(c.N) * dist)
        candidates = np.broadcast_to(g, (len(tests), *g.shape)).copy()
        candidates[:, :, m] += fields - fields[0]
        j = np.argmin(model(candidates))
        x[m, i] = tests[j]
        g = candidates[j]
    return x


def fp_aux(field):
    desired = field.diagonal(axis1=-2, axis2=-1)
    power = np.abs(field) ** 2
    signal = np.abs(desired) ** 2
    denominator = 1 + power.sum(axis=-1)
    alpha = np.sqrt(denominator / ((denominator - signal) * field.shape[-1]))
    return alpha, alpha * desired / denominator


def candidate_model(u, mu, alpha, balanced):
    left, s, vh = np.linalg.svd(u, full_matrices=False)
    keep = s > np.finfo(float).eps * max(u.shape) * s[0]
    q = left[:, keep]
    inverse = vh[keep].conj().T / s[keep]
    k = len(alpha)
    eye = np.eye(k)

    def optimize(h, a, m):
        t = m.conj()[..., :, None] * h
        t_h = t.conj().swapaxes(-2, -1)
        reg = np.sum(np.abs(m) ** 2, axis=-1, keepdims=True)
        cov = t @ t_h + reg[..., None] * eye
        v = (t_h @ np.linalg.inv(cov)) * a[..., None, :]
        return v / np.linalg.norm(v, axis=(-2, -1), keepdims=True)

    def evaluate(g, *, precoder=False):
        h = g @ q
        v = optimize(h, alpha, mu)
        equal = v / np.maximum(np.sqrt(k) * np.linalg.norm(v, axis=-2, keepdims=True), 1e-15)
        equal = equal / np.linalg.norm(equal, axis=(-2, -1), keepdims=True)
        a, m = fp_aux(h @ v)
        b, n = fp_aux(h @ equal)
        improve = (np.log(b).sum(axis=-1) > np.log(a).sum(axis=-1))[..., None]
        a, m = np.where(improve, b, a), np.where(improve, n, m)
        v = optimize(h, a, m)
        if balanced:
            v = v / np.maximum(np.linalg.norm(v, axis=-2, keepdims=True), 1e-15)
            v = v / np.linalg.norm(v, axis=(-2, -1), keepdims=True)
        if precoder:
            return inverse @ v
        gain, _ = fp_aux(h @ v)
        return -np.log(gain).sum(axis=-1)

    return evaluate


def solve_fp(c, channel, initial_u, init, rng, iterations):
    x = np.tile(np.linspace(0, c.length, c.N), (c.M, 1))
    u = initial_u.copy()
    size = (c.n_rf, c.K)
    d = init.normal(size=size) + 1j * init.normal(size=size)
    scale = np.sqrt(c.power / c.noise)
    g = scale * channel(x)
    d = d / np.linalg.norm(u @ d)
    w = u @ d
    rates = [wsr(g, w, 1.0)]
    for i in range(iterations):
        alpha, mu = fp_aux(g @ w)
        trial_u = update_rf(g, u, mu, alpha)
        model = candidate_model(trial_u, mu, alpha, i < 2 * c.N)
        if i % c.N == 0:
            order = np.array([rng.permutation(c.N) for _ in range(c.M)])
        trial_x = update_positions(x, channel, scale, model, rng, order[:, i % c.N])
        trial_g = scale * channel(trial_x)
        trial_d = model(trial_g, precoder=True)
        trial_d /= np.linalg.norm(trial_u @ trial_d)
        trial_w = trial_u @ trial_d
        rate = wsr(trial_g, trial_w, 1.0)
        if rate >= rates[-1]:
            x, u, g, w = trial_x, trial_u, trial_g, trial_w
        else:
            rate = rates[-1]
        rates.append(rate)
    return np.array(rates)


def solve_zf(c, channel, initial_u, rng, iterations):
    scale = np.sqrt(c.power / c.noise)
    x = shade(c, lambda z: waterfill_zf(scale * channel(z)), rng)
    h = channel(x)
    _, target = waterfill_zf(scale * h, return_target=True)
    rates = np.empty(iterations)
    errors = np.empty(iterations)
    unfinished = 0
    u = initial_u
    for i in range(iterations):
        d = np.linalg.lstsq(u, target, rcond=None)[0]
        u, _, ok = rf_cg(u, target @ d.conj().T, np.eye(c.M), d @ d.conj().T, c)
        unfinished += int(not ok)
        w = u @ d
        w_bb = np.sqrt(c.power) * d / np.linalg.norm(w)
        rates[i] = wsr(h, u @ w_bb, c.noise)
        errors[i] = np.linalg.norm(w - target) ** 2
    return rates, errors, unfinished


def solve(c, seed, iterations):
    geometry, _, init, search, local = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    ]
    users = geometry.uniform(0, c.length, (c.K, 2))
    channel = Channel(c, users)
    u = np.exp(2j * np.pi * init.random((c.M, c.n_rf)))
    fp = solve_fp(c, channel, u, init, local, iterations)
    zf, error, unfinished = solve_zf(c, channel, u, search, iterations)
    return fp, zf, error, unfinished


def plot(c, fp, zf, error, args):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=.08, right=.97, top=.75, bottom=.23, wspace=.25)
    steps = np.arange(1, args.iterations + 1)
    blue, green = "#2B569D", "#027769"
    for ax in (left, right):
        ax.set_xlabel("Outer iteration")
        ax.grid(axis="y", color="#DEE6ED", lw=.8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
    left.set_title("ZF hybrid approximation", loc="left", pad=10)
    left.set_ylabel(r"$\|W_{\mathrm{ZF}} - W_{\mathrm{RF}}W_{\mathrm{BB}}\|_F^2$")
    left.plot(steps, error, color=blue, lw=2)
    if np.all(error > 0):
        left.set_yscale("log")
    left.set_xlim(1, args.iterations)
    right.set_title("FP and ZF convergence", loc="left", pad=10)
    right.set_ylabel("Mean user rate (bit/s/Hz)")
    right.plot(np.arange(len(fp)), fp, color=green, lw=2.2, label=f"FP   {fp[-1]:.3f}")
    right.plot(steps, zf, color=blue, lw=1.8, ls="--", label=f"ZF   {zf[-1]:.3f}")
    right.scatter([0, args.iterations], fp[[0, -1]], color=green, s=22, clip_on=False)
    right.set_xlim(0, args.iterations)
    right.legend(loc="lower right", bbox_to_anchor=(1, 0.06), framealpha=.95)
    fig.text(.055, .91, "Tri-hybrid PASS convergence", fontsize=16, weight="bold")
    fig.text(.055, .84, f"M = {c.M}     N = {c.N}     K = {c.K}     RF chains = {c.n_rf}"
             f"     P = {c.power_dbm:g} dBm     Trials = {args.trials}     Seed = {args.seed}")
    fig.text(.055, .055, f"Independent FP initialization     ZF uses {c.generations} SHADE generations"
             f" with {c.population} candidates per generation before hybrid decomposition.",
             color="#344D65")
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tri-hybrid PASS convergence example")
    parser.add_argument("--size", type=int, choices=(4, 6, 8), default=6, help="M = N with M/2 RF chains")
    parser.add_argument("--iterations", type=int, default=100, help="outer iterations per method")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("convergence.png"))
    args = parser.parse_args()
    if args.iterations < 2 or args.trials < 1 or args.seed < 0:
        parser.error("Require iterations >= 2, trials >= 1 and seed >= 0")

    c = Config(M=args.size, N=args.size, n_rf=args.size // 2)
    fp = np.zeros(args.iterations + 1)
    zf = np.zeros(args.iterations)
    error = np.zeros(args.iterations)
    unfinished = 0
    for seed in range(args.seed, args.seed + args.trials):
        rates, baseline, residual, count = solve(c, seed, args.iterations)
        fp += rates / args.trials
        zf += baseline / args.trials
        error += residual / args.trials
        unfinished += count
    print(f"ZF final rate   {zf[-1]:.6f} bit/s/Hz")
    print(f"FP initial rate {fp[0]:.6f} bit/s/Hz")
    print(f"FP final rate   {fp[-1]:.6f} bit/s/Hz")
    print(f"FP minus ZF     {fp[-1] - zf[-1]:+.6f} bit/s/Hz")
    print(f"ZF RF updates without convergence = {unfinished}/{args.trials * args.iterations}")
    plot(c, fp, zf, error, args)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
