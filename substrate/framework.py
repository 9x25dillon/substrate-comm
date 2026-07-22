"""
framework.py — enforcement of the invariance-group framework (FRAMEWORK.md).

A renderer's LEVEL is a declared lower bound on its invariance group
Inv(R,D) = { g : D(g(R(w))) = w  for all messages w }. This module samples
random elements of the declared group (and every subgroup below it in the
chain) and requires BER = 0 for each sample. One counterexample demotes the
renderer — levels here are *verified*, not asserted.

Group generators (orientation-preserving, acting on amplitude or time):
    amp_scale   s -> a*s                     a > 0
    amp_affine  s -> a*s + b                 a > 0
    amp_mono    s -> a*s + c*tanh(d*(s-s0))  a > |c*d|  (strictly increasing)
    t_scale     uniform resampling by factor r in [0.7, 1.4]
    t_mono      smooth monotone warp (component-preserving amplitude kept)

Noise/quantisation/clipping are NOT group elements (not invertible
reparametrisations); they are stochastic channel damage and belong to the
gauntlet, not to the level definition.
"""
from __future__ import annotations

import numpy as np

from .renderers import Renderer, bit_error_rate

# ---- random group elements ----------------------------------------------

def amp_scale(rng):
    a = float(np.exp(rng.uniform(-1.2, 1.2)))
    return lambda s: a * s, f"amp_scale a={a:.2f}"


def amp_affine(rng):
    a = float(np.exp(rng.uniform(-1.0, 1.0)))
    b = float(rng.uniform(-0.5, 1.5))
    return lambda s: a * s + b, f"amp_affine a={a:.2f} b={b:.2f}"


def amp_mono(rng):
    """Strictly increasing nonlinearity: f(s) = a*s + c*tanh(d*(s-s0)).
    f'(s) = a + c*d*sech^2 >= a - |c*d| > 0 by construction."""
    a = float(np.exp(rng.uniform(-0.5, 0.8)))
    d = float(rng.uniform(0.3, 1.5))
    c = float(rng.uniform(-0.9, 0.9)) * a / d * 0.9   # |c*d| < a
    s0 = float(rng.uniform(0.0, 4.0))
    return (lambda s: a * s + c * np.tanh(d * (s - s0)),
            f"amp_mono a={a:.2f} c={c:.2f} d={d:.2f}")


def t_scale(rng):
    r = float(rng.uniform(0.7, 1.4))

    def f(s):
        n = len(s)
        m = max(8, int(round(n * r)))
        return np.interp(np.linspace(0, n - 1, m), np.arange(n), s)
    return f, f"t_scale r={r:.2f}"


def t_mono(rng):
    """Smooth monotone time warp t -> t + alpha*(T/2pi)*sin(2pi k t/T),
    monotone iff |alpha*k| < 1; kept mild (component-preserving)."""
    # Component-preserving bound: min warp derivative is 1 - alpha*k, and the
    # narrowest encoded feature is ~3 samples, so alpha*k <= 0.35 keeps every
    # feature >= ~2 samples wide. Harsher warps collapse features below the
    # sampling resolution and are OUTSIDE the COUNT group by definition
    # (FRAMEWORK.md sec. 6, "quotient collapse").
    k = int(rng.integers(1, 4))
    alpha = float(rng.uniform(0.05, 0.35 / k))

    def f(s):
        n = len(s)
        t = np.arange(n)
        warp = t + alpha * n / (2 * np.pi * k) * np.sin(2 * np.pi * k * t / n)
        return np.interp(t, np.clip(warp, 0, n - 1), s)
    return f, f"t_mono k={k} alpha={alpha:.2f}"


# The subgroup chain: each level's generator set CONTAINS everything below.
LEVEL_GENERATORS = {
    "ABSOLUTE": [],
    "RATIO":    [amp_scale, t_scale],
    "ORDINAL":  [amp_scale, amp_affine, amp_mono, t_scale],
    "COUNT":    [amp_scale, amp_affine, amp_mono, t_scale, t_mono],
}
LEVEL_ORDER = ["ABSOLUTE", "RATIO", "ORDINAL", "COUNT"]


def verify_declared_level(r: Renderer, msg: np.ndarray,
                          n_samples: int = 25, seed: int = 7) -> dict:
    """Sample n elements of the renderer's declared group; require BER = 0 for
    every one. Returns pass/fail with the first counterexample if any."""
    rng = np.random.default_rng(seed)
    gens = LEVEL_GENERATORS[r.level]
    sig = r.encode(msg)
    failures = []
    tried = 0
    for _ in range(n_samples):
        for gen in gens:
            g, desc = gen(rng)
            tried += 1
            try:
                ber = bit_error_rate(msg, r.decode(g(sig)))
            except Exception:
                ber = 1.0
            if ber > 0:
                failures.append((desc, ber))
    return {
        "renderer": r.name,
        "declared": r.level,
        "samples": tried,
        "failures": failures[:3],
        "verified": not failures,
    }


def verified_level(r: Renderer, msg: np.ndarray,
                   n_samples: int = 25, seed: int = 7) -> str:
    """The highest level in the chain whose ENTIRE generator set the channel
    survives (sup of verified groups) — a measured lower bound on Inv(R,D)."""
    rng = np.random.default_rng(seed)
    sig = r.encode(msg)
    best = "ABSOLUTE"
    for level in LEVEL_ORDER[1:]:
        ok = True
        for _ in range(n_samples):
            for gen in LEVEL_GENERATORS[level]:
                g, _ = gen(rng)
                try:
                    if bit_error_rate(msg, r.decode(g(sig))) > 0:
                        ok = False
                        break
                except Exception:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            best = level
        else:
            break
    return best


def framework_report(renderers: list[Renderer], msg: np.ndarray) -> str:
    lines = [f"{'renderer':20}{'declared':10}{'verified?':11}{'measured sup':13}notes",
             "-" * 78]
    all_ok = True
    for r in renderers:
        v = verify_declared_level(r, msg)
        sup = verified_level(r, msg)
        # a declaration is honest if verified AND the measured sup is at least
        # the declared level (it may be higher — declarations are lower bounds)
        honest = v["verified"] and LEVEL_ORDER.index(sup) >= LEVEL_ORDER.index(r.level)
        all_ok &= honest
        note = "ok (lower bound holds)" if honest else \
            f"DEMOTED: {v['failures'][:1]}"
        lines.append(f"{r.name:20}{r.level:10}{str(v['verified']):11}{sup:13}{note}")
    lines.append("-" * 78)
    lines.append(f"framework holds for all renderers: {all_ok}")
    return "\n".join(lines)


if __name__ == "__main__":
    from .renderers import ALL_RENDERERS
    from .symbols import FIBONACCI
    print(framework_report(ALL_RENDERERS, FIBONACCI.to_bits(9)))
