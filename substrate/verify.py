"""
verify.py — the verification harness.

Four independent checks, each of which can FAIL and thereby falsify a claim:

  1. Mutual information.  Lossless transfer requires I(X; Xhat) = H(X).
  2. Adversarial decode.  Decoding a rendering of a *different* message must
     NOT return the original — a decoder that does is manufacturing structure.
  3. Surrogate control.  A phase-randomised surrogate (Theiler et al. 1992)
     preserves the power spectrum EXACTLY while destroying higher-order
     structure. If the message survives the surrogate, it was spectral content
     and means nothing. The message must die in the surrogate.
  4. Channel gauntlet.  Bit-error rate per renderer per distortion, exposing
     which level of the fragility hierarchy each renderer actually occupies.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .renderers import Renderer, bit_error_rate


# ---- 1. mutual information ----------------------------------------------
def entropy_bits(x: np.ndarray) -> float:
    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def mutual_information_bits(x: np.ndarray, y: np.ndarray) -> float:
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    xs = np.unique(x); ys = np.unique(y)
    xi = {v: i for i, v in enumerate(xs)}
    yi = {v: i for i, v in enumerate(ys)}
    J = np.zeros((len(xs), len(ys)))
    for a, b in zip(x, y):
        J[xi[a], yi[b]] += 1
    J /= J.sum()
    px = J.sum(1, keepdims=True); py = J.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = J * np.log2(J / (px @ py))
    return float(np.nansum(term))


# ---- 2. adversarial decode ----------------------------------------------
def adversarial_decode(r: Renderer, msg: np.ndarray, other: np.ndarray) -> float:
    """BER between `msg` and the decode of a rendering of `other`. Should be
    ~chance: the decoder recovers `other`, not `msg`."""
    return bit_error_rate(msg, r.decode(r.encode(other)))


# ---- 3. surrogate control -----------------------------------------------
def phase_randomised_surrogate(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Amplitude-adjusted phase randomisation: identical power spectrum,
    randomised phases (Theiler 1992). Higher-order structure destroyed."""
    n = len(sig)
    F = np.fft.rfft(sig)
    mag = np.abs(F)
    phases = rng.uniform(0, 2 * np.pi, size=len(F))
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    sur = np.fft.irfft(mag * np.exp(1j * phases), n=n)
    return sur


def surrogate_ensemble(r: Renderer, msg: np.ndarray, n: int = 100,
                       seed: int = 11) -> dict:
    """The pre-registered falsifier (SPEC sec. 7a), measured: n independent
    phase-randomised surrogates; report mean +- sigma of the surrogate BER and
    the effect size z = (mean_surr - BER_real) / sigma. Rejecting the null
    'content lives in the power spectrum' requires z > 3 with BER_real ~ 0."""
    rng = np.random.default_rng(seed)
    sig = r.encode(msg)
    ber_real = bit_error_rate(msg, r.decode(sig))
    bers = []
    for _ in range(n):
        sur = phase_randomised_surrogate(sig, rng)
        try:
            bers.append(bit_error_rate(msg, r.decode(sur)))
        except Exception:
            bers.append(1.0)
    bers = np.array(bers)
    sigma = float(bers.std(ddof=1)) if n > 1 else 0.0
    z = float((bers.mean() - ber_real) / sigma) if sigma > 0 else float("inf")
    return {
        "n": n, "ber_real": float(ber_real),
        "ber_surr_mean": float(bers.mean()), "ber_surr_sigma": sigma,
        "effect_z": z, "null_rejected": bool(z > 3.0 and ber_real < 0.02),
    }


# ---- 3b. COMPOSITION-MATCHED surrogates (symbol level) -------------------
# The surrogate above randomises the phases of the RENDERED signal. That is the
# right control for "is this a spectral channel?", but it is the wrong control
# for any statistic computed on the SYMBOL sequence, because recovering a
# symbol string from a phase-randomised waveform means re-binarising it, and
# re-binarising at the median forces the L-fraction to exactly 0.5000 against
# the Fibonacci word's true 0.6180. The marginal moves, so any gap in a
# downstream statistic is confounded by letter frequency — which is the one
# thing a null for a SUBSTITUTION word has to hold fixed.
#
# Two complementary nulls replace it, and they answer different questions:
#   * shuffle — preserves letter counts exactly, destroys all order.
#     "Is there ANY order structure here?"
#   * iAAFT   — preserves letter counts exactly AND the power spectrum to a
#     measured tolerance. "Is there structure BEYOND the power spectrum?"
# A statistic that beats shuffle but not iAAFT is second-order and nothing
# more; the Sturmian defect beats both, which is the point of using a
# theorem-backed grammar statistic rather than a spectral one.

def median_rebinarised_surrogate(x: np.ndarray,
                                 rng: np.random.Generator) -> np.ndarray:
    """BROKEN CONTROL, retained so the failure stays visible and measured.

    Phase-randomise the symbol sequence, then re-binarise at the median. The
    median split forces exactly half the samples above it, so the surrogate's
    L-fraction is 0.5000 whatever the original's was. Used by
    `composition_match_report` to show the confound this module exists to
    avoid; it must NOT be used as a null. [negative control]
    """
    n = len(x)
    F = np.fft.rfft(np.asarray(x, dtype=float))
    ph = rng.uniform(0, 2 * np.pi, size=len(F))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    s = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=n)
    return (s > np.median(s)).astype(int)


def iaaft_surrogate(x: np.ndarray, rng: np.random.Generator,
                    n_iter: int = 300, tol: float = 1e-14) -> tuple[np.ndarray, dict]:
    """Iterative amplitude-adjusted Fourier transform (Schreiber & Schmitz,
    PRL 77, 635, 1996). Returns (surrogate, diagnostics).

    Alternates two projections until they stop fighting each other:
      1. SPECTRAL step — impose the original amplitude spectrum, keep phases.
      2. RANK step — remap values onto the original's sorted values by rank,
         which restores the empirical distribution EXACTLY.
    The rank step is last, so the returned surrogate holds the original's
    multiset of symbols exactly: letter counts are identical, not merely close,
    and the L-fraction difference is 0 to machine representation rather than
    to a tolerance.

    Plain AAFT does the rank remap ONCE, at the end, which distorts the
    spectrum badly for a strongly non-Gaussian marginal — and a binary sequence
    is maximally non-Gaussian, so AAFT is the wrong tool here. iAAFT iterates
    the pair to convergence and reaches a compromise; the residual spectral
    mismatch is the price of holding the marginal exact, and it is REPORTED
    (`power_spectrum_rel_err`) rather than assumed negligible. Expect it to be
    far worse than the 1e-16 of a pure phase randomisation, which pays for its
    exact spectrum by destroying the marginal.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    sorted_x = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x))
    ps_target = target_amp ** 2

    s = rng.permutation(x)
    prev_err = np.inf
    iters = 0
    for k in range(n_iter):
        iters = k + 1
        F = np.fft.rfft(s)
        s = np.fft.irfft(target_amp * np.exp(1j * np.angle(F)), n=n)
        s = sorted_x[np.argsort(np.argsort(s))]        # exact marginal
        ps = np.abs(np.fft.rfft(s)) ** 2
        err = float(np.max(np.abs(ps - ps_target)) / (np.max(ps_target) + 1e-30))
        if abs(prev_err - err) < tol:
            break
        prev_err = err
    ps = np.abs(np.fft.rfft(s)) ** 2
    return s.astype(x.dtype if x.dtype.kind in "iu" else float), {
        "iterations": iters,
        "power_spectrum_rel_err": float(
            np.max(np.abs(ps - ps_target)) / (np.max(ps_target) + 1e-30)),
        "spectrum_corr": float(np.corrcoef(ps, ps_target)[0, 1]),
    }


def shuffle_surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order-destroying null with exact letter counts."""
    return rng.permutation(np.asarray(x))


def composition_match_report(x: np.ndarray, n: int = 50,
                             seed: int = 3) -> dict:
    """Do the nulls hold the marginal fixed? Measured, per null.

    This is the check that decides whether a downstream effect size means
    anything: a null whose letter frequency differs from the original's is not
    a null for a substitution word, it is a different message.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    f0 = float((x == 0).mean())
    out = {"original_L_fraction": f0, "n_draws": n}
    for label, fn in (
        ("iaaft", lambda: iaaft_surrogate(x, rng)[0]),
        ("shuffle", lambda: shuffle_surrogate(x, rng)),
        ("median_rebinarised_BROKEN", lambda: median_rebinarised_surrogate(x, rng)),
    ):
        fr = np.array([float((np.asarray(fn()) == 0).mean()) for _ in range(n)])
        out[label] = {
            "L_fraction_mean": float(fr.mean()),
            "max_abs_dev_from_original": float(np.max(np.abs(fr - f0))),
            "composition_matched": bool(np.max(np.abs(fr - f0)) <= 1e-9),
        }
    return out


def symbol_surrogate_ensemble(x: np.ndarray, n: int = 50,
                              seed: int = 5) -> dict:
    """Sturmian defect of the real word vs both matched nulls.

    The statistic is `symbols.sturmian_defect` — the deviation of the factor
    complexity p(k) from the Sturmian law p(k) = k+1. It is theorem-backed
    rather than spectral, so no surrogate can reproduce it by construction,
    and it is exactly 0 for the Fibonacci word. Effect sizes are reported
    against BOTH nulls because they license different conclusions (harness
    invariant 3: no bare effect size).
    """
    from .symbols import sturmian_defect

    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    letters = np.array(["L", "S"])

    def defect(v) -> float:
        return sturmian_defect("".join(letters[np.asarray(v).astype(int)]))

    real = defect(x)
    res: dict = {"real_defect": real, "n": n}
    spec_errs = []
    for label, fn in (("iaaft", lambda: iaaft_surrogate(x, rng)),
                      ("shuffle", lambda: (shuffle_surrogate(x, rng), None))):
        vals = []
        for _ in range(n):
            sur, diag = fn()
            if diag is not None:
                spec_errs.append(diag["power_spectrum_rel_err"])
            vals.append(defect(sur))
        a = np.array(vals)
        sd = float(a.std(ddof=1))
        res[label] = {
            "null_mean": float(a.mean()), "null_sd": sd,
            "z": float((real - a.mean()) / sd) if sd > 0 else float("-inf"),
            "n_le_real": int((a <= real).sum()),
            "p_empirical": float((int((a <= real).sum()) + 1) / (n + 1)),
        }
    res["iaaft_power_spectrum_rel_err_mean"] = float(np.mean(spec_errs))
    res["iaaft_power_spectrum_rel_err_max"] = float(np.max(spec_errs))
    return res


def surrogate_control(r: Renderer, msg: np.ndarray,
                      rng: np.random.Generator) -> dict:
    sig = r.encode(msg)
    sur = phase_randomised_surrogate(sig, rng)
    # power spectra should match to numerical precision
    ps_sig = np.abs(np.fft.rfft(sig)) ** 2
    ps_sur = np.abs(np.fft.rfft(sur)) ** 2
    ps_err = float(np.max(np.abs(ps_sig - ps_sur)) / (np.max(ps_sig) + 1e-12))
    try:
        ber_sur = bit_error_rate(msg, r.decode(sur))
    except Exception:
        ber_sur = 1.0
    return {"power_spectrum_rel_err": ps_err, "ber_on_surrogate": ber_sur}


# ---- 4. channel gauntlet ------------------------------------------------
# Fourteen channels spanning the four distortion families the fragility
# hierarchy makes differential predictions about: amplitude maps (which
# ABSOLUTE alone must fail), order-preserving nonlinearities (which ORDINAL
# must survive), time reparameterisations (which RATIO survives globally but
# not locally, and which COUNT survives outright), and event-destroying noise
# (which nothing survives past a point — the floor is measured, not assumed).
def ch_clean(s, rng):        return s.copy()


def _gain(g):
    def f(s, rng):
        return g * s
    return f


def _awgn(snr_db):
    """Additive white Gaussian noise at a stated SNR, referenced to the mean
    square of the whole rendering (markers included — they are part of what
    the receiver actually gets, so excluding them would flatter the result)."""
    def f(s, rng):
        p = float(np.mean(s ** 2))
        sigma = np.sqrt(p / (10 ** (snr_db / 10.0)))
        return s + rng.normal(0, sigma, size=s.shape)
    return f


def _timewarp(alpha):
    """Monotone nonlinear time warp t -> t + alpha*(n/2pi)*sin(2pi t/n).
    Strictly increasing for alpha < 1; `alpha` is the stated percentage."""
    def f(s, rng):
        n = len(s)
        t = np.arange(n)
        warp = np.clip(t + alpha * n / (2 * np.pi) * np.sin(2 * np.pi * t / n),
                       0, n - 1)
        return np.interp(t, warp, s)
    return f


def _quantize(levels):
    def f(s, rng):
        lo, hi = s.min(), s.max()
        q = np.round((s - lo) / (hi - lo + 1e-12) * (levels - 1)) / (levels - 1)
        return lo + q * (hi - lo)
    return f


def ch_offset(s, rng):       return s + 1.0
def ch_gamma(s, rng):        return np.sign(s) * np.abs(s) ** 0.5     # amplitude monotone
def ch_soft_sat(s, rng):     cap = 4.0; return cap * np.tanh(s / cap)  # order-preserving
# Uniform resampling (a pure tempo change) is deliberately NOT one of the 14.
# It is a GROUP element, not channel damage — an invertible reparameterisation
# of time — so it belongs to the invariance-group property tests, where
# `framework.t_scale` samples it over r in [0.7, 1.4] and requires SER 0 for
# every draw at RATIO and above. Testing it twice would spend a gauntlet slot
# on a distortion already covered by a stronger test.


def ch_hard_clip(s, rng):    return np.clip(s, 0, 1.9)   # caps markers -> framing dies


CHANNELS = {
    "clean":          ch_clean,
    "gain-0.30x":     _gain(0.30),      # the ABSOLUTE killer (see below)
    "gain-3.0x":      _gain(3.0),
    "offset+1.0":     ch_offset,
    "gamma-0.5":      ch_gamma,
    "soft-sat-tanh":  ch_soft_sat,
    "quantize-6lv":   _quantize(6),
    "quantize-1bit":  _quantize(2),
    "awgn-12dB":      _awgn(12.0),
    "awgn-6dB":       _awgn(6.0),
    "awgn-0dB":       _awgn(0.0),
    "awgn--6dB":      _awgn(-6.0),
    "timewarp-20%":   _timewarp(0.20),
    "timewarp-60%":   _timewarp(0.60),
}

# A GAIN channel is mandatory, not decorative. Without `y = g*x` in the
# gauntlet the ABSOLUTE control survives every distortion and "proves" a
# robustness it does not have — the control would pass and the negative
# control would be testing nothing (harness invariant 4). gain-0.30x is the
# channel that makes the bottom rung fail by design.

# NOT in the gauntlet, and reported separately by `framing_prerequisite`:
# hard clipping. It caps the framing MARKERS, so every renderer at every level
# fails together. That is a documented failure of the shared framing layer,
# not a discriminating test of the value encoding, and mixing it into the
# level gauntlet would blur the one distinction the gauntlet exists to make.
# It is kept and still reported — a negative result is not deleted because it
# is inconvenient.
FRAMING_CHANNELS = {"hard-clip-1.9": ch_hard_clip}


def framing_prerequisite(renderers: list[Renderer], msg: np.ndarray,
                         seed: int = 0) -> dict:
    """Shared-framing failure mode, measured. Markers are the prerequisite ALL
    renderers sit on; hard clipping merges them into the cell population and
    takes every level down at once. Reported apart from the level gauntlet
    because it discriminates nothing between levels — which is exactly the
    point being recorded."""
    rng = np.random.default_rng(seed)
    out = {}
    for r in renderers:
        sig = r.encode(msg)
        row = {}
        for cname, ch in FRAMING_CHANNELS.items():
            try:
                row[cname] = bit_error_rate(msg, r.decode(ch(sig, rng)))
            except Exception:
                row[cname] = 1.0
        out[r.name] = row
    return out


def _cell_rng(seed: int, rname: str, cname: str) -> np.random.Generator:
    """A generator seeded per (renderer, channel) CELL rather than one stream
    shared across the whole table.

    A single sequential stream makes every stochastic cell depend on how many
    draws the preceding cells happened to take, so adding a renderer or
    reordering the channel dict silently changes unrelated numbers. That was
    live here: `count-topology` at awgn 0 dB read 0.000 measured alone and
    0.989 measured inside the table, purely from draw order. Per-cell seeding
    makes each measurement reproducible in isolation, which is a precondition
    for the table being evidence at all.
    """
    # hashlib, NOT the builtin hash(): Python salts string hashing per process
    # (PYTHONHASHSEED), so builtin hash() would reseed every cell on every run
    # and the "reproducible" table would silently differ between invocations.
    # That was live here and it is exactly the failure this function exists to
    # prevent, so the stable digest is load-bearing rather than fastidious.
    digest = hashlib.blake2b(f"{rname}|{cname}|{seed}".encode(),
                             digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def channel_gauntlet(renderers: list[Renderer], msg: np.ndarray,
                     seed: int = 0) -> dict:
    table = {}
    for r in renderers:
        sig = r.encode(msg)
        row = {}
        for cname, ch in CHANNELS.items():
            try:
                row[cname] = bit_error_rate(
                    msg, r.decode(ch(sig, _cell_rng(seed, r.name, cname))))
            except Exception:
                row[cname] = 1.0
        table[r.name] = row
    return table


def channel_gauntlet_ensemble(renderers: list[Renderer], msg: np.ndarray,
                              n_seeds: int = 20) -> dict:
    """Mean +- sd of SER over `n_seeds` independent noise draws.

    The single-seed table is one draw of a stochastic experiment. For the
    deterministic channels (gain, offset, gamma, quantise, warp) the draw is
    irrelevant and mean == the table value exactly. For the AWGN channels it is
    not, and a renderer sitting near its detection floor will read 0.000 on a
    lucky seed. Reporting the ensemble is what stops a marginal channel being
    presented as a clean pass — `count-topology` at awgn 0 dB is exactly such a
    case and the spread is where that shows up.
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    for r in renderers:
        sig = r.encode(msg)
        row = {}
        for cname, ch in CHANNELS.items():
            vals = []
            for s in range(n_seeds):
                try:
                    vals.append(bit_error_rate(
                        msg, r.decode(ch(sig, _cell_rng(s, r.name, cname)))))
                except Exception:
                    vals.append(1.0)
            a = np.array(vals, dtype=float)
            row[cname] = {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
                          "max": float(a.max()),
                          "n_nonzero": int((a > 1e-12).sum()), "n": n_seeds}
        out[r.name] = row
    return out


def error_profile(r: Renderer, msg: np.ndarray, channel: str,
                  n_seeds: int = 20) -> dict:
    """Is a failure SUBSTITUTION-dominated or INSERTION-dominated?

    A bare SER cannot tell those apart, and they mean opposite things about
    the receiver. A substitution-dominated failure is a decoder reading real
    events wrongly; an insertion-dominated one is a decoder firing on events
    that were never sent. Only the second is the signature that
    `psychophysics` prediction 2 turns on, so the distinction has to be
    measured rather than inferred from the SER value — which is exactly why
    `symbol_error_rate` normalises by the reference length and is allowed to
    exceed 1.
    """
    sig = r.encode(msg)
    lens, sers = [], []
    for s in range(n_seeds):
        try:
            rec = r.decode(CHANNELS[channel](sig, _cell_rng(s, r.name, channel)))
        except Exception:
            rec = np.zeros(0, dtype=int)
        lens.append(len(rec))
        sers.append(bit_error_rate(msg, rec))
    lens = np.array(lens, dtype=float)
    sers = np.array(sers, dtype=float)
    return {
        "channel": channel, "renderer": r.name, "n_seeds": n_seeds,
        "ref_len": int(len(msg)),
        "decoded_len_mean": float(lens.mean()),
        "length_ratio": float(lens.mean() / len(msg)),
        "n_insertion_dominated": int((lens > len(msg)).sum()),
        "ser_mean": float(sers.mean()), "ser_max": float(sers.max()),
        "insertion_dominated": bool((lens > len(msg)).sum() > n_seeds // 2),
    }


def format_gauntlet(table: dict) -> str:
    chans = list(CHANNELS.keys())
    w = 15
    head = "renderer".ljust(20) + "".join(c[:w].ljust(w) for c in chans)
    lines = [head, "-" * len(head)]
    for name, row in table.items():
        lines.append(name.ljust(20) + "".join(f"{row[c]:.2f}".ljust(w) for c in chans))
    return "\n".join(lines)
