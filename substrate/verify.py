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
def ch_clean(s, rng):        return s.copy()
def ch_gain(s, rng):         return 3.0 * s
def ch_offset(s, rng):       return s + 1.0
def ch_gamma(s, rng):        return np.sign(s) * np.abs(s) ** 0.5     # amplitude monotone
def ch_soft_sat(s, rng):     cap = 4.0; return cap * np.tanh(s / cap)  # order-preserving
def ch_quantize(s, rng):
    lo, hi = s.min(), s.max()
    lv = 6
    q = np.round((s - lo) / (hi - lo + 1e-12) * (lv - 1)) / (lv - 1)
    return lo + q * (hi - lo)
def ch_noise(s, rng):
    p = np.mean(s ** 2)
    snr = 10 ** (12 / 10)                          # 12 dB
    return s + rng.normal(0, np.sqrt(p / snr), size=s.shape)
def ch_time_warp(s, rng):
    n = len(s); t = np.arange(n)
    warp = t + 0.18 * n / (2 * np.pi) * np.sin(2 * np.pi * t / n)  # monotone stretch
    warp = np.clip(warp, 0, n - 1)
    return np.interp(t, warp, s)
def ch_resample(s, rng):
    n = len(s); m = int(n * 1.3)
    return np.interp(np.linspace(0, n - 1, m), np.arange(n), s)
def ch_hard_clip(s, rng):    return np.clip(s, 0, 1.9)   # caps markers -> framing dies

CHANNELS = {
    "clean": ch_clean, "gain x3": ch_gain, "offset +1": ch_offset,
    "gamma 0.5": ch_gamma, "soft-sat tanh": ch_soft_sat, "quantize 6lv": ch_quantize,
    "noise 12dB": ch_noise, "time-warp": ch_time_warp, "resample x1.3": ch_resample,
    "hard-clip 1.9": ch_hard_clip,
}


def channel_gauntlet(renderers: list[Renderer], msg: np.ndarray,
                     seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    table = {}
    for r in renderers:
        sig = r.encode(msg)
        row = {}
        for cname, ch in CHANNELS.items():
            try:
                row[cname] = bit_error_rate(msg, r.decode(ch(sig, rng)))
            except Exception:
                row[cname] = 1.0
        table[r.name] = row
    return table


def format_gauntlet(table: dict) -> str:
    chans = list(CHANNELS.keys())
    w = 15
    head = "renderer".ljust(20) + "".join(c[:w].ljust(w) for c in chans)
    lines = [head, "-" * len(head)]
    for name, row in table.items():
        lines.append(name.ljust(20) + "".join(f"{row[c]:.2f}".ljust(w) for c in chans))
    return "\n".join(lines)
