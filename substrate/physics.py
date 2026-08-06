"""
physics.py — physical instantiation of the symbol layer as a layered acoustic
(phonon) medium, solved by the transfer-matrix method.

Two layer types A, B are stacked in the order given by the Fibonacci word
(L->A, S->B). Each layer contributes an acoustic ABCD (pressure-velocity)
transfer matrix; their ordered product gives the stack, and the power
transmittance T(omega) follows. The Fibonacci ordering produces a
fragmented, self-similar transmission spectrum (Kohmoto-Kadanoff-Tang 1983;
realised in GaAs/AlAs Fibonacci superlattices, Merlin et al. PRL 55, 1768,
1985). [L0]

The self-similarity is shown by overlaying a magnified sub-band on the whole.
A fractal dimension of the gap set is NOT asserted from a finite approximant:
per the grounding, a defensible dimension needs ~2 decades of scaling range,
which a finite stack does not provide. The scaling range actually available
is measured and reported, and any dimension is tagged accordingly. [respects
the "no dimension without scaling range" constraint]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LayerParams:
    ZA: float = 1.0      # acoustic impedance of layer A (units of ZA)
    ZB: float = 2.6      # impedance of layer B (contrast r = ZB/ZA)
    tauA: float = 1.0    # traversal time d/c of layer A (sets the phase phi=omega*tau)
    tauB: float = 1.0    # traversal time of layer B
    Zin: float = 1.0     # semi-infinite input medium
    Zout: float = 1.0    # semi-infinite output medium


def _layer_matrix(Z: float, phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 1j * Z * s], [1j * s / Z, c]], dtype=complex)


def stack_transmittance(word: str, omegas: np.ndarray,
                        p: LayerParams = LayerParams(),
                        mapping: dict[str, str] | None = None) -> np.ndarray:
    """Power transmittance T(omega) of the layer stack ordered by `word`.
    mapping sends word symbols to 'A'/'B' (default: first alphabet symbol->A)."""
    if mapping is None:
        syms = sorted(set(word))
        mapping = {syms[0]: "A", syms[1] if len(syms) > 1 else syms[0]: "B"}
    Z = {"A": p.ZA, "B": p.ZB}
    tau = {"A": p.tauA, "B": p.tauB}
    seq = [mapping[c] for c in word]
    T = np.empty_like(omegas, dtype=float)
    for k, w in enumerate(omegas):
        M = np.eye(2, dtype=complex)
        for lyr in seq:
            M = _layer_matrix(Z[lyr], w * tau[lyr]) @ M
        A, B, C, D = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        denom = A * p.Zout + B + C * p.Zin * p.Zout + D * p.Zin
        T[k] = 4.0 * p.Zin * p.Zout / (np.abs(denom) ** 2)
    return T


def gap_set_scaling(T: np.ndarray, omegas: np.ndarray, n_layers: int,
                    thresh: float = 0.5) -> dict:
    """Box-count the 'forbidden' set {omega : T < thresh}.

    Two different 'ranges' must not be conflated:
      * boxcount_sampling_decades — the span of box SIZES the sampling grid
        permits. Large simply because the grid is fine; NOT physical.
      * physical_scaling_generations — how many times the spectrum can
        genuinely self-replicate, bounded by the Fibonacci generation count
        log_phi(n_layers). THIS is what a fractal-dimension claim needs, and
        for any finite stack it is far below the ~2-decade (~= many
        generations) floor. The reported dimension is therefore L2:
        consistent with the established Cantor spectrum (KKT, L0) but not a
        measured dimension.

    THE FINITE-APPROXIMANT CAVEAT, stated because the fitted number is
    otherwise actively misleading: the pass-band set of a FINITE stack is a
    finite union of intervals, and the box dimension of a finite union of
    intervals is EXACTLY 1. Every sub-unit slope reported here is therefore
    pre-asymptotic by construction — it measures how far the finite
    approximant has got toward the infinite-limit Cantor set, not a dimension
    the object possesses. `local_slopes` exists for this reason: a genuine
    fractal shows a PLATEAU in the local slope across scales, and reading the
    ladder is the only way to see whether the global fit summarises a plateau
    or averages across a crossover. A high R^2 does not settle it — a smooth
    crossover fits a straight line beautifully. [L0 that the finite set has
    dimension 1; L2 for any dimension attributed to the limit]
    """
    forbidden = T < thresh
    n = len(omegas)
    sizes, counts = [], []
    b = 1
    while b < n // 4:
        boxes = forbidden[: (n // b) * b].reshape(-1, b).any(axis=1)
        sizes.append(b); counts.append(int(boxes.sum()))
        b *= 2
    sizes = np.array(sizes, dtype=float)
    counts = np.array(counts, dtype=float)
    good = counts > 0
    sizes, counts = sizes[good], counts[good]
    if len(sizes) > 1:
        coeff = np.polyfit(np.log(sizes), np.log(counts), 1)
        slope = float(coeff[0])
        pred = np.polyval(coeff, np.log(sizes))
        ss_res = np.sum((np.log(counts) - pred) ** 2)
        ss_tot = np.sum((np.log(counts) - np.log(counts).mean()) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        sampling_dec = float(np.log10(sizes.max() / sizes.min()))
    else:
        slope, r2, sampling_dec = 0.0, 0.0, 0.0
    # Local (successive-pair) slopes: -dlog(N)/dlog(eps) between adjacent
    # rungs. A real scaling regime is a PLATEAU here; drift means the global
    # fit is averaging a crossover and the single number is not a dimension.
    if len(sizes) > 1:
        local = (-np.diff(np.log(counts)) / np.diff(np.log(sizes))).tolist()
        ladder = [
            {"eps": float(sizes[i + 1]), "count": float(counts[i + 1]),
             "local_slope": float(local[i])}
            for i in range(len(local))
        ]
        tail = local[-3:] if len(local) >= 3 else local
        plateau_spread = float(max(tail) - min(tail)) if tail else float("nan")
    else:
        local, ladder, plateau_spread = [], [], float("nan")
    generations = float(np.log(n_layers) / np.log((1 + 5 ** 0.5) / 2))
    return {
        "forbidden_fraction": float(forbidden.mean()),
        "box_sizes": sizes, "box_counts": counts,
        "boxcount_ladder": ladder,
        "local_slopes": local,
        "local_slope_tail_spread": plateau_spread,
        "boxcount_sampling_decades": sampling_dec,
        "boxcount_fit_r2": r2,
        "box_dimension_estimate": -slope,
        "physical_scaling_generations": generations,
        "meets_2_decade_floor": False,   # a finite approximant never does
        "finite_approximant_true_dimension": 1.0,
        "caveat": "A finite stack's pass-band set is a finite union of "
                  "intervals, whose true box dimension is exactly 1. Any "
                  "sub-unit slope reported here is pre-asymptotic. [L2]",
    }


def render_figure(path: str, order: int = 12) -> dict:
    """Compute the Fibonacci-stack transmittance, plot the whole spectrum and
    a magnified sub-band (self-similarity), and save to `path`. Returns the
    gap-set scaling report.

    matplotlib is OPTIONAL. Every number this function returns comes from
    `gap_set_scaling`, which needs only numpy; the plot is a rendering of
    numbers already computed. If matplotlib is missing the numbers are still
    produced and `figure` reports why there is no file, so a minimal install
    (numpy + sympy) runs the whole harness without a silent hole in it.
    """
    from .symbols import FIBONACCI

    word = FIBONACCI.generate(order)              # ~ F_{order} layers
    omegas = np.linspace(0.01, 3.0 * np.pi, 8000)
    T = stack_transmittance(word, omegas)
    report = gap_set_scaling(T, omegas, len(word))
    report["layers"] = len(word)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        report["figure"] = "(skipped: matplotlib not installed)"
        return report

    # a sub-band to magnify: middle third, rescaled to the full axis
    lo, hi = np.pi * 0.9, np.pi * 1.1
    sub = (omegas >= lo) & (omegas <= hi)

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5))
    ax[0].plot(omegas / np.pi, T, lw=0.5, color="#1f3b57")
    ax[0].set_title(f"Fibonacci acoustic stack, {len(word)} layers — "
                    f"transmittance T(omega)")
    ax[0].set_xlabel("omega / pi"); ax[0].set_ylabel("T")
    ax[0].axvspan(lo / np.pi, hi / np.pi, color="#d98f27", alpha=0.18)
    ax[0].set_ylim(0, 1.02)

    ax[1].plot(omegas[sub] / np.pi, T[sub], lw=0.6, color="#8a3b2f")
    ax[1].set_title(f"magnified sub-band [{lo/np.pi:.2f}, {hi/np.pi:.2f}] pi — "
                    f"same fragmented structure at finer scale")
    ax[1].set_xlabel("omega / pi"); ax[1].set_ylabel("T")
    ax[1].set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    report["figure"] = path
    return report


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    r = render_figure("figures/fibonacci_stack.png")
    print(f"layers                    : {r['layers']}")
    print(f"forbidden fraction (T<0.5): {r['forbidden_fraction']:.3f}")
    print(f"box-dimension estimate    : {r['box_dimension_estimate']:.3f}  "
          f"(log-log fit R^2={r['boxcount_fit_r2']:.3f})")
    print(f"boxcount sampling decades : {r['boxcount_sampling_decades']:.2f}  "
          f"(grid artifact, NOT physical scaling)")
    print(f"physical self-similar gens: {r['physical_scaling_generations']:.1f}  "
          f"(bounded by layer count)")
    print(f"meets 2-decade floor      : {r['meets_2_decade_floor']}  -> the "
          f"dimension is L2 (Cantor spectrum itself is L0/KKT); the figure "
          f"shows the self-similarity, the number is not a measured dimension")
    print(f"figure                    : {r['figure']}")
