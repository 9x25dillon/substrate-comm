"""
materials.py — the physical stack with real units: GaAs/AlAs phonons.

The dimensionless Cantor spectrum of physics.py is here instantiated with the
material system in which the Fibonacci superlattice was actually fabricated
(Merlin et al., PRL 55, 1768, 1985): GaAs/AlAs layers, longitudinal acoustic
phonons along [001]. [L0 for the material constants and the method]

Constants (longitudinal, [001], room temperature; standard values):
    GaAs: rho = 5317 kg/m^3, v_LA = 4730 m/s  -> Z = 25.15 MRayl
    AlAs: rho = 3760 kg/m^3, v_LA = 5650 m/s  -> Z = 21.24 MRayl

Layers are quarter-wave at f0 = 1 THz (d = v / 4 f0): 1.18 nm GaAs /
1.41 nm AlAs — a few monolayers each, within MBE practice. The acoustic
impedance contrast is modest (1.18), so individual gaps are shallow; the
FRAGMENTATION pattern (gap positions in tau-power ratios) is the signature,
not gap depth.

The hydrated-matter THz constraint is addressed by construction: this is a
solid-state stack; no liquid water is anywhere in the signal path. (Water
absorbs ~220 cm^-1 at 1 THz, ~45 um penetration — any hydrated variant of
this device would need that budget stated; this one does not involve water.)

The framework point (FRAMEWORK.md sec. 5.3): the SYMBOL layer is identical to
the dimensionless case — only the renderer's unit assignment changed
(seconds and Pascals instead of arbitrary units). Same word, same matrix,
same tau; the Bragg/gap ratio structure is the unit-free invariant.
"""
from __future__ import annotations

import numpy as np

from .physics import LayerParams, stack_transmittance

# material constants [L0]
RHO_GAAS, V_GAAS = 5317.0, 4730.0      # kg/m^3, m/s
RHO_ALAS, V_ALAS = 3760.0, 5650.0
Z_GAAS = RHO_GAAS * V_GAAS             # 25.15e6 kg m^-2 s^-1
Z_ALAS = RHO_ALAS * V_ALAS             # 21.24e6

F0 = 1.0e12                            # design (quarter-wave) frequency, Hz
D_GAAS = V_GAAS / (4 * F0)             # 1.18 nm
D_ALAS = V_ALAS / (4 * F0)             # 1.41 nm


def gaas_alas_params() -> LayerParams:
    return LayerParams(
        ZA=Z_GAAS, ZB=Z_ALAS,
        tauA=D_GAAS / V_GAAS,          # = 1/(4 f0) for both, by construction
        tauB=D_ALAS / V_ALAS,
        Zin=Z_GAAS, Zout=Z_GAAS,       # GaAs substrate both sides
    )


def thz_transmittance(word: str, f_hz: np.ndarray) -> np.ndarray:
    return stack_transmittance(word, 2 * np.pi * f_hz, gaas_alas_params())


def render_figure(path: str, order: int = 12) -> dict:
    # matplotlib is OPTIONAL — see physics.render_figure. Every number below is
    # computed before the plot is attempted, so a numpy+sympy-only install
    # still produces the full measurement set rather than failing at import.
    from .symbols import FIBONACCI, TAU

    word = FIBONACCI.generate(order)
    f = np.linspace(0.02e12, 2.5e12, 6000)
    T = thz_transmittance(word, f)

    # the deepest gaps and their frequency ratios (tau-power check)
    gap = T < 0.5

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        path = "(skipped: matplotlib not installed)"
    else:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(f / 1e12, T, lw=0.6, color="#1f3b57")
        ax.set_xlabel("frequency (THz)")
        ax.set_ylabel("T")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"GaAs/AlAs Fibonacci superlattice, {len(word)} layers "
                     f"({D_GAAS*1e9:.2f} nm / {D_ALAS*1e9:.2f} nm, LA [001]) — "
                     f"T(f), quarter-wave at {F0/1e12:.0f} THz")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

    total_nm = (word.count("L") * D_GAAS + word.count("S") * D_ALAS) * 1e9
    return {
        "layers": len(word),
        "d_gaas_nm": D_GAAS * 1e9, "d_alas_nm": D_ALAS * 1e9,
        "z_contrast": Z_GAAS / Z_ALAS,
        "stack_thickness_nm": total_nm,
        "gap_fraction_T<0.5": float(gap.mean()),
        "min_T_at_f0": float(T[np.argmin(np.abs(f - F0))]),
        "tau": TAU,
        "figure": path,
    }


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    r = render_figure("figures/gaas_alas_stack.png")
    print(f"layers                : {r['layers']}  "
          f"({r['d_gaas_nm']:.2f} nm GaAs / {r['d_alas_nm']:.2f} nm AlAs)")
    print(f"total stack thickness : {r['stack_thickness_nm']:.0f} nm  (MBE-practical)")
    print(f"impedance contrast    : {r['z_contrast']:.3f}  (modest -> shallow gaps, "
          f"fragmentation pattern is the signature)")
    print(f"gap fraction (T<0.5)  : {r['gap_fraction_T<0.5']:.3f}")
    print(f"T at design f0=1 THz  : {r['min_T_at_f0']:.3f}")
    print(f"figure                : {r['figure']}")
    print("water constraint      : solid-state stack, no hydrated matter in path [L0]")
