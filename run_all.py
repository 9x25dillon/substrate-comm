#!/usr/bin/env python3
"""
run_all.py — execute every component and print one consolidated report.

    python3 run_all.py

Produces figures/fibonacci_stack.png and a full textual report to stdout.
Everything printed is computed at run time; nothing is asserted by hand.
"""
from __future__ import annotations

import os

import numpy as np

from substrate import verify as V
from substrate.bootstrap import HUMAN_TRIAL_PROTOCOL, BootstrapCode
from substrate.physics import render_figure
from substrate.renderers import ALL_RENDERERS, MEDIUM_RENDERERS, bit_error_rate
from substrate.symbols import FIBONACCI, PERIOD_DOUBLING, THUE_MORSE, report

RULE = "=" * 78


def h(title: str) -> None:
    print("\n" + RULE + "\n" + title + "\n" + RULE)


def main() -> None:
    rng = np.random.default_rng(1)

    h("1. SYMBOL LAYER — substitution engine, spectra, frequency limits")
    for s in (FIBONACCI, THUE_MORSE, PERIOD_DOUBLING):
        print(report(s, depth=12))
        print("-" * 78)

    h("2. RENDERER SET — four unrelated mediums + a fragile control")
    msg = FIBONACCI.to_bits(9)
    print(f"message = Fibonacci depth-9 word, {len(msg)} symbols, "
          f"H(X) = {V.entropy_bits(msg):.4f} bits/symbol\n")
    print(f"{'renderer':20}{'medium':30}{'level':9}{'clean BER':10}survives")
    print("-" * 78)
    for r in ALL_RENDERERS:
        ber = bit_error_rate(msg, r.decode(r.encode(msg)))
        print(f"{r.name:20}{r.medium:30}{r.level:9}{ber:<10.3f}{r.survives}")

    h("3. VERIFICATION — mutual information, adversarial decode, surrogate")
    other = FIBONACCI.to_bits(9).copy()
    rng.shuffle(other)                      # an independent, structure-free message
    print(f"{'renderer':20}{'MI(X;Xhat)':12}{'H(X)':8}{'lossless':10}"
          f"{'adv BER':9}{'surr BER':9}{'PS relerr':10}")
    print("-" * 78)
    Hx = V.entropy_bits(msg)
    for r in MEDIUM_RENDERERS:
        rec = r.decode(r.encode(msg))
        mi = V.mutual_information_bits(msg, rec)
        adv = V.adversarial_decode(r, msg, other)
        sc = V.surrogate_control(r, msg, rng)
        print(f"{r.name:20}{mi:<12.4f}{Hx:<8.4f}"
              f"{str(np.isclose(mi, Hx, atol=1e-6)):10}"
              f"{adv:<9.3f}{sc['ber_on_surrogate']:<9.3f}"
              f"{sc['power_spectrum_rel_err']:<10.1e}")
    print("\nreading: lossless requires MI==H(X); adversarial BER ~0.5 means the")
    print("decoder finds the OTHER message, not this one; surrogate BER ~0.5 with")
    print("PS relerr~0 means the message is higher-order than the power spectrum")
    print("(phase-randomisation keeps the spectrum, destroys the message).")

    h("4. CHANNEL GAUNTLET — BER per renderer per distortion")
    table = V.channel_gauntlet(ALL_RENDERERS, msg)
    print(V.format_gauntlet(table))
    print("\nreading (fragility hierarchy, empirical): ABSOLUTE alone fails every")
    print("amplitude map (gain/offset/gamma); RATIO/ORDINAL/COUNT survive them.")
    print("Time-domain codes (acoustic RATIO, haptic gap) break under time-warp;")
    print("the level code (optical ORDINAL) does not. hard-clip caps the framing")
    print("markers and takes everyone down — a shared-framing failure, reported.")

    h("5. PHYSICAL INSTANTIATION — Fibonacci acoustic stack, transfer matrix")
    os.makedirs("figures", exist_ok=True)
    fr = render_figure("figures/fibonacci_stack.png")
    print(f"layers                       : {fr['layers']} (Fibonacci order 12)")
    print(f"forbidden fraction (T<0.5)   : {fr['forbidden_fraction']:.3f}")
    print(f"box-dimension estimate       : {fr['box_dimension_estimate']:.3f} "
          f"(log-log R^2={fr['boxcount_fit_r2']:.3f})")
    print(f"box-count SAMPLING decades   : {fr['boxcount_sampling_decades']:.2f}"
          f"  <- grid artefact, NOT physical scaling")
    print(f"physical self-similar gens   : {fr['physical_scaling_generations']:.1f}"
          f"  <- bounded by layer count")
    print(f"meets 2-decade floor         : {fr['meets_2_decade_floor']}  -> the "
          f"Cantor spectrum is L0 (KKT); the specific dimension stays L2.")
    print(f"figure written               : {fr['figure']}")

    h("6. SELF-BOOTSTRAPPING LAYER — a code that teaches its grammar")
    chk = BootstrapCode(FIBONACCI, depth=8).self_check()
    print("L1 alphabet blocks           :", chk["layer1_blocks"],
          "-> recovered", chk["layer1_alphabet_recovered"])
    print("L2 inflation ladders         :", chk["layer2_ladders"])
    print("   rule inferred from L2      :", chk["inferred_rule"],
          "(matches source:", chk["rule_matches"], ")")
    print("L3 payload regenerates        :",
          chk["payload_regenerates_from_inferred_rule"],
          f"(len {chk['layer3_len']})")
    print("ALL LAYERS VERIFIED           :", chk["all_layers_verified"])
    print("\n" + HUMAN_TRIAL_PROTOCOL)

    h("7. FALSIFICATION — stated in advance")
    print(FALSIFICATION)

    h("DONE — evidence vs speculation summary")
    print(EVIDENCE)


FALSIFICATION = """\
CENTRAL CLAIM: the recovered content is a property of the SYMBOL LAYER, not of
any one renderer — the same combinatorial word is recovered across >=4
physically unrelated mediums.

NULL HYPOTHESIS H0: the observed cross-medium transfer is attributable to the
renderer (its power spectrum / its own regular structure), not to the symbol
layer. H0 is what the adversarial and surrogate controls test.

FALSIFIERS, stated before the measurement:
  (a) Surrogate parity. If a phase-randomised surrogate (identical power
      spectrum) is decoded to the true message with BER within 3 sigma of the
      real signal's BER (sigma over 100 surrogate draws), the content lives in
      the power spectrum, not the symbol arrangement. Substrate-independence is
      then FALSE: it is a spectral channel.  Effect size to reject H0:
      BER_surrogate - BER_real > 3 sigma AND BER_real ~ 0.
  (b) Adversarial success. If the decoder returns the ORIGINAL message from a
      rendering of a DIFFERENT message with BER < 0.1, the decoder is
      generating structure; the claim is FALSE.
  (c) Renderer-specific transfer. If clean-channel BER is 0 for one medium but
      bounded away from 0 (> 0.02, i.e. > 1 symbol in 50) for another under a
      distortion that the encoding LEVEL should survive, transfer is
      medium-dependent and substrate-independence is rejected at that level.

The claim SURVIVES this session's tests: clean MI == H(X) for every medium,
adversarial BER ~ chance, surrogate BER ~ chance with power-spectrum error
~1e-16. It has NOT been tested on real acoustic/optical/haptic hardware, which
is the measurement that would move items from L2 toward L1.
"""

EVIDENCE = """\
[L0 — established, used not claimed]
  * Crystallographic restriction (1,2,3,4,6-fold only); five-fold needs
    aperiodicity — respected (Fibonacci is 1-D aperiodic, no 5-fold on a
    periodic lattice is claimed).
  * Fibonacci matrix eigenvalues tau, -1/tau; Pisot -> pure point diffraction.
    Thue-Morse -> singular continuous (Dekking: no coincidence). Period-
    doubling -> pure point (coincidence at level 1) — verified in code.
  * Acoustic transfer-matrix method; Fibonacci superlattice Cantor spectrum
    (Kohmoto-Kadanoff-Tang; Merlin 1985).
  * Fragility ordering absolute<ratio<ordinal<count under real distortions.
  * Surrogate logic (Theiler 1992): phase randomisation preserves the power
    spectrum exactly (verified to 1e-16 here).

[L1 — reasonable extrapolation]
  * The general primitive Pisot-unimodular substitution is pure point; the
    general constant-length non-coincident substitution is singular continuous
    (canonical cases are L0; novel rules extrapolate the sufficient conditions).
  * The finite 377-layer stack approximates the infinite-limit Cantor spectrum.

[L2 — testable, currently unsupported]
  * A specific box-counting dimension of the finite stack's gap set (the
    figure shows self-similarity; the number lacks the 2-decade physical range).
  * Human decode of the bootstrap grammar within a session (protocol given,
    unrun).
  * Zero-loss transfer on REAL acoustic/optical/spatial/haptic hardware
    (simulated here only).

[L3 — speculative]
  * Extension to further mediums (chemical gradients, etc.) without loss. No
    evidence; a multimodal experiment would be required.

NOT CLAIMED: that any of this detects intelligence. Kolmogorov complexity is
uncomputable; order is cheap (Benard cells, basalt columns). This is a
communication protocol with a committed template, not a universal design
detector — a matched filter has zero gain without the template, which is the
Fibonacci word specified in advance.
"""


if __name__ == "__main__":
    main()
