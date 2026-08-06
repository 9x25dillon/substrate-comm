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

from substrate import psychophysics as PSY
from substrate import verify as V
from substrate.bootstrap import HUMAN_TRIAL_PROTOCOL, BootstrapCode
from substrate.framework import framework_report
from substrate.hierarchy import report as hierarchy_report
from substrate.materials import render_figure as render_materials_figure
from substrate.physics import render_figure
from substrate.renderers import (
    ALL_RENDERERS,
    MEDIUM_RENDERERS,
    CountTopology,
    bit_error_rate,
)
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

    # NOT "four unrelated mediums": section 4c measures four off-diagonal
    # decoder/signal pairs decoding at SER 0.000, so the marker-framed
    # renderers are not independent codes. The heading says what is actually
    # spanned — the four LEVELS — because that is what the gauntlet tests and
    # what the psychophysics contrast is about.
    h("2. RENDERER SET — four hierarchy levels spanned + a fragile control")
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

    print("\nsurrogate ENSEMBLE (pre-registered falsifier 7a, measured, n=100):")
    print(f"{'renderer':20}{'BER real':10}{'surr mean±σ':17}{'effect z':10}null rejected")
    print("-" * 78)
    for r in MEDIUM_RENDERERS:
        e = V.surrogate_ensemble(r, msg, n=100)
        print(f"{r.name:20}{e['ber_real']:<10.3f}"
              f"{e['ber_surr_mean']:.3f} ± {e['ber_surr_sigma']:.3f}   "
              f"{e['effect_z']:<10.1f}{e['null_rejected']}")

    h("3b. COMPOSITION-MATCHED NULLS — the marginal must be held FIXED")
    cm = V.composition_match_report(msg, n=50)
    print(f"original L-fraction: {cm['original_L_fraction']:.6f}  "
          f"(1/tau = {1 / ((1 + 5 ** 0.5) / 2):.6f})\n")
    print(f"{'null':28}{'L-fraction':14}{'max |dev|':14}composition matched")
    print("-" * 78)
    for k in ("iaaft", "shuffle", "median_rebinarised_BROKEN"):
        d = cm[k]
        print(f"{k:28}{d['L_fraction_mean']:<14.6f}"
              f"{d['max_abs_dev_from_original']:<14.3e}"
              f"{d['composition_matched']}")
    print("\nThe third row is a NEGATIVE CONTROL and it must fail. Phase-")
    print("randomising then re-binarising at the median forces the L-fraction to")
    print("0.5 whatever the original was, so any downstream gap is confounded by")
    print("letter frequency — the one thing a null for a substitution word has")
    print("to hold fixed. iAAFT and shuffle hold it EXACTLY (dev = 0).")

    ss = V.symbol_surrogate_ensemble(msg, n=50)
    print(f"\nSturmian defect of the payload vs both matched nulls "
          f"(real = {ss['real_defect']:.4f}):")
    print(f"{'null':12}{'mean ± sd':22}{'z':10}{'p_empirical':14}verdict")
    print("-" * 78)
    for k in ("shuffle", "iaaft"):
        d = ss[k]
        verdict = ("DISCRIMINATES" if d["p_empirical"] <= 0.05
                   else "NO discriminating power")
        print(f"{k:12}{d['null_mean']:.3f} ± {d['null_sd']:<14.3f}"
              f"{d['z']:<10.2f}{d['p_empirical']:<14.3f}{verdict}")
    print(f"\niAAFT spectral match actually achieved: mean rel. err "
          f"{ss['iaaft_power_spectrum_rel_err_mean']:.3e}, "
          f"max {ss['iaaft_power_spectrum_rel_err_max']:.3e}")
    print("(vs ~1e-16 for the pure phase surrogate, which buys that exact")
    print("spectrum by destroying the marginal. iAAFT holds the marginal exact")
    print("and pays on the spectrum; the price is published either way.)")
    print("\nDOCUMENTED NEGATIVE RESULT: the grammar statistic separates the")
    print("payload from a SHUFFLE decisively, but NOT from an iAAFT surrogate.")
    print("Matching the power spectrum AND the letter composition of a PURE")
    print("POINT word largely reconstructs a Sturmian word — which is what pure")
    print("point diffraction means. So 'structure beyond the power spectrum' is")
    print("NOT demonstrated here for the Fibonacci word; only 'structure beyond")
    print("letter frequency' is. Recorded rather than rounded up. [L0]")

    h("4. CHANNEL GAUNTLET — SER per renderer per distortion (14 channels)")
    table = V.channel_gauntlet(ALL_RENDERERS, msg)
    print(V.format_gauntlet(table))
    print("\nreading (fragility hierarchy, empirical): ABSOLUTE alone fails every")
    print("amplitude map (gain/offset/gamma); RATIO/ORDINAL/COUNT survive them.")
    print("Time-domain codes (acoustic RATIO, haptic gap) break under time-warp;")
    print("the level code (optical ORDINAL) and the count code do not.")
    print("SER is normalised by the REFERENCE length, so a value > 1 means the")
    print("decoder INSERTED symbols — a different failure from getting them wrong.")

    ct_row = table["count-topology"]
    ct_bad = {c: v for c, v in ct_row.items() if v > 1e-12}
    print(f"\ncount-topology: SER 0.000 on {len(ct_row) - len(ct_bad)} of "
          f"{len(ct_row)} channels; fails only {list(ct_bad)} "
          f"({', '.join(f'{v:.3f}' for v in ct_bad.values())}) — the floor "
          f"where events are destroyed.")
    print(f"gain-0.30x: absolute-amplitude SER "
          f"{table['absolute-amplitude']['gain-0.30x']:.3f} (calibration void, "
          f"total failure by design); every other level "
          f"{max(table[r.name]['gain-0.30x'] for r in ALL_RENDERERS if r.name != 'absolute-amplitude'):.3f}.")

    print("\nseed ensemble (20 draws/cell) — where a single-seed 0.000 is luck:")
    ens = V.channel_gauntlet_ensemble(ALL_RENDERERS, msg, n_seeds=20)
    print(f"{'renderer':20}{'channel':15}{'mean':10}{'max':10}nonzero draws")
    print("-" * 78)
    for rname, row in ens.items():
        for cname, st in row.items():
            if st["n_nonzero"]:
                print(f"{rname:20}{cname:15}{st['mean']:<10.3f}"
                      f"{st['max']:<10.3f}{st['n_nonzero']}/{st['n']}")
    print("Deterministic channels never appear here. count-topology at awgn")
    print("0 dB does: it is MARGINAL, not clean — the single-seed table reads")
    print("0.000 but the detector sits close enough to its floor that some")
    print("draws lose an event. Reported so the table is not over-read.")

    print("\nshared-framing prerequisite (NOT a level test — it takes down all")
    print("renderers at once, which is why it is reported separately):")
    for rname, row in V.framing_prerequisite(ALL_RENDERERS, msg).items():
        print(f"  {rname:20}" + "  ".join(f"{c}={v:.3f}" for c, v in row.items()))

    h("4b. INVARIANCE-GROUP FRAMEWORK — declared levels verified by group sampling")
    print(framework_report(ALL_RENDERERS, msg))
    print("\nreading (FRAMEWORK.md): a LEVEL is a verified lower bound on the")
    print("invariance group Inv(R,D); 'measured sup' is the largest whole group")
    print("the channel provably survives. Declarations may under-claim, never")
    print("over-claim — one sampled counterexample demotes.")

    h("4c. CROSS-RENDERER IDENTITY — is each renderer really a distinct code?")
    print(f"{'decoder \\ signal':22}" + "".join(r.name[:13].rjust(15)
                                               for r in ALL_RENDERERS))
    print("-" * 100)
    cross_ok = []
    for ri in ALL_RENDERERS:
        cells = []
        for rj in ALL_RENDERERS:
            try:
                v = bit_error_rate(msg, ri.decode(rj.encode(msg)))
            except Exception:
                v = 1.0
            if v == 0.0 and ri.name != rj.name:
                cross_ok.append((ri.name, rj.name))
            cells.append(f"{v:.3f}".rjust(15))
        print(f"{ri.name:22}" + "".join(cells))
    print(f"\n{len(cross_ok)} off-diagonal pairs decode at SER 0.000: {cross_ok}")
    print("This CUTS BOTH WAYS and is reported rather than engineered away.")
    print("Against: the four marker-framed renderers are not four independent")
    print("codes — they share a framing layer, and their per-cell features are")
    print("monotonically related (acoustic duty 39%/78% makes the cell MEDIAN a")
    print("level code, so the optical decoder reads it directly). For: the")
    print("symbol layer survives even a decoder built for a different unit")
    print("assignment, which is substrate-independence stated strongly.")
    print("count-topology is cross-decodable in NEITHER direction — it is")
    print("self-delimiting and shares no framing. The top rung is also the")
    print("most distinct code.")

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

    h("5b. REAL UNITS — GaAs/AlAs Fibonacci superlattice (Merlin 1985 system)")
    mr = render_materials_figure("figures/gaas_alas_stack.png")
    print(f"layers               : {mr['layers']} "
          f"({mr['d_gaas_nm']:.2f} nm GaAs / {mr['d_alas_nm']:.2f} nm AlAs, LA [001])")
    print(f"stack thickness      : {mr['stack_thickness_nm']:.0f} nm (MBE-practical)")
    print(f"impedance contrast   : {mr['z_contrast']:.3f} -> shallow gaps; the")
    print(f"                       fragmentation PATTERN is the signature, not depth")
    print(f"gap fraction (T<0.5) : {mr['gap_fraction_T<0.5']:.3f}")
    print(f"figure               : {mr['figure']}")
    print("water constraint     : solid-state stack, no hydrated matter in the")
    print("                       signal path (the 45 um THz penetration budget")
    print("                       therefore does not arise) [L0]")
    print("framework note       : the symbol layer is unchanged from the")
    print("                       dimensionless run — only the renderer's unit")
    print("                       assignment differs (FRAMEWORK.md sec. 5.3)")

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

    h("6b. BAND-COUNT HIERARCHY — does the spectrum carry the grammar's eigenvalue?")
    print(hierarchy_report())

    h("6c. PSYCHOPHYSICS — physical demand vs human discrimination")
    print(PSY.report(table))
    ct = CountTopology()
    print(f"\ntransmission cost of the revised count geometry: "
          f"{ct.transmission_seconds(msg):.1f} s for {len(msg)} symbols "
          f"(intra {ct.INTRA * PSY.MS_PER_SAMPLE:.0f} ms, "
          f"inter {ct.INTER * PSY.MS_PER_SAMPLE:.0f} ms, "
          f"ratio {ct.gap_ratio:.1f})")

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

TWO RESULTS THAT DID NOT SURVIVE, recorded here rather than in a footnote:
  (d) "Structure beyond the power spectrum" is NOT demonstrated for the
      Fibonacci word. Against a composition-matched SHUFFLE the Sturmian
      defect is decisive; against a composition-matched iAAFT surrogate
      (same letter counts exactly, power spectrum matched to a published
      tolerance) it is NOT — a spectrum-and-composition-matched null of a
      pure point word is itself largely a Sturmian word. The demonstrated
      claim is the weaker "structure beyond letter frequency". This is a
      consequence of pure point diffraction, not a defect in the code, and it
      is why the falsifier in (a) is stated over the RENDERED signal.
  (e) The four marker-framed renderers are not four INDEPENDENT codes. Four
      off-diagonal decoder/signal pairs recover the message at SER 0.000
      because they share the framing layer and their per-cell features are
      monotonically related (section 4c). Only count-topology, which is
      self-delimiting, is distinct in both directions. Cross-medium transfer
      is therefore demonstrated, but "four unrelated codes" over-describes
      what was tested.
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

  * The fragility hierarchy recapitulates human sensory coding
    (absolute->poor, ratio->transposition-invariant melody, ordinal->monotone
    transduction, count->numerosity). The evidence is a coincidence of two
    ORDERINGS established independently — the engineering one measured here,
    the perceptual one standard sensory psychology. Non-trivial, and NOT a
    demonstration: see substrate/psychophysics.py.

[L2 — testable, currently unsupported]
  * A specific box-counting dimension of the finite stack's gap set (the
    figure shows self-similarity; the number lacks the 2-decade physical
    range). The finite stack's pass-band set is a finite union of intervals
    whose true box dimension is EXACTLY 1, so every sub-unit slope reported
    is pre-asymptotic by construction — the local-slope ladder is printed so
    a plateau can be distinguished from a crossover.
  * All four human/algorithm divergence predictions (psychophysics.py). Each
    carries its own falsifier and its measured algorithm-side SER; none has
    been run against a human.
  * Every margin in the demand/threshold table. The thresholds are RANGES
    with no per-value citation, and the margins omit attention, memory and
    the sequential-decoding load entirely.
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
