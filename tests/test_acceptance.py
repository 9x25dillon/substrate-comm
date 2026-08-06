"""
test_acceptance.py — the acceptance criteria, as executable assertions.

    python3 -m unittest discover -s tests -v

Written against `unittest` so the suite adds no dependency: a fresh clone runs
it with nothing but `requirements.txt` installed.

TWO KINDS OF TEST LIVE HERE, and the second kind matters as much as the first:

  * POSITIVE — the claims the repo makes must hold.
  * NEGATIVE CONTROL — the things that must FAIL must actually fail. A control
    that passes is not evidence of robustness, it is evidence that the harness
    has stopped measuring anything. Three of these guard failures that were
    live in this codebase and were silent: the median decoder that emitted a
    constant string while the adversarial test reported a pass, the
    median-rebinarised surrogate that moved the letter frequency it was
    supposed to hold fixed, and the stretch-and-correlate statistic that looks
    like a result until it is put against a matched null.
"""
from __future__ import annotations

import unittest

import numpy as np

from substrate import hierarchy as H
from substrate import psychophysics as P
from substrate import verify as V
from substrate.renderers import (
    ALL_RENDERERS,
    AcousticDuration,
    CountTopology,
    OpticalBlink,
    symbol_error_rate,
)
from substrate.symbols import (
    FIBONACCI,
    PERIOD_DOUBLING,
    TAU,
    THUE_MORSE,
    sturmian_defect,
)

MSG = FIBONACCI.to_bits(9)


def renderer(name: str):
    return next(r for r in ALL_RENDERERS if r.name == name)


# ---------------------------------------------------------------------------
class TestDiffractionClassification(unittest.TestCase):
    """The reviewer-corrected Pisot predicate must not regress.

    The naive |lambda_2| < 1 magnitude test fails in BOTH directions here, so
    these two assertions are the ones that catch a re-derivation: Thue-Morse
    passes the magnitude test but is singular continuous (Kakutani), and
    period-doubling has a second eigenvalue ON the unit circle but is pure
    point (Dekking coincidence).
    """

    def test_thue_morse_is_singular_continuous(self):
        char, why = THUE_MORSE.diffraction_character()
        self.assertIn("singular continuous", char)
        self.assertFalse(THUE_MORSE.pisot()["irreducible"],
                         "Thue-Morse chi = x(x-2) is REDUCIBLE; that, not the "
                         "eigenvalue magnitude, is the disqualifier")

    def test_period_doubling_is_pure_point(self):
        char, why = PERIOD_DOUBLING.diffraction_character()
        self.assertIn("pure point", char)
        found, level, pos = PERIOD_DOUBLING.coincidence()
        self.assertTrue(found, "pure point here is Dekking coincidence")
        self.assertEqual(level, 1)

    def test_fibonacci_is_pure_point_and_pisot(self):
        char, _ = FIBONACCI.diffraction_character()
        p = FIBONACCI.pisot()
        self.assertIn("pure point", char)
        self.assertTrue(p["pisot_leading"] and p["irreducible"]
                        and p["unimodular"] and p["primitive"])
        self.assertAlmostEqual(p["perron"], TAU, places=9)

    def test_magnitude_test_alone_would_be_wrong(self):
        """NEGATIVE CONTROL: the naive test must be shown to misfire."""
        ev = np.sort(np.abs(THUE_MORSE.eigenvalues()))[::-1]
        self.assertLess(ev[1], 1.0,
                        "Thue-Morse |lambda_2| = 0 < 1, so a magnitude-only "
                        "test would wrongly call it Pisot-type")
        char, _ = THUE_MORSE.diffraction_character()
        self.assertNotIn("pure point", char,
                         "...and yet it is NOT pure point — which is the "
                         "whole reason charpoly_irreducible() exists")


# ---------------------------------------------------------------------------
class TestCompositionInvariance(unittest.TestCase):
    """Decoders must not depend on how the message's letters are balanced."""

    CASES = {
        "fibonacci 61.8/38.2": MSG,
        "swapped 38.2/61.8": 1 - MSG,
        "thue-morse 50/50": THUE_MORSE.to_bits(7),
    }

    def test_every_renderer_round_trips_at_every_composition(self):
        for r in ALL_RENDERERS:
            for label, m in self.CASES.items():
                with self.subTest(renderer=r.name, composition=label):
                    rec = r.decode(r.encode(m))
                    self.assertEqual(symbol_error_rate(m, rec), 0.0)

    def test_decode_is_never_constant(self):
        """The specific signature of the bug: a decoder that dies quietly."""
        for r in ALL_RENDERERS:
            for label, m in self.CASES.items():
                with self.subTest(renderer=r.name, composition=label):
                    rec = r.decode(r.encode(m))
                    self.assertGreater(
                        len(set(rec.tolist())), 1,
                        "constant output means the decoder stopped decoding")
                    self.assertAlmostEqual(
                        V.mutual_information_bits(m, rec),
                        V.entropy_bits(m), places=9)

    def test_median_threshold_negative_control(self):
        """NEGATIVE CONTROL — the old rule must still fail if reinstated.

        Reproduces the exact failure: on the swapped composition a median
        split lands in the bright cluster, nothing exceeds it, the decode is
        constant and MI collapses to 0. If this test ever passes cleanly, the
        median rule has become harmless and the guard is pointless — but it
        has not, which is why the estimator had to change rather than be
        tuned.
        """
        o = OpticalBlink()
        swapped = 1 - MSG
        sig = o.encode(swapped)
        from substrate.renderers import _segment
        feats = np.array([np.median(c) for c in _segment(sig)])
        broken = (feats > np.median(feats)).astype(int)     # the OLD rule
        self.assertEqual(len(set(broken.tolist())), 1,
                         "the median rule must still produce a CONSTANT here")
        self.assertAlmostEqual(V.mutual_information_bits(swapped, broken), 0.0,
                               places=12)
        self.assertGreater(symbol_error_rate(swapped, broken), 0.6)
        # ...and the adversarial control would have reported a PASS on it,
        # which is the reason a bare adversarial number is not sufficient.
        self.assertGreater(symbol_error_rate(MSG, broken), 0.1)

    def test_ratio_decoder_precondition_is_documented_not_assumed(self):
        """The percentile unit needs both symbols present; Sturmian words
        always have both, so p(1) == 2 is the guarantee being relied on."""
        from substrate.symbols import factor_complexity
        self.assertEqual(factor_complexity(FIBONACCI.generate(9), 1), 2)


# ---------------------------------------------------------------------------
class TestGauntlet(unittest.TestCase):
    def setUp(self):
        self.table = V.channel_gauntlet(ALL_RENDERERS, MSG)

    def test_fourteen_channels(self):
        self.assertEqual(len(V.CHANNELS), 14)

    def test_gain_channel_is_present(self):
        """Without y = g*x the ABSOLUTE control passes trivially."""
        self.assertIn("gain-0.30x", V.CHANNELS)

    def test_absolute_control_fails_totally_under_gain(self):
        self.assertEqual(self.table["absolute-amplitude"]["gain-0.30x"], 1.0)

    def test_every_other_level_survives_gain(self):
        for r in ALL_RENDERERS:
            if r.name == "absolute-amplitude":
                continue
            with self.subTest(renderer=r.name):
                self.assertEqual(self.table[r.name]["gain-0.30x"], 0.0)

    def test_count_topology_clean_except_awgn_minus6(self):
        row = self.table["count-topology"]
        failing = {c: v for c, v in row.items() if v > 1e-12}
        self.assertEqual(set(failing), {"awgn--6dB"},
                         f"expected only awgn--6dB to fail, got {failing}")
        self.assertEqual(len(row) - len(failing), 13)

    def test_ordinal_survives_every_monotone_map(self):
        """A declared ORDINAL renderer failing a monotone map would falsify
        its level — this is the assertion that caught BRIGHT=2.0 colliding
        with the marker threshold under gamma-0.5."""
        for ch in ("gamma-0.5", "soft-sat-tanh", "gain-3.0x", "offset+1.0"):
            with self.subTest(channel=ch):
                self.assertEqual(self.table["optical-blink"][ch], 0.0)

    def test_renderers_span_the_whole_hierarchy(self):
        self.assertEqual({r.level for r in ALL_RENDERERS},
                         {"ABSOLUTE", "RATIO", "ORDINAL", "COUNT"})

    def test_framing_failure_is_reported_not_deleted(self):
        """hard-clip is kept out of the level gauntlet but must still be
        measured — a removed negative result is a lost negative result."""
        fr = V.framing_prerequisite(ALL_RENDERERS, MSG)
        self.assertTrue(all("hard-clip-1.9" in row for row in fr.values()))
        self.assertGreater(
            sum(1 for row in fr.values() if row["hard-clip-1.9"] > 0), 3,
            "hard clipping must take down most renderers — it is a shared "
            "framing prerequisite, not a per-level property")

    def test_ser_can_exceed_one_for_insertions(self):
        """The metric must be able to express an insertion-dominated failure;
        a max(len)-normalised rate saturates near 1.0 and cannot."""
        p = V.error_profile(renderer("haptic-gap"), MSG, "awgn--6dB")
        self.assertTrue(p["insertion_dominated"])
        self.assertGreater(p["length_ratio"], 1.0)


# ---------------------------------------------------------------------------
class TestSurrogates(unittest.TestCase):
    def test_nulls_hold_composition_fixed(self):
        rep = V.composition_match_report(MSG, n=30)
        for null in ("iaaft", "shuffle"):
            with self.subTest(null=null):
                self.assertLessEqual(
                    rep[null]["max_abs_dev_from_original"], 1e-9)
                self.assertTrue(rep[null]["composition_matched"])

    def test_median_rebinarised_surrogate_negative_control(self):
        """NEGATIVE CONTROL: the broken surrogate must still break.

        It forces the L-fraction to ~0.5 against the true 0.618, which is the
        confound that disqualifies it as a null for a substitution word.
        """
        rep = V.composition_match_report(MSG, n=30)
        broken = rep["median_rebinarised_BROKEN"]
        self.assertFalse(broken["composition_matched"])
        self.assertAlmostEqual(broken["L_fraction_mean"], 0.5, delta=0.05)
        self.assertAlmostEqual(rep["original_L_fraction"], 1 / TAU, places=2)

    def test_iaaft_reports_its_spectral_match_as_a_number(self):
        rng = np.random.default_rng(0)
        _, diag = V.iaaft_surrogate(MSG, rng)
        self.assertIn("power_spectrum_rel_err", diag)
        self.assertTrue(np.isfinite(diag["power_spectrum_rel_err"]))
        self.assertGreater(diag["spectrum_corr"], 0.9,
                           "iAAFT should still track the spectrum closely "
                           "even though the marginal is held exact")

    def test_grammar_statistic_beats_the_shuffle_null(self):
        res = V.symbol_surrogate_ensemble(MSG, n=30)
        self.assertEqual(res["real_defect"], 0.0)
        self.assertLess(res["shuffle"]["z"], -3.0)
        self.assertLessEqual(res["shuffle"]["p_empirical"], 0.05)

    def test_iaaft_null_is_documented_as_non_discriminating(self):
        """DOCUMENTED NEGATIVE RESULT, asserted so it cannot be quietly lost.

        The Sturmian defect separates the real word from a SHUFFLE but not
        from an iAAFT surrogate: matching the power spectrum and the letter
        composition of a PURE POINT word largely reconstructs a Sturmian word.
        That is what pure point diffraction means, and it is the honest limit
        of this statistic — reported, not buried.
        """
        res = V.symbol_surrogate_ensemble(MSG, n=30)
        self.assertGreater(res["iaaft"]["p_empirical"], 0.05,
                           "if this ever becomes significant, the claim "
                           "'structure beyond the power spectrum' has been "
                           "earned and this test should be rewritten, not "
                           "deleted")

    def test_signal_level_surrogate_preserves_power_spectrum(self):
        rng = np.random.default_rng(3)
        sc = V.surrogate_control(renderer("optical-blink"), MSG, rng)
        self.assertLess(sc["power_spectrum_rel_err"], 1e-12)


# ---------------------------------------------------------------------------
class TestBandHierarchy(unittest.TestCase):
    def test_last3_mean_rises_monotonically_toward_tau(self):
        rows = H.eigenvalue_convergence()
        tails = [t for _, _, t in rows]
        self.assertEqual(len(tails), 3)
        self.assertTrue(all(b > a for a, b in zip(tails, tails[1:])),
                        f"expected monotone rise toward tau, got {tails}")
        # tau is BRACKETED, not approached from below throughout: the coarse
        # grids under-count narrow bands (1.5266, 1.5908 < tau) and the finest
        # grid overshoots (1.6463 > tau). Bracketing is the stronger claim and
        # is what `hierarchy.py` actually documents, so assert that.
        self.assertLess(tails[1], TAU)
        self.assertGreater(tails[2], TAU)
        self.assertAlmostEqual(tails[0], 1.5266, places=3)
        self.assertAlmostEqual(tails[1], 1.5908, places=3)
        self.assertAlmostEqual(tails[2], 1.6463, places=3)

    def test_vectorised_transmittance_matches_reference(self):
        from substrate.physics import stack_transmittance
        w = FIBONACCI.generate(7)
        om = np.linspace(1e-9, np.pi, 400)
        self.assertLess(
            float(np.max(np.abs(stack_transmittance(w, om)
                                - H.stack_transmittance_fast(w, om)))), 1e-10)

    def test_stretch_correlate_negative_result_retained(self):
        """NEGATIVE CONTROL: a bare effect size must not become a claim."""
        e = H.stretch_correlate_null_ensemble(FIBONACCI.generate(12), .30, .70)
        self.assertGreater(e["p_empirical"], 0.05)
        self.assertGreater(e["n_ge"], 0,
                           "shuffles scoring higher is the finding: the "
                           "correlation has no discriminating power")


# ---------------------------------------------------------------------------
class TestFractalReporting(unittest.TestCase):
    def test_dimension_carries_range_and_finite_caveat(self):
        from substrate.hierarchy import stack_transmittance_fast
        from substrate.physics import gap_set_scaling
        word = FIBONACCI.generate(12)
        omegas = np.linspace(0.01, 3.0 * np.pi, 8000)
        r = gap_set_scaling(stack_transmittance_fast(word, omegas),
                            omegas, len(word))
        for key in ("boxcount_sampling_decades", "physical_scaling_generations",
                    "local_slopes", "finite_approximant_true_dimension",
                    "caveat", "meets_2_decade_floor"):
            self.assertIn(key, r)
        self.assertFalse(r["meets_2_decade_floor"])
        self.assertEqual(r["finite_approximant_true_dimension"], 1.0)
        self.assertGreater(len(r["local_slopes"]), 3,
                           "a ladder of local slopes is required: a single "
                           "fitted slope cannot show a plateau")


# ---------------------------------------------------------------------------
class TestPsychophysics(unittest.TestCase):
    def test_thresholds_are_ranges_never_point_estimates(self):
        for row in P.demand_table():
            with self.subTest(renderer=row.renderer):
                self.assertLess(row.threshold.lo, row.threshold.hi,
                                "a point estimate here would overstate the "
                                "sourcing this module has")
                self.assertTrue(row.threshold.citation)

    def test_demands_are_derived_from_encoder_constants(self):
        """Change a renderer constant and the demand must move with it."""
        rows = {r.renderer: r for r in P.demand_table()}
        expected_optical = 10 * np.log10(OpticalBlink.BRIGHT / OpticalBlink.DIM)
        self.assertAlmostEqual(rows["optical-blink"].demand_value,
                               expected_optical, places=9)
        expected_acoustic = 100.0 * (AcousticDuration.LONG
                                     - AcousticDuration.SHORT) / AcousticDuration.SHORT
        self.assertAlmostEqual(rows["acoustic-duration"].demand_value,
                               expected_acoustic, places=9)

    def test_margins_match_the_specified_table(self):
        rows = {r.renderer: r for r in P.demand_table()}
        for name, lo, hi in (("acoustic-duration", 10.0, 20.0),
                             ("optical-blink", 5.0, 10.5),
                             ("haptic-gap", 5.0, 15.0),
                             ("count-topology", 3.3, 10.0)):
            with self.subTest(renderer=name):
                self.assertAlmostEqual(rows[name].margin_lo, lo, delta=0.35)
                self.assertAlmostEqual(rows[name].margin_hi, hi, delta=0.55)
        self.assertTrue(np.isnan(rows["absolute-amplitude"].margin_lo),
                        "the ABSOLUTE control has no margin — it fails by "
                        "design and must not be given a number")

    def test_count_topology_geometry_holds_the_ratio(self):
        ct = CountTopology()
        self.assertAlmostEqual(ct.gap_ratio, 6.3, places=6)
        self.assertAlmostEqual(ct.INTRA * P.MS_PER_SAMPLE, 100.0, places=6)
        self.assertAlmostEqual(ct.INTER * P.MS_PER_SAMPLE, 630.0, places=6)

    def test_four_predictions_each_have_a_falsifier(self):
        table = V.channel_gauntlet(ALL_RENDERERS, MSG)
        preds = P.divergence_predictions(table)
        self.assertEqual(len(preds), 4)
        for p in preds:
            with self.subTest(prediction=p.channel):
                self.assertTrue(p.falsifier.strip())
                self.assertIn("FALSIFIED", p.falsifier)
                self.assertTrue(np.isfinite(p.algorithm_ser))

    def test_absolute_convergence_result(self):
        table = V.channel_gauntlet(ALL_RENDERERS, MSG)
        preds = {p.renderer: p for p in P.divergence_predictions(table)}
        self.assertEqual(preds["absolute-amplitude"].algorithm_ser, 1.0)

    def test_matched_filter_gain_names_its_template(self):
        mf = P.matched_filter_gain_db()
        self.assertIn("rectangular box", mf["template"])
        self.assertEqual(mf["gain_without_template_db"], 0.0)
        self.assertAlmostEqual(mf["gain_db"],
                               10 * np.log10(CountTopology.PULSE), places=9)


# ---------------------------------------------------------------------------
class TestCrossRenderer(unittest.TestCase):
    """The cross-renderer identity matrix, and what it actually shows.

    A first draft of this suite asserted that every OFF-diagonal decode must
    fail — that the five renderers are five different codes over one shared
    symbol layer. That assertion is FALSE, and the matrix says so: several
    marker-framed pairs are mutually decodable at SER 0.000. The cause is not
    subtle once measured. Every marker-framed renderer writes its symbol into
    a fixed-width cell, and the per-cell features are monotonically related to
    each other:

        acoustic  SHORT=14/36 = 39% duty, LONG=28/36 = 78% duty, so the cell
                  MEDIAN is 0 for SHORT and 1 for LONG — the optical decoder's
                  level split reads the duration code directly.
        haptic    measures last_onset - first_onset, which for a contiguous
                  acoustic burst is exactly the duration.
        absolute  levels 1.0/2.0 straddle optical's 0.5/1.65 across the same
                  fixed threshold 1.5.

    Recorded rather than engineered away, because it is informative in both
    directions: it WEAKENS any claim that four independent codes were tested
    (four of the five share a framing layer and correlated cell features),
    and it STRENGTHENS the substrate-independence claim proper (the symbol
    layer survives even a decoder built for a different unit assignment).
    The one renderer that is cross-decodable in NEITHER direction is
    count-topology — the self-delimiting one, which shares no framing with
    anything. The top rung of the hierarchy is also the most distinct code.
    """

    #: measured, not assumed — see the class docstring for the mechanism
    EXPECTED_CROSS_DECODABLE = {
        ("absolute-amplitude", "optical-blink"),
        ("optical-blink", "absolute-amplitude"),
        ("optical-blink", "acoustic-duration"),
        ("haptic-gap", "acoustic-duration"),
    }

    def test_diagonal_always_decodes(self):
        for r in ALL_RENDERERS:
            with self.subTest(renderer=r.name):
                self.assertEqual(
                    symbol_error_rate(MSG, r.decode(r.encode(MSG))), 0.0)

    def test_cross_decodable_set_is_exactly_as_documented(self):
        """Pins the matrix. If a renderer change makes a new pair mutually
        decodable, this fails and the docstring above has to be re-derived
        rather than the surprise being absorbed silently."""
        found = set()
        for ri in ALL_RENDERERS:
            for rj in ALL_RENDERERS:
                if ri.name == rj.name:
                    continue
                try:
                    ser = symbol_error_rate(MSG, ri.decode(rj.encode(MSG)))
                except Exception:
                    ser = 1.0
                if ser == 0.0:
                    found.add((ri.name, rj.name))
        self.assertEqual(found, self.EXPECTED_CROSS_DECODABLE)

    def test_count_topology_shares_no_code_with_anything(self):
        """The self-delimiting renderer must be distinct in BOTH directions."""
        ct = renderer("count-topology")
        for other in ALL_RENDERERS:
            if other.name == ct.name:
                continue
            with self.subTest(other=other.name):
                self.assertGreater(
                    symbol_error_rate(MSG, ct.decode(other.encode(MSG))), 0.0)
                self.assertGreater(
                    symbol_error_rate(MSG, other.decode(ct.encode(MSG))), 0.0)

    def test_adversarial_decode_is_near_chance(self):
        other = MSG.copy()
        np.random.default_rng(1).shuffle(other)
        for r in ALL_RENDERERS:
            if r.name == "absolute-amplitude":
                continue
            with self.subTest(renderer=r.name):
                self.assertGreater(V.adversarial_decode(r, MSG, other), 0.1)


# ---------------------------------------------------------------------------
class TestOfflineAndPersistence(unittest.TestCase):
    """The 'runs forever, costs nothing' guarantee, enforced rather than
    asserted in a README. Each of these is a property a future edit could
    quietly break — an added `requests` import, a CDN stylesheet in the
    report, a hard matplotlib dependency — and each would only be noticed
    when someone tried to run this offline on a machine that no longer had
    whatever was silently required."""

    ROOT = __import__("os").path.dirname(
        __import__("os").path.dirname(__import__("os").path.abspath(__file__)))

    def test_no_module_imports_a_network_or_billing_client(self):
        import subprocess
        import sys
        r = subprocess.run(
            [sys.executable, "tools/audit_offline.py"],
            cwd=self.ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("offline-clean", r.stdout)

    def test_matplotlib_is_optional(self):
        """Every NUMBER must survive a minimal install; only figures may not."""
        import subprocess
        import sys
        blocker = (
            "import sys,os,runpy\n"
            "sys.path.insert(0, os.getcwd())\n"
            "class B:\n"
            "    def find_spec(self,n,p=None,t=None):\n"
            "        if n.split('.')[0]=='matplotlib': raise ImportError('blocked')\n"
            "        return None\n"
            "sys.meta_path.insert(0,B())\n"
            "runpy.run_path('run_all.py', run_name='__main__')\n")
        r = subprocess.run([sys.executable, "-c", blocker],
                           cwd=self.ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0,
                         "run_all.py must exit 0 without matplotlib\n"
                         + r.stdout[-3000:] + r.stderr[-3000:])
        self.assertIn("box-dimension estimate", r.stdout,
                      "the numbers must still be computed")
        self.assertIn("skipped: matplotlib not installed", r.stdout,
                      "and the absence of the figure must be stated, not hidden")

    def test_report_is_self_contained(self):
        import os
        import re
        import subprocess
        import sys
        raw = os.path.join(self.ROOT, "data", "raw_measurements.json")
        if not os.path.exists(raw):
            self.skipTest("run tools/export_raw.py first")
        r = subprocess.run(
            [sys.executable, "tools/build_report.py", "--no-record"],
            cwd=self.ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        page = open(os.path.join(self.ROOT, "report.html"), encoding="utf-8").read()
        # Strip the inlined image payloads FIRST. Base64 alphabet includes '/',
        # so a naive scan for '//' finds thousands of hits inside the very data
        # URIs that make the page self-contained — the test would fail on the
        # evidence that it passes.
        stripped = re.sub(r'data:image/[a-z+]+;base64,[A-Za-z0-9+/=]+', 'data:', page)
        urls = re.findall(r'https?://[^\s"\'<>)]+', stripped)
        urls += re.findall(r'(?:src|href)\s*=\s*["\']//[^\s"\'<>]+', stripped)
        self.assertEqual(urls, [], f"report must fetch nothing; found {urls[:5]}")
        for attr in ("<script src=", "<link rel=\"stylesheet\"", "@import"):
            self.assertNotIn(attr, page)
        self.assertIn("data:image/png;base64,", page,
                      "figures must be inlined, not referenced")


if __name__ == "__main__":
    unittest.main(verbosity=2)
