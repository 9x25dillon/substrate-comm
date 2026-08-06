"""
psychophysics.py — what the code asks a nervous system for, against what a
nervous system can deliver.

WHY THIS MODULE EXISTS
----------------------
The fragility hierarchy ABSOLUTE < RATIO < ORDINAL < COUNT was derived as an
engineering ordering: which encodings survive which channel distortions. That
ordering could have been arbitrary — a property of the particular decoders in
`renderers.py` and nothing more. This module tests whether it is arbitrary by
asking a different question of the same rungs: how much does each renderer
demand of a HUMAN receiver, relative to what human discrimination actually
supplies?

The answer is that the two orderings coincide, which is the [L1] claim stated
in `HIERARCHY_RECAPITULATION` below and the reason the module is worth having.

TWO RULES THIS MODULE FOLLOWS, BOTH OF WHICH CONSTRAIN IT
--------------------------------------------------------
1. Every demand is DERIVED FROM THE ENCODER, by reading the renderer classes'
   own constants and converting with `renderers.MS_PER_SAMPLE`. Nothing here is
   a transcribed number. Change `AcousticDuration.LONG` and the demand, the
   margin and the verdict all move; that is the point, and it is what stops
   this table drifting away from the code it describes.

2. Every human threshold is a RANGE, never a point estimate. There is no
   per-value citation behind these numbers yet, and pretending otherwise by
   quoting a single figure would be the exact error this repo's confidence
   tagging exists to prevent. The ranges are the spread across the ordinary
   textbook conditions; a real trial protocol has to pin each one to a
   citation AND to the individual subject's own measured threshold, because
   between-subject variation is comparable to the width of these ranges.
   Until that is done every margin here is [L2] — testable, unsupported.

WHAT IS NOT CLAIMED
-------------------
That any human has decoded any of this. No trial has been run. The margins say
how much headroom the encoding has over published discrimination limits; they
do not say a person will succeed, because they omit attention, memory,
learning and the sequential-decoding burden entirely — a 10x margin on a
single discrimination says nothing about holding 89 of them in order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .renderers import (
    ALL_RENDERERS,
    MS_PER_SAMPLE,
    AbsoluteLevel,
    AcousticDuration,
    CountTopology,
    HapticGap,
    OpticalBlink,
    samples_to_ms,
)

__all__ = [
    "ThresholdRange",
    "DemandRow",
    "demand_table",
    "divergence_predictions",
    "matched_filter_gain_db",
    "report",
]


# ---------------------------------------------------------------------------
# human discrimination thresholds — RANGES, with their status stated
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ThresholdRange:
    """A human discrimination limit, as an interval. Never a point estimate.

    `citation` is deliberately a description of the LITERATURE REGION rather
    than a specific paper: the module must not imply a precision of sourcing it
    does not have. Pinning each of these to a specific measurement under
    specific conditions is a required step of the trial protocol, not
    something that can be settled by picking a number here.
    """
    lo: float
    hi: float
    unit: str
    what: str
    citation: str

    def __str__(self) -> str:
        return f"{self.lo:g}-{self.hi:g} {self.unit}"


# All four are stated as the spread over ordinary laboratory conditions. Each
# is wide because the underlying quantity genuinely depends on level, duration,
# body site and practice — narrowing them is a measurement, not a decision.
DURATION_JND = ThresholdRange(
    5.0, 10.0, "% of base duration", "Weber fraction for duration",
    "duration-discrimination literature; ~5-10% over the 100 ms-1 s range, "
    "rising sharply below ~50 ms [L1 as a range, L2 for any single value]")

INTENSITY_JND = ThresholdRange(
    0.5, 1.0, "dB", "luminance/intensity difference limen",
    "brightness-discrimination literature; ~0.5-1 dB near photopic "
    "adaptation, degrading at low luminance [L1 as a range]")

TACTILE_ACUITY = ThresholdRange(
    10.0, 30.0, "ms", "vibrotactile temporal gap detection",
    "tactile temporal-order and gap-detection literature; ~10-30 ms "
    "depending on site and stimulus [L1 as a range]")

ABSOLUTE_CATEGORIES = ThresholdRange(
    5.0, 7.0, "categories", "absolute identification without a reference",
    "the classical unidimensional absolute-judgement limit (~2.5 bits); "
    "the ceiling is the reason ABSOLUTE is the bottom rung [L0 as a "
    "qualitative ceiling, L1 for the specific 5-7]")


# ---------------------------------------------------------------------------
# demand rows
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DemandRow:
    renderer: str
    level: str
    demand_text: str
    demand_value: float          # in the threshold's own units
    threshold: ThresholdRange
    margin_lo: float             # demand / threshold.hi
    margin_hi: float             # demand / threshold.lo
    note: str = ""

    @property
    def margin_text(self) -> str:
        if not np.isfinite(self.margin_lo):
            return "fails by design"
        return f"{self.margin_lo:.1f}-{self.margin_hi:.1f}x"


def _margins(demand: float, t: ThresholdRange) -> tuple[float, float]:
    return demand / t.hi, demand / t.lo


def demand_table() -> list[DemandRow]:
    """Build the demand/threshold/margin table FROM THE ENCODER CONSTANTS.

    Each `demand` below is a read of a renderer class attribute, converted to
    the threshold's units. No literal appears on the demand side.
    """
    rows: list[DemandRow] = []

    # --- RATIO: acoustic duration ------------------------------------------
    # The demand is the SEPARATION between the two durations expressed as a
    # Weber fraction of the shorter one, because that is the quantity a
    # duration JND is stated in. LONG/SHORT = 2 means a 100% difference.
    a = AcousticDuration
    ratio = a.LONG / a.SHORT
    rows.append(DemandRow(
        "acoustic-duration", "RATIO",
        f"{ratio:.0f}:1 duration ({samples_to_ms(a.SHORT):.0f} vs "
        f"{samples_to_ms(a.LONG):.0f} ms)",
        100.0 * (a.LONG - a.SHORT) / a.SHORT, DURATION_JND,
        *_margins(100.0 * (a.LONG - a.SHORT) / a.SHORT, DURATION_JND),
        "ratio code: the demand is scale-free, so tempo drift does not eat "
        "the margin"))

    # --- ORDINAL: optical brightness ---------------------------------------
    # Intensity contrast in dB, from the two encoded radiant intensities.
    o = OpticalBlink
    contrast_db = 10.0 * float(np.log10(o.BRIGHT / o.DIM))
    rows.append(DemandRow(
        "optical-blink", "ORDINAL",
        f"{contrast_db:.1f} dB ({o.DIM:g} vs {o.BRIGHT:g} rel. intensity)",
        contrast_db, INTENSITY_JND,
        *_margins(contrast_db, INTENSITY_JND),
        "ordinal code: only the ORDER of the two levels must survive, so any "
        "monotone display response keeps the margin"))

    # --- ORDINAL: haptic gap ------------------------------------------------
    # The demand is the DIFFERENCE between the two gaps: the decoder splits the
    # gap population at its midrange, so what must be resolvable is the
    # separation between the clusters, not either absolute gap.
    hp = HapticGap
    gap_delta_ms = samples_to_ms(hp.GAP1 - hp.GAP0)
    rows.append(DemandRow(
        "haptic-gap", "ORDINAL",
        f"{gap_delta_ms:.0f} ms gap delta ({samples_to_ms(hp.GAP0):.0f} vs "
        f"{samples_to_ms(hp.GAP1):.0f} ms)",
        gap_delta_ms, TACTILE_ACUITY,
        *_margins(gap_delta_ms, TACTILE_ACUITY),
        "ordinal in TIME: amplitude is irrelevant, but a nonlinear time warp "
        "can reorder the clusters — the weakness the gauntlet finds"))

    # --- COUNT: pulse-group cardinality ------------------------------------
    # The binding constraint is the INTRA-group gap: two pulses inside a group
    # must be resolved as two events. The inter-group gap is 6.3x larger and
    # is never the limiting discrimination.
    c = CountTopology
    intra_ms = samples_to_ms(c.INTRA)
    rows.append(DemandRow(
        "count-topology", "COUNT",
        f"{intra_ms:.0f} ms intra-group gap (inter {samples_to_ms(c.INTER):.0f} "
        f"ms, ratio {c.INTER / c.INTRA:.1f})",
        intra_ms, TACTILE_ACUITY,
        *_margins(intra_ms, TACTILE_ACUITY),
        "COUNT: cardinality is categorical, so the margin is on EVENT "
        "RESOLUTION only — see the geometry note below"))

    # --- ABSOLUTE: the fragile control -------------------------------------
    # There is no margin to compute. The demand is not a discrimination at all:
    # it is absolute identification against a remembered reference, and the
    # channel is free to invalidate the reference.
    ab = AbsoluteLevel
    rows.append(DemandRow(
        "absolute-amplitude", "ABSOLUTE",
        f"fixed threshold {ab.THR:g} on levels {ab.LO:g}/{ab.HI:g} (no ref.)",
        float("nan"), ABSOLUTE_CATEGORIES,
        float("nan"), float("nan"),
        "FAILS BY DESIGN: an unknown gain is an unknown affine map on the "
        "judged quantity, and absolute identification cannot invert it"))
    return rows


# ---------------------------------------------------------------------------
# the count-topology geometry note (Step 4 result, kept next to its margin)
# ---------------------------------------------------------------------------
COUNT_GEOMETRY_NOTE = """\
count-topology margin, before and after the gap revision:
    intra 35 ms  -> 35/30 = 1.2x  ..  35/10 = 3.5x   (inside tactile acuity!)
    intra 100 ms -> 100/30 = 3.3x .. 100/10 = 10.0x
The original geometry put the binding discrimination INSIDE the coarse end of
the tactile acuity range: at a 30 ms acuity a 35 ms gap is a 1.2x margin, i.e.
no margin. The revision scales BOTH gaps to hold the 6.3 ratio (which is what
the decoder's largest-gap clustering needs) while lifting intra clear of the
acuity floor. Both moves are required and neither suffices alone — the sweep
in `CountTopology`'s docstring is the measurement. Cost: transmission time
grows ~2.5x, reported by `renderers.CountTopology.transmission_seconds`."""


# ---------------------------------------------------------------------------
# matched-filter gain — stated only with its template (harness invariant 6)
# ---------------------------------------------------------------------------
def matched_filter_gain_db(pulse_samples: int = CountTopology.PULSE) -> dict:
    """SNR gain of the count decoder's detector, WITH ITS TEMPLATE NAMED.

    TEMPLATE: a rectangular box of width `pulse_samples` samples
    (= CountTopology.PULSE = 40 ms at the renderer sample rate) — the
    renderer's own pulse shape, published in advance as part of the protocol.

    Coherent integration over N matched samples multiplies signal amplitude by
    N and white-noise amplitude by sqrt(N), so the power SNR improves by
    10*log10(N). A receiver that does NOT hold the template gets none of this:
    the gain is a property of knowing what to look for, which is why quoting it
    without naming the template would be meaningless. [L0]
    """
    return {
        "template": f"rectangular box, width {pulse_samples} samples "
                    f"({pulse_samples * MS_PER_SAMPLE:.0f} ms)",
        "n_samples": int(pulse_samples),
        "gain_db": float(10.0 * np.log10(pulse_samples)),
        "gain_without_template_db": 0.0,
    }


# ---------------------------------------------------------------------------
# falsifiable divergence predictions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Prediction:
    channel: str
    renderer: str
    claim: str
    reason: str
    falsifier: str
    algorithm_ser: float = float("nan")     # filled in by measurement
    evidence: str = ""                      # ...and so is this


def divergence_predictions(measured: dict | None = None) -> list[Prediction]:
    """Four places where a human receiver and this algorithm should DIVERGE.

    All four are [L2]: testable, currently unsupported. They are the reason
    the psychophysics contrast is worth running at all — a model that only
    predicted agreement would be unfalsifiable by any human trial.

    `measured` is a gauntlet table (renderer -> channel -> SER). The algorithm
    side of each prediction is read from it, so the predictions cannot drift
    away from what the code actually scores.
    """
    def ser(r: str, c: str) -> float:
        if not measured:
            return float("nan")
        return float(measured.get(r, {}).get(c, float("nan")))

    def profile(rname: str, channel: str) -> str:
        """Measured error decomposition, so prediction 2's 'insertion-
        dominated' claim rests on the decomposition rather than on one draw."""
        from .verify import error_profile
        r = next((x for x in ALL_RENDERERS if x.name == rname), None)
        if r is None:
            return ""
        from .symbols import FIBONACCI
        p = error_profile(r, FIBONACCI.to_bits(9), channel)
        return (f"{p['n_seeds']}-seed ensemble: SER mean {p['ser_mean']:.3f} "
                f"(max {p['ser_max']:.3f}); decoded {p['decoded_len_mean']:.1f} "
                f"symbols vs {p['ref_len']} sent = {p['length_ratio']:.2f}x "
                f"length; insertion-dominated on "
                f"{p['n_insertion_dominated']}/{p['n_seeds']} seeds "
                f"-> {p['insertion_dominated']}")

    return [
        Prediction(
            "timewarp-60%", "acoustic-duration",
            "HUMAN BEATS ALGORITHM",
            "The decoder estimates ONE global unit from a single percentile "
            "over the whole message, so a slow local drift moves every "
            "duration away from a unit computed elsewhere. Human rhythm "
            "perception tracks a local tempo and re-references continuously, "
            "so a smooth 60% warp is heard as rubato and the 2:1 contrast "
            "survives it.",
            "FALSIFIED if human SER >= algorithm SER. A human who does no "
            "better has no local tempo tracking to offer, and the RATIO rung "
            "buys nothing a global estimator does not already have.",
            ser("acoustic-duration", "timewarp-60%")),
        Prediction(
            "awgn--6dB", "haptic-gap",
            "HUMAN BEATS ALGORITHM BY A LARGE MARGIN",
            "The algorithm's failure here is INSERTION-dominated: the detector "
            "fires on noise and emits more symbols than were sent (see the "
            "measured length ratio on the evidence line — a single SER value "
            "cannot show this, which is why the decomposition is reported). "
            "Perceptual grouping suppresses exactly this failure: isolated "
            "noise transients do not bind into the pulse stream, so a human "
            "should show substitutions but few insertions.",
            "FALSIFIED if human errors are ALSO insertion-dominated "
            "(human SER > 1). That would show the grouping advantage is "
            "absent when events are this far into the noise, and the "
            "divergence is an artefact of detector design rather than a "
            "perceptual property.",
            ser("haptic-gap", "awgn--6dB"),
            profile("haptic-gap", "awgn--6dB")),
        Prediction(
            "quantize-1bit", "optical-blink",
            "BOTH FAIL",
            "One bit cannot carry two distinguishable non-marker levels. The "
            "information is destroyed in the channel, not lost in the "
            "decoder, so no receiver of any kind can recover it. This is the "
            "control that keeps the other three predictions honest: a "
            "framework that predicted a human advantage EVERYWHERE would be "
            "predicting magic rather than mechanism.",
            "FALSIFIED if human SER << algorithm SER. That would mean usable "
            "information survived the quantiser and the decoder simply threw "
            "it away — a decoder defect, not an information limit.",
            ser("optical-blink", "quantize-1bit")),
        Prediction(
            "gain-0.30x", "absolute-amplitude",
            "BOTH FAIL — THE CONVERGENCE RESULT",
            "An unknown gain is an unknown scaling of the judged quantity, "
            "and absolute identification cannot invert it. The human limit is "
            "the same limit: absolute intensity identification without a "
            "reference tops out around 5-7 categories, and even that ceiling "
            "does not help when the mapping itself has moved. The bottom rung "
            "of the engineering hierarchy is ALSO the bottom rung of human "
            "sensory coding — the two orderings agree at the floor, which is "
            "the sharpest evidence that the ordering is not arbitrary.",
            "FALSIFIED if human SER is substantially below the algorithm's. "
            "A human who decodes a 0.30x-scaled absolute code is using an "
            "in-signal reference the encoding was built not to provide, and "
            "the ABSOLUTE rung has been mis-specified.",
            ser("absolute-amplitude", "gain-0.30x")),
    ]


HIERARCHY_RECAPITULATION = """\
[L1] THE FRAGILITY HIERARCHY IS NOT AN ARBITRARY ENGINEERING ORDERING — IT
RECAPITULATES HUMAN SENSORY CODING.

    ABSOLUTE  poor.  Absolute identification on one dimension saturates at
                     ~5-7 categories; intensity judgements without a
                     reference are famously unstable. Bottom rung in both
                     orderings.
    RATIO     good.  Melody is transposition-invariant and rhythm is
                     tempo-invariant: the auditory system natively codes
                     frequency and duration RATIOS, discarding the absolute
                     values that the ABSOLUTE rung depends on.
    ORDINAL   good.  Sensory transduction is monotone but not linear
                     (compressive power laws, log-like ranges), so ORDER is
                     preserved through transduction while magnitude is not.
                     An ordinal code is invariant to exactly the distortion
                     the receiver's own front end applies.
    COUNT     best.  Numerosity is a distinct, categorical channel — small
                     counts are subitised rather than measured, so the
                     quantity survives any distortion that leaves the events
                     resolvable.

WHY THIS IS ONLY L1. The evidence is a coincidence of ORDERINGS, established
independently on each side: the engineering ordering is measured here by the
channel gauntlet, and the perceptual ordering is standard sensory psychology.
That the two agree is a real and non-trivial observation, and it is the reason
to expect a human trial to reproduce the gauntlet's shape. It is NOT a
demonstration: no human has decoded any of this, the margins below omit
attention, memory and the sequential-decoding load entirely, and a coincidence
of orderings across four points is weak evidence for a shared cause. The
prediction table above is what would move it toward L0 or kill it."""


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def report(measured: dict | None = None) -> str:
    """Human-readable demand/threshold/margin table plus the predictions.

    `measured` is an optional gauntlet table; when absent it is computed here
    so the module runs standalone via `python3 -m substrate.psychophysics`.
    """
    if measured is None:
        from .symbols import FIBONACCI
        from .verify import channel_gauntlet
        measured = channel_gauntlet(ALL_RENDERERS, FIBONACCI.to_bits(9))

    # No banner here: `run_all.py` prints its own section header, and this
    # module's __main__ prints one below. Duplicating it made the consolidated
    # report show the same title twice.
    L: list[str] = []
    L.append("Demands are DERIVED from the renderer constants (nothing "
             "transcribed);")
    L.append("thresholds are RANGES, never point estimates. See module "
             "docstring for why.")
    L.append("")

    rows = demand_table()
    L.append(f"{'renderer':20}{'level':10}{'demand':50}"
             f"{'threshold':24}margin")
    L.append("-" * 118)
    for r in rows:
        L.append(f"{r.renderer:20}{r.level:10}{r.demand_text:50}"
                 f"{str(r.threshold):24}{r.margin_text}")
    L.append("-" * 118)
    L.append("")
    for r in rows:
        L.append(f"  {r.renderer}: {r.note}")
    L.append("")
    L.append("threshold provenance (all RANGES — a trial must pin each to a "
             "citation AND")
    L.append("to the subject's own measured threshold before any margin here "
             "is evidence):")
    seen = set()
    for r in rows:
        if r.threshold.what in seen:
            continue
        seen.add(r.threshold.what)
        L.append(f"  {r.threshold.what:42} {str(r.threshold):18} "
                 f"{r.threshold.citation}")

    L.append("")
    L.append(COUNT_GEOMETRY_NOTE)

    mf = matched_filter_gain_db()
    L.append("")
    L.append("matched-filter gain of the COUNT detector, with its template:")
    L.append(f"  template : {mf['template']}")
    L.append(f"  gain     : {mf['gain_db']:.2f} dB  "
             f"(without the template: {mf['gain_without_template_db']:.1f} dB)")

    L.append("")
    L.append("FALSIFIABLE DIVERGENCE PREDICTIONS [all L2 — testable, unrun]")
    L.append("=" * 78)
    for i, p in enumerate(divergence_predictions(measured), 1):
        L.append(f"{i}. {p.channel} on {p.renderer}  ->  {p.claim}")
        L.append(f"   measured algorithm SER : {p.algorithm_ser:.3f}"
                 f"   (single-seed gauntlet cell)")
        if p.evidence:
            L.append(f"   evidence : {p.evidence}")
        L.append(f"   why      : {p.reason}")
        L.append(f"   FALSIFIER: {p.falsifier}")
        L.append("")

    L.append(HIERARCHY_RECAPITULATION)
    return "\n".join(L)


if __name__ == "__main__":
    print("PSYCHOPHYSICS — physical demand vs human discrimination")
    print("=" * 78)
    print(report())
