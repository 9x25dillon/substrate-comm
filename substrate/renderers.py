"""
renderers.py — map the unitless symbol sequence into physically unrelated
mediums, and decode it back.

The fragility hierarchy (most fragile -> most durable), from the grounding:
    ABSOLUTE  < RATIO < ORDINAL < COUNT/TOPOLOGY
Each renderer encodes the *same* symbol sequence but reads it at a chosen
level of that hierarchy. The decoder for level L survives exactly the
distortions that preserve level-L structure. The channel gauntlet
(verify.py) then measures this ordering empirically.

Common frame: every rendering is a 1-D real sampled profile made of CELLS
(one per symbol) separated by MARKER spikes. Markers are the largest values
in the signal, so they are recovered by an *ordinal* top-percentile test —
itself an application of the design rule (push detection down the hierarchy).
Marker recovery is therefore monotone-invariant; it fails only when the top
order statistics are destroyed (hard clipping), which is a reported failure
mode rather than a hidden assumption.

Only two-symbol alphabets are rendered here (sufficient for Fibonacci and
Thue-Morse); the scheme generalises to k symbols by using k levels/counts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MARK = 8.0            # marker amplitude: well above any cell content in [0,2]
MARK_W = 6            # marker width in samples

# The renderer array is written in SAMPLES; this constant is the single place
# that assigns them a physical duration. It exists so `psychophysics.py` can
# derive each renderer's physical demand FROM THE ENCODER CONSTANTS rather than
# from transcribed numbers — change a cell width here and the demand table,
# the margins and the transmission-time cost all move with it.
# 100 Hz (10 ms/sample) is the slowest rate that still resolves the narrowest
# encoded feature (the 3-sample haptic closing tick = 30 ms) above the coarse
# end of tactile temporal acuity, so no renderer encodes a distinction the
# skin provably cannot resolve. [L1 — the rate is a design choice, not a
# measurement; the margins it implies are what a trial would falsify]
SAMPLE_RATE_HZ = 100.0
MS_PER_SAMPLE = 1000.0 / SAMPLE_RATE_HZ


def samples_to_ms(n: float) -> float:
    """Sample count -> milliseconds at the declared renderer sample rate."""
    return float(n) * MS_PER_SAMPLE


# ---- marker framing (shared) --------------------------------------------
# Markers are the framing layer every renderer sits on. They are emitted a
# clean factor of 4 above any cell content, so a half-of-maximum threshold
# isolates them. This framing survives gain, scaling, offset (< cell gap) and
# monotone maps down to about gamma = 0.5; it fails under hard clipping or
# extreme compression, which merges the marker and cell populations. That is
# a shared prerequisite for ALL renderers and is reported as such — the
# fragility results below concern the VALUE encoding, given intact framing.
def _emit(cells: list[np.ndarray]) -> np.ndarray:
    marker = np.full(MARK_W, MARK)
    out = [marker]
    for c in cells:
        out.append(c)
        out.append(marker)
    return np.concatenate(out)


def _segment(sig: np.ndarray) -> list[np.ndarray]:
    """Recover cell slices between marker runs (markers = samples above half
    the signal maximum; cells are a factor ~4 below the marker level).

    The marker mask is dilated by one sample on each side: resampling/warping
    interpolates a ramp sample between a marker (8.0) and cell content, which
    can fall just below threshold and would otherwise bleed a large spurious
    value into a cell edge — corrupting duration/gap/count features. Dilation
    absorbs the ramp into the marker. (Found by the framework's group-sampling
    property test, not by the single-draw gauntlet.)"""
    thr = 0.5 * float(np.max(sig))
    is_mark = sig >= thr
    is_mark = is_mark | np.roll(is_mark, 1) | np.roll(is_mark, -1)
    cells, i, n = [], 0, len(sig)
    # walk: skip a marker run, collect the cell until the next marker run
    while i < n and is_mark[i]:
        i += 1
    while i < n:
        j = i
        while j < n and not is_mark[j]:
            j += 1
        if j > i:
            cells.append(sig[i:j])
        # skip the marker run
        while j < n and is_mark[j]:
            j += 1
        i = j
    return cells


@dataclass
class Renderer:
    name: str
    medium: str
    level: str            # ABSOLUTE | RATIO | ORDINAL | COUNT
    survives: str         # human summary of the distortions it tolerates

    def encode(self, bits: np.ndarray) -> np.ndarray: ...
    def decode(self, sig: np.ndarray) -> np.ndarray: ...


# ---- ABSOLUTE (fragile control) -----------------------------------------
class AbsoluteLevel(Renderer):
    """Symbol -> absolute amplitude (1.0 vs 2.0), read against a FIXED
    threshold. The bottom of the hierarchy: destroyed by any gain, offset,
    or nonlinear response."""
    W = 40
    LO = 1.0             # stored calibration: the two absolute levels...
    HI = 2.0
    THR = 1.5            # ...and the fixed threshold between them

    def __init__(self):
        super().__init__("absolute-amplitude", "reference (electrical level)",
                         "ABSOLUTE",
                         "clean channel + small noise only; fails gain/offset/nonlinearity")

    def encode(self, bits):
        return _emit([np.full(self.W, self.HI if b else self.LO) for b in bits])

    def decode(self, sig):
        """Read each cell against a FIXED external reference, and declare
        decode failure when that reference no longer applies.

        The calibration check is the honest part of an absolute code. If every
        received cell falls on the same side of the stored threshold, the two
        symbols are no longer separated by it: the receiver's reference has
        been invalidated and there is no decision left to make. Emitting a
        confident constant string instead would report SER 0.382 on the
        Fibonacci word — better than chance — and dress up a total calibration
        loss as partial success. Returning nothing scores SER 1.000, which is
        what actually happened.

        This is the property that makes ABSOLUTE the bottom rung: it is the
        only level whose decoder carries state that the channel can invalidate.
        Every level above reconstructs its own reference from the signal
        (RATIO from a percentile unit, ORDINAL from the midrange, COUNT from
        the gap population), so no amplitude or tempo map can void them.
        """
        cells = _segment(sig)
        if not cells:
            return np.zeros(0, dtype=int)
        means = np.array([c.mean() for c in cells])
        if np.all(means > self.THR) or np.all(means <= self.THR):
            return np.zeros(0, dtype=int)      # calibration void -> SER 1.000
        return (means > self.THR).astype(int)


# ---- RATIO (acoustic duration) ------------------------------------------
class AcousticDuration(Renderer):
    """Symbol -> tone-ON duration (short vs long, ratio tau), padded to a
    fixed cell. Read by normalising each duration to the median and
    thresholding at 1: survives global time scaling (tempo) and amplitude
    gain; fails a nonlinear time-warp (which changes duration ratios)."""
    SHORT = 14
    LONG = 28            # 2x separation: +-3-sample jitter can't cross
    PAD = 36             # cell width >= LONG + slack

    def __init__(self):
        super().__init__("acoustic-duration", "acoustic (tone bursts)", "RATIO",
                         "tempo (time scaling), amplitude gain; fails nonlinear time-warp")

    def encode(self, bits):
        cells = []
        for b in bits:
            d = self.LONG if b else self.SHORT
            cell = np.zeros(self.PAD)
            cell[:d] = 1.0
            cells.append(cell)
        return _emit(cells)

    def decode(self, sig):
        """RATIO decode: estimate the SHORT-symbol unit from a low percentile
        and read each duration as a multiple of it.

        Why not a median threshold: `np.median(durations)` is a
        composition-DEPENDENT statistic. On a majority-LONG sequence the median
        lands on the long cluster, the threshold collapses to (or past) a level,
        and the decoder emits a CONSTANT string — MI = 0. That is not a decode
        failure that announces itself: a constant decoder still scores
        "adversarial pass", because it returns the wrong message for every
        input. It is a FALSE PASS caused by the instrument dying, which is why
        the class-balance dependence has to go rather than be tuned around.

        The 20th percentile sits inside the short cluster for any composition
        in which the short symbol holds at least ~20% of the mass, and the
        decision `round(d/u) >= 2` is a RATIO test, so it is invariant to
        global time scaling (tempo) — which is the level this renderer claims.

        PRECONDITION: both symbols occur. On a degenerate all-LONG input the
        20th percentile lands in the long cluster, u is wrong by 2x, and every
        symbol reads SHORT. Sturmian words always contain both letters (a
        Sturmian word has p(1) = 2), so the precondition holds by construction
        for every message this system is built to carry; it is stated rather
        than silently assumed. [L0]
        """
        cells = _segment(sig)
        durs = []
        for c in cells:
            thr = 0.5 * (np.percentile(c, 95) + np.percentile(c, 5))  # ordinal on-level
            durs.append(int(np.sum(c > thr)))
        durs = np.array(durs, dtype=float)
        if len(durs) == 0:
            return np.zeros(0, dtype=int)
        u = float(np.percentile(durs, 20))          # SHORT-symbol unit level
        if u <= 0:
            u = float(durs.max()) if durs.max() > 0 else 1.0
        return (np.round(durs / u) >= 2).astype(int)


# ---- ORDINAL (optical blink) --------------------------------------------
class OpticalBlink(Renderer):
    """Symbol -> brightness level (dim vs bright), fixed width. Read by an
    ordinal two-cluster split across all cells: survives ANY monotone
    distortion (gamma, log response, saturation up to order preservation),
    scaling, and gain. Fails only when noise/clipping destroys level order."""
    W = 40
    # Relative radiant intensities of the two symbols. The encoded contrast is
    # 10*log10(BRIGHT/DIM) = 5.19 dB — psychophysics.py recomputes it from
    # these two numbers rather than quoting it.
    #
    # BRIGHT is bounded above by the SHARED FRAMING layer, not by anything
    # optical: markers survive a gamma-g map only while MARK^g > 2*cell^g, i.e.
    # while MARK/cell > 2^(1/g) = 4 at the gauntlet's gamma-0.5. At BRIGHT=2.0
    # that bound is met with EQUALITY (8/2 = 4, sqrt(8)/2 = sqrt(2) exactly),
    # the bright cells are read as markers, segmentation collapses and the
    # renderer scored SER 0.618 on gamma-0.5 — an ORDINAL renderer failing a
    # monotone map, which would have falsified its declared level. 1.65 keeps
    # ~10% headroom on that bound. Measured, not reasoned about after the fact.
    DIM = 0.50
    BRIGHT = 1.65

    def __init__(self):
        super().__init__("optical-blink", "optical (LED brightness)", "ORDINAL",
                         "any monotone map (gamma/log/gain/offset), scaling; fails order-destroying noise/clip")

    def encode(self, bits):
        return _emit([np.full(self.W, self.BRIGHT if b else self.DIM)
                      for b in bits])

    def decode(self, sig):
        """ORDINAL decode by a composition-INVARIANT two-cluster split.

        This decoder previously split at `np.median(feats)` — the class-balance
        bug, and it was live here. On the Fibonacci word (61.8% dim) the median
        happens to land in the dim cluster and the decode is clean; on the
        SWAPPED composition (38.2% dim) it lands in the BRIGHT cluster, no
        feature exceeds it, and the decoder emits a CONSTANT string —
        SER 0.618, MI 0.0000, measured before the fix.

        That failure does not announce itself. A constant decoder still scores
        "adversarial pass", because it also fails to return the original
        message from a rendering of a different one. The adversarial control
        reported True for a decoder that had stopped decoding at all: a false
        pass caused by the instrument dying. Hence a level estimator that
        cannot depend on class balance, rather than a threshold tuned to one.

        The midrange (min+max)/2 depends only on the two extreme order
        statistics, so it is invariant to how mass is split between them. It is
        also the right estimator for the declared LEVEL: any strictly monotone
        map sends the two clusters to two values and leaves the midrange
        strictly between them, so the split survives gamma, log and saturation
        exactly as an ORDINAL code must. Precondition, as for the RATIO
        decoder: both symbols occur (guaranteed for Sturmian words).
        """
        cells = _segment(sig)
        if not cells:
            return np.zeros(0, dtype=int)
        feats = np.array([np.median(c) for c in cells])
        split = 0.5 * (feats.min() + feats.max())      # composition-invariant
        return (feats > split).astype(int)


# ---- ORDINAL (haptic gap) -----------------------------------------------
class HapticGap(Renderer):
    """Symbol -> inter-pulse GAP (short vs long) after a unit pulse. Read by
    an ordinal median split of gap lengths. Pulses are detected ordinally so
    amplitude distortion is irrelevant; the weakness is a nonlinear time-warp
    that can reorder gap lengths."""
    PULSE = 6
    TICK = 3             # closing tick; 3 samples so 0.7x resampling keeps >=2
    # Gaps are a 2:1 pair chosen so their DIFFERENCE (15 samples = 150 ms at
    # SAMPLE_RATE_HZ) is the quantity a receiver must resolve. The difference,
    # not the absolute gap, is the perceptual demand: the decoder splits the
    # gap population at its midrange, so what must be discriminable is the
    # separation between the two clusters. psychophysics.py reads these
    # constants directly.
    GAP0 = 15
    GAP1 = 30
    PAD = 42             # >= PULSE + GAP1 + TICK = 39, with slack

    def __init__(self):
        super().__init__("haptic-gap", "haptic (vibration pulses)", "ORDINAL",
                         "amplitude monotone maps, gain; weak to nonlinear time-warp")

    def encode(self, bits):
        cells = []
        for b in bits:
            g = self.GAP1 if b else self.GAP0
            cell = np.zeros(self.PAD)
            cell[:self.PULSE] = 1.0                    # the pulse
            # gap is the zeros immediately after; a trailing tick closes it
            end = min(self.PULSE + g, self.PAD - self.TICK)
            cell[end:end + self.TICK] = 1.0
            cells.append(cell)
        return _emit(cells)

    def decode(self, sig):
        cells = _segment(sig)
        gaps = []
        for c in cells:
            thr = 0.5 * (np.percentile(c, 95) + np.percentile(c, 5))
            on = c > thr
            # gap = run of OFF between the first pulse and the closing tick
            idx = np.where(on)[0]
            if len(idx) >= 2:
                gaps.append(idx[-1] - idx[0])
            else:
                gaps.append(0)
        gaps = np.array(gaps, dtype=float)
        split = 0.5 * (gaps.min() + gaps.max()) if len(gaps) else 0.0
        return (gaps > split).astype(int)


# ---- COUNT / TOPOLOGY (pulse groups) ------------------------------------
class CountTopology(Renderer):
    """Symbol -> CARDINALITY of a delimited pulse group (1 vs 2 pulses).

    The top of the hierarchy. The carried quantity is a count, so it survives
    amplitude maps, monotone response, tempo scaling and warp; it fails only
    when the channel destroys or invents events.

    Delimited groups, not a fixed window. Counting pulses inside a fixed time
    window would re-introduce an ABSOLUTE time reference — a 60% tempo warp
    slides events across the window edge and the count changes even though the
    topology did not. Counting per group delimited by the largest gaps is
    invariant to any monotone reparameterisation of time, which is the whole
    point of sitting at COUNT rather than at RATIO.

    GAP GEOMETRY — measured tradeoff sweep (SER, this renderer). DO NOT
    "optimise" the inter-group gap back down; the failures come straight back:

        intra    inter   ratio   timewarp-60%   awgn-0dB    mean
        35 ms    220 ms    6.3          0.517      0.326    0.140
       100 ms    220 ms    2.2          0.517      0.202    0.120
       100 ms    300 ms    3.0          0.382      0.112    0.082
       100 ms    630 ms    6.3          0.000      0.000    0.000

    Read the first and last rows together: 35/220 and 100/630 have the SAME
    ratio 6.3 and the same behaviour is NOT observed, because the 35 ms intra
    gap is itself too narrow to survive. Read the middle rows: widening intra
    alone (35->100 at fixed 220 inter) leaves timewarp-60% at 0.517 unchanged.
    THE INVARIANT IS THE RATIO, and both members have to be scaled to hold it
    while keeping intra above the channel's event-resolution floor — the
    decoder separates intra from inter by largest-gap clustering, so what
    matters is the separability of the two gap populations, not either
    absolute value.

    Cost of the fix: transmission time grows ~2.5x (computed in
    `transmission_seconds`). That is the price of the top hierarchy rung and it
    is reported rather than absorbed.

    SELF-DELIMITING — this renderer emits NO framing markers. Every other
    renderer sits on the shared marker layer, which needs the markers a clean
    factor of 4 above cell content. That dynamic range is exactly what 1-bit
    quantisation cannot keep: quantised to two levels the markers survive and
    everything beneath them — the entire payload — goes to zero (measured: the
    marker-framed variant of this renderer scored SER 0.382 on quantize-1bit,
    decoding every group as a single pulse). A count code does not need the
    framing layer, because the gap structure delimits the groups by itself.
    Dropping the markers is therefore not a convenience: it is why this
    renderer survives a channel that destroys the levels every other renderer
    is read against, and it is the sharpest statement of what the top rung of
    the hierarchy actually buys.
    """
    # geometry in samples; the ms values are these times MS_PER_SAMPLE
    PULSE = 4            # 40 ms event
    INTRA = 10           # 100 ms within-group gap
    INTER = 63           # 630 ms between-group gap  -> ratio 6.3

    def __init__(self):
        super().__init__("count-topology",
                         "haptic/spatial (resolved pulse groups)", "COUNT",
                         "amplitude, any monotone map, scaling, tempo warp; fails only when events are destroyed/invented")

    # ---- geometry helpers (psychophysics.py derives its demand from these) --
    @property
    def gap_ratio(self) -> float:
        """Inter/intra gap ratio — the quantity the decoder actually needs."""
        return self.INTER / self.INTRA

    def transmission_seconds(self, bits: np.ndarray) -> float:
        """Wall-clock length of this rendering, from the encoder, in seconds."""
        return len(self.encode(bits)) / SAMPLE_RATE_HZ

    def encode(self, bits):
        """A bare pulse train: k pulses per symbol at INTRA spacing, groups
        separated by INTER. No markers, no padding — the only structure in the
        signal is where the events are, which is the whole claim."""
        out = []
        for i, b in enumerate(bits):
            k = 2 if b else 1
            for j in range(k):
                out.append(np.ones(self.PULSE))
                if j < k - 1:
                    out.append(np.zeros(self.INTRA))
            if i < len(bits) - 1:
                out.append(np.zeros(self.INTER))
        return np.concatenate(out) if out else np.zeros(0)

    # Detection constants. K_MAD is a constant-false-alarm threshold in robust
    # sigmas; FLOOR_FRAC is a relative floor that keeps the threshold sane when
    # the signal is noiseless (where the MAD estimate is exactly zero).
    K_MAD = 3.5
    FLOOR_FRAC = 0.15

    def _events(self, sig: np.ndarray) -> np.ndarray:
        """Event onset positions: matched box filter, then a CFAR threshold.

        TEMPLATE, NAMED INLINE (harness invariant 6): a rectangular box of
        width PULSE = 4 samples = 40 ms — the renderer's own pulse shape, fixed
        in advance and published as part of the protocol, not fitted to the
        received signal. Its coherent gain on a matched event is PULSE while
        white noise averages down by sqrt(PULSE), so the SNR improvement is
        10*log10(PULSE) = 6.02 dB. That gain exists ONLY because the pulse
        width is known in advance; a receiver without the template gets none of
        it. (`psychophysics.matched_filter_gain_db` recomputes this from PULSE
        rather than quoting it.)

        Why the threshold is median + K*MAD and not the midrange: the midrange
        depends on the extreme order statistics, and under noise the maximum is
        an outlier — the threshold rises with the loudest noise spike and real
        events fall beneath it. Measured, midrange scored SER 0.989 at
        awgn 0 dB. The median/MAD pair is computed from the silent majority of
        the trace (duty cycle here is ~8%), so it estimates the NOISE floor and
        is unmoved by outliers. It stays composition-invariant for the same
        reason the other decoders' estimators do: it never references how the
        mass is split between the two symbols.

        No minimum-run filter. It was tried and it is actively harmful: at
        0 dB the noise chops real pulses into short runs, so requiring >= 2
        consecutive samples above threshold deletes true events and drove the
        20-seed mean SER from 0.150 to 0.799. Only the spacing debounce
        (>= PULSE apart) is applied, which cannot delete an event, only merge
        a double-trigger.
        """
        if len(sig) < self.PULSE:
            return np.zeros(0, dtype=int)
        box = np.ones(self.PULSE) / self.PULSE
        f = np.convolve(sig, box, mode="same")
        med = float(np.median(f))
        mad = 1.4826 * float(np.median(np.abs(f - med)))   # robust sigma
        thr = max(med + self.K_MAD * mad,
                  med + self.FLOOR_FRAC * (float(f.max()) - med))
        on = f > thr
        rise = np.where(on[1:] & ~on[:-1])[0] + 1
        if len(on) and on[0]:
            rise = np.concatenate(([0], rise))
        if len(rise) == 0:
            return rise
        keep = [int(rise[0])]
        for x in rise[1:]:
            if x - keep[-1] >= self.PULSE:
                keep.append(int(x))
        return np.array(keep, dtype=int)

    def decode(self, sig):
        """Group the event train by LARGEST-GAP CLUSTERING, then count.

        The intra/inter split point is derived from the signal's own gap
        population rather than from a stored constant, so it rides tempo
        changes: under a global time scale every gap scales together and the
        split scales with them. That is what keeps this decoder at COUNT
        instead of quietly reintroducing an absolute time reference.

        The 6.3 design ratio is what makes the split unambiguous — it is the
        separation between the two gap clusters, and the sweep in the class
        docstring is the measurement of how much separation is required.
        """
        ev = self._events(sig)
        if len(ev) == 0:
            return np.zeros(0, dtype=int)
        gaps = np.diff(ev).astype(float)
        if len(gaps) == 0:
            return np.zeros(1, dtype=int)      # one event -> one 1-pulse group

        # Largest-gap clustering IN LOG SPACE. The log is not cosmetic: the
        # design invariant is a RATIO (inter/intra = 6.3), and a ratio is a
        # DISTANCE only after taking logs. Clustering on raw gaps measures the
        # wrong thing and fails in both directions, both measured:
        #
        #   * one missed event merges two gaps into an outlier ~2x the inter
        #     gap. On raw gaps the widest jump is then that outlier, not the
        #     intra/inter boundary; the split lands above every real gap, the
        #     whole train collapses into one group and 89 symbols decode as 2
        #     (SER 0.989 at awgn 0 dB, on 10/25 seeds).
        #   * under timewarp-60% the gaps spread into two broad continua. A
        #     global two-class criterion (Otsu on log gaps) then prefers to
        #     split the wide inter population internally: SER 0.416 on 25/25
        #     seeds.
        #
        # In log space both go away. The outlier sits log(2) = 0.69 above the
        # inter cluster while the intra/inter boundary is log(6.3) = 1.84, so
        # the true boundary is still the widest jump; and a global time warp is
        # an ADDITIVE shift in log space, which moves both clusters together
        # and leaves the gap between them intact. Measured after the change:
        # timewarp-60% clean on 25/25 seeds, awgn 0 dB mean SER 0.122 -> 0.031.
        s = np.sort(np.log(np.maximum(gaps, 1e-9)))
        jumps = np.diff(s)
        # Degenerate case: if the whole gap population spans less than a factor
        # of 2 there is no second cluster to find, so every gap is an inter gap
        # and every group holds a single pulse.
        if len(jumps) == 0 or (s[-1] - s[0]) < np.log(2.0):
            split = 0.0
        else:
            cut = int(np.argmax(jumps))
            split = float(np.exp(0.5 * (s[cut] + s[cut + 1])))

        counts, cur = [], 1
        for g in gaps:
            if g > split:
                counts.append(cur)
                cur = 1
            else:
                cur += 1
        counts.append(cur)
        return np.array([1 if c >= 2 else 0 for c in counts], dtype=int)


ALL_RENDERERS: list[Renderer] = [
    AbsoluteLevel(), AcousticDuration(), OpticalBlink(), HapticGap(), CountTopology(),
]
# The four "mutually unrelated mediums" required by the deliverable are the
# non-control renderers: acoustic, optical, haptic, spatial. AbsoluteLevel is
# the fragile reference that anchors the bottom of the hierarchy.
MEDIUM_RENDERERS = ALL_RENDERERS[1:]


def symbol_error_rate(ref: np.ndarray, hyp: np.ndarray) -> float:
    """(substitutions + insertions + deletions) / len(REFERENCE).

    Normalised by the reference length, not by max(len(ref), len(hyp)). The
    distinction matters: dividing by max(...) caps the score near 1.0, so a
    decoder that hallucinates a thousand symbols from an 89-symbol message
    scores ~1.0 — indistinguishable from a decoder that simply got every
    symbol wrong. Those are different failures and the gauntlet has to tell
    them apart, because an insertion-dominated failure (SER > 1) is the
    signature of a channel that INVENTED events rather than corrupting them.
    That signature is what falsifier 2 in `psychophysics.py` turns on, so the
    metric has to be able to express it. [L0 — this is the standard
    ASR-style SER definition, not a new statistic]
    """
    n = min(len(ref), len(hyp))
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else float("inf")
    errs = int(np.sum(ref[:n] != hyp[:n])) + abs(len(ref) - len(hyp))
    return errs / len(ref)


# Retained name: the harness, the framework property tests and the SPEC all
# refer to this quantity, and for a two-symbol alphabet with equal lengths it
# is numerically the bit error rate.
bit_error_rate = symbol_error_rate


if __name__ == "__main__":
    from .symbols import FIBONACCI
    bits = FIBONACCI.to_bits(9)      # 0/1 over {L,S}
    print(f"message: {len(bits)} symbols")
    for r in ALL_RENDERERS:
        sig = r.encode(bits)
        rec = r.decode(sig)
        print(f"  {r.name:20s} [{r.level:8s}] len(sig)={len(sig):5d} "
              f"clean BER={bit_error_rate(bits, rec):.3f}")
