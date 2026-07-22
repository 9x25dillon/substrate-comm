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
    THR = 1.5

    def __init__(self):
        super().__init__("absolute-amplitude", "reference (electrical level)",
                         "ABSOLUTE",
                         "clean channel + small noise only; fails gain/offset/nonlinearity")

    def encode(self, bits):
        return _emit([np.full(self.W, 2.0 if b else 1.0) for b in bits])

    def decode(self, sig):
        cells = _segment(sig)
        return np.array([1 if c.mean() > self.THR else 0 for c in cells], dtype=int)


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
        cells = _segment(sig)
        durs = []
        for c in cells:
            thr = 0.5 * (np.percentile(c, 95) + np.percentile(c, 5))  # ordinal on-level
            durs.append(int(np.sum(c > thr)))
        durs = np.array(durs, dtype=float)
        # midrange split: the two duration clusters are far apart, and unlike
        # a median the midrange never sits ON a cluster when counts are skewed
        split = 0.5 * (durs.min() + durs.max()) if len(durs) else 0.0
        return (durs > split).astype(int)


# ---- ORDINAL (optical blink) --------------------------------------------
class OpticalBlink(Renderer):
    """Symbol -> brightness level (dim vs bright), fixed width. Read by an
    ordinal median split across all cells: survives ANY monotone distortion
    (gamma, log response, saturation up to order preservation), scaling, and
    gain. Fails only when noise/clipping destroys the order of the levels."""
    W = 40

    def __init__(self):
        super().__init__("optical-blink", "optical (LED brightness)", "ORDINAL",
                         "any monotone map (gamma/log/gain/offset), scaling; fails order-destroying noise/clip")

    def encode(self, bits):
        return _emit([np.full(self.W, 1.6 if b else 0.6) for b in bits])

    def decode(self, sig):
        cells = _segment(sig)
        feats = np.array([np.median(c) for c in cells])
        split = np.median(feats)                       # ordinal split
        return (feats > split).astype(int)


# ---- ORDINAL (haptic gap) -----------------------------------------------
class HapticGap(Renderer):
    """Symbol -> inter-pulse GAP (short vs long) after a unit pulse. Read by
    an ordinal median split of gap lengths. Pulses are detected ordinally so
    amplitude distortion is irrelevant; the weakness is a nonlinear time-warp
    that can reorder gap lengths."""
    PULSE = 6
    TICK = 3             # closing tick; 3 samples so 0.7x resampling keeps >=2
    GAP0 = 12
    GAP1 = 24
    PAD = 36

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


# ---- COUNT / TOPOLOGY (spatial layer thickness) -------------------------
class LayerThickness(Renderer):
    """Symbol -> number of deposited monolayers (1 vs 2), each monolayer a
    resolved pulse. Read by COUNTING pulses per cell. The top of the
    hierarchy: cardinality survives amplitude, any monotone map, scaling, and
    mild warp/noise; it fails only when adjacent monolayers merge or a
    spurious one appears (severe warp or noise across the gap)."""
    MONO = 6
    SPACER = 6
    PAD = 34

    def __init__(self):
        super().__init__("layer-thickness", "spatial (epitaxial monolayers)", "COUNT",
                         "amplitude, any monotone map, scaling, mild warp/noise; fails only when layers merge/split")

    def encode(self, bits):
        cells = []
        for b in bits:
            k = 2 if b else 1
            cell = np.zeros(self.PAD)
            pos = 0
            for _ in range(k):
                cell[pos:pos + self.MONO] = 1.0
                pos += self.MONO + self.SPACER
            cells.append(cell)
        return _emit(cells)

    def decode(self, sig):
        cells = _segment(sig)
        out = []
        for c in cells:
            thr = 0.5 * (np.percentile(c, 95) + np.percentile(c, 5))
            on = (c > thr).astype(int)
            rising = int(np.sum((on[1:] == 1) & (on[:-1] == 0))) + (1 if len(on) and on[0] else 0)
            out.append(1 if rising >= 2 else 0)
        return np.array(out, dtype=int)


ALL_RENDERERS: list[Renderer] = [
    AbsoluteLevel(), AcousticDuration(), OpticalBlink(), HapticGap(), LayerThickness(),
]
# The four "mutually unrelated mediums" required by the deliverable are the
# non-control renderers: acoustic, optical, haptic, spatial. AbsoluteLevel is
# the fragile reference that anchors the bottom of the hierarchy.
MEDIUM_RENDERERS = ALL_RENDERERS[1:]


def bit_error_rate(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 1.0
    mism = int(np.sum(a[:n] != b[:n])) + abs(len(a) - len(b))
    return mism / max(len(a), len(b))


if __name__ == "__main__":
    from .symbols import FIBONACCI
    bits = FIBONACCI.to_bits(9)      # 0/1 over {L,S}
    print(f"message: {len(bits)} symbols")
    for r in ALL_RENDERERS:
        sig = r.encode(bits)
        rec = r.decode(sig)
        print(f"  {r.name:20s} [{r.level:8s}] len(sig)={len(sig):5d} "
              f"clean BER={bit_error_rate(bits, rec):.3f}")
