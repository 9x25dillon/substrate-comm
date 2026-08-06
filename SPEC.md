# Substrate-Independent Symbolic Communication — Specification

A message whose content is a **unitless substitution word**, rendered into
mediums spanning all four rungs of a fragility hierarchy, verified to transfer
without loss, and falsifiable. Everything below is produced by `run_all.py`;
numbers quoted are run-time outputs, not hand assertions.

> **Scope correction, stated up front rather than buried.** An earlier
> framing of this document claimed *four physically unrelated mediums*. §5b
> measures four off-diagonal decoder/signal pairs decoding at SER `0.000`: the
> marker-framed renderers share a framing layer and monotonically related cell
> features, so they are **not** four independent codes. What is demonstrated
> is cross-medium transfer and full coverage of the four hierarchy **levels**.
> Only `count-topology`, which is self-delimiting, is a distinct code in both
> directions.

Confidence tags: **L0** established · **L1** reasonable extrapolation ·
**L2** testable, currently unsupported · **L3** speculative.

---

## Executive summary

The combinatorial engine is the **Fibonacci substitution** `L→LS, S→L`. Its
incidence matrix `[[1,1],[1,0]]` has eigenvalues `τ, −1/τ`; `τ` is Pisot and
the matrix is unimodular, so the diffraction is **pure point** (L0). The
unitless word is mapped to four mediums — acoustic tone-burst duration,
optical brightness level, haptic inter-pulse gap, and pulse-group cardinality
— plus a deliberately fragile absolute-amplitude control. Each renderer sits
at a named rung of the fragility hierarchy, and all four rungs are occupied
(ABSOLUTE < RATIO < ORDINAL < COUNT); without full coverage the hierarchy
makes no differential prediction and is untested. A transfer-matrix solution
of the Fibonacci-ordered acoustic stack exhibits the fragmented, self-similar
(Cantor) transmission spectrum (L0; Kohmoto-Kadanoff-Tang, Merlin 1985). The
verification harness confirms `I(X;X̂) = H(X)` on clean channels **at all
three test compositions**, chance-level adversarial decode, and **death of the
message under a phase-randomised surrogate whose power spectrum is preserved
to ~1e-16** — which establishes that the content is higher-order than the
spectrum *at the rendered-signal level*. At the **symbol** level the
corresponding claim does **not** hold: a composition-matched iAAFT surrogate
is not separated by the grammar statistic (§5), so what is demonstrated there
is the weaker "structure beyond letter frequency". Every claim is stated with
an explicit falsifier and a matched null.

---

## Architecture

```
   SYMBOL LAYER (unitless)              LINEAR ALGEBRA OF THE RULE
  ┌───────────────────────┐          ┌───────────────────────────┐
  │ alphabet {L,S}        │          │ M = [[1,1],[1,0]]         │
  │ σ: L→LS, S→L          │ ───────▶ │ eig = τ , −1/τ            │
  │ word W_n = σⁿ(L)      │          │ Pisot ∧ unimodular        │
  │ (no units ⇒ no loss)  │          │ ⇒ pure point (Bragg) L0   │
  └──────────┬────────────┘          └───────────────────────────┘
             │  index sequence x ∈ {0,1}^N
             ▼
  ┌───────────────────────────────────────────────────────────────┐
  │ RENDERER ARRAY  (1-D marker-framed waveforms)                  │
  │  acoustic duration   RATIO     optical level    ORDINAL        │
  │  haptic gap          ORDINAL   layer count      COUNT          │
  │  absolute amplitude  ABSOLUTE  (fragile control)               │
  └──────────┬────────────────────────────────────────────────────┘
             │  physical signal  s(t)
             ▼
  ┌──────────────────────┐   ┌──────────────────────────────────┐
  │ CHANNEL GAUNTLET     │   │ DECODER (ordinal marker framing)  │
  │ gain/offset/γ/sat/   │──▶│ per-cell feature → level-L rule   │──▶ x̂
  │ quant/noise/warp/    │   └──────────────────────────────────┘
  │ resample/clip        │
  └──────────────────────┘
             │
             ▼
  ┌───────────────────────────────────────────────────────────────┐
  │ VERIFICATION                                                   │
  │  I(X;X̂) vs H(X)  ·  adversarial decode  ·  phase surrogate     │
  │  ─ lossless iff MI==H ─ adv~chance ─ surrogate kills message ─ │
  └───────────────────────────────────────────────────────────────┘

  PHYSICAL: Fibonacci acoustic stack  ── transfer matrix ──▶ Cantor T(ω)
  BOOTSTRAP: L1 alphabet ▸ L2 syntax ▸ L3 payload (each verifies the next)
```

---

## 1. Symbol-layer specification

- **Alphabet** `A = {L, S}` (any finite set; the code is alphabet-agnostic).
- **Substitution** `σ(L)=LS, σ(S)=L`; **word** `W_n = σⁿ(seed)`, `|W_12|=377`.
- **Unitlessness (proof).** `σ` is defined by concatenation and symbol
  identity only. Neither operation references a metric, a scale, or a
  dimension; `W_n ∈ A^*` is an equivalence class under any relabelling of the
  physical carrier. A quantity that has no units cannot lose units under a
  change of units — every renderer *adds* a unit (seconds, candela, metres),
  and every decoder *removes* it, returning to `A^*`. The invariant that
  crosses all mediums is the ordered sequence of distinctions, not any
  measured value. (L0.)
- **Generation depth** `n` is free; entropy of the word is
  `H(X)=0.9595 bit/symbol` at the Fibonacci letter frequencies
  `f_L=1/τ, f_S=1/τ²` (measured `L/S → 1.618056` at depth 12 vs `τ=1.618034`).

## 2. Substitution engine (`substrate/symbols.py`)

Given any rule set it returns: the word to depth `n`; the incidence matrix and
its eigenvalues; **Pisot/coincidence classification** and the predicted
diffraction character; and the letter-frequency ratio with its limit.

Classification is done correctly, not by eigenvalues alone:
- **non-constant length** → Pisot test (Fibonacci: `τ` Pisot, unimodular,
  primitive → **pure point**, L0).
- **constant length** → **Dekking's coincidence criterion** (L0). Thue-Morse
  `0→01,1→10` has no coincidence → **singular continuous**; period-doubling
  `a→ab,b→aa` has a coincidence at level 1 → **pure point (limit-periodic)**.
  The eigenvalue-only shortcut used by naive implementations mislabels
  period-doubling (its second eigenvalue is `−1`, on the unit circle) — this
  code does not.

## 3. Renderer set (`substrate/renderers.py`)

Every rendering is a marker-framed 1-D waveform; markers are the top value
cluster, recovered by a half-of-maximum (ordinal) threshold — a monotone-
robust framing layer shared by all renderers (it survives gain, scaling,
moderate monotone maps; it fails under hard clipping, which is reported).

| renderer | medium | level | survives | fails |
|---|---|---|---|---|
| acoustic-duration | tone-burst on-time | **RATIO** | tempo (time scale), amplitude gain/offset/γ | nonlinear time-warp |
| optical-blink | LED brightness | **ORDINAL** | any monotone amplitude map, scaling | order-destroying noise/clip |
| haptic-gap | inter-pulse gap | **ORDINAL (time)** | amplitude monotone maps | nonlinear time-warp |
| count-topology | resolved pulse groups | **COUNT** | amplitude, monotone, scaling, tempo warp, 1-bit quantisation | events destroyed (awgn −6 dB) |
| absolute-amplitude | electrical level (control) | **ABSOLUTE** | clean + small noise | any gain/offset/nonlinearity |

Clean-channel SER is `0.000` for all five (`run_all.py` §2), at **all three
compositions** — 61.8/38.2, 38.2/61.8 and 50/50 (`run_all.py` §2, asserted in
`tests/test_acceptance.py::TestCompositionInvariance`). That is a fix, not a
restatement: the optical decoder previously split at `np.median(feats)`, a
composition-DEPENDENT statistic. On the swapped composition the median landed
in the bright cluster, nothing exceeded it, and the decoder emitted a
**constant string** — SER 0.618, MI 0.0000. It failed silently: a constant
decoder still scores an adversarial "pass", so the control reported success
for an instrument that had stopped measuring. Every level estimator is now
composition-invariant (RATIO: 20th-percentile unit + `round(d/u) >= 2`;
ORDINAL: midrange; COUNT: log-space gap clustering). The negative control is
retained and asserted to still fail (L0).

**`count-topology` is self-delimiting** — it emits no framing markers. The
other four sit on a shared marker layer that needs markers a factor of 4 above
cell content, and 1-bit quantisation cannot keep that dynamic range: the
markers survive and the entire payload goes to zero (measured: the
marker-framed variant scored SER 0.382 on `quantize-1bit`). A count code does
not need framing because the gap structure delimits the groups itself. This is
why it is the only renderer that survives that channel (L0).

**Gap geometry (measured sweep, `renderers.CountTopology` docstring).** The
invariant is the **RATIO** inter/intra = 6.3, not either absolute gap:

| intra | inter | ratio | timewarp-60% | awgn-0dB | mean |
|---|---|---|---|---|---|
| 35 ms | 220 ms | 6.3 | 0.517 | 0.326 | 0.140 |
| 100 ms | 220 ms | 2.2 | 0.517 | 0.202 | 0.120 |
| 100 ms | 300 ms | 3.0 | 0.382 | 0.112 | 0.082 |
| **100 ms** | **630 ms** | **6.3** | **0.000** | **0.000** | **0.000** |

Widening intra alone leaves `timewarp-60%` unchanged at 0.517; both members
must scale together. Cost: transmission time `63.8 s` for 89 symbols
(computed by `CountTopology.transmission_seconds`, ~2.5× the 220 ms-inter
baseline).

## 4. Physical instantiation (`substrate/physics.py`)

Acoustic ABCD transfer matrix per layer
`[[cos φ, iZ sin φ],[i sin φ/Z, cos φ]]`, `φ=ωτ_layer`; the stack is the
ordered product; power transmittance `T = 4 Z_in Z_out / |A Z_out + B + C Z_in
Z_out + D Z_in|²` (verified `T=1` for the identity stack). The Fibonacci-
ordered 377-layer stack yields a fragmented `T(ω)` (`figures/fibonacci_stack.png`);
the magnified sub-band reproduces the whole's structure — self-similarity, L0
(KKT). **Scaling range is reported honestly:** the box-count log-log fit is
clean (R²≈1.0), but its 3.0 "decades" are the *sampling-grid* span, not
physical scaling; the genuine self-similar depth is `≈12.3` Fibonacci
generations, below the ~2-decade defensibility floor. The specific box
dimension is therefore **L2**; only the existence of the Cantor spectrum is
L0. (Respects: *no fractal dimension without its scaling range.*)

**The finite-approximant caveat, stated because the fitted number is otherwise
misleading:** a finite stack's pass-band set is a **finite union of intervals**,
whose true box dimension is **exactly 1**. Every sub-unit slope reported here
(`0.954`, R² `0.9999`) is therefore **pre-asymptotic by construction** — it
measures how far the finite approximant has travelled toward the infinite-limit
Cantor set, not a dimension the object possesses. A **ladder of local slopes**
is printed for this reason: a genuine scaling regime is a *plateau*, and a
high R² does not distinguish one from a smooth crossover. Measured ladder:
`0.946, 0.951, 0.957, 0.953, 0.950, 0.931, 0.960, 0.923, 0.951, 1.100` — a
near-plateau at ≈0.95 with the coarsest rung already climbing toward 1, which
is the crossover the caveat predicts.

## 5. Verification harness (`substrate/verify.py`)

- **Mutual information.** `I(X;X̂)=H(X)=0.9595` for every medium on a clean
  channel ⇒ lossless (§3 of the run).
- **Adversarial decode.** Decoding a rendering of an independent, shuffled
  message gives BER `≈0.449` ⇒ the decoder finds the other message, not this
  one (no manufactured structure).
- **Error metric.** SER = (substitutions + insertions + deletions) / **length
  of the reference**. Normalising by `max(len(ref), len(hyp))` caps the score
  near 1.0, which makes a decoder that hallucinates a thousand symbols
  indistinguishable from one that simply got every symbol wrong. Those are
  different failures: `SER > 1` means the channel caused **insertions**. The
  haptic decoder at awgn −6 dB decodes `134.7` symbols against `89` sent
  (1.51× length, insertion-dominated on 20/20 seeds) — the signature
  psychophysics prediction 2 turns on. (L0, standard ASR-style definition.)
- **Surrogate control (Theiler 1992), signal level.** Phase-randomised
  surrogate: power spectrum preserved to `~1e-16`, decode BER `0.63–0.88` ⇒
  the message is destroyed although the spectrum is intact. Ensemble
  falsifier: n=100 draws per renderer, z = 7.9–11.7, null rejected at 3σ.
- **Composition-matched nulls, symbol level (§3b of the run).** A null for a
  substitution word must hold the **letter frequency** fixed. Phase-randomising
  and re-binarising at the median does not: it forces the L-fraction to
  `0.5056` against the true `0.6180`, so any downstream gap is confounded by
  the marginal. That broken surrogate is retained as a negative control and
  asserted to still fail. The two nulls used instead hold composition
  **exactly** (max deviation `0.000e+00`, ≤ 1e-9 required):
  **shuffle** (destroys all order — "is there any order?") and **iAAFT**
  (Schreiber & Schmitz 1996; preserves the spectrum too — "is there structure
  beyond the spectrum?"). Plain AAFT is not used: its single rank-remap
  distorts the spectrum badly for a maximally non-Gaussian binary marginal.
  **Achieved iAAFT spectral match is published**: mean relative error
  `8.7e-02`, max `3.2e-01` — far worse than the `1e-16` of a pure phase
  surrogate, which is the price of holding the marginal exact.
- **DOCUMENTED NEGATIVE RESULT.** The grammar statistic (Sturmian defect,
  theorem-backed) separates the payload from a **shuffle** decisively
  (z = −16.8, p ≤ 0.020) but **not** from an **iAAFT** surrogate
  (z = −1.72, p = 0.235). Matching the power spectrum *and* the composition of
  a pure point word largely reconstructs a Sturmian word — which is what pure
  point diffraction means. So *"structure beyond the power spectrum"* is **not
  demonstrated** at the symbol level for the Fibonacci word; only *"structure
  beyond letter frequency"* is. The stronger claim survives only at the
  **rendered-signal** level, where falsifier 7(a) is stated. (L0.)
- **Channel gauntlet — 14 channels.** SER per renderer per distortion (§4).
  A **gain** channel (`y = 0.30·x`) is mandatory: without it the ABSOLUTE
  control survives everything and the negative control tests nothing.
  Measured: `absolute-amplitude` = **1.000** under `gain-0.30x` (its stored
  calibration is void, so it declares decode failure rather than emitting a
  confident constant that would have scored a flattering 0.382); every other
  level = **0.000**. `count-topology` = **0.000 on 13 of 14 channels**,
  failing only `awgn −6 dB` (0.753) — the floor where events are destroyed.
- **Seed ensemble (§4).** The single-seed table is one draw. A 20-seed
  ensemble is reported for every cell so a marginal channel cannot pass as
  clean: `count-topology` at `awgn 0 dB` reads 0.000 in the table but is
  **marginal**, losing an event on some draws. Reported, not smoothed.
- **Hard-clip is reported separately**, not in the level gauntlet: it caps the
  shared framing markers and takes every renderer down at once, so it
  discriminates nothing between levels. Kept and measured (a negative result
  is not deleted for being inconvenient).

## 5b. Cross-renderer identity (`run_all.py` §4c)

Does each renderer constitute a genuinely distinct code? **Partly, and the
measurement says where not.** Four off-diagonal decoder/signal pairs recover
the message at SER `0.000`: the four marker-framed renderers share a framing
layer and their per-cell features are monotonically related (acoustic duty
39%/78% makes the cell *median* a level code, so the optical decoder reads the
duration code directly; the haptic span statistic reads a contiguous burst as
its duration).

This cuts both ways and is reported rather than engineered away. **Against:**
"four physically unrelated codes" over-describes what was tested — four of the
five share framing. **For:** the symbol layer is recovered even by a decoder
built for a different unit assignment, which is substrate-independence stated
strongly. `count-topology` is cross-decodable in **neither** direction: it is
self-delimiting and shares no framing. The top rung of the hierarchy is also
the most distinct code. (L0 — measured; pinned in
`tests/test_acceptance.py::TestCrossRenderer`.)

## 5c. Psychophysics (`substrate/psychophysics.py`)

What the encoding demands of a human receiver, against what human
discrimination supplies. **Every demand is derived from the encoder
constants** (change `AcousticDuration.LONG` and the demand, margin and verdict
all move); **every threshold is a RANGE**, never a point estimate.

| renderer | level | demand | threshold | margin |
|---|---|---|---|---|
| acoustic-duration | RATIO | 2:1 duration (140 vs 280 ms) | 5–10% duration JND | 10.0–20.0× |
| optical-blink | ORDINAL | 5.2 dB (0.5 vs 1.65 rel. intensity) | 0.5–1 dB intensity JND | 5.2–10.4× |
| haptic-gap | ORDINAL | 150 ms gap Δ (150 vs 300 ms) | 10–30 ms tactile acuity | 5.0–15.0× |
| count-topology | COUNT | 100 ms intra-group gap (inter 630, ratio 6.3) | 10–30 ms tactile acuity | 3.3–10.0× |
| absolute-amplitude | ABSOLUTE | fixed threshold, no in-signal reference | ~5–7 absolute categories | **fails by design** |

The count-topology margin is the reason the gap geometry was revised: at
`intra = 35 ms` the binding discrimination sat **inside** the coarse end of
tactile acuity (35/30 = **1.2×**, i.e. no margin). Scaling both gaps to hold
the 6.3 ratio lifts it to **3.3–10×**.

**Four falsifiable divergence predictions [all L2]**, each with its measured
algorithm-side SER and its own falsifier — `timewarp-60%` acoustic (human
should win: the decoder uses one global percentile, human rhythm tracks local
tempo); `awgn −6 dB` haptic (human should win large: the algorithm's failure
is insertion-dominated, 1.51× length, and perceptual grouping suppresses
exactly that); `quantize-1bit` optical (**both fail** — information is
genuinely destroyed, the control that keeps the other three honest);
`gain-0.30x` absolute (**both fail**, SER 1.000 — *the convergence result*).

**[L1] The fragility hierarchy recapitulates human sensory coding.**
absolute → poor (absolute identification saturates at ~5–7 categories);
ratio → transposition-invariant melody and tempo-invariant rhythm;
ordinal → monotone-but-nonlinear sensory transduction; count → numerosity as a
categorical channel. The evidence is a **coincidence of two orderings**
established independently — the engineering one measured by the gauntlet here,
the perceptual one standard sensory psychology. Non-trivial, and **not** a
demonstration: no human has decoded any of this, and the margins omit
attention, memory and the sequential-decoding load entirely.

**Matched-filter gain is stated only with its template**: a rectangular box of
width `CountTopology.PULSE` = 4 samples = 40 ms — the renderer's own pulse
shape, published in advance. Gain `10·log₁₀(4) = 6.02 dB`; **0 dB without the
template** (L0).

## 6. Self-bootstrapping layer (`substrate/bootstrap.py`)

Three nested, mutually verifiable layers:
`L1` alphabet (each symbol shown a **prime** number of times — Arecibo's
anti-artefact trick), `L2` syntax (one inflation ladder per letter, from which
the receiver infers `σ`), `L3` payload (**self-verifying**: regenerated from
the `L2`-inferred rule and checked). Run-time `self_check` confirms the rule is
recovered from `L2` and the payload regenerates (`all_layers_verified=True`).
A **human trial protocol** (N=20, naive, scrambled-arm control, chance
baseline `0.618⁸≈0.021`) is specified but **unrun (L2)**.

## 7. Falsification protocol

Central claim, null hypothesis, and three pre-registered falsifiers with
effect sizes are in `run_all.py` §7. In brief: substrate-independence is
**rejected** if a power-spectrum-matched surrogate decodes to the true message
within 3σ of the real signal (it is then a *spectral* channel), if an
adversarial rendering decodes to the original with BER < 0.1, or if a
distortion that a given encoding *level* should survive yields BER > 0.02 in
one medium but 0 in another. This session passes all three; it has **not** been
run on physical hardware — that measurement moves the L2 items toward L1.

---

## Complexity analysis

- Word generation `O(|W_n|)=O(τⁿ)`; matrix work `O(k³)` in alphabet size `k`.
- Coincidence test `O(k·qᴸ)` bounded (`qᴸ≤4096`).
- Transfer spectrum `O(N·M)` for `N` layers × `M` frequencies (377×8000 ≈ 3M
  complex 2×2 products; seconds in NumPy).
- Gauntlet `O(R·C·|s|)` for `R` renderers × `C` channels × signal length.

## Failure modes

1. **Framing collapse (hard clip / γ<0.5).** Markers merge with cell content;
   *all* renderers fail. Shared prerequisite, not a per-level property —
   measured and reported outside the level gauntlet (L0).
2. **Framing bounds the cell code from above.** Markers survive a gamma-`g`
   map only while `MARK/cell > 2^(1/g)` = 4 at γ=0.5. `optical-blink` at
   `BRIGHT = 2.0` met this with **equality** (`√8/2 = √2`), bright cells were
   read as markers, and an ORDINAL renderer failed a monotone map at SER
   0.618. Fixed to 1.65 (~10% headroom). This is a *level misdeclaration*,
   the failure `FRAMEWORK.md` §6 names (L0, measured).
3. **Time-warp on time-domain codes.** Acoustic (RATIO) degrades to 0.382 and
   haptic (ORDINAL-time) to 0.281 under `timewarp-60%`; the level code
   (optical) and the count code stay at 0.000 (L0, `run_all.py` §4).
4. **Noise floor, measured per level.** `awgn −6 dB` breaks every renderer;
   `count-topology` holds to 0.000 through `awgn 0 dB` at the canonical seed
   but is **marginal** there across seeds. Failures at this depth are
   **insertion-dominated** (haptic decodes 1.44–1.51× the sent length), not
   substitution-dominated (L0, §4 ensemble).
5. **Matched-filter gain requires the template.** The count detector's
   template is a rectangular box of width `CountTopology.PULSE` = 4 samples =
   40 ms, published in advance; gain `10·log₁₀(4) = 6.02 dB`, and **0 dB**
   without it. Separately, the message-level matched filter's template is the
   Fibonacci word, also fixed in advance (L0).
6. **Quantisation death.** If a duration/level pair falls below one quantum
   the pair is lost. At `quantize-1bit` this kills all four marker-framed
   renderers (0.382): one bit cannot separate markers from cells *and* cells
   from silence. Only the self-delimiting count code survives (0.000), because
   it needs just one threshold (L0).
7. **Composition dependence in a level estimator.** Any threshold derived from
   a class-balance-sensitive statistic (`np.median` over cells) fails on a
   composition it was not tuned for, and fails **silently** — a constant
   decoder still passes the adversarial control. Fixed at every level;
   retained as an asserted negative control (L0).

## Open questions

- Does a naive human infer `σ` from `L2` within a session, and how fast? (L2)
- Do the four divergence predictions in §5c survive a human trial? Each has a
  stated falsifier and a measured algorithm-side SER; none has been run. (L2)
- Can each threshold RANGE in §5c be pinned to a citation **and** to the
  individual subject's own measured threshold? Until then every margin in
  that table is unsupported. (L2)
- What is the gap-set dimension of a *fabricated* Fibonacci superlattice
  measured over ≥2 decades? (L2)
- Do real acoustic/optical/haptic transducers preserve `I=H` end-to-end? (L2)
- Is there a symbol-level statistic that separates the payload from an iAAFT
  surrogate? The Sturmian defect does not (§5). A statistic that did would
  upgrade "structure beyond letter frequency" to "structure beyond the power
  spectrum" at the symbol level. (L2)
- Would a probabilistic decoder (factor-graph inference over the event train,
  with the substitution grammar as a prior) recover `awgn −6 dB`, the one
  channel `count-topology` still fails? Baseline to beat: SER 0.753. Stated
  as a scoped hypothesis with a baseline, not as a plan. (L2)
- Extension to a 5th, chemically-distinct medium without loss? (L3)

## The governing mathematical framework

`FRAMEWORK.md` formalises the compiled results: fragility levels are a chain
of channel-transformation groups; a renderer's level is a **verified lower
bound on its invariance group** `Inv(R,D) = {g : D∘g∘R = id}`; substrate
independence is the commuting of the decode diagram through the orbit map
`q_G : S → S/G` for every renderer simultaneously. `substrate/framework.py`
enforces this by property-testing (25 sampled group elements per generator
per renderer; one counterexample demotes — all five renderers currently
verify, and `optical-blink` under-claims at ORDINAL with a measured sup of
COUNT). The enforcement passes have now forced **nine** real fixes, tabulated
in `FRAMEWORK.md` §5.1; the two that matter most were silent failures — a
median cluster split that made a decoder emit a constant string while the
adversarial control reported a pass, and an optical contrast that met the
marker/cell bound with equality so an ORDINAL renderer failed a monotone map. The surrogate falsifier (§7a) is now an **ensemble measurement**:
n=100 phase-randomised draws per renderer, effect sizes z = 7.9–11.7, all
rejecting the spectral null at the pre-registered 3σ. `substrate/materials.py`
grounds the stack in real units (GaAs/AlAs, quarter-wave at 1 THz, 479 nm
total, LA [001]) — same unitless word, different unit assignment, which is
the framework's central point.

## Evidence vs speculation

See `run_all.py` closing section. Nothing here detects intelligence
(Kolmogorov complexity is uncomputable; order is cheap). This is a
committed-template communication protocol — a matched filter with the template
(the Fibonacci word) fixed in advance — not a universal design detector.

### Hard-constraint ledger
- No five-fold/icosahedral symmetry on a periodic lattice (Fibonacci is 1-D
  aperiodic). ✔
- Diamond never described as piezoelectric (diamond not used; solid-state
  stack is generic acoustic). ✔
- Every fractal-dimension mention carries its scaling range in decades, the
  2-decade floor, the local-slope ladder, **and** the finite-approximant
  caveat (true dimension of a finite union of intervals is exactly 1). ✔
- Matched-filter gain always paired with its template, named inline
  (rectangular box, 4 samples / 40 ms). ✔
- Every effect size carries a **matched null**, matched in length **and**
  letter composition (max deviation `0.000e+00`). ✔
- Negative controls present **and failing**: the median decoder still emits a
  constant (asserted); the median-rebinarised surrogate still breaks
  composition (asserted); stretch-and-correlate still has no discriminating
  power (asserted); the ABSOLUTE control still fails totally under gain
  (asserted). ✔
- A **gain** channel is present, without which the ABSOLUTE control would pass
  trivially. ✔
- Renderers span all four rungs: ABSOLUTE, RATIO, ORDINAL, COUNT. ✔
- COUNT uses counts per **delimited group**, never per fixed window (a fixed
  window would reintroduce an absolute time reference and fail tempo warp). ✔
- Surrogate control present for the one "signal as evidence" claim. ✔
- THz-in-water avoided: solid-state phononic stack, no hydrated THz. ✔
- L0–L3 tags throughout. ✔

### Claims that did NOT survive this session
Recorded here, not in a footnote:
1. *"Structure beyond the power spectrum"* is **not** demonstrated at the
   symbol level (§5, iAAFT result). The demonstrated claim is the weaker
   *"structure beyond letter frequency"*.
2. *"Four physically unrelated codes"* over-describes what was tested (§5b).
   Four of the five renderers share a framing layer and are partly mutually
   decodable. Only `count-topology` is distinct in both directions.
3. `count-topology` at `awgn 0 dB` is **marginal**, not clean — the
   single-seed table reads 0.000, the 20-seed ensemble does not (§4).

### Reproducing every number here
```bash
pip install -r requirements.txt
python3 run_all.py                       # the full report; exits 0
python3 -m substrate.hierarchy           # band ratio -> tau, negative result
python3 -m substrate.psychophysics       # demand/threshold/margin table
python3 tools/export_raw.py              # data/raw_measurements.json
python3 -m unittest discover -s tests    # the acceptance criteria, asserted
```
