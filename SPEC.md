# Substrate-Independent Symbolic Communication — Specification

A message whose content is a **unitless substitution word**, rendered across
four physically unrelated mediums, verified to transfer without loss, and
falsifiable. Everything below is produced by `run_all.py`; numbers quoted are
run-time outputs, not hand assertions.

Confidence tags: **L0** established · **L1** reasonable extrapolation ·
**L2** testable, currently unsupported · **L3** speculative.

---

## Executive summary

The combinatorial engine is the **Fibonacci substitution** `L→LS, S→L`. Its
incidence matrix `[[1,1],[1,0]]` has eigenvalues `τ, −1/τ`; `τ` is Pisot and
the matrix is unimodular, so the diffraction is **pure point** (L0). The
unitless word is mapped to four unrelated mediums — acoustic tone-burst
duration, optical brightness level, spatial monolayer count, haptic
inter-pulse gap — plus a deliberately fragile absolute-amplitude control.
Each renderer sits at a named rung of the fragility hierarchy
(ABSOLUTE < RATIO < ORDINAL < COUNT). A transfer-matrix solution of the
Fibonacci-ordered acoustic stack exhibits the fragmented, self-similar
(Cantor) transmission spectrum (L0; Kohmoto-Kadanoff-Tang, Merlin 1985). The
verification harness confirms `I(X;X̂) = H(X)` on clean channels, chance-level
adversarial decode, and **death of the message under a phase-randomised
surrogate whose power spectrum is preserved to ~1e-16** — the decisive result
that the content is higher-order than the spectrum. The claim is stated with
explicit falsifiers and an effect size.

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
| layer-thickness | epitaxial monolayer count | **COUNT** | amplitude, monotone, scaling, mild warp | layers merging/splitting |
| absolute-amplitude | electrical level (control) | **ABSOLUTE** | clean + small noise | any gain/offset/nonlinearity |

Clean-channel BER is `0.000` for all five (`run_all.py` §2).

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

## 5. Verification harness (`substrate/verify.py`)

- **Mutual information.** `I(X;X̂)=H(X)=0.9595` for every medium on a clean
  channel ⇒ lossless (§3 of the run).
- **Adversarial decode.** Decoding a rendering of an independent, shuffled
  message gives BER `≈0.449` ⇒ the decoder finds the other message, not this
  one (no manufactured structure).
- **Surrogate control (Theiler 1992).** Phase-randomised surrogate: power
  spectrum preserved to `~1e-16`, decode BER `0.63–0.88` ⇒ **the message is
  destroyed although the spectrum is intact** — it is higher-order than the
  power spectrum, so it is not a spectral artefact. (Respects: *no
  sonification/visualisation as evidence without a surrogate control.*)
- **Channel gauntlet.** BER per renderer per distortion (§4 of the run). The
  empirical hierarchy: ABSOLUTE alone fails every amplitude map (gain/offset/γ
  → 0.62); RATIO/ORDINAL/COUNT survive them (0.00). Time-domain codes
  (acoustic, haptic) break under nonlinear time-warp; the level code (optical)
  does not. Hard-clip caps the markers and takes everyone down (framing
  failure, reported as shared).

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
   *all* renderers fail. Shared prerequisite, not a per-level property.
2. **Time-warp on time-domain codes.** Acoustic (RATIO) and haptic (ORDINAL-
   time) degrade; level/count codes do not.
3. **Noise floor.** 12 dB pushes BER up (0.1–0.6); ordinal-level is most
   robust. A matched filter would recover more **only with the template**
   (the Fibonacci word), gain `10·log₁₀(N)` — zero without it.
4. **Quantisation death.** If a duration/level pair falls below one quantum,
   the pair is lost; keep the pair separation > 1 quantum.

## Open questions

- Does a naive human infer `σ` from `L2` within a session, and how fast? (L2)
- What is the gap-set dimension of a *fabricated* Fibonacci superlattice
  measured over ≥2 decades? (L2)
- Do real acoustic/optical/haptic transducers preserve `I=H` end-to-end? (L2)
- Extension to a 5th, chemically-distinct medium without loss? (L3)

## The governing mathematical framework

`FRAMEWORK.md` formalises the compiled results: fragility levels are a chain
of channel-transformation groups; a renderer's level is a **verified lower
bound on its invariance group** `Inv(R,D) = {g : D∘g∘R = id}`; substrate
independence is the commuting of the decode diagram through the orbit map
`q_G : S → S/G` for every renderer simultaneously. `substrate/framework.py`
enforces this by property-testing (25 sampled group elements per generator
per renderer; one counterexample demotes). The framework's first enforcement
pass found and forced four real fixes: marker-mask dilation against
resampling ramps, midrange (not median) cluster splits, a downsample-proof
haptic tick, and an explicit component-preserving bound on the COUNT warp
group. The surrogate falsifier (§7a) is now an **ensemble measurement**:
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
- Every fractal-dimension mention carries its scaling range and the 2-decade
  floor. ✔
- Matched-filter gain always paired with its template. ✔
- Surrogate control present for the one "signal as evidence" claim. ✔
- THz-in-water avoided: solid-state phononic stack, no hydrated THz. ✔
- L0–L3 tags throughout. ✔
