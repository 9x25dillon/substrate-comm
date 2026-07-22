# The Invariance-Group Framework

A mathematical framework unifying the compiled results of `SPEC.md`. It turns
the informal "fragility hierarchy" into a chain of transformation groups, and
turns "substrate independence" into a factorisation theorem about orbit maps.
The code in `substrate/framework.py` *enforces* this framework by
property-testing every renderer against the group it declares.

Confidence: the framework itself is definitional (mathematics, not physics);
where it touches physical claims the L-tags of SPEC.md continue to apply.

---

## 1. Objects

**Symbol space.** Let `A` be a finite alphabet and `A*` the free monoid over
it. A substitution is a monoid endomorphism `σ : A* → A*` determined by its
values on letters. The message space is

    M = { σⁿ(a) : a ∈ A, n ∈ ℕ } ⊂ A*.

`A*` carries no metric, scale, or dimension: it is the initial object of the
picture, and everything physical is downstream of it.

**Signal space.** Let `S = ℝ^T` be finite real sampled profiles (T free).
Every physical rendering lives here after transduction.

**Renderers and decoders.** A renderer is a map `R : A* → S`; a decoder is a
map `D : S → A*`. A rendering channel is correct when `D ∘ R = id` on `M`.

## 2. Channel groups

Physical channels act on signals. Collect the actions into subgroups of the
group `Homeo⁺` of orientation-preserving re-parametrisations acting on
amplitude and on time independently:

    amplitude:  G_amp^scale ⊂ G_amp^affine ⊂ G_amp^mono
                (positive scaling)  (a·s+b, a>0)  (strictly increasing f)

    time:       G_t^scale ⊂ G_t^mono
                (uniform resampling)  (monotone warps)

A *channel group* is a product `G = G_amp × G_t` of one member from each
chain. The two chains are ordered by inclusion, so channel groups form a
lattice; "more durable" literally means "invariant under a larger group."

## 3. Levels as invariance groups

Define the encoding **level** of a rendering channel `(R, D)` as the largest
channel group `G` for which

    D ∘ g ∘ R = id   on M,   for all g ∈ G.          (level = Inv(R, D))

The fragility hierarchy of the grounding is then the subgroup chain:

| level    | invariance group `Inv(R,D)` contains              |
|----------|---------------------------------------------------|
| ABSOLUTE | `{id}` only                                       |
| RATIO    | `G_amp^scale × G_t^scale`                         |
| ORDINAL  | `G_amp^mono × G_t^scale`                          |
| COUNT    | `G_amp^mono × G_t^mono` (mild: component-preserving) |

The design rule "push the encoding down the hierarchy" becomes: *maximise the
invariance group subject to the bandwidth of the orbit map* (larger groups
have fewer invariants, hence fewer distinguishable messages per cell — counts
are more durable than values precisely because the quotient is coarser).

## 4. The substrate-independence theorem (definitional form)

Let `q_G : S → S/G` be the orbit map onto the quotient of signal space by a
channel group `G`. A channel `(R, D)` is at level `G` iff `D` factors through
the quotient:

    D = D̄ ∘ q_G     for some D̄ : S/G → A*,

and correctness means `D̄ ∘ q_G ∘ R = id` on `M`. Then for two renderers
`R₁, R₂` into *different* mediums with groups `G₁, G₂`:

    D̄₁ ∘ q_{G₁} ∘ g₁ ∘ R₁ = id = D̄₂ ∘ q_{G₂} ∘ g₂ ∘ R₂   ∀ gᵢ ∈ Gᵢ.

The message is the common value of two different orbit-invariants of two
physically unrelated signal families. **Substrate independence = the diagram
commutes for every renderer in the set.** This is exactly what the harness
measures: MI(X;X̂) = H(X) says the composite is the identity (information-
theoretically); the gauntlet samples `g` from each group; the surrogate and
adversarial tests reject the two ways the diagram could commute spuriously
(content in the spectrum; decoder inventing structure).

Nothing here is metaphysics: the "theorem" is a definition-chase. Its value is
that it makes every claim *testable by group sampling*, which `framework.py`
does.

## 5. What the framework adds operationally

1. **Property tests, not anecdotes.** A renderer's declared level is checked
   by sampling N random elements of its declared group (and of each subgroup
   below it) and requiring BER = 0 for every sample. A single counterexample
   demotes the renderer. Conversely a renderer is *not* required to fail
   above its level — levels are lower bounds (sup of verified groups).
2. **Statistical falsification.** The surrogate control becomes an ensemble:
   100 phase-randomised draws, report `BER_surr` mean ± σ and the effect size
   `(mean(BER_surr) − BER_real)/σ`. The pre-registered rejection threshold is
   3σ (SPEC §7 falsifier (a)), now measured rather than asserted.
3. **Physical grounding with units.** The dimensionless stack of `physics.py`
   is instantiated with real GaAs/AlAs material constants (`materials.py`) so
   the Cantor spectrum sits at a fabricable scale (THz phonons in a solid —
   the hydrated-matter THz constraint is avoided by construction: no water).
   The unitless word `M` is unchanged; only the renderer's unit assignment
   differs — which is the framework's point.

## 6. Framework-level failure modes

- **Group misdeclaration.** A renderer claiming ORDINAL that fails one
  monotone sample is ABSOLUTE-or-RATIO in fact; the property test finds this.
- **Framing prerequisites.** Marker framing is itself a channel assumption
  (the marker/cell order statistic must survive). Formally: the *effective*
  invariance group is `Inv(framing) ∩ Inv(cell code)`. Hard clipping leaves
  every declared group through the framing factor — reported, not hidden.
- **Quotient collapse.** If two messages fall in one `G`-orbit (e.g. two
  count-codes with equal counts), no decoder at that level can separate them:
  injectivity of `q_G ∘ R` on `M` is a design obligation checked at encode
  time.
