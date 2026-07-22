# Release plan

**Tagline:** *Nature builds the forms energy can take.*

**Status:** private. **Target public release: 2026-11-23 — Fibonacci Day**
(11/23 = 1, 1, 2, 3 — the repo's own sequence). The date is not numerology-
first: the gate arithmetic below lands ready-state in early October 2026, and
Fibonacci Day is the first memorable date after ready + soak. If the gates
slip past it, the release slips — gates rule, the date is the ceremony.

## Release gates (what makes this credible in public, per its own ethos)

The repo's central honest caveat is its own L2 line: *"zero-loss transfer on
REAL acoustic/optical/spatial/haptic hardware (simulated here only)."* A
public release that still says that invites the correct criticism. So the
gates are:

| gate | work | est. sessions |
|---|---|---|
| G1 | LICENSE chosen + file (operator decision — MIT/Apache/AGPL) | 0.5 |
| G2 | Plain-language README intro (the "nobody will understand this" fix): the tagline, one paragraph, one figure | 0.5 |
| G3 | **Hardware demo 1 — acoustic loopback** (speaker → room → laptop mic): one medium moves L2 → L1 | 1–2 |
| G4 | **Hardware demo 2 — optical** (screen blink → webcam): a second, physically unrelated medium — substrate independence demonstrated **in matter**, not simulation | 1–2 |
| G5 | Freeze SPEC numbers from the real-hardware runs; tag v1.0 | 0.5 |
| opt | Human-trial *pilot* (N≈5, not the full N=20 protocol) — nice-to-have, not blocking | 1 + scheduling |

Total blocking work: **4–5.5 sessions.**

## The calculation

- Cadence: this is a side project; the operator's primary project occupies
  the ~2 sessions/week cadence through its own launch window (Aug–Sep 2026).
  Realistic substrate cadence: **~1 session/week starting ~2026-09-01.**
- Work / cadence: 4–5.5 sessions ÷ 1/week → **ready ≈ 2026-10-01 … 10-10.**
- Soak: 2+ weeks with the hardware numbers frozen, in case a real-channel
  failure mode surfaces late (the framework predicts where: framing under
  room reverb for G3, rolling-shutter warp for G4 — both have named groups).
- First memorable date ≥ ready + soak: **2026-11-23, Fibonacci Day.**

## Falsifier for the plan itself

If either hardware demo produces BER bounded away from 0 at its declared
level and the fix requires *weakening a declared invariance group* (rather
than repairing a decoder), the public claim must be downgraded before
release — the README then says what was measured, not what was simulated.
That outcome delays the date and improves the repo.
