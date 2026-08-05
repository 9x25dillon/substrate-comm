# substrate-comm

> **Nature builds the forms energy can take.**

Substrate-independent symbolic communication: a unitless substitution word
rendered across four physically unrelated mediums and verified to transfer
losslessly, with a falsification protocol. Private until the release gates
in `RELEASE.md` are met — target: **2026-11-23, Fibonacci Day**.

## Run

```bash
python3 run_all.py          # full report + figures/fibonacci_stack.png
```

Individual modules are runnable too:

```bash
python3 -m substrate.symbols        # substitution engine, Pisot/coincidence, diffraction
python3 -m substrate.renderers      # four mediums + control, clean round-trip
python3 -m substrate.physics        # Fibonacci acoustic stack, Cantor spectrum figure
python3 -m substrate.bootstrap      # self-teaching L1/L2/L3 code
python3 -m substrate.hierarchy      # band-count ratio -> tau; documented negative result
python3 -m substrate.psychophysics  # demand/threshold/margin table + predictions
```

Regenerate the frozen measurements, and check the acceptance criteria:

```bash
python3 tools/export_raw.py               # -> data/raw_measurements.json
python3 -m unittest discover -s tests     # 38 assertions, incl. negative controls
```

Requires `numpy`, `matplotlib`, `sympy` (scipy not needed).
`sympy` is used only for the characteristic-polynomial irreducibility
test that gates the Pisot classification. Install with
`pip install -r requirements.txt`.

## Layout

| file | role |
|---|---|
| `substrate/symbols.py`  | symbol layer; matrix/eigenvalues; Pisot + Dekking classification; freq limits |
| `substrate/renderers.py`| 4 mediums + fragile control; encode/decode; fragility levels |
| `substrate/physics.py`  | acoustic transfer matrix; Cantor `T(ω)`; honest scaling report |
| `substrate/verify.py`   | mutual information; adversarial decode; phase + iAAFT/shuffle surrogates; 14-channel gauntlet |
| `substrate/bootstrap.py`| self-bootstrapping 3-layer code; human trial protocol |
| `substrate/hierarchy.py`| band-count hierarchy vs Perron eigenvalue; vectorised transmittance; documented negative result |
| `substrate/framework.py`| invariance-group enforcement: declared levels verified by group sampling |
| `substrate/materials.py`| real units: GaAs/AlAs THz phononic stack (Merlin 1985 system) |
| `substrate/psychophysics.py`| demand-vs-threshold contrast; 4 falsifiable human/algorithm divergences |
| `tools/export_raw.py`   | freezes every measurement to `data/raw_measurements.json` (regenerated, never transcribed) |
| `tests/test_acceptance.py`| the acceptance criteria as assertions, incl. negative controls that must fail |
| `run_all.py`            | orchestrator — one consolidated report |
| `SPEC.md`               | full specification |
| `FRAMEWORK.md`          | the invariance-group mathematical framework governing the code |

Confidence tags throughout: **L0** established · **L1** extrapolation ·
**L2** testable/unsupported · **L3** speculative. See `SPEC.md` for the
hard-constraint ledger.
