# substrate-comm

> **Nature builds the forms energy can take.**

Substrate-independent symbolic communication: a unitless substitution word
rendered across four physically unrelated mediums and verified to transfer
losslessly, with a falsification protocol. Private until the release gates
in `RELEASE.md` are met — target: **2026-11-23, Fibonacci Day**.

## Run

```bash
./run                       # measure, rebuild report.html, open it
```

That is the whole thing. **No server, no account, no network, no cost** — and
nothing here can acquire one: there is no API key, no license check, no
telemetry and no metering anywhere in the package. Verify that yourself rather
than taking it on trust:

```bash
./run check                 # AST-walks every import; exits 1 if anything could phone home
```

| command | does |
|---|---|
| `./run` | measure → `report.html` → open |
| `./run report` | rebuild the page from existing measurements |
| `./run history` | run-to-run table of the headline numbers |
| `./run text` | the full console report |
| `./run test` | the acceptance suite |
| `./run check` | prove it is offline-clean |

`report.html` is **one self-contained file** — figures inlined as data URIs,
styles inline, zero external requests. Open it by double-clicking, keep it,
mail it, read it on a phone with aeroplane mode on. It will render identically
in ten years on a machine with no Python installed.

Each build also appends one line to `data/history.jsonl`, so the headline
numbers **accumulate** instead of being overwritten — `./run history` shows a
number moving between runs instead of silently replacing its predecessor.

```bash
python3 run_all.py          # the same report, straight to stdout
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

Requires `numpy` and `sympy` (scipy not needed). `sympy` is used only for the
characteristic-polynomial irreducibility test that gates the Pisot
classification. **`matplotlib` is optional** — it draws the two spectrum
figures and nothing else; with it blocked, `run_all.py` still exits 0 and every
number is still computed (the figure fields just read `(skipped)`). Install
with `pip install -r requirements.txt`.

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
| `tools/build_report.py` | one self-contained offline `report.html`; appends to `data/history.jsonl` |
| `tools/audit_offline.py`| AST-walks every import; proves nothing can reach the network or bill you |
| `run`                   | POSIX-sh launcher — the whole harness in one command |
| `tests/test_acceptance.py`| the acceptance criteria as assertions, incl. negative controls that must fail |
| `run_all.py`            | orchestrator — one consolidated report |
| `SPEC.md`               | full specification |
| `FRAMEWORK.md`          | the invariance-group mathematical framework governing the code |

Confidence tags throughout: **L0** established · **L1** extrapolation ·
**L2** testable/unsupported · **L3** speculative. See `SPEC.md` for the
hard-constraint ledger.
