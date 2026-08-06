#!/usr/bin/env python3
"""
build_report.py — turn the frozen measurements into a standalone HTML page.

    python3 tools/build_report.py            # -> report.html

WHY THIS EXISTS
---------------
`run_all.py` prints 534 lines and exits. That is fine for a harness and useless
as something to *keep*: to look at last week's numbers you had to re-run the
whole thing, and to look at them on a phone you had to not.

This writes `report.html`: ONE file, no server, no build step, no account, no
network. Open it with a double click or `file://`; it renders the same in five
years on a machine with no Python at all. Every figure is inlined as a data:
URI and every style is inline, so there is nothing to fetch and nothing that
can go dead — no CDN, no font host, no analytics, no telemetry.

It also appends one line per run to `data/history.jsonl`, so the headline
numbers accumulate instead of being overwritten. That is the difference between
a script that reports and a thing that remembers: `--history` prints the
accumulated table, and a number that moves between runs becomes visible
instead of silently replacing its predecessor.

COST: none, and there is nothing here that could acquire one. The whole
package imports numpy, sympy and (optionally) matplotlib — all FOSS, all
offline. There is no API key, no license check, no call-home, and no code path
in this repository that opens a socket.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw_measurements.json")
HISTORY = os.path.join(ROOT, "data", "history.jsonl")
OUT = os.path.join(ROOT, "report.html")

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#6a6a70;--line:#e2e0da;--card:#fff;
--ok:#1a7f4b;--okbg:#e6f4ec;--warn:#8a5a00;--warnbg:#fdf3e0;--bad:#a32b1c;
--badbg:#fbeae7;--accent:#1f3b57;--code:#f4f2ed;}
@media (prefers-color-scheme:dark){:root{--bg:#14151a;--fg:#e9e9ec;--mut:#9a9aa4;
--line:#2a2c34;--card:#1b1d23;--ok:#5fd39b;--okbg:#12291f;--warn:#e0b062;
--warnbg:#2c2415;--bad:#f08b7c;--badbg:#2e1a17;--accent:#8fb6d9;--code:#1f2129;}}
:root[data-theme=dark]{--bg:#14151a;--fg:#e9e9ec;--mut:#9a9aa4;--line:#2a2c34;
--card:#1b1d23;--ok:#5fd39b;--okbg:#12291f;--warn:#e0b062;--warnbg:#2c2415;
--bad:#f08b7c;--badbg:#2e1a17;--accent:#8fb6d9;--code:#1f2129;}
:root[data-theme=light]{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#6a6a70;--line:#e2e0da;
--card:#fff;--ok:#1a7f4b;--okbg:#e6f4ec;--warn:#8a5a00;--warnbg:#fdf3e0;
--bad:#a32b1c;--badbg:#fbeae7;--accent:#1f3b57;--code:#f4f2ed;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:19px;margin:38px 0 10px;padding-bottom:6px;
border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:22px 0 8px;color:var(--mut);
text-transform:uppercase;letter-spacing:.06em}
p{margin:8px 0}
.sub{color:var(--mut);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 16px;margin:12px 0}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;font-size:13px;width:100%;min-width:520px}
th,td{padding:6px 9px;text-align:left;border-bottom:1px solid var(--line);
white-space:nowrap}
th{font-weight:600;color:var(--mut);font-size:11px;text-transform:uppercase;
letter-spacing:.05em}
td.n{font-variant-numeric:tabular-nums;text-align:right}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
font-size:12.5px}
.pill{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;
font-weight:600}
.ok{background:var(--okbg);color:var(--ok)}
.warn{background:var(--warnbg);color:var(--warn)}
.bad{background:var(--badbg);color:var(--bad)}
.tag{font-size:10.5px;font-weight:700;padding:1px 5px;border-radius:4px;
background:var(--code);color:var(--mut);margin-left:6px}
.note{border-left:3px solid var(--accent);padding:8px 0 8px 12px;margin:12px 0;
color:var(--mut);font-size:13.5px}
.neg{border-left-color:var(--bad)}
img{max-width:100%;height:auto;border-radius:8px;border:1px solid var(--line)}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
.kv div{background:var(--card);border:1px solid var(--line);border-radius:8px;
padding:10px 12px}
.kv b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.kv span{font-size:11px;color:var(--mut);text-transform:uppercase;
letter-spacing:.05em}
.toggle{position:fixed;top:14px;right:14px;background:var(--card);
border:1px solid var(--line);color:var(--fg);border-radius:8px;padding:6px 10px;
cursor:pointer;font-size:12px}
"""


def esc(s) -> str:
    return html.escape(str(s))


def ser_cell(v: float) -> str:
    """Colour a SER by what it MEANS, not by a smooth gradient.

    0 is a pass; anything above it is a failure; above 1.0 is a qualitatively
    different failure (the decoder invented symbols). Three buckets, because a
    continuous colour ramp would imply 0.38 and 0.75 differ in degree when the
    thing worth seeing is that both are simply broken.
    """
    if v <= 1e-12:
        return f'<td class="n"><span class="pill ok">{v:.3f}</span></td>'
    if v > 1.0:
        return (f'<td class="n"><span class="pill bad">{v:.3f}</span>'
                f'<span class="sub"> ins</span></td>')
    return f'<td class="n"><span class="pill warn">{v:.3f}</span></td>'


def table(headers, rows, first_plain=True) -> str:
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = []
    for r in rows:
        tds = []
        for i, c in enumerate(r):
            tds.append(c if isinstance(c, str) and c.startswith("<td")
                       else f"<td{'' if i == 0 and first_plain else ' class=n'}>"
                            f"{esc(c)}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<div class="scroll"><table><thead><tr>{h}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def img_tag(path: str) -> str:
    full = os.path.join(ROOT, path) if not os.path.isabs(path) else path
    if not os.path.exists(full):
        return f'<p class="sub">figure not generated: {esc(path)}</p>'
    with open(full, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    return f'<img alt="{esc(os.path.basename(path))}" src="data:image/png;base64,{b64}">'


def build(d: dict) -> str:
    P = []
    prov = d["provenance"]
    msg = d["message"]
    g = d["gauntlet"]
    chans = list(next(iter(g.values())).keys())
    renderers = list(g.keys())

    P.append(f"""<button class="toggle" onclick="(function(){{
var r=document.documentElement;var c=r.getAttribute('data-theme');
var m=window.matchMedia('(prefers-color-scheme:dark)').matches;
r.setAttribute('data-theme',(c?c==='dark':m)?'light':'dark');}})()">theme</button>""")
    P.append('<div class="wrap">')
    P.append("<h1>substrate-comm — measurement report</h1>")
    P.append(f'<p class="sub">generated {esc(prov["generated_utc"])} · '
             f'git {esc(prov["git_rev"][:12])} · python {esc(prov["python"])} '
             f'· numpy {esc(prov["numpy"])}</p>')
    P.append('<div class="note">Every number on this page was produced by '
             'running the package. Nothing is transcribed. This file is '
             'self-contained: no server, no network, no account — it renders '
             'offline, forever.</div>')

    # ---- headline ----------------------------------------------------------
    ct = d["psychophysics"]["count_topology_geometry"]
    ct_fail = sum(1 for v in g["count-topology"].values() if v > 1e-12)
    P.append('<div class="kv">')
    for label, val in (
        ("symbols", msg["n_symbols"]),
        ("H(X) bits/sym", f'{msg["entropy_bits_per_symbol"]:.4f}'),
        ("L-fraction", f'{msg["L_fraction"]:.4f}'),
        ("count clean", f'{len(chans) - ct_fail}/{len(chans)}'),
        ("gap ratio", f'{ct["gap_ratio"]:.1f}'),
        ("transmission", f'{ct["transmission_seconds"]:.1f}s'),
    ):
        P.append(f"<div><b>{esc(val)}</b><span>{esc(label)}</span></div>")
    P.append("</div>")

    # ---- gauntlet ----------------------------------------------------------
    P.append("<h2>Channel gauntlet — SER per renderer per distortion</h2>")
    rows = []
    for r in renderers:
        rows.append([r] + [ser_cell(g[r][c]) for c in chans])
    P.append(table(["renderer"] + chans, rows))
    P.append('<p class="sub">SER is normalised by the REFERENCE length, so '
             '<span class="pill bad">&gt;1</span> marks an insertion-dominated '
             'failure — the decoder emitted more symbols than were sent. A '
             'max-normalised rate saturates near 1.0 and cannot show this.</p>')

    ens = d.get("gauntlet_seed_ensemble", {})
    marginal = [(r, c, s) for r, row in ens.items() for c, s in row.items()
                if s["n_nonzero"] and g[r][c] <= 1e-12]
    if marginal:
        P.append('<div class="note neg"><b>Marginal cells.</b> These read '
                 '0.000 in the table above but are not clean across seeds — '
                 'the single-seed value was luck, and is reported as such '
                 'rather than banked.' +
                 "".join(f'<br><code>{esc(r)} / {esc(c)}</code>: mean '
                         f'{s["mean"]:.3f}, nonzero on {s["n_nonzero"]}/{s["n"]} '
                         f'draws' for r, c, s in marginal) + "</div>")

    # ---- composition invariance -------------------------------------------
    P.append("<h2>Composition invariance <span class=tag>L0</span></h2>")
    ci = d["composition_invariance"]
    P.append(table(["renderer", "61.8/38.2", "38.2/61.8", "50/50"],
                   [[r, ser_cell(v["fibonacci_61.8_38.2"]),
                     ser_cell(v["swapped_38.2_61.8"]),
                     ser_cell(v["thue_morse_50_50"])] for r, v in ci.items()]))
    P.append('<div class="note neg">The decoder that failed here failed '
             '<b>silently</b>: a median split lands in the wrong cluster on a '
             'composition it was not tuned for, the decoder emits a CONSTANT '
             'string (MI = 0), and the adversarial control still reports a '
             'pass — because a constant decoder also fails to return the '
             'original message from a rendering of a different one. A control '
             'reporting success for a dead instrument is the failure mode this '
             'whole column exists to catch.</div>')

    # ---- cross-renderer ----------------------------------------------------
    P.append("<h2>Cross-renderer identity — are these distinct codes?</h2>")
    xr = d["cross_renderer_identity"]
    rows = []
    for ri in renderers:
        rows.append([ri] + [ser_cell(xr[ri][rj]) for rj in renderers])
    P.append(table(["decoder \\ signal"] + renderers, rows))
    pairs = [(a, b) for a in renderers for b in renderers
             if a != b and xr[a][b] == 0.0]
    P.append(f'<div class="note neg"><b>{len(pairs)} off-diagonal pairs decode '
             f'at SER 0.000.</b> The marker-framed renderers share a framing '
             f'layer and monotonically related cell features, so they are '
             f'<i>not</i> independent codes — "four unrelated mediums" '
             f'over-describes what was tested. Only <code>count-topology</code>, '
             f'which is self-delimiting, is distinct in both directions.</div>')

    # ---- surrogates --------------------------------------------------------
    P.append("<h2>Composition-matched nulls</h2>")
    cm = d["surrogate_composition_match"]
    rows = []
    for k in ("iaaft", "shuffle", "median_rebinarised_BROKEN"):
        v = cm[k]
        ok = ("<span class='pill ok'>matched</span>" if v["composition_matched"]
              else "<span class='pill bad'>BROKEN</span>")
        rows.append([k, f'{v["L_fraction_mean"]:.6f}',
                     f'{v["max_abs_dev_from_original"]:.3e}', f"<td>{ok}</td>"])
    P.append(table(["null", "L-fraction", "max |dev|", "status"], rows))
    P.append(f'<p class="sub">original L-fraction '
             f'<code>{cm["original_L_fraction"]:.6f}</code>. The third row is a '
             f'NEGATIVE CONTROL and must fail — re-binarising at the median '
             f'forces the marginal to 0.5 whatever it was, confounding any '
             f'downstream effect with letter frequency.</p>')

    ss = d["surrogate_symbol_level"]
    rows = []
    for k in ("shuffle", "iaaft"):
        v = ss[k]
        verdict = ("<span class='pill ok'>discriminates</span>"
                   if v["p_empirical"] <= 0.05
                   else "<span class='pill bad'>no power</span>")
        rows.append([k, f'{v["null_mean"]:.3f} ± {v["null_sd"]:.3f}',
                     f'{v["z"]:.2f}', f'{v["p_empirical"]:.3f}',
                     f"<td>{verdict}</td>"])
    P.append(table(["null", "defect mean ± sd", "z", "p", "verdict"], rows))
    P.append(f'<div class="note neg"><b>Documented negative result.</b> The '
             f'grammar statistic separates the payload from a shuffle '
             f'decisively but <b>not</b> from an iAAFT surrogate. Matching the '
             f'power spectrum <i>and</i> the composition of a pure point word '
             f'largely reconstructs a Sturmian word — which is what pure point '
             f'diffraction means. So "structure beyond the power spectrum" is '
             f'NOT demonstrated at the symbol level; only "structure beyond '
             f'letter frequency" is. iAAFT spectral match achieved: mean '
             f'{ss["iaaft_power_spectrum_rel_err_mean"]:.3e}.</div>')

    # ---- psychophysics -----------------------------------------------------
    P.append("<h2>Psychophysics — demand vs human discrimination</h2>")
    rows = [[r["renderer"], r["level"], r["demand_text"],
             f'{r["threshold_lo"]:g}–{r["threshold_hi"]:g} {r["threshold_unit"]}',
             r["margin_text"]] for r in d["psychophysics"]["rows"]]
    P.append(table(["renderer", "level", "demand (derived from encoder)",
                    "threshold (RANGE)", "margin"], rows))
    P.append('<p class="sub">Demands are computed from the renderer constants, '
             'not transcribed. Thresholds are RANGES with no per-value '
             'citation: a trial must pin each to a citation <i>and</i> to the '
             "subject's own measured threshold before any margin here is "
             'evidence. <span class="tag">L2</span></p>')

    P.append("<h3>Falsifiable divergence predictions</h3>")
    for i, p in enumerate(d["psychophysics"]["predictions"], 1):
        P.append(f'<div class="card"><b>{i}. {esc(p["channel"])} on '
                 f'{esc(p["renderer"])} → {esc(p["claim"])}</b>'
                 f'<span class="tag">{esc(p["confidence"])}</span>'
                 f'<p class="sub">measured algorithm SER '
                 f'<code>{p["algorithm_ser"]:.3f}</code>'
                 + (f' · {esc(p["evidence"])}' if p.get("evidence") else "")
                 + f'</p><p>{esc(p["reason"])}</p>'
                 f'<p class="sub"><b>FALSIFIER:</b> {esc(p["falsifier"])}</p></div>')

    # ---- engine ------------------------------------------------------------
    P.append("<h2>Substitution engine — diffraction classification</h2>")
    rows = []
    for name, e in d["engine"].items():
        rows.append([name, str(e["matrix"]), f'{e["perron"]:.6f}',
                     str(e["irreducible"]), str(e["unimodular"]),
                     e["diffraction_character"]])
    P.append(table(["system", "matrix", "perron λ", "irreducible",
                    "unimodular", "diffraction"], rows))
    P.append('<div class="note">The naive <code>|λ₂| &lt; 1</code> test fails '
             'in <b>both</b> directions: Thue-Morse passes it yet is singular '
             'continuous (Kakutani), and period-doubling has λ₂ on the unit '
             'circle yet is pure point (Dekking coincidence). Classification '
             'here uses charpoly irreducibility + coincidence, never '
             'eigenvalue magnitude alone. <span class="tag">L0</span></div>')

    # ---- band hierarchy ----------------------------------------------------
    P.append("<h2>Band-count hierarchy → Perron eigenvalue</h2>")
    P.append(table(["n_omega", "mean(all)", "mean(last 3)"],
                   [[f'{c["n_omega"]}', f'{c["mean_all"]:.4f}',
                     f'{c["mean_last3"]:.4f}']
                    for c in d["eigenvalue_convergence"]]))
    P.append('<p class="sub">τ = 1.6180. The last-3 mean rises monotonically '
             'and <b>brackets</b> τ between the 2^16 and 2^18 grids — coarse '
             'grids under-count narrow bands. <span class="tag">L1</span></p>')

    # ---- boxcount ----------------------------------------------------------
    bc = d["boxcount"]
    P.append("<h2>Gap-set box counting</h2>")
    P.append(f'<p>dimension estimate <code>{bc["box_dimension_estimate"]:.4f}</code> '
             f'(R² {bc["boxcount_fit_r2"]:.4f}) · sampling span '
             f'<code>{bc["boxcount_sampling_decades"]:.2f}</code> decades · '
             f'physical self-similar generations '
             f'<code>{bc["physical_scaling_generations"]:.1f}</code></p>')
    P.append('<p class="sub">local slopes: <code>'
             + ", ".join(f"{s:.3f}" for s in bc["local_slopes"]) + "</code></p>")
    P.append(f'<div class="note neg"><b>Finite-approximant caveat.</b> '
             f'{esc(bc["caveat"])} A genuine scaling regime is a <i>plateau</i> '
             f'in the local slopes; a high R² cannot distinguish one from a '
             f'smooth crossover, which is why the ladder is printed.</div>')
    for fig in (d["boxcount"].get("figure"), d["materials"].get("figure")):
        if fig and not str(fig).startswith("("):
            P.append(img_tag(fig))

    P.append('<h2>Reproduce every number here</h2>')
    P.append('<div class="card mono">pip install -r requirements.txt<br>'
             'python3 run_all.py<br>python3 -m substrate.psychophysics<br>'
             'python3 tools/export_raw.py<br>'
             'python3 tools/build_report.py<br>'
             'python3 -m unittest discover -s tests</div>')
    P.append('<p class="sub">No network access is required or performed at any '
             'point. matplotlib is optional — without it every number is still '
             'computed, only the two figures are skipped.</p>')
    P.append("</div>")
    return "".join(P)


def snapshot(d: dict) -> dict:
    """The headline numbers worth watching across runs."""
    g = d["gauntlet"]
    ss = d["surrogate_symbol_level"]
    return {
        "utc": d["provenance"]["generated_utc"],
        "git": d["provenance"]["git_rev"][:12],
        "entropy": round(d["message"]["entropy_bits_per_symbol"], 6),
        "count_clean": sum(1 for v in g["count-topology"].values() if v <= 1e-12),
        "count_channels": len(g["count-topology"]),
        "absolute_gain030": g["absolute-amplitude"]["gain-0.30x"],
        "tau_last3": round(d["eigenvalue_convergence"][-1]["mean_last3"], 6),
        "boxdim": round(d["boxcount"]["box_dimension_estimate"], 6),
        "iaaft_p": round(ss["iaaft"]["p_empirical"], 4),
        "shuffle_p": round(ss["shuffle"]["p_empirical"], 4),
        "iaaft_spec_err": round(ss["iaaft_power_spectrum_rel_err_mean"], 6),
        "transmission_s": d["psychophysics"]["count_topology_geometry"][
            "transmission_seconds"],
    }


def show_history() -> int:
    if not os.path.exists(HISTORY):
        print("no history yet — run tools/build_report.py at least once")
        return 1
    rows = [json.loads(l) for l in open(HISTORY) if l.strip()]
    # (column, display width). The timestamp needs 16 to reach the minutes —
    # truncated to 12 it read "2026-08-06T0", which is the one column you
    # actually scan and the one place a fixed width was wrong.
    cols = [("utc", 16), ("git", 12), ("count_clean", 11),
            ("absolute_gain030", 8), ("tau_last3", 9), ("boxdim", 9),
            ("iaaft_p", 8), ("shuffle_p", 9), ("transmission_s", 8)]
    head = "  ".join(c[:w].ljust(w) for c, w in cols)
    print(head)
    print("-" * len(head))
    changed = set()
    for i, r in enumerate(rows):
        print("  ".join(str(r.get(c, ""))[:w].ljust(w) for c, w in cols))
        if i:
            changed |= {c for c, _ in cols
                        if c not in ("utc", "git") and r.get(c) != rows[i - 1].get(c)}
    print(f"\n{len(rows)} run(s) recorded in data/history.jsonl")
    if changed:
        print("MOVED between runs: " + ", ".join(sorted(changed)))
        print("A headline number that changes is the thing this file exists to "
              "surface — check it was a deliberate change, not a drift.")
    elif len(rows) > 1:
        print("every headline number identical across all runs (reproducible).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--history", action="store_true",
                    help="print the accumulated run history and exit")
    ap.add_argument("--no-record", action="store_true",
                    help="build the page without appending to history")
    a = ap.parse_args()

    if a.history:
        return show_history()

    if not os.path.exists(RAW):
        print(f"missing {RAW}\nrun: python3 tools/export_raw.py", file=sys.stderr)
        return 1
    with open(RAW) as fh:
        d = json.load(fh)

    page = (f"<!doctype html><html><head><meta charset=utf-8>"
            f"<meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>substrate-comm report</title><style>{CSS}</style></head>"
            f"<body>{build(d)}</body></html>")
    with open(OUT, "w") as fh:
        fh.write(page)

    if not a.no_record:
        os.makedirs(os.path.dirname(HISTORY), exist_ok=True)
        with open(HISTORY, "a") as fh:
            fh.write(json.dumps(snapshot(d), sort_keys=True) + "\n")

    n = sum(1 for _ in open(HISTORY)) if os.path.exists(HISTORY) else 0
    print(f"wrote {OUT}  ({os.path.getsize(OUT) / 1024:.0f} KiB, self-contained)")
    print(f"history: {n} run(s) in data/history.jsonl  "
          f"(python3 tools/build_report.py --history)")
    print(f"open it: file://{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
