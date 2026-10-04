"""The compliance artifact: one self-contained HTML file (no scripts, no network) with the privacy statement, the
side-by-side distributions and the correlation heatmaps. Hover any bar or cell for its value. to_pdf() prints it."""
from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path
from typing import Any

REAL, SYN = "#3987e5", "#d95926"
CSS = """body{font:14px/1.5 system-ui,sans-serif;color:#16181d;max-width:1040px;margin:24px auto;padding:0 16px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:4px 8px;border-bottom:1px solid #eee;vertical-align:top}
.num{text-align:right}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}
.tile{border:1px solid #ddd;border-radius:8px;padding:10px}.tile b{display:block;font-size:20px}.tile span{color:#646a73;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}.card{border:1px solid #ddd;border-radius:8px;padding:8px 10px}
.card h3{font-size:13px;margin:0 0 4px}.dim{color:#646a73}.box{border-left:4px solid #a15c00;background:#fff4dc;padding:8px 12px;margin:8px 0}
.ok{border-left-color:#1d7a46;background:#e3f4ea}svg{max-width:100%;height:auto}.key i{display:inline-block;width:10px;height:10px;margin:0 4px 0 10px}
@media print{.card,.tile{break-inside:avoid}}"""


def e(x: Any) -> str:
    return html.escape(str(x))


def bars(h: dict[str, Any], width: int = 300, height: int = 110) -> str:
    n = len(h["labels"])
    top = max([*h["real"], *h["synthetic"], 1e-9])
    w = width / n
    parts = []
    for i, (label, r, s) in enumerate(zip(h["labels"], h["real"], h["synthetic"])):
        for k, (v, color, who) in enumerate(((r, REAL, "real"), (s, SYN, "synthetic"))):
            bh = v / top * (height - 4)
            parts.append(f'<rect x="{i * w + k * w * 0.45 + w * 0.05:.1f}" y="{height - bh:.1f}" width="{w * 0.43:.1f}" height="{bh:.1f}" fill="{color}">'
                         f"<title>{e(label)}: {who} {v:.1%}</title></rect>")
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="real versus synthetic distribution">{"".join(parts)}</svg>'


def heat(columns: list[str], matrix: list[list[float]], diverging: bool, cell: int = 22) -> str:
    n = len(columns)
    parts = []
    for i in range(n):
        for j in range(n):
            v = matrix[i][j]
            a = min(abs(v), 1.0)
            color = f"rgba(42,120,214,{a:.2f})" if v >= 0 or not diverging else f"rgba(227,73,72,{a:.2f})"
            if diverging:       # neutral grey midpoint under the two poles: "no difference" reads as nothing
                parts.append(f'<rect x="{j * cell}" y="{i * cell}" width="{cell - 2}" height="{cell - 2}" fill="#f0efec"/>')
            parts.append(f'<rect x="{j * cell}" y="{i * cell}" width="{cell - 2}" height="{cell - 2}" fill="{color}"><title>{e(columns[i])} x {e(columns[j])}: {v:.2f}</title></rect>')
    return f'<svg viewBox="0 0 {n * cell} {n * cell}" width="{n * cell}" role="img" aria-label="correlation heatmap">{"".join(parts)}</svg>'


def render_html(r: dict[str, Any]) -> str:
    f, p, d = r["fidelity"], r["privacy"], r["dataset"]
    s = f["summary"]
    ml = f.get("ml_utility") or {}
    pc = f["privacy_checks"]
    tiles = [("Mean JS distance", s["mean_js_distance"], "0 = identical distributions"),
             ("Mean Wasserstein / std", s["mean_wasserstein_over_std"], "numeric columns"),
             ("Mutual-information difference", s["mutual_information_mean_abs_diff"], "mean absolute, all column pairs"),
             ("Pearson difference", s["pearson_mean_abs_diff"], "mean absolute, numeric pairs")]
    if "auc_trained_on_synthetic" in ml:
        tiles.append((f"AUC predicting {ml['target']}", f"{ml['auc_trained_on_synthetic']} vs {ml['auc_trained_on_real']}", "trained on synthetic vs on real; tested on real held-out rows"))
    tiles.append(("Privacy budget", f"epsilon {p['epsilon_total']}" if p["dp_training"] else "none", f"delta {p['delta_total']:.1e}" if p["dp_training"] else "trained without differential privacy"))
    if p["dp_training"]:
        outside = p["columns_with_metadata_read_from_data"]
        statement = (f'<div class="box ok"><b>Guarantee.</b> The model was trained with DP-SGD (per-row gradient clipping at {p["max_grad_norm"]}, Gaussian noise multiplier '
                     f'{p["noise_multiplier"]}, {p["accountant"]} accountant). Training and the private category lists together satisfy '
                     f'(epsilon = {p["epsilon_total"]}, delta = {p["delta_total"]:.1e})-differential privacy with respect to adding or removing one training row.</div>')
        if outside:
            statement += (f'<div class="box"><b>Outside the guarantee.</b> For {len(outside)} column(s) the category list or the bin edges were read directly from the data '
                          f'({e(", ".join(outside))}). Rare categories and exact minimum / maximum values of those columns can therefore appear in the output. '
                          "Flag them \"force DP\" to remove this." + (f' Lookup tables read from the data: {e(", ".join(x["determinant"] + " -> " + x["dependent"] for x in p["lookups_read_from_data"]))}.' if p["lookups_read_from_data"] else "") + "</div>")
    else:
        statement = ('<div class="box"><b>No formal guarantee.</b> This run did not use differential privacy. The measurements below show no copied rows, '
                     "but measurements are evidence, not proof: a model trained this way can memorise unusual records.</div>")
    cards = "".join(f'<div class="card"><h3>{e(c["name"])} <span class="dim">JS {c["js_distance"]}' + (f' · W/std {c["wasserstein_over_std"]}' if "wasserstein_over_std" in c else "")
                    + f'</span></h3>{bars(c["histogram"])}</div>' for c in f["columns"])
    mi = f["mutual_information"]
    diff = [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(mi["synthetic"], mi["real"])]
    ex, dist = pc["exact_copies_of_training_rows"], pc["distance_to_closest_training_row"]
    roles = r["roles"]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fidelity &amp; audit report</title><style>{CSS}</style></head><body>
<h1>Fidelity &amp; audit report</h1>
<p class="dim">{d["rows"]:,} source rows: {d["training_rows"]:,} used for training, {d["holdout_rows"]:,} held out for comparison. {d["synthetic_rows"]:,} synthetic rows generated.</p>
<div class="tiles">{"".join(f'<div class="tile"><span>{e(a)}</span><b>{e(b)}</b><span>{e(c)}</span></div>' for a, b, c in tiles)}</div>
<h2>Privacy</h2>{statement}
<table><tr><th>Check (measured)</th><th class="num">Synthetic rows</th><th class="num">Real held-out rows</th></tr>
<tr><td>Identical to a training row</td><td class="num">{ex["synthetic"]:.3%}</td><td class="num">{ex["real_holdout_baseline"]:.3%}</td></tr>
<tr><td>Distance to the closest training row, median</td><td class="num">{dist["synthetic_median"]}</td><td class="num">{dist["holdout_median"]}</td></tr>
<tr><td>Distance to the closest training row, 5th percentile</td><td class="num">{dist["synthetic_5th_percentile"]}</td><td class="num">{dist["holdout_5th_percentile"]}</td></tr></table>
<p class="dim">Synthetic rows that sit closer to training rows than real held-out rows do would suggest memorisation.
Identifier columns replaced with mock values: {e(", ".join(roles["pii_replaced"]) or "none")}. Ids regenerated: {e(", ".join(roles["ids_regenerated"]) or "none")}. Dropped: {e(", ".join(roles["dropped"]) or "none")}.</p>
<h2>Distributions, column by column</h2>
<p class="key"><i style="background:{REAL}"></i>real (training rows)<i style="background:{SYN}"></i>synthetic</p><div class="grid">{cards}</div>
<h2>Dependencies between columns (normalised mutual information)</h2>
<div class="grid"><div class="card"><h3>Real</h3>{heat(mi["columns"], mi["real"], False)}</div><div class="card"><h3>Synthetic</h3>{heat(mi["columns"], mi["synthetic"], False)}</div>
<div class="card"><h3>Synthetic minus real <span class="dim">red = weaker than real, blue = stronger</span></h3>{heat(mi["columns"], [[4 * v for v in row] for row in diff], True)}</div></div>
<p class="dim">Column order: {e(", ".join(mi["columns"]))}. The difference panel is amplified 4x.</p>
</body></html>"""


def to_pdf(html_path: Path, pdf_path: Path) -> bool:
    """Print the report to PDF with a locally installed Chrome / Chromium. False if none is found."""
    chrome = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("chromium") or "",
                               shutil.which("google-chrome") or "", shutil.which("chromium-browser") or "") if c and Path(c).exists()), None)
    if chrome is None:
        return False
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)
    return pdf_path.exists()
