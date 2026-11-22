"""Static HTML catalyst dashboard: one self-contained file (no server, no external assets).

Shows upcoming readouts for listed companies with predicted success probability, confidence, ticker,
top drivers and warnings (results may already be out, low confidence, little sponsor history), plus
the walk-forward backtest's calibration so the probabilities can be judged.

Build: uv run trialpred dashboard   ->  data/dashboard.html (open in any browser)
"""

from __future__ import annotations

import html
import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from trialpred import config
from trialpred import model as model_mod

DASHBOARD_PATH = config.DATA_DIR / "dashboard.html"


def _drivers(pipe, f: pd.DataFrame, top: int = 3) -> list[list]:
    """Top driver groups per catalyst as [name, points] pairs (light Shapley settings for speed)."""
    from trialpred.explain import attributions

    bg = getattr(pipe, "reference", None)
    if bg is None or f.empty:
        return [[] for _ in range(len(f))]
    X = model_mod.model_matrix(f, pipe.columns)
    out = []
    for i in range(len(X)):
        same = bg[bg["__pg"] == f.iloc[i]["phase_group"]]
        same = (same if len(same) else bg).head(25).drop(columns="__pg")
        contrib, _, _ = attributions(pipe, X.iloc[[i]], same, n_perm=4)
        ranked = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:top]
        out.append([[g, round(v * 100)] for g, v in ranked if round(v * 100) != 0])
    return out


def _warnings(r) -> list[dict]:
    w = []
    if r.get("readout_news"):
        w.append({"level": "serious", "label": "Results may already be out",
                  "detail": f"Drug-specific headline read as {r['readout_news']}: {r.get('latest_news', '')}"})
    if r["confidence"] == "low":
        w.append({"level": "warning", "label": "Low confidence",
                  "detail": "Bagged models disagree; treat the probability as rough."})
    if r["sponsor_history_n"] < 3:
        w.append({"level": "warning", "label": "Little sponsor history",
                  "detail": f"Sponsor has {r['sponsor_history_n']} earlier trials with known outcomes."})
    return w


def calibration_data(path: Path | None = None) -> dict | None:
    path = path or config.DATA_DIR / "backtest_predictions.csv"
    if not path.exists():
        return None
    p = pd.read_csv(path)
    rel = model_mod.reliability_table(p["label"].to_numpy(), p["p_success"].to_numpy())
    m = model_mod.metrics(p["label"].to_numpy(), p["p_success"].to_numpy())
    mb = model_mod.metrics(p["label"].to_numpy(), p["p_base"].to_numpy())
    return {"bins": rel.to_dict("records"), "n": int(len(p)), "auc": m["auc"], "brier": m["brier"],
            "ece": m["ece"], "brier_base": mb["brier"], "years": f"{p['year'].min()}-{p['year'].max()}"}


def build_rows(conn: sqlite3.Connection, days: int = 180, today: date | None = None, news: bool = True) -> list[dict]:
    from trialpred.catalysts import upcoming_catalysts

    today = today or date.today()
    pipe = model_mod.load_model()
    df, f = upcoming_catalysts(conn, days=days, today=today, pipe=pipe, return_features=True)
    if df.empty:
        return []
    if news:
        from trialpred.enrich import add_news_columns

        df = add_news_columns(conn, df)
    df["drivers"] = _drivers(pipe, f)
    df["days_away"] = (pd.to_datetime(df["primary_completion_date"]) - pd.Timestamp(today)).dt.days
    rows = []
    for r in df.replace({np.nan: None}).to_dict("records"):
        r["warnings"] = _warnings(r)
        rows.append({k: r.get(k) for k in [
            "primary_completion_date", "primary_completion_date_type", "days_away", "ticker", "lead_sponsor",
            "nct_id", "phases", "brief_title", "p_success", "base_rate", "confidence", "drivers", "warnings",
            "latest_news", "news_sentiment", "news_n", "n_papers"]})
    return rows


def _calibration_svg(cal: dict) -> str:
    """Reliability diagram: predicted vs observed per probability bin, diagonal = perfect calibration."""
    W, H, L, B, T, R = 360, 300, 48, 40, 12, 22
    pw, ph = W - L - R, H - T - B
    top = 1.0
    sx = lambda v: L + v / top * pw  # noqa: E731
    sy = lambda v: T + (1 - v / top) * ph  # noqa: E731
    g = []
    for t in np.arange(0, top + 1e-9, 0.2):
        g.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                 f'<text class="tick" x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{t:.0%}</text>'
                 f'<text class="tick" x="{sx(t):.1f}" y="{T + ph + 16}" text-anchor="middle">{t:.0%}</text>')
    g.append(f'<line class="diag" x1="{sx(0)}" y1="{sy(0)}" x2="{sx(top)}" y2="{sy(top)}"/>')
    pts = [b for b in cal["bins"] if b["n"] >= 20]
    path = " ".join(f"{'M' if i == 0 else 'L'}{sx(b['mean_pred']):.1f},{sy(b['observed']):.1f}" for i, b in enumerate(pts))
    g.append(f'<path class="line" d="{path}"/>')
    for b in pts:
        tip = f"Predicted {b['mean_pred']:.0%} · observed {b['observed']:.0%} · {b['n']} trials"
        g.append(f'<circle class="dot" cx="{sx(b["mean_pred"]):.1f}" cy="{sy(b["observed"]):.1f}" r="4.5" '
                 f'data-tip="{html.escape(tip)}"><title>{html.escape(tip)}</title></circle>')
    g.append(f'<text class="axis" x="{L + pw / 2}" y="{H - 4}" text-anchor="middle">Predicted probability</text>'
             f'<text class="axis" transform="translate(12,{T + ph / 2}) rotate(-90)" text-anchor="middle">Observed success rate</text>'
             f'<text class="note" x="{sx(0.55):.1f}" y="{sy(0.38):.1f}">dashed = perfect calibration</text>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Calibration chart">{"".join(g)}</svg>'


def render(rows: list[dict], cal: dict | None, days: int, generated: str) -> str:
    n_p3 = sum(1 for r in rows if "P3" in (r["phases"] or ""))
    n_out = sum(1 for r in rows if any(w["label"].startswith("Results") for w in r["warnings"]))
    tiles = [("Upcoming readouts", f"{len(rows)}", f"next {days} days, listed sponsors"),
             ("Phase 3", f"{n_p3}", "readouts in window"),
             ("May already be out", f"{n_out}", "drug headline with a clear result")]
    if cal:
        tiles.append(("Backtest AUC", f"{cal['auc']:.2f}",
                      f"{cal['n']:,} trials, {cal['years']}; Brier {cal['brier']:.3f} vs {cal['brier_base']:.3f} base rate"))
    tiles_html = "".join(f'<div class="tile"><div class="tl">{a}</div><div class="tv">{b}</div><div class="ts">{c}</div></div>'
                         for a, b, c in tiles)
    cal_html = ""
    if cal:
        cal_html = f"""<section class="card cal"><h2>How trustworthy are the probabilities?</h2>
<p class="sub">Walk-forward backtest ({cal['years']}): each year scored by a model trained only on earlier
outcomes. Dots near the diagonal mean a predicted 30% really succeeded about 30% of the time.
ECE {cal['ece']:.3f}.</p>{_calibration_svg(cal)}</section>"""
    data = json.dumps(rows, default=str).replace("</", "<\\/")
    return TEMPLATE.replace("{{TILES}}", tiles_html).replace("{{CAL}}", cal_html).replace("{{DATA}}", data) \
        .replace("{{GENERATED}}", generated).replace("{{DISCLAIMER}}", html.escape(config.DISCLAIMER)) \
        .replace("{{DAYS}}", str(days))


def build(conn: sqlite3.Connection, days: int = 180, out: Path | None = None, news: bool = True) -> tuple[Path, int]:
    out = Path(out or DASHBOARD_PATH)
    rows = build_rows(conn, days=days, news=news)
    text = render(rows, calibration_data(), days, date.today().isoformat())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out, len(rows)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trial Outcome Predictor - upcoming catalysts</title>
<style>
:root{--bg:#f4f4f2;--surface:#fcfcfb;--text:#0b0b0b;--text2:#52514e;--muted:#8a8984;--line:#e4e3df;
--bar:#2a78d6;--track:#e8eef7;--good:#006300;--warning:#fab219;--serious:#ec835a;--critical:#d03b3b;--chip:#f0efec}
@media (prefers-color-scheme:dark){:root{--bg:#121211;--surface:#1a1a19;--text:#f0efec;--text2:#c3c2b7;--muted:#8f8e86;
--line:#2e2e2b;--bar:#3987e5;--track:#25303d;--chip:#2a2a27}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--text)}
main{max-width:1280px;margin:0 auto;padding:20px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:0 0 6px}.sub{color:var(--text2);margin:0 0 12px}
.banner{background:var(--surface);border-left:4px solid var(--critical);padding:10px 14px;margin:14px 0;border-radius:6px;color:var(--text2)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:14px 0}
.tile,.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px}
.tl{color:var(--text2);font-size:12px;text-transform:uppercase;letter-spacing:.04em}.tv{font-size:28px;font-weight:650;margin:2px 0}
.ts{color:var(--muted);font-size:12px}
.filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:4px 0 10px}
.filters input,.filters select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--text)}
.filters label{color:var(--text2);display:flex;gap:6px;align-items:center}
table{width:100%;border-collapse:collapse}th,td{padding:8px 6px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left}
th{font-size:12px;color:var(--text2);font-weight:600;cursor:pointer;user-select:none;white-space:nowrap;position:sticky;top:0;background:var(--surface)}
th[aria-sort=ascending]::after{content:" \25B2"}th[aria-sort=descending]::after{content:" \25BC"}
tbody tr:hover{background:var(--chip)}
.tick-s{font-weight:650}.small{font-size:12px;color:var(--text2)}.title a{color:var(--text);text-decoration:none}.title a:hover{text-decoration:underline}
.pcell{min-width:150px}.pbar{position:relative;height:8px;background:var(--track);border-radius:4px;margin-top:4px}
.pfill{position:absolute;left:0;top:0;bottom:0;background:var(--bar);border-radius:4px}
.pbase{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--text2)}
.pnum{font-weight:650;font-variant-numeric:tabular-nums}
.conf{display:inline-block;padding:1px 8px;border-radius:10px;background:var(--chip);font-size:12px}
.warn{display:flex;gap:6px;align-items:flex-start;font-size:12px;margin-bottom:3px}
.ico{flex:none;width:16px;height:16px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;color:#0b0b0b}
.ico.serious{background:var(--serious)}.ico.warning{background:var(--warning)}
.drv{font-size:12px;color:var(--text2);white-space:nowrap}.nw{white-space:nowrap}.up{color:var(--text)}.news{font-size:12px;color:var(--text2);max-width:280px}
.cal{max-width:440px}.cal svg{width:100%;height:auto}
.grid{stroke:var(--line);stroke-width:1}.diag{stroke:var(--muted);stroke-dasharray:4 4;stroke-width:1.5}
.line{fill:none;stroke:var(--bar);stroke-width:2}.dot{fill:var(--bar);stroke:var(--surface);stroke-width:2}
.tick,.axis,.note{fill:var(--text2);font-size:11px}.note{fill:var(--muted)}
.layout{display:grid;grid-template-columns:1fr;gap:14px}
#tip{position:fixed;pointer-events:none;background:var(--text);color:var(--surface);padding:5px 8px;border-radius:6px;font-size:12px;display:none;z-index:9}
footer{color:var(--muted);font-size:12px;margin:18px 0}
.legend{font-size:12px;color:var(--text2);display:flex;gap:16px;flex-wrap:wrap;margin:-2px 0 8px}
.legend span{display:inline-flex;gap:6px;align-items:center}
.lg-bar{width:22px;height:8px;background:var(--bar);border-radius:4px;display:inline-block}.lg-base{width:2px;height:12px;background:var(--text2);display:inline-block}
</style></head><body><main>
<h1>Upcoming clinical trial catalysts</h1>
<p class="sub">Phase 2/3 readouts for listed companies expected in the next {{DAYS}} days (primary completion date), with the model's
calibrated probability that the trial succeeds. Generated {{GENERATED}}.</p>
<div class="banner"><strong>Not financial advice.</strong> {{DISCLAIMER}} "Success" is a proxy:
phase 2 = the drug starts phase 3 within 3 years; phase 3 = FDA approval within 3 years. Readout dates are sponsor estimates and often slip.</div>
<div class="tiles">{{TILES}}</div>
<div class="layout">
<section class="card">
<div class="filters">
<input id="q" type="search" placeholder="Search ticker, sponsor, drug, NCT..." size="32" aria-label="Search">
<select id="ph" aria-label="Phase"><option value="">All phases</option><option value="P3">Phase 3 (incl. 2/3)</option><option value="P2only">Phase 2 only</option></select>
<select id="cf" aria-label="Confidence"><option value="">Any confidence</option><option>high</option><option>medium</option><option>low</option></select>
<select id="win" aria-label="Window"><option value="9999">Whole window</option><option value="30">Next 30 days</option><option value="60">Next 60 days</option><option value="90">Next 90 days</option></select>
<label><input id="hide" type="checkbox"> Hide "may already be out"</label>
<span id="count" class="small"></span>
</div>
<div class="legend"><span><i class="lg-bar"></i> predicted success probability</span><span><i class="lg-base"></i> historical base rate for the phase</span>
<span><i class="ico serious">!</i> results may already be out</span><span><i class="ico warning">?</i> caution</span></div>
<div style="overflow:auto;max-height:75vh"><table id="t"><thead><tr>
<th data-k="primary_completion_date" aria-sort="ascending">Expected</th><th data-k="ticker">Ticker</th><th data-k="phases">Phase</th>
<th data-k="brief_title">Trial</th><th data-k="p_success">P(success)</th><th data-k="confidence">Confidence</th>
<th data-k="drivers">Top drivers</th><th data-k="warnings">Warnings</th><th data-k="news_n">News</th></tr></thead><tbody></tbody></table></div>
</section>
{{CAL}}
</div>
<footer>Built by trialpred from ClinicalTrials.gov, openFDA, PubMed and public news feeds. Drivers are percentage-point
contributions versus a typical trial of the same phase (sampled Shapley values over feature groups). {{DISCLAIMER}}</footer>
</main><div id="tip"></div>
<script id="data" type="application/json">{{DATA}}</script>
<script>
const rows=JSON.parse(document.getElementById('data').textContent);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const confRank={high:3,medium:2,low:1};let sortK='primary_completion_date',sortDir=1;
function val(r,k){if(k==='drivers')return r.drivers.length?Math.abs(r.drivers[0][1]):0;if(k==='warnings')return r.warnings.length;
 if(k==='confidence')return confRank[r.confidence]||0;return r[k]??'';}
function render(){const q=document.getElementById('q').value.toLowerCase(),ph=document.getElementById('ph').value,
 cf=document.getElementById('cf').value,win=+document.getElementById('win').value,hide=document.getElementById('hide').checked;
 let rs=rows.filter(r=>(!q||[r.ticker,r.lead_sponsor,r.brief_title,r.nct_id].join(' ').toLowerCase().includes(q))
  &&(!ph||(ph==='P3'?r.phases.includes('P3'):!r.phases.includes('P3')))&&(!cf||r.confidence===cf)&&r.days_away<=win
  &&(!hide||!r.warnings.some(w=>w.label.startsWith('Results'))));
 rs.sort((a,b)=>{const x=val(a,sortK),y=val(b,sortK);return (x>y?1:x<y?-1:0)*sortDir;});
 document.getElementById('count').textContent=rs.length+' of '+rows.length+' readouts';
 document.querySelector('#t tbody').innerHTML=rs.map(r=>{
  const p=r.p_success,b=r.base_rate;
  const drv=r.drivers.map(d=>`<div class="${d[1]>0?'up':''}">${d[1]>0?'+':'−'}${Math.abs(d[1])} pts ${esc(d[0])}</div>`).join('')||'<span class="small">near typical</span>';
  const w=r.warnings.map(x=>`<div class="warn" title="${esc(x.detail)}"><span class="ico ${x.level}">${x.level==='serious'?'!':'?'}</span><span>${esc(x.label)}</span></div>`).join('');
  const news=r.news_n?`<div class="news">${r.news_n} headline${r.news_n>1?'s':''}${r.news_sentiment?' ('+esc(r.news_sentiment)+')':''}: ${esc((r.latest_news||'').slice(0,110))}</div>`:'';
  const papers=r.n_papers?`<div class="small">${r.n_papers} paper${r.n_papers>1?'s':''}</div>`:'';
  return `<tr><td class="nw"><div>${esc(r.primary_completion_date)}</div><div class="small">in ${r.days_away} d${r.primary_completion_date_type==='ESTIMATED'?' (est.)':''}</div></td>
  <td><div class="tick-s">${esc(r.ticker)}</div><div class="small">${esc(r.lead_sponsor)}</div></td><td>${esc(r.phases)}</td>
  <td class="title"><a href="https://clinicaltrials.gov/study/${esc(r.nct_id)}" target="_blank" rel="noopener">${esc(r.brief_title)}</a><div class="small">${esc(r.nct_id)}</div></td>
  <td class="pcell"><span class="pnum">${Math.round(p*100)}%</span> <span class="small">base ${b==null?'?':Math.round(b*100)+'%'}</span>
   <div class="pbar" data-tip="Predicted ${Math.round(p*100)}% vs phase base rate ${b==null?'?':Math.round(b*100)+'%'}"><div class="pfill" style="width:${(p*100).toFixed(1)}%"></div>${b==null?'':`<div class="pbase" style="left:${(b*100).toFixed(1)}%"></div>`}</div></td>
  <td><span class="conf">${esc(r.confidence)}</span></td><td class="drv">${drv}</td><td>${w}</td><td>${news}${papers}</td></tr>`;}).join('');}
document.querySelectorAll('#t th').forEach(th=>th.addEventListener('click',()=>{const k=th.dataset.k;
 sortDir=(sortK===k)?-sortDir:(k==='p_success'||k==='warnings'||k==='news_n'||k==='drivers'?-1:1);sortK=k;
 document.querySelectorAll('#t th').forEach(h=>h.removeAttribute('aria-sort'));th.setAttribute('aria-sort',sortDir>0?'ascending':'descending');render();}));
['q','ph','cf','win','hide'].forEach(id=>document.getElementById(id).addEventListener('input',render));
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-tip]');if(!t){tip.style.display='none';return;}
 tip.textContent=t.dataset.tip;tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
render();
</script></body></html>
"""
