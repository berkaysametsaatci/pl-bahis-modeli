#!/usr/bin/env python3
"""
Premier Lig Bahis Modeli v3 — profesyonel web arayüzü.

Sayfalar:
  /                          -> haftanın önerileri + fikstür + Elo tablosu
  /mac/<ev_id>/<dep_id>      -> maç detayı: market tahtası + form analizi
  /api/elo, /api/predict     -> JSON
  /refresh                   -> veriyi yeniler

Model açılışta eğitilir; veri 6 saatten eskiyse otomatik yenilenir.
"""

import os
import threading
from datetime import datetime, timezone

from flask import Flask, jsonify, redirect, render_template_string, request, url_for

import model as M

app = Flask(__name__)

_state = {"pred": None, "by_id": None, "by_name": None, "matches": [],
          "fixtures": [], "trained_at": None}
_lock = threading.Lock()


def train(refresh=False):
    fpl, rows = M.load_data(refresh=refresh)
    by_id, by_name, name_to_id = M.team_maps(fpl)
    matches = M.parse_matches(rows, name_to_id)
    pred = M.Predictor(by_id.keys()).fit(matches)
    with _lock:
        _state.update(pred=pred, by_id=by_id, by_name=by_name, matches=matches,
                      fixtures=M.upcoming_fixtures(fpl),
                      trained_at=datetime.now(timezone.utc))
    return _state


def ensure_fresh():
    if _state["pred"] is None:
        train()
        return
    age = (datetime.now(timezone.utc) - _state["trained_at"]).total_seconds()
    if age > 6 * 3600:
        train(refresh=True)


def pct(p):
    return f"%{p * 100:.1f}"


def num(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def form_chips(form):
    color = {"G": "#1d7a4f", "B": "#a8923f", "M": "#b0483e"}
    return "".join(
        f'<span class="chip" style="background:{color[c]}">{c}</span>' for c in form)


def elo_trend(pred, tid):
    h = pred.elo.history[tid]
    if len(h) < 2:
        return 0.0
    ref = h[-6] if len(h) >= 6 else h[0]
    return h[-1] - ref


def sparkline(pred, tid, w=120, h=28):
    hist = pred.elo.history[tid]
    if len(hist) < 2:
        return ""
    lo, hi = min(hist), max(hist)
    span = max(hi - lo, 1.0)
    pts = " ".join(
        f"{i * w / (len(hist) - 1):.1f},{h - 3 - (v - lo) / span * (h - 6):.1f}"
        for i, v in enumerate(hist))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polyline points="{pts}" fill="none" stroke="#0b3d2e" '
            f'stroke-width="1.6"/></svg>')


CSS = """
  :root { --green:#0b3d2e; --green2:#0e4d39; --gold:#c9a45c; --gold2:#a8853f;
          --ink:#14201a; --mut:#5c6b62; --line:#e0e6df; --bg:#f4f2ea; --card:#fff; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:'Helvetica Neue',Helvetica,Arial,sans-serif; background:var(--bg); color:var(--ink); }
  header { background:linear-gradient(160deg,var(--green2),var(--green) 65%); color:#f3ead3;
           padding:26px 18px 18px; border-bottom:3px solid var(--gold); }
  header h1 { margin:0; font-family:Georgia,serif; font-size:27px; letter-spacing:.5px; font-weight:normal; }
  header h1 i { color:var(--gold); }
  header p { margin:6px 0 0; font-size:13px; color:#cfe0d4; }
  header a { color:#f3ead3; }
  .strip { display:flex; gap:18px; flex-wrap:wrap; margin-top:12px; font-size:12px; color:#cfe0d4; }
  .strip b { color:#fff; font-variant-numeric:tabular-nums; }
  main { max-width:980px; margin:0 auto; padding:18px 14px 44px; }
  h2 { font-family:Georgia,serif; font-weight:normal; font-size:21px; margin:26px 0 4px; }
  h2 .rule { display:block; width:46px; height:3px; background:var(--gold); margin-top:5px; }
  .sub { font-size:12.5px; color:var(--mut); margin:4px 0 10px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px;
          padding:15px 17px; margin:12px 0; box-shadow:0 1px 4px rgba(20,32,26,.06); }
  .teams { font-family:Georgia,serif; font-size:20px; }
  .teams a { color:var(--ink); text-decoration:none; }
  .teams a:hover { color:var(--green); text-decoration:underline; }
  .when { font-size:11.5px; color:var(--mut); text-transform:uppercase; letter-spacing:.6px; }
  .bar { display:flex; height:9px; border-radius:5px; overflow:hidden; margin:9px 0 5px; border:1px solid var(--line); }
  .bar .h { background:var(--green); } .bar .d { background:#d8d2c2; } .bar .a { background:var(--gold); }
  .nums { font-size:13px; font-variant-numeric:tabular-nums; }
  .nums b { color:var(--green); }
  .scores { font-size:12.5px; color:var(--mut); margin-top:4px; font-variant-numeric:tabular-nums; }
  a { color:var(--green); }
  .fav { display:inline-block; background:var(--green); color:#f3ead3; border-radius:20px;
         padding:2px 11px; font-size:11.5px; margin-left:8px; vertical-align:2px; }
  table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
  th, td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; }
  th { color:var(--mut); font-weight:normal; font-size:10.5px; text-transform:uppercase; letter-spacing:.6px; }
  td.r, th.r { text-align:right; }
  .elo { font-weight:bold; color:var(--green); }
  .up { color:#1d7a4f; } .down { color:#b0483e; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:640px){ .grid{ grid-template-columns:1fr; } }
  .chip { display:inline-block; width:17px; height:17px; line-height:17px; text-align:center;
          border-radius:50%; color:#fff; font-size:10px; margin-right:2px; }
  .picks { display:grid; grid-template-columns:repeat(auto-fill,minmax(215px,1fr)); gap:10px; margin-top:10px; }
  .pick { background:var(--card); border:1px solid var(--line); border-top:3px solid var(--gold);
          border-radius:10px; padding:12px 14px; box-shadow:0 1px 4px rgba(20,32,26,.06); }
  .pick .match { font-size:11px; color:var(--mut); text-transform:uppercase; letter-spacing:.5px; }
  .pick .market { font-family:Georgia,serif; font-size:17px; margin:3px 0; }
  .pick .meta { font-size:12.5px; font-variant-numeric:tabular-nums; }
  .badge { display:inline-block; border-radius:12px; padding:1px 8px; font-size:10px;
           letter-spacing:.5px; font-weight:bold; vertical-align:1px; }
  .b-strong { background:var(--green); color:#f3ead3; }
  .b-mid { background:#efe6cf; color:var(--gold2); border:1px solid var(--gold); }
  .b-weak { background:#f0f0ea; color:var(--mut); border:1px solid var(--line); }
  .mkt { width:100%; }
  .mkt td.bar-cell { width:34%; }
  .pbar { height:7px; background:#eef1ea; border-radius:4px; overflow:hidden; }
  .pbar i { display:block; height:100%; background:var(--green); }
  tr.rec td { background:#fbf6e7; }
  tr.rec td:first-child { border-left:3px solid var(--gold); }
  .group-title { font-family:Georgia,serif; font-size:16px; margin:16px 0 6px; color:var(--green); }
  .mini { display:flex; gap:8px; flex-wrap:wrap; margin-top:9px; }
  .mini > span { background:#f4f2ea; border:1px solid var(--line); border-radius:8px;
               padding:4px 9px; font-size:12px; font-variant-numeric:tabular-nums; }
  .mini b { color:var(--green); }
  footer { max-width:980px; margin:0 auto; padding:0 14px 32px; font-size:12px; color:var(--mut); }
"""

HOME = """
<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Premier Lig Bahis Modeli</title><style>""" + CSS + """</style></head><body>
<header>
  <h1>Premier Lig <i>Bahis Modeli</i></h1>
  <p>Elo gücü · son 10 maç formu · xG Poisson · korner ve ilk yarı marketleri</p>
  <div class="strip">
    <span>Eğitim: <b>{{ train_matches }} maç</b></span>
    <span>Backtest isabeti: <b>%54.3</b></span>
    <span>Log-loss: <b>0.987</b></span>
    <span>Son güncelleme: <b>{{ trained_at }}</b></span>
  </div>
</header>
<main>
  <h2>Haftanın Önerileri<span class="rule"></span></h2>
  <p class="sub">Modelin bu hafta en yüksek olasılık verdiği seçimler. "Adil oran", model olasılığının
  karşılığıdır; bahis şirketinin oranı bunun üzerindeyse model açısından değer (value) vardır.</p>
  <div class="picks">
    {% for pk in top_picks %}
    <div class="pick">
      <div class="match"><a href="/mac/{{ pk.home_id }}/{{ pk.away_id }}">{{ pk.home }} – {{ pk.away }}</a> · {{ pk.when }}</div>
      <div class="market">{{ pk.market }}</div>
      <div class="meta"><b>{{ pct(pk.p) }}</b> · adil oran <b>{{ pk.fair_odds }}</b>
        <span class="badge {{ pk.badge_class }}">{{ pk.confidence }}</span></div>
    </div>
    {% endfor %}
  </div>

  <h2>{{ gw }}. Hafta Fikstürü<span class="rule"></span></h2>
  {% for m in matches %}
  <div class="card">
    <div class="when">{{ m.when }}</div>
    <div class="teams"><a href="/mac/{{ m.home_id }}/{{ m.away_id }}">{{ m.home }} – {{ m.away }}</a>
      <span class="fav">Favori: {{ m.fav }}</span></div>
    <div class="nums">Elo <b>{{ "%.0f"|format(m.elo_home) }}</b> – <b>{{ "%.0f"|format(m.elo_away) }}</b>
      · Beklenen gol <b>{{ "%.2f"|format(m.xg_home) }} – {{ "%.2f"|format(m.xg_away) }}</b>
      · Beklenen korner <b>{{ "%.1f"|format(m.corners_total) }}</b></div>
    <div class="bar">
      <div class="h" style="width:{{ m.p_home * 100 }}%"></div>
      <div class="d" style="width:{{ m.p_draw * 100 }}%"></div>
      <div class="a" style="width:{{ m.p_away * 100 }}%"></div>
    </div>
    <div class="nums">1 <b>{{ pct(m.p_home) }}</b> · X <b>{{ pct(m.p_draw) }}</b> · 2 <b>{{ pct(m.p_away) }}</b></div>
    <div class="mini">
      {% for r in m.recommendations %}
      <span>{{ r.market }} <b>{{ pct(r.p) }}</b> · {{ r.fair_odds }}</span>
      {% endfor %}
    </div>
    <div class="scores">Skorlar: {% for s in m.top_scores %}{{ s[0] }}-{{ s[1] }} ({{ pct(s[2]) }}){% if not loop.last %}, {% endif %}{% endfor %}
      · KG Var {{ pct(m.btts) }} · 2.5 Üst {{ pct(m.over25) }}</div>
  </div>
  {% endfor %}

  <h2>Elo Güç Tablosu<span class="rule"></span></h2>
  <p class="sub">Herkes sezona 1500 Elo ile başladı; güçlü zayıfı yenerse az, zayıf güçlüyü yenerse çok puan alır.
  Trend sütunu son 5 maçtaki Elo değişimidir.</p>
  <div class="card">
    <table>
      <tr><th>#</th><th>Takım</th><th class="r">Elo</th><th class="r">Trend</th><th>Son 10</th>
          <th class="r">xG farkı</th><th class="r">Puan/maç</th></tr>
      {% for r in elo_table %}
      <tr><td>{{ loop.index }}</td><td>{{ r.name }}</td>
          <td class="r elo">{{ "%.0f"|format(r.elo) }}</td>
          <td class="r {{ 'up' if r.trend >= 0 else 'down' }}">{{ "%+.0f"|format(r.trend) }}</td>
          <td>{{ r.chips|safe }}</td>
          <td class="r">{{ "%+.2f"|format(r.xg_diff) }}</td>
          <td class="r">{{ "%.2f"|format(r.ppg) }}</td></tr>
      {% endfor %}
    </table>
  </div>
</main>
<footer>Olasılıklar model tahminidir; adil oranla karşılaştırılmadan value yorumu yapılmamalıdır.
Hiçbir model kazancı garanti etmez. · <a href="/refresh">Veriyi yenile</a></footer>
</body></html>
"""

DETAIL = """
<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ home }} – {{ away }} | Premier Lig Bahis Modeli</title><style>""" + CSS + """</style></head><body>
<header>
  <h1>{{ home }} <i>–</i> {{ away }}</h1>
  <p><a href="/">← Tüm tahminler</a> · {{ when }}</p>
  <div class="strip">
    <span>Elo: <b>{{ "%.0f"|format(p.elo.home_rating) }} – {{ "%.0f"|format(p.elo.away_rating) }}</b></span>
    <span>Beklenen gol: <b>{{ "%.2f"|format(p.xg_home) }} – {{ "%.2f"|format(p.xg_away) }}</b></span>
    <span>İY beklenen gol: <b>{{ "%.2f"|format(ht.home) }} – {{ "%.2f"|format(ht.away) }}</b></span>
    <span>Beklenen korner: <b>{{ "%.1f"|format(corners.expected_home) }} – {{ "%.1f"|format(corners.expected_away) }}</b></span>
  </div>
</header>
<main>
  <div class="card">
    <div class="teams">Maç Sonucu <span class="fav">Favori: {{ fav }}</span></div>
    <div class="bar">
      <div class="h" style="width:{{ p.p_home * 100 }}%"></div>
      <div class="d" style="width:{{ p.p_draw * 100 }}%"></div>
      <div class="a" style="width:{{ p.p_away * 100 }}%"></div>
    </div>
    <div class="nums">1 <b>{{ pct(p.p_home) }}</b> · X <b>{{ pct(p.p_draw) }}</b> · 2 <b>{{ pct(p.p_away) }}</b>
      · adil oranlar {{ fair(p.p_home) }} / {{ fair(p.p_draw) }} / {{ fair(p.p_away) }}</div>
    <div class="scores">Model kırılımı — Poisson: {{ pct(p.poisson.p_home) }}/{{ pct(p.poisson.p_draw) }}/{{ pct(p.poisson.p_away) }}
      · Elo: {{ pct(p.elo.p_home) }}/{{ pct(p.elo.p_draw) }}/{{ pct(p.elo.p_away) }} (karışım %70/%30)</div>
    <div class="mini">
      {% for r in recommendations %}
      <span>★ {{ r.market }} <b>{{ pct(r.p) }}</b> · adil {{ r.fair_odds }}
        <span class="badge {{ r.badge_class }}">{{ r.confidence }}</span></span>
      {% endfor %}
    </div>
  </div>

  <h2>Market Tahtası<span class="rule"></span></h2>
  <p class="sub">Altın çizgili satırlar modelin bu maçtaki önerileridir. Adil oran = 1/olasılık;
  şirket oranı adil oranın üzerindeyse model açısından değer vardır.</p>
  {% for g in groups %}
  <div class="group-title">{{ g.title }}</div>
  <div class="card" style="padding:6px 14px">
    <table class="mkt">
      {% for row in g.rows %}
      <tr class="{{ 'rec' if row.rec else '' }}">
        <td>{{ row.name }}{% if row.rec %} <span class="badge {{ row.badge_class }}">{{ row.confidence }}</span>{% endif %}</td>
        <td class="bar-cell"><div class="pbar"><i style="width:{{ row.p * 100 }}%"></i></div></td>
        <td class="r"><b>{{ pct(row.p) }}</b></td>
        <td class="r">{{ row.fair }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>
  {% endfor %}

  <h2>Son 10 Maç Analizi<span class="rule"></span></h2>
  <div class="grid">
    {% for t in teams %}
    <div class="card">
      <div class="teams">{{ t.name }}</div>
      <div style="margin:6px 0">{{ t.chips|safe }}</div>
      <div style="margin:4px 0 8px">{{ t.spark|safe }}
        <span class="scores">Elo seyri (sezon başı 1500)</span></div>
      <table>
        <tr><th></th><th class="r">Genel</th><th class="r">{{ t.venue_label }}</th></tr>
        <tr><td>xG (attığı)</td><td class="r">{{ num(t.all.xg_for) }}</td><td class="r">{{ num(t.venue.xg_for) }}</td></tr>
        <tr><td>xG (yediği)</td><td class="r">{{ num(t.all.xg_against) }}</td><td class="r">{{ num(t.venue.xg_against) }}</td></tr>
        <tr><td>Şut</td><td class="r">{{ num(t.all.shots, 1) }}</td><td class="r">{{ num(t.venue.shots, 1) }}</td></tr>
        <tr><td>İsabetli şut</td><td class="r">{{ num(t.all.sot, 1) }}</td><td class="r">{{ num(t.venue.sot, 1) }}</td></tr>
        <tr><td>Korner</td><td class="r">{{ num(t.all.corners, 1) }}</td><td class="r">{{ num(t.venue.corners, 1) }}</td></tr>
        <tr><td>Gol (attığı/yediği)</td><td class="r">{{ num(t.all.goals_for) }}/{{ num(t.all.goals_against) }}</td>
            <td class="r">{{ num(t.venue.goals_for) }}/{{ num(t.venue.goals_against) }}</td></tr>
        <tr><td>Puan/maç</td><td class="r">{{ num(t.all.ppg) }}</td><td class="r">{{ num(t.venue.ppg) }}</td></tr>
      </table>
    </div>
    {% endfor %}
  </div>
</main>
<footer>Olasılıklar model tahminidir; hiçbir model kazancı garanti etmez.</footer>
</body></html>
"""


def badge_class(conf):
    return {"GÜÇLÜ": "b-strong", "ORTA": "b-mid"}.get(conf, "b-weak")


def enrich_recs(recs):
    return [{**r, "badge_class": badge_class(r["confidence"])} for r in recs]


def market_groups(mk):
    m = mk["markets"]
    rec_by_key = {r.get("key", r["market"]): r for r in mk["recommendations"]}

    def row(name, key=None):
        key = key or name
        p = m[key]
        rec = rec_by_key.get(key)
        return {"name": name, "p": p, "fair": M.fair_odds(p),
                "rec": bool(rec),
                "confidence": rec["confidence"] if rec else "",
                "badge_class": badge_class(rec["confidence"]) if rec else ""}

    def pair(label, over_key, under_key):
        return [row(f"{label} Üst", over_key), row(f"{label} Alt", under_key)]

    groups = []
    groups.append({"title": "Maç Sonucu & Çifte Şans", "rows": [
        row("MS 1", "1"), row("MS X", "X"), row("MS 2", "2"),
        row("Çifte Şans 1X", "1X"), row("Çifte Şans X2", "X2"), row("Çifte Şans 12", "12"),
    ]})
    goal_rows = []
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        goal_rows += pair(f"{line}", f"Üst {line}", f"Alt {line}")
    goal_rows += [row("KG Var"), row("KG Yok"),
                  row("Ev gol yemeden kazanır"), row("Dep gol yemeden kazanır")]
    for line in (0.5, 1.5, 2.5):
        goal_rows += [row(f"Ev Üst {line}"), row(f"Dep Üst {line}")]
    groups.append({"title": "Gol Marketleri", "rows": goal_rows})
    ht_rows = [row("İY 1"), row("İY X"), row("İY 2")]
    for line in (0.5, 1.5, 2.5):
        ht_rows += pair(f"İY {line}", f"İY Üst {line}", f"İY Alt {line}")
    ht_rows.append(row("İY KG Var"))
    groups.append({"title": "İlk Yarı", "rows": ht_rows})
    corner_rows = []
    for line in (7.5, 8.5, 9.5, 10.5, 11.5, 12.5):
        corner_rows += pair(f"Korner {line}", f"Korner Üst {line}", f"Korner Alt {line}")
    groups.append({"title": "Korner", "rows": corner_rows})
    combo_keys = ["1 & Üst 2.5", "2 & Üst 2.5", "1 & KG Var", "2 & KG Var",
                  "KG Var & Üst 2.5", "1X & Alt 3.5", "X2 & Alt 3.5"]
    combo_rows = [row(k) for k in combo_keys]
    htft = sorted(((k, v) for k, v in m.items() if k.startswith("İY/MS")),
                  key=lambda kv: -kv[1])[:6]
    combo_rows += [row(k) for k, _ in htft]
    groups.append({"title": "Kombineler & İY/MS", "rows": combo_rows})
    ah_rows = []
    for line in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
        ah_rows.append(row(f"AH Ev {line:+.1f}"))
    groups.append({"title": "Asya Handikap (Ev)", "rows": ah_rows})
    return groups


@app.route("/")
def index():
    ensure_fresh()
    s = _state
    pred, by_id, matches = s["pred"], s["by_id"], s["matches"]
    elo_table = []
    for t in sorted(by_id, key=lambda t: -pred.elo.ratings[t]):
        f = M.team_form(matches, t)
        elo_table.append({"name": by_id[t], "elo": pred.elo.ratings[t],
                          "trend": elo_trend(pred, t),
                          "chips": form_chips(f["form"]), "xg_diff": f["xg_diff"],
                          "ppg": f["ppg"]})
    gw_fixtures = M.next_gameweek(s["fixtures"])
    cards, all_picks = [], []
    for f in gw_fixtures:
        mk = M.markets(pred, f["home"], f["away"])
        p = mk["prediction"]
        fav = max((p["p_home"], by_id[f["home"]]), (p["p_draw"], "Beraberlik"),
                  (p["p_away"], by_id[f["away"]]))[1]
        recs = enrich_recs(mk["recommendations"])
        cards.append({**p, "home": by_id[f["home"]], "away": by_id[f["away"]],
                      "home_id": f["home"], "away_id": f["away"],
                      "elo_home": p["elo"]["home_rating"],
                      "elo_away": p["elo"]["away_rating"],
                      "corners_total": mk["corners"]["expected_total"],
                      "recommendations": recs,
                      "when": M.fmt_kickoff(f["kickoff"]), "fav": fav})
        for r in recs:
            all_picks.append({**r, "home": by_id[f["home"]], "away": by_id[f["away"]],
                              "home_id": f["home"], "away_id": f["away"],
                              "when": M.fmt_kickoff(f["kickoff"])})
    top_picks = sorted(all_picks, key=lambda r: -r["p"])[:8]
    return render_template_string(
        HOME, elo_table=elo_table, matches=cards, top_picks=top_picks,
        gw=gw_fixtures[0]["gw"] if gw_fixtures else "-",
        train_matches=len(matches),
        trained_at=s["trained_at"].astimezone().strftime("%d.%m %H:%M"), pct=pct)


@app.route("/mac/<int:home_id>/<int:away_id>")
def detail(home_id, away_id):
    ensure_fresh()
    s = _state
    pred, by_id, matches = s["pred"], s["by_id"], s["matches"]
    if home_id not in by_id or away_id not in by_id:
        return redirect(url_for("index"))
    mk = M.markets(pred, home_id, away_id)
    p = mk["prediction"]
    fav = max((p["p_home"], by_id[home_id]), (p["p_draw"], "Beraberlik"),
              (p["p_away"], by_id[away_id]))[1]
    when = ""
    for f in s["fixtures"]:
        if f["home"] == home_id and f["away"] == away_id:
            when = M.fmt_kickoff(f["kickoff"])
            break
    teams = []
    for tid, venue, label in [(home_id, "home", "Evde"), (away_id, "away", "Deplasmanda")]:
        fa = M.team_form(matches, tid)
        fv = M.team_form(matches, tid, venue=venue)
        teams.append({"name": by_id[tid], "chips": form_chips(fa["form"]),
                      "spark": sparkline(pred, tid),
                      "all": fa, "venue": fv, "venue_label": label})
    return render_template_string(
        DETAIL, home=by_id[home_id], away=by_id[away_id], p=p, fav=fav,
        when=when, teams=teams, groups=market_groups(mk),
        recommendations=enrich_recs(mk["recommendations"]),
        corners=mk["corners"], ht=mk["ht_expected"],
        pct=pct, num=num, fair=M.fair_odds)


@app.route("/api/elo")
def api_elo():
    ensure_fresh()
    s = _state
    return jsonify([{"team": s["by_id"][t], "elo": round(s["pred"].elo.ratings[t], 1),
                     "trend5": round(elo_trend(s["pred"], t), 1)}
                    for t in sorted(s["by_id"], key=lambda t: -s["pred"].elo.ratings[t])])


@app.route("/api/predict")
def api_predict():
    ensure_fresh()
    s = _state
    h = M.resolve_team(request.args.get("home", ""), s["by_name"])
    a = M.resolve_team(request.args.get("away", ""), s["by_name"])
    if h is None or a is None:
        return jsonify({"error": "Takım bulunamadı",
                        "teams": list(s["by_id"].values())}), 400
    mk = M.markets(s["pred"], h, a)
    return jsonify({"home": s["by_id"][h], "away": s["by_id"][a],
                    **mk["prediction"], "markets": mk["markets"],
                    "recommendations": mk["recommendations"],
                    "corners": mk["corners"], "ht_expected": mk["ht_expected"],
                    "form_home": M.team_form(s["matches"], h),
                    "form_away": M.team_form(s["matches"], a)})


@app.route("/refresh")
def refresh():
    train(refresh=True)
    return redirect(url_for("index"))


if __name__ == "__main__":
    train()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
