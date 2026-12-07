#!/usr/bin/env python3
"""
Premier Lig Bahis Modeli v2 — web arayüzü.

Sayfalar:
  /                          -> Elo güç tablosu + sıradaki hafta tahminleri
  /mac/<ev_id>/<dep_id>      -> maç detayı: Elo, son 10 maç analizi, tahmin
  /api/elo                   -> JSON Elo tablosu
  /api/predict?home=&away=   -> JSON tahmin (Elo + form + olasılıklar)
  /refresh                   -> veriyi yeniler, modeli yeniden eğitir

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
    color = {"G": "#1d7a4f", "B": "#b8a86a", "M": "#b0483e"}
    return "".join(
        f'<span style="display:inline-block;width:17px;height:17px;line-height:17px;'
        f'text-align:center;border-radius:50%;background:{color[c]};color:#fff;'
        f'font-size:10px;margin-right:2px;font-family:Helvetica,Arial,sans-serif">{c}</span>'
        for c in form)


CSS = """
  :root { --green:#0b3d2e; --gold:#c9a45c; --ink:#14201a; --mut:#5c6b62; --line:#e3e8e2; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Georgia,'Times New Roman',serif; background:#f7f5ef; color:var(--ink); }
  header { background:var(--green); color:#f3ead3; padding:22px 18px 16px; }
  header h1 { margin:0; font-size:24px; letter-spacing:.4px; }
  header p { margin:6px 0 0; font-family:Helvetica,Arial,sans-serif; font-size:13px; color:#cfe0d4; }
  header a { color:#f3ead3; }
  main { max-width:900px; margin:0 auto; padding:18px 14px 40px; }
  h2 { font-size:19px; margin:22px 0 8px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:12px 0;
          box-shadow:0 1px 3px rgba(20,32,26,.05); }
  .teams { font-size:19px; font-weight:bold; }
  .when { font-family:Helvetica,Arial,sans-serif; font-size:12px; color:var(--mut); }
  .bar { display:flex; height:10px; border-radius:6px; overflow:hidden; margin:10px 0 6px; border:1px solid var(--line); }
  .bar .h { background:var(--green); } .bar .d { background:#d8d2c2; } .bar .a { background:var(--gold); }
  .nums { font-family:Helvetica,Arial,sans-serif; font-size:13px; }
  .nums b { color:var(--green); }
  .scores { font-family:Helvetica,Arial,sans-serif; font-size:13px; color:var(--mut); margin-top:4px; }
  a { color:var(--green); }
  .fav { display:inline-block; background:var(--green); color:#f3ead3; border-radius:20px;
         padding:2px 10px; font-family:Helvetica,Arial,sans-serif; font-size:12px; margin-left:8px; }
  table { width:100%; border-collapse:collapse; font-family:Helvetica,Arial,sans-serif; font-size:13px; }
  th, td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; }
  th { color:var(--mut); font-weight:normal; font-size:11px; text-transform:uppercase; letter-spacing:.5px; }
  td.r, th.r { text-align:right; }
  .elo { font-weight:bold; color:var(--green); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:640px){ .grid{ grid-template-columns:1fr; } }
  footer { max-width:900px; margin:0 auto; padding:0 14px 30px; font-family:Helvetica,Arial,sans-serif;
           font-size:12px; color:var(--mut); }
"""

HOME = """
<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Premier Lig Bahis Modeli</title><style>""" + CSS + """</style></head><body>
<header>
  <h1>⚽ Premier Lig Bahis Modeli</h1>
  <p>Elo gücü + son 10 maç formu + xG Poisson · {{ train_matches }} maçla eğitildi · son eğitim: {{ trained_at }}</p>
</header>
<main>
  <h2>♟️ Elo Güç Tablosu</h2>
  <div class="card">
    <table>
      <tr><th>#</th><th>Takım</th><th class="r">Elo</th><th>Son 10</th>
          <th class="r">xG farkı</th><th class="r">Puan/maç</th></tr>
      {% for r in elo_table %}
      <tr><td>{{ loop.index }}</td><td>{{ r.name }}</td>
          <td class="r elo">{{ "%.0f"|format(r.elo) }}</td>
          <td>{{ r.chips|safe }}</td>
          <td class="r">{{ "%+.2f"|format(r.xg_diff) }}</td>
          <td class="r">{{ "%.2f"|format(r.ppg) }}</td></tr>
      {% endfor %}
    </table>
    <p style="font-family:Helvetica,Arial,sans-serif;font-size:12px;color:var(--mut);margin:8px 0 0">
      Herkes sezona 1500 Elo ile başladı. Güçlü takım zayıfı yenerse az,
      zayıf güçlüyü yenerse çok puan kazanır; gol farkı ve ev avantajı da hesaba katılır.</p>
  </div>

  <h2>{{ gw }}. hafta tahminleri</h2>
  {% for m in matches %}
  <div class="card">
    <div class="when">{{ m.when }}</div>
    <div class="teams"><a href="/mac/{{ m.home_id }}/{{ m.away_id }}">{{ m.home }} – {{ m.away }}</a>
      <span class="fav">Favori: {{ m.fav }}</span></div>
    <div class="nums">Elo: <b>{{ "%.0f"|format(m.elo_home) }}</b> – <b>{{ "%.0f"|format(m.elo_away) }}</b>
      · Beklenen gol: {{ "%.2f"|format(m.xg_home) }} – {{ "%.2f"|format(m.xg_away) }}</div>
    <div class="bar">
      <div class="h" style="width:{{ m.p_home * 100 }}%"></div>
      <div class="d" style="width:{{ m.p_draw * 100 }}%"></div>
      <div class="a" style="width:{{ m.p_away * 100 }}%"></div>
    </div>
    <div class="nums">1 <b>{{ pct(m.p_home) }}</b> · X <b>{{ pct(m.p_draw) }}</b> · 2 <b>{{ pct(m.p_away) }}</b></div>
    <div class="scores">Skorlar: {% for s in m.top_scores %}{{ s[0] }}-{{ s[1] }} ({{ pct(s[2]) }}){% if not loop.last %}, {% endif %}{% endfor %}
      · KG Var {{ pct(m.btts) }} · 2.5 Üst {{ pct(m.over25) }}</div>
  </div>
  {% endfor %}
</main>
<footer>Olasılıklar model tahminidir; bahis oranlarıyla karşılaştırılmadan "value" yorumu yapılmamalıdır.
Hiçbir model kazancı garanti etmez. · <a href="/refresh">Veriyi yenile</a></footer>
</body></html>
"""

DETAIL = """
<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ home }} – {{ away }} | Premier Lig Bahis Modeli</title><style>""" + CSS + """</style></head><body>
<header>
  <h1>⚽ {{ home }} – {{ away }}</h1>
  <p><a href="/">← Tüm tahminler</a> · {{ when }}</p>
</header>
<main>
  <div class="card">
    <div class="teams">Tahmin <span class="fav">Favori: {{ fav }}</span></div>
    <div class="nums">Elo: <b>{{ "%.0f"|format(p.elo.home_rating) }}</b> – <b>{{ "%.0f"|format(p.elo.away_rating) }}</b>
      (fark {{ "%+.0f"|format(p.elo.home_rating + 60 - p.elo.away_rating) }} ev avantajı dahil)</div>
    <div class="nums">Beklenen gol: <b>{{ "%.2f"|format(p.xg_home) }}</b> – <b>{{ "%.2f"|format(p.xg_away) }}</b></div>
    <div class="bar">
      <div class="h" style="width:{{ p.p_home * 100 }}%"></div>
      <div class="d" style="width:{{ p.p_draw * 100 }}%"></div>
      <div class="a" style="width:{{ p.p_away * 100 }}%"></div>
    </div>
    <div class="nums">1 <b>{{ pct(p.p_home) }}</b> · X <b>{{ pct(p.p_draw) }}</b> · 2 <b>{{ pct(p.p_away) }}</b></div>
    <div class="scores">Model kırılımı — Poisson: {{ pct(p.poisson.p_home) }}/{{ pct(p.poisson.p_draw) }}/{{ pct(p.poisson.p_away) }}
      · Elo: {{ pct(p.elo.p_home) }}/{{ pct(p.elo.p_draw) }}/{{ pct(p.elo.p_away) }} (karışım %70/%30)</div>
    <div class="scores">Skorlar: {% for s in p.top_scores %}{{ s[0] }}-{{ s[1] }} ({{ pct(s[2]) }}){% if not loop.last %}, {% endif %}{% endfor %}
      · KG Var {{ pct(p.btts) }} · 2.5 Üst {{ pct(p.over25) }}</div>
  </div>

  <h2>Son 10 maç analizi</h2>
  <div class="grid">
    {% for t in teams %}
    <div class="card">
      <div class="teams">{{ t.name }}</div>
      <div style="margin:6px 0">{{ t.chips|safe }}</div>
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


@app.route("/")
def index():
    ensure_fresh()
    s = _state
    pred, by_id, matches = s["pred"], s["by_id"], s["matches"]
    elo_table = []
    for t in sorted(by_id, key=lambda t: -pred.elo.ratings[t]):
        f = M.team_form(matches, t)
        elo_table.append({"name": by_id[t], "elo": pred.elo.ratings[t],
                          "chips": form_chips(f["form"]), "xg_diff": f["xg_diff"],
                          "ppg": f["ppg"]})
    gw_fixtures = M.next_gameweek(s["fixtures"])
    cards = []
    for f in gw_fixtures:
        p = pred.predict(f["home"], f["away"])
        fav = max((p["p_home"], by_id[f["home"]]), (p["p_draw"], "Beraberlik"),
                  (p["p_away"], by_id[f["away"]]))[1]
        cards.append({**p, "home": by_id[f["home"]], "away": by_id[f["away"]],
                      "home_id": f["home"], "away_id": f["away"],
                      "elo_home": p["elo"]["home_rating"],
                      "elo_away": p["elo"]["away_rating"],
                      "when": M.fmt_kickoff(f["kickoff"]), "fav": fav})
    return render_template_string(
        HOME, elo_table=elo_table, matches=cards,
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
    p = pred.predict(home_id, away_id)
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
                      "all": fa, "venue": fv, "venue_label": label})
    return render_template_string(DETAIL, home=by_id[home_id], away=by_id[away_id],
                                  p=p, fav=fav, when=when, teams=teams,
                                  pct=pct, num=num)


@app.route("/api/elo")
def api_elo():
    ensure_fresh()
    s = _state
    return jsonify([{"team": s["by_id"][t], "elo": round(s["pred"].elo.ratings[t], 1)}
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
    p = s["pred"].predict(h, a)
    return jsonify({"home": s["by_id"][h], "away": s["by_id"][a], **p,
                    "form_home": M.team_form(s["matches"], h),
                    "form_away": M.team_form(s["matches"], a)})


@app.route("/refresh")
def refresh():
    train(refresh=True)
    return redirect(url_for("index"))


if __name__ == "__main__":
    train()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
