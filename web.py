#!/usr/bin/env python3
"""
Premier Lig Bahis Modeli — web arayüzü (Altare'da çalışacak sürüm).

Sayfalar:
  /                     -> sıradaki haftanın fikstürü + tüm tahminler
  /mac/<ev>/<dep>       -> tek maçın detaylı tahmini (takım id'leri)
  /api/fixtures         -> JSON: sıradaki hafta maçları
  /api/predict?home=..&away=..  -> JSON: tek maç tahmini (takım adı veya id)
  /refresh              -> veriyi FPL API'den yeniler, modeli yeniden eğitir

Model açılışta eğitilir; veri 6 saatten eskiyse otomatik yenilenir.
"""

import os
import threading
from datetime import datetime, timezone

from flask import Flask, jsonify, redirect, render_template_string, request, url_for

import model as M

app = Flask(__name__)

_state = {"model": None, "by_id": None, "by_name": None, "fixtures": [], "trained_at": None}
_lock = threading.Lock()


def train(refresh=False):
    data = M.load_data(refresh=refresh)
    by_id, by_name = M.team_maps(data)
    matches = M.played_matches(data)
    mdl = M.DixonColes(by_id.keys()).fit(matches)
    with _lock:
        _state.update(model=mdl, by_id=by_id, by_name=by_name,
                      fixtures=M.upcoming_fixtures(data),
                      trained_at=datetime.now(timezone.utc),
                      train_matches=len(matches))
    return _state


def ensure_fresh():
    if _state["model"] is None:
        train()
        return
    age = (datetime.now(timezone.utc) - _state["trained_at"]).total_seconds()
    if age > 6 * 3600:
        train(refresh=True)


def pct(p):
    return f"%{p * 100:.1f}"


PAGE = """
<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Premier Lig Bahis Modeli</title>
<style>
  :root { --green:#0b3d2e; --gold:#c9a45c; --ink:#14201a; --mut:#5c6b62; --line:#e3e8e2; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:Georgia,'Times New Roman',serif; background:#f7f5ef; color:var(--ink); }
  header { background:var(--green); color:#f3ead3; padding:22px 18px 16px; }
  header h1 { margin:0; font-size:24px; letter-spacing:.4px; }
  header p { margin:6px 0 0; font-family:Helvetica,Arial,sans-serif; font-size:13px; color:#cfe0d4; }
  main { max-width:860px; margin:0 auto; padding:18px 14px 40px; }
  .card { background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:12px 0;
          box-shadow:0 1px 3px rgba(20,32,26,.05); }
  .teams { font-size:19px; font-weight:bold; }
  .when { font-family:Helvetica,Arial,sans-serif; font-size:12px; color:var(--mut); }
  .bar { display:flex; height:10px; border-radius:6px; overflow:hidden; margin:10px 0 6px; border:1px solid var(--line); }
  .bar .h { background:var(--green); } .bar .d { background:#d8d2c2; } .bar .a { background:var(--gold); }
  .nums { font-family:Helvetica,Arial,sans-serif; font-size:13px; color:var(--ink); }
  .nums b { color:var(--green); }
  .scores { font-family:Helvetica,Arial,sans-serif; font-size:13px; color:var(--mut); margin-top:4px; }
  a { color:var(--green); }
  .fav { display:inline-block; background:var(--green); color:#f3ead3; border-radius:20px;
         padding:2px 10px; font-family:Helvetica,Arial,sans-serif; font-size:12px; margin-left:8px; }
  footer { max-width:860px; margin:0 auto; padding:0 14px 30px; font-family:Helvetica,Arial,sans-serif;
           font-size:12px; color:var(--mut); }
</style></head><body>
<header>
  <h1>⚽ Premier Lig Bahis Modeli</h1>
  <p>Poisson + Dixon-Coles · {{ train_matches }} maçla eğitildi · son eğitim: {{ trained_at }}</p>
</header>
<main>
  <h2 style="font-size:18px;">{{ gw }}. hafta tahminleri</h2>
  {% for m in matches %}
  <div class="card">
    <div class="when">{{ m.when }}</div>
    <div class="teams">{{ m.home }} – {{ m.away }}<span class="fav">Favori: {{ m.fav }}</span></div>
    <div class="bar">
      <div class="h" style="width:{{ m.p_home * 100 }}%"></div>
      <div class="d" style="width:{{ m.p_draw * 100 }}%"></div>
      <div class="a" style="width:{{ m.p_away * 100 }}%"></div>
    </div>
    <div class="nums">1 <b>{{ pct(m.p_home) }}</b> · X <b>{{ pct(m.p_draw) }}</b> · 2 <b>{{ pct(m.p_away) }}</b>
      · Beklenen gol: {{ "%.2f"|format(m.xg_home) }} – {{ "%.2f"|format(m.xg_away) }}</div>
    <div class="scores">Skorlar: {% for s in m.top_scores %}{{ s[0] }}-{{ s[1] }} ({{ pct(s[2]) }}){% if not loop.last %}, {% endif %}{% endfor %}
      · KG Var {{ pct(m.btts) }} · 2.5 Üst {{ pct(m.over25) }}</div>
  </div>
  {% endfor %}
</main>
<footer>Olasılıklar model tahminidir; bahis oranlarıyla karşılaştırılmadan "value" yorumu yapılmamalıdır.
Hiçbir model kazancı garanti etmez. · <a href="/refresh">Veriyi yenile</a></footer>
</body></html>
"""


@app.route("/")
def index():
    ensure_fresh()
    s = _state
    gw_fixtures = M.next_gameweek(s["fixtures"])
    matches = []
    for f in gw_fixtures:
        p = s["model"].predict(f["home"], f["away"])
        fav = max((p["p_home"], s["by_id"][f["home"]]),
                  (p["p_draw"], "Beraberlik"),
                  (p["p_away"], s["by_id"][f["away"]]))[1]
        matches.append({**p, "home": s["by_id"][f["home"]], "away": s["by_id"][f["away"]],
                        "when": M.fmt_kickoff(f["kickoff"]), "fav": fav})
    return render_template_string(
        PAGE, matches=matches, gw=gw_fixtures[0]["gw"] if gw_fixtures else "-",
        train_matches=s["train_matches"],
        trained_at=s["trained_at"].astimezone().strftime("%d.%m %H:%M"), pct=pct)


@app.route("/api/fixtures")
def api_fixtures():
    ensure_fresh()
    s = _state
    gw_fixtures = M.next_gameweek(s["fixtures"])
    return jsonify([{"home": s["by_id"][f["home"]], "away": s["by_id"][f["away"]],
                     "kickoff": f["kickoff"], "gw": f["gw"]} for f in gw_fixtures])


@app.route("/api/predict")
def api_predict():
    ensure_fresh()
    s = _state
    h = M.resolve_team(request.args.get("home", ""), s["by_name"])
    a = M.resolve_team(request.args.get("away", ""), s["by_name"])
    if h is None or a is None:
        return jsonify({"error": "Takım bulunamadı",
                        "teams": list(s["by_id"].values())}), 400
    p = s["model"].predict(h, a)
    return jsonify({"home": s["by_id"][h], "away": s["by_id"][a], **p})


@app.route("/refresh")
def refresh():
    train(refresh=True)
    return redirect(url_for("index"))


if __name__ == "__main__":
    train()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
