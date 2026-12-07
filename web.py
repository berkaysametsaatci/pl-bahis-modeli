#!/usr/bin/env python3
"""
Premier Lig Bahis Modeli v4 — profesyonel web arayüzü.

Sayfalar:
  /                          -> value fırsatları, öneriler, fikstür,
                                puan durumu, Elo tablosu, strateji testi
  /mac/<ev_id>/<dep_id>      -> maç detayı: market tahtası, oran/value,
                                sakatlıklar, H2H, hava, kupon + Kelly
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
          "fixtures": [], "odds": {}, "h2h": {}, "injuries": {},
          "table": [], "backtest": None, "value_bt": None, "trained_at": None}
_lock = threading.Lock()


def compute_table(matches, by_id):
    table = {t: {"o": 0, "g": 0, "b": 0, "m": 0, "gf": 0, "ga": 0, "p": 0}
             for t in by_id}
    for m in matches:
        h, a = table[m["home"]], table[m["away"]]
        h["o"] += 1; a["o"] += 1
        h["gf"] += m["hg"]; h["ga"] += m["ag"]
        a["gf"] += m["ag"]; a["ga"] += m["hg"]
        if m["hg"] > m["ag"]:
            h["g"] += 1; h["p"] += 3; a["m"] += 1
        elif m["hg"] == m["ag"]:
            h["b"] += 1; a["b"] += 1; h["p"] += 1; a["p"] += 1
        else:
            a["g"] += 1; a["p"] += 3; h["m"] += 1
    order = sorted(table, key=lambda t: (-table[t]["p"],
                                         -(table[t]["gf"] - table[t]["ga"]),
                                         -table[t]["gf"]))
    return ([{"name": by_id[t], **table[t],
              "av": table[t]["gf"] - table[t]["ga"]} for t in order], order)


def train(refresh=False):
    fpl, rows, odds_rows, prev_rows = M.load_data(refresh=refresh)
    by_id, by_name, name_to_id = M.team_maps(fpl)
    matches = M.supplement_with_fpl(M.parse_matches(rows, name_to_id), fpl, by_id)
    pred = M.Predictor(by_id.keys()).fit(matches)
    injuries = M.injury_report(fpl.get("players", []), by_id.keys())
    pred.set_injuries(injuries)
    table_rows, table_order = compute_table(matches, by_id)
    with _lock:
        _state.update(
            pred=pred, by_id=by_id, by_name=by_name, matches=matches,
            fixtures=M.upcoming_fixtures(fpl),
            odds=M.parse_odds(odds_rows, name_to_id),
            h2h=M.parse_h2h(prev_rows, matches, name_to_id),
            injuries=injuries, table=table_rows, table_order=table_order,
            backtest=M.backtest(matches, by_id.keys()),
            value_bt=M.value_backtest(matches, by_id.keys()),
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
  .pick.value { border-top-color:#1d7a4f; background:#f4faf5; }
  .pick .match { font-size:11px; color:var(--mut); text-transform:uppercase; letter-spacing:.5px; }
  .pick .market { font-family:Georgia,serif; font-size:17px; margin:3px 0; }
  .pick .meta { font-size:12.5px; font-variant-numeric:tabular-nums; }
  .badge { display:inline-block; border-radius:12px; padding:1px 8px; font-size:10px;
           letter-spacing:.5px; font-weight:bold; vertical-align:1px; }
  .b-strong { background:var(--green); color:#f3ead3; }
  .b-mid { background:#efe6cf; color:var(--gold2); border:1px solid var(--gold); }
  .b-weak { background:#f0f0ea; color:var(--mut); border:1px solid var(--line); }
  .b-value { background:#1d7a4f; color:#fff; }
  .mkt { width:100%; }
  .mkt td.bar-cell { width:34%; }
  .pbar { height:7px; background:#eef1ea; border-radius:4px; overflow:hidden; }
  .pbar i { display:block; height:100%; background:var(--green); }
  tr.rec td { background:#fbf6e7; }
  tr.rec td:first-child { border-left:3px solid var(--gold); }
  tr.val td { background:#eef7f0; }
  tr.val td:first-child { border-left:3px solid #1d7a4f; }
  .group-title { font-family:Georgia,serif; font-size:16px; margin:16px 0 6px; color:var(--green); }
  .mini { display:flex; gap:8px; flex-wrap:wrap; margin-top:9px; }
  .mini > span { background:#f4f2ea; border:1px solid var(--line); border-radius:8px;
               padding:4px 9px; font-size:12px; font-variant-numeric:tabular-nums; }
  .mini b { color:var(--green); }
  .warn { color:#b0483e; font-size:12px; margin-top:6px; }
  .coupon { position:sticky; bottom:10px; background:var(--green); color:#f3ead3;
            border-radius:12px; padding:12px 16px; margin-top:14px; font-size:13px;
            box-shadow:0 4px 14px rgba(11,61,46,.35); }
  .coupon b { color:#fff; }
  input[type=number] { width:90px; padding:5px 7px; border:1px solid var(--line);
            border-radius:6px; font-size:13px; font-variant-numeric:tabular-nums; }
  .tabs { display:flex; gap:6px; margin:10px 0 8px; flex-wrap:wrap; }
  .tab-btn { background:#f4f2ea; border:1px solid var(--line); border-radius:16px;
             padding:4px 12px; font-size:12px; cursor:pointer; font-family:inherit; }
  .tab-btn.active { background:var(--green); color:#f3ead3; border-color:var(--green); }
  .tab-pane { display:none; }
  .tab-pane.active { display:block; }
  .res { display:inline-block; width:18px; height:18px; line-height:18px; text-align:center;
         border-radius:4px; color:#fff; font-size:10.5px; font-weight:bold; }
  .res-G { background:#1d7a4f; } .res-B { background:#a8923f; } .res-M { background:#b0483e; }
  .sumstrip { display:flex; gap:7px; flex-wrap:wrap; margin:6px 0 10px; }
  .sumstrip span { background:#fbf6e7; border:1px solid #eadfbe; border-radius:8px;
                   padding:4px 9px; font-size:12px; font-variant-numeric:tabular-nums; }
  .sumstrip b { color:var(--green); }
  footer { max-width:980px; margin:0 auto; padding:0 14px 32px; font-size:12px; color:var(--mut); }
"""

HOME = """
<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Premier Lig Bahis Modeli</title><style>""" + CSS + """</style></head><body>
<header>
  <h1>Premier Lig <i>Bahis Modeli</i></h1>
  <p>Elo gücü · son 10 maç formu · xG Poisson · canlı oran value analizi · sakatlık düzeltmesi</p>
  <div class="strip">
    <span>Eğitim: <b>{{ train_matches }} maç</b></span>
    <span>Backtest isabeti: <b>%{{ "%.1f"|format(bt.accuracy) }}</b></span>
    <span>Log-loss: <b>{{ "%.3f"|format(bt.logloss) }}</b></span>
    <span>Value stratejisi ROI: <b>%{{ "%+.1f"|format(vb.roi) }}</b> ({{ vb.total_bets }} bahis)</span>
    <span>Son güncelleme: <b>{{ trained_at }}</b></span>
  </div>
</header>
<main>
  <h2>Value Fırsatları<span class="rule"></span></h2>
  <p class="sub">Şirket oranının (en iyi oran) modelin adil oranının üzerinde olduğu seçimler.
  EV, birim bahis başına beklenen getiridir; Kelly, kasa yüzdesi önerisidir (çeyrek Kelly güvenli taraftır).</p>
  {% if value_picks %}
  <div class="picks">
    {% for pk in value_picks %}
    <div class="pick value">
      <div class="match"><a href="/mac/{{ pk.home_id }}/{{ pk.away_id }}">{{ pk.home }} – {{ pk.away }}</a> · {{ pk.when }}</div>
      <div class="market">{{ pk.market }}</div>
      <div class="meta">Model <b>{{ pct(pk.p) }}</b> · adil <b>{{ pk.fair }}</b> · oran <b>{{ pk.price }}</b><br>
      EV <b>%{{ "%+.1f"|format(pk.ev * 100) }}</b> · Kelly %{{ "%.1f"|format(pk.quarter_kelly * 100) }}
      <span class="badge b-value">VALUE</span></div>
    </div>
    {% endfor %}
  </div>
  {% else %}
  <div class="card">Bu haftanın oranları henüz yayınlanmadı ya da model hiçbir seçimde %5 üzeri değer görmüyor.
  Oranlar güncellenince bu bölüm otomatik dolar.</div>
  {% endif %}

  <h2>Haftanın Önerileri<span class="rule"></span></h2>
  <p class="sub">Modelin bu hafta en yüksek olasılık verdiği seçimler (adil oran = 1/olasılık).</p>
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
      <span class="fav">Favori: {{ m.fav }}</span>
      {% if m.has_value %}<span class="badge b-value">VALUE VAR</span>{% endif %}</div>
    <div class="nums">Elo <b>{{ "%.0f"|format(m.elo_home) }}</b> – <b>{{ "%.0f"|format(m.elo_away) }}</b>
      · Beklenen gol <b>{{ "%.2f"|format(m.xg_home) }} – {{ "%.2f"|format(m.xg_away) }}</b>
      · Korner <b>{{ "%.1f"|format(m.corners_total) }}</b> · Kart <b>{{ "%.1f"|format(m.cards_total) }}</b></div>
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
    {% if m.absentees %}<div class="warn">⚠ Eksikler: {{ m.absentees }}</div>{% endif %}
    <div class="scores">Skorlar: {% for s in m.top_scores %}{{ s[0] }}-{{ s[1] }} ({{ pct(s[2]) }}){% if not loop.last %}, {% endif %}{% endfor %}
      · KG Var {{ pct(m.btts) }} · 2.5 Üst {{ pct(m.over25) }}</div>
  </div>
  {% endfor %}

  <h2>Puan Durumu<span class="rule"></span></h2>
  <div class="card">
    <table>
      <tr><th>#</th><th>Takım</th><th class="r">O</th><th class="r">G</th><th class="r">B</th>
          <th class="r">M</th><th class="r">Gol</th><th class="r">AV</th><th class="r">Puan</th></tr>
      {% for r in table %}
      <tr><td>{{ loop.index }}</td><td>{{ r.name }}</td>
          <td class="r">{{ r.o }}</td><td class="r">{{ r.g }}</td><td class="r">{{ r.b }}</td>
          <td class="r">{{ r.m }}</td><td class="r">{{ r.gf }}-{{ r.ga }}</td>
          <td class="r">{{ "%+d"|format(r.av) }}</td><td class="r elo">{{ r.p }}</td></tr>
      {% endfor %}
    </table>
  </div>

  <h2>Elo Güç Tablosu<span class="rule"></span></h2>
  <p class="sub">Herkes sezona 1500 Elo ile başladı; güçlü zayıfı yenerse az, zayıf güçlüyü yenerse çok puan alır.
  Trend sütunu son 5 maçtaki Elo değişimidir. Elo, puan tablosundan farklıdır: rakip gücünü ve gol farkını da tartar.</p>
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

  <h2>Strateji Testi<span class="rule"></span></h2>
  <div class="card">
    <p style="margin:0">Son {{ vb.weeks }} haftada, kapanış oranlarına karşı modelin %5 üzeri değer gördüğü
    her seçime 1 birim oynansaydı: <b>{{ vb.total_bets }} bahis</b>,
    <b>{{ "%+.2f"|format(vb.total_profit) }} birim</b> kâr/zarar, ROI <b>%{{ "%+.1f"|format(vb.roi) }}</b>
    (MS: {{ vb.bets }} bahis, {{ "%+.2f"|format(vb.profit) }}; Alt/Üst: {{ vb.bets_ou }} bahis, {{ "%+.2f"|format(vb.profit_ou) }}).</p>
    <p class="scores">Not: {{ vb.total_bets }} bahis küçük bir örneklemdir; geçmiş ROI gelecek kazancı garanti etmez.</p>
  </div>
</main>
<footer>Olasılıklar model tahminidir; hiçbir model kazancı garanti etmez. · <a href="/refresh">Veriyi yenile</a></footer>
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
    <span>Korner: <b>{{ "%.1f"|format(corners.expected_home) }} – {{ "%.1f"|format(corners.expected_away) }}</b></span>
    <span>Kart: <b>{{ "%.1f"|format(cards.expected_total) }}</b></span>
    <span>Şut: <b>{{ "%.1f"|format(shots.expected_total) }}</b></span>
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
      · Elo: {{ pct(p.elo.p_home) }}/{{ pct(p.elo.p_draw) }}/{{ pct(p.elo.p_away) }} (karışım %70/%30, sakatlık düzeltmeli)</div>
    <div class="mini" id="recs">
      {% for r in recommendations %}
      <span><label><input type="checkbox" class="pick-box" data-p="{{ r.p }}" data-name="{{ r.market }}">
      ★ {{ r.market }} <b>{{ pct(r.p) }}</b> · adil {{ r.fair_odds }}
      <span class="badge {{ r.badge_class }}">{{ r.confidence }}</span></label></span>
      {% endfor %}
    </div>
    <div class="coupon" id="coupon" style="display:none"></div>
  </div>

  {% if value_rows %}
  <h2>Oran &amp; Value<span class="rule"></span></h2>
  <div class="card" style="padding:6px 14px">
    <table class="mkt">
      <tr><th>Seçim</th><th class="r">Model</th><th class="r">Adil</th><th class="r">Ort. oran</th>
          <th class="r">En iyi</th><th class="r">EV</th><th class="r">Çeyrek Kelly</th></tr>
      {% for v in value_rows %}
      <tr class="{{ 'val' if v.is_value else '' }}">
        <td>{{ v.market }}{% if v.is_value %} <span class="badge b-value">VALUE</span>{% endif %}</td>
        <td class="r">{{ pct(v.p) }}</td><td class="r">{{ v.fair }}</td>
        <td class="r">{{ v.avg_odds or "—" }}</td><td class="r">{{ v.max_odds or "—" }}</td>
        <td class="r {{ 'up' if v.ev > 0 else 'down' }}">%{{ "%+.1f"|format(v.ev * 100) }}</td>
        <td class="r">%{{ "%.1f"|format(v.quarter_kelly * 100) }}</td></tr>
      {% endfor %}
    </table>
    <p class="scores" style="padding:6px 2px">Kendi oranını dene:
      olasılık <input type="number" id="kp" step="0.1" min="1" max="99" placeholder="örn. 62"> %
      oran <input type="number" id="ko" step="0.01" min="1.01" placeholder="örn. 1.85">
      <span id="kout" class="nums"></span></p>
  </div>
  {% endif %}

  <h2>Market Tahtası<span class="rule"></span></h2>
  <p class="sub">Altın çizgili satırlar modelin önerileridir. Adil oran = 1/olasılık.</p>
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

  <h2>Maç Bağlamı<span class="rule"></span></h2>
  <div class="grid">
    <div class="card">
      <div class="teams">Sakatlıklar &amp; Eksikler</div>
      {% for t in teams %}
      <p style="margin:8px 0 2px"><b>{{ t.name }}</b></p>
      {% if t.absentees %}
      <table>
        {% for a in t.absentees %}
        <tr><td>{{ a.name }}</td><td class="r">%{{ a.chance }}</td>
            <td class="scores">{{ a.news }}</td></tr>
        {% endfor %}
      </table>
      {% else %}<p class="scores">Düzenli oynayanlarda eksik yok.</p>{% endif %}
      {% endfor %}
      <p class="scores">Yüzde, oyuncunun oynama ihtimalidir; model beklenen golü buna göre düzeltir.</p>
    </div>
    <div class="card">
      <div class="teams">Dinlenme · Hakem · Hava</div>
      <table>
        <tr><td>{{ home }} dinlenme</td><td class="r">{{ rest_h.rest_days }} gün (son 14 günde {{ rest_h.last14 }} maç)</td></tr>
        <tr><td>{{ away }} dinlenme</td><td class="r">{{ rest_a.rest_days }} gün (son 14 günde {{ rest_a.last14 }} maç)</td></tr>
        <tr><td>Hakem</td><td class="r">{{ referee.name or "henüz belli değil" }}{% if referee.info %} · maç başı {{ "%.1f"|format(referee.info.avg_cards) }} kart ({{ referee.info.matches }} maç){% endif %}</td></tr>
        <tr><td>Hava (maç saati)</td><td class="r">{% if weather %}{{ weather.temp }}°C · rüzgar {{ weather.wind }} m/s{% if weather.precip is not none %} · yağış {{ weather.precip }} mm{% endif %}{% else %}tahmin yok{% endif %}</td></tr>
      </table>
      <div class="teams" style="margin-top:12px">Son Karşılaşmalar</div>
      {% if h2h %}
      <table>
        {% for g in h2h %}
        <tr><td>{{ g.date }}</td><td>{{ g.home_name }} – {{ g.away_name }}</td>
            <td class="r"><b>{{ g.hg }}-{{ g.ag }}</b></td></tr>
        {% endfor %}
      </table>
      {% else %}<p class="scores">Kayıtlı karşılaşma yok.</p>{% endif %}
    </div>
  </div>

  <h2>Analiz Motoru<span class="rule"></span></h2>
  <p class="sub">Ev sahibinin ev performansı ile deplasman takımının deplasman performansı,
  son 5 ve son 10 maç kırılımlarıyla.</p>
  <div class="card">
    <table>
      <tr><th></th><th class="r">{{ home }} (Evde)</th><th class="r">{{ away }} (Deplasmanda)</th></tr>
      <tr><td>Son 10: G-B-M</td><td class="r">{{ cmp_h.w }}-{{ cmp_h.d }}-{{ cmp_h.l }}</td><td class="r">{{ cmp_a.w }}-{{ cmp_a.d }}-{{ cmp_a.l }}</td></tr>
      <tr><td>Puan/maç</td><td class="r">{{ "%.2f"|format(cmp_h.ppg) }}</td><td class="r">{{ "%.2f"|format(cmp_a.ppg) }}</td></tr>
      <tr><td>Gol (attığı/yediği)</td><td class="r">{{ num(cmp_h.gf) }}/{{ num(cmp_h.ga) }}</td><td class="r">{{ num(cmp_a.gf) }}/{{ num(cmp_a.ga) }}</td></tr>
      <tr><td>xG (attığı/yediği)</td><td class="r">{{ num(cmp_h.xgf) }}/{{ num(cmp_h.xga) }}</td><td class="r">{{ num(cmp_a.xgf) }}/{{ num(cmp_a.xga) }}</td></tr>
      <tr><td>KG Var / 2.5 Üst</td><td class="r">{{ pct(cmp_h.btts) }} / {{ pct(cmp_h.over25) }}</td><td class="r">{{ pct(cmp_a.btts) }} / {{ pct(cmp_a.over25) }}</td></tr>
      <tr><td>Gol yemediği maç</td><td class="r">{{ pct(cmp_h.clean_sheet) }}</td><td class="r">{{ pct(cmp_a.clean_sheet) }}</td></tr>
      <tr><td>Korner ort.</td><td class="r">{{ num(cmp_h.corners, 1) }}</td><td class="r">{{ num(cmp_a.corners, 1) }}</td></tr>
    </table>
  </div>
  <div class="grid">
    {% for t in analysis %}
    <div class="card">
      <div class="teams">{{ t.name }}</div>
      <div style="margin:6px 0">{{ t.chips|safe }}</div>
      <div style="margin:4px 0 4px">{{ t.spark|safe }} <span class="scores">Elo seyri</span></div>
      <div class="tabs">
        <button class="tab-btn active" data-tab="g{{ loop.index }}">Genel Son 10</button>
        <button class="tab-btn" data-tab="v{{ loop.index }}">{{ t.venue_label }} Son 10</button>
        <button class="tab-btn" data-tab="k{{ loop.index }}">Kırılımlar</button>
      </div>
      <div class="tab-pane active" id="g{{ loop.index }}">
        <div class="sumstrip">
          <span>Son 10: <b>{{ t.genel.sum10.w }}G {{ t.genel.sum10.d }}B {{ t.genel.sum10.l }}M</b></span>
          <span>Puan/maç <b>{{ "%.2f"|format(t.genel.sum10.ppg) }}</b></span>
          <span>xG <b>{{ num(t.genel.sum10.xgf) }}/{{ num(t.genel.sum10.xga) }}</b></span>
          <span>KG <b>{{ pct(t.genel.sum10.btts) }}</b></span>
          <span>Son 5 Puan/maç <b>{{ "%.2f"|format(t.genel.sum5.ppg) }}</b></span>
        </div>
        <table>
          <tr><th>Tarih</th><th>Rakip</th><th></th><th class="r">Skor</th><th class="r">xG</th><th class="r">Şut</th><th class="r">Kor</th></tr>
          {% for g in t.genel.list %}
          <tr><td>{{ g.date }}</td><td>{{ g.opp_name }} <span class="scores">({{ g.venue }})</span></td>
              <td><span class="res res-{{ g.result }}">{{ g.result }}</span></td>
              <td class="r"><b>{{ g.gf }}-{{ g.ga }}</b></td>
              <td class="r">{{ num(g.xgf) }}-{{ num(g.xga) }}</td>
              <td class="r">{{ g.shots if g.shots is not none else "—" }}</td>
              <td class="r">{{ g.corners if g.corners is not none else "—" }}</td></tr>
          {% endfor %}
        </table>
      </div>
      <div class="tab-pane" id="v{{ loop.index }}">
        <div class="sumstrip">
          <span>Son 10: <b>{{ t.venue.sum10.w }}G {{ t.venue.sum10.d }}B {{ t.venue.sum10.l }}M</b></span>
          <span>Puan/maç <b>{{ "%.2f"|format(t.venue.sum10.ppg) }}</b></span>
          <span>xG <b>{{ num(t.venue.sum10.xgf) }}/{{ num(t.venue.sum10.xga) }}</b></span>
          <span>KG <b>{{ pct(t.venue.sum10.btts) }}</b></span>
          <span>Son 5 Puan/maç <b>{{ "%.2f"|format(t.venue.sum5.ppg) }}</b></span>
        </div>
        <table>
          <tr><th>Tarih</th><th>Rakip</th><th></th><th class="r">Skor</th><th class="r">xG</th><th class="r">Şut</th><th class="r">Kor</th></tr>
          {% for g in t.venue.list %}
          <tr><td>{{ g.date }}</td><td>{{ g.opp_name }}</td>
              <td><span class="res res-{{ g.result }}">{{ g.result }}</span></td>
              <td class="r"><b>{{ g.gf }}-{{ g.ga }}</b></td>
              <td class="r">{{ num(g.xgf) }}-{{ num(g.xga) }}</td>
              <td class="r">{{ g.shots if g.shots is not none else "—" }}</td>
              <td class="r">{{ g.corners if g.corners is not none else "—" }}</td></tr>
          {% endfor %}
        </table>
      </div>
      <div class="tab-pane" id="k{{ loop.index }}">
        <table>
          <tr><th>Yarı kırılımı</th><th class="r">Attığı</th><th class="r">Yediği</th></tr>
          <tr><td>1. yarı (maç başı)</td><td class="r">{{ num(t.halves.h1_for) }}</td><td class="r">{{ num(t.halves.h1_against) }}</td></tr>
          <tr><td>2. yarı (maç başı)</td><td class="r">{{ num(t.halves.h2_for) }}</td><td class="r">{{ num(t.halves.h2_against) }}</td></tr>
        </table>
        <table style="margin-top:10px">
          <tr><th>Rakip gücü</th><th class="r">G-B-M</th><th class="r">Puan/maç</th><th class="r">xG farkı</th></tr>
          <tr><td>Üst yarı rakipler</td><td class="r">{{ t.strength.vs_top.w }}-{{ t.strength.vs_top.d }}-{{ t.strength.vs_top.l }}</td>
              <td class="r">{{ "%.2f"|format(t.strength.vs_top.ppg) }}</td><td class="r">{{ "%+.2f"|format(t.strength.vs_top.xgf - t.strength.vs_top.xga) }}</td></tr>
          <tr><td>Alt yarı rakipler</td><td class="r">{{ t.strength.vs_bottom.w }}-{{ t.strength.vs_bottom.d }}-{{ t.strength.vs_bottom.l }}</td>
              <td class="r">{{ "%.2f"|format(t.strength.vs_bottom.ppg) }}</td><td class="r">{{ "%+.2f"|format(t.strength.vs_bottom.xgf - t.strength.vs_bottom.xga) }}</td></tr>
        </table>
        <div class="sumstrip" style="margin-top:10px">
          <span>Gol yemediği <b>{{ pct(t.genel.sum10.clean_sheet) }}</b></span>
          <span>Gol atamadığı <b>{{ pct(t.genel.sum10.failed_score) }}</b></span>
          <span>2.5 Üst <b>{{ pct(t.genel.sum10.over25) }}</b></span>
          <span>Kart ort. <b>{{ num(t.genel.sum10.cards, 1) }}</b></span>
        </div>
      </div>
    </div>
    {% endfor %}
  </div>
</main>
<footer>Olasılıklar model tahminidir; hiçbir model kazancı garanti etmez.</footer>
<script>
document.querySelectorAll('.tab-btn').forEach(function(btn){
  btn.addEventListener('click', function(){
    var card = btn.closest('.card');
    card.querySelectorAll('.tab-btn').forEach(function(b){b.classList.remove('active');});
    card.querySelectorAll('.tab-pane').forEach(function(p){p.classList.remove('active');});
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  });
});
function updCoupon(){
  var boxes=document.querySelectorAll('.pick-box:checked'), el=document.getElementById('coupon');
  if(!boxes.length){el.style.display='none';return;}
  var p=1,names=[];
  boxes.forEach(function(b){p*=parseFloat(b.dataset.p);names.push(b.dataset.name);});
  el.style.display='block';
  el.innerHTML='Kupon: <b>'+names.join(' + ')+'</b><br>Kombine olasılık: <b>%'+(p*100).toFixed(1)+'</b> · Adil oran: <b>'+(1/p).toFixed(2)+'</b> <span style="opacity:.8">(seçimler bağımsız varsayıldı)</span>';
}
document.querySelectorAll('.pick-box').forEach(function(b){b.addEventListener('change',updCoupon);});
function updKelly(){
  var p=parseFloat(document.getElementById('kp').value)/100, o=parseFloat(document.getElementById('ko').value), out=document.getElementById('kout');
  if(!p||!o||o<=1){out.textContent='';return;}
  var ev=p*o-1, k=Math.max(0,ev/(o-1));
  out.innerHTML=' → EV <b>%'+(ev*100).toFixed(1)+'</b> · Çeyrek Kelly: kasanın <b>%'+(k*25).toFixed(1)+'</b>\'i';
}
['kp','ko'].forEach(function(id){var e=document.getElementById(id); if(e) e.addEventListener('input',updKelly);});
</script>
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
    card_rows = []
    for line in (2.5, 3.5, 4.5, 5.5, 6.5):
        card_rows += pair(f"Kart {line}", f"Kart Üst {line}", f"Kart Alt {line}")
    groups.append({"title": "Kart", "rows": card_rows})
    shot_rows = []
    for line in (19.5, 21.5, 23.5, 25.5, 27.5):
        shot_rows += pair(f"Şut {line}", f"Şut Üst {line}", f"Şut Alt {line}")
    for k in sorted(m):
        if k.startswith("Ev Şut Üst") or k.startswith("Dep Şut Üst"):
            shot_rows.append(row(k))
    groups.append({"title": "Şut", "rows": shot_rows})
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


def absentee_summary(injuries, home_id, away_id, by_id):
    parts = []
    for tid in (home_id, away_id):
        names = [a["name"] for a in injuries.get(tid, {}).get("absentees", [])
                 if a["chance"] < 75][:3]
        if names:
            parts.append(f"{by_id[tid]}: {', '.join(names)}")
    return " · ".join(parts)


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
    cards, all_picks, value_picks = [], [], []
    for f in gw_fixtures:
        odds = s["odds"].get((f["home"], f["away"]))
        mk = M.markets(pred, f["home"], f["away"], odds=odds)
        p = mk["prediction"]
        fav = max((p["p_home"], by_id[f["home"]]), (p["p_draw"], "Beraberlik"),
                  (p["p_away"], by_id[f["away"]]))[1]
        recs = enrich_recs(mk["recommendations"])
        vrows = M.value_rows(mk, odds)
        has_value = any(v["is_value"] for v in vrows)
        cards.append({**p, "home": by_id[f["home"]], "away": by_id[f["away"]],
                      "home_id": f["home"], "away_id": f["away"],
                      "elo_home": p["elo"]["home_rating"],
                      "elo_away": p["elo"]["away_rating"],
                      "corners_total": mk["corners"]["expected_total"],
                      "cards_total": mk["cards"]["expected_total"],
                      "recommendations": recs, "has_value": has_value,
                      "absentees": absentee_summary(s["injuries"], f["home"],
                                                    f["away"], by_id),
                      "when": M.fmt_kickoff(f["kickoff"]), "fav": fav})
        for r in recs:
            all_picks.append({**r, "home": by_id[f["home"]], "away": by_id[f["away"]],
                              "home_id": f["home"], "away_id": f["away"],
                              "when": M.fmt_kickoff(f["kickoff"])})
        for v in vrows:
            if v["is_value"]:
                value_picks.append({**v, "home": by_id[f["home"]],
                                    "away": by_id[f["away"]],
                                    "home_id": f["home"], "away_id": f["away"],
                                    "when": M.fmt_kickoff(f["kickoff"])})
    top_picks = sorted(all_picks, key=lambda r: -r["p"])[:8]
    value_picks = sorted(value_picks, key=lambda v: -v["ev"])[:8]
    return render_template_string(
        HOME, elo_table=elo_table, matches=cards, top_picks=top_picks,
        value_picks=value_picks, table=s["table"], bt=s["backtest"],
        vb=s["value_bt"],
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
    odds = s["odds"].get((home_id, away_id))
    mk = M.markets(pred, home_id, away_id, odds=odds)
    p = mk["prediction"]
    fav = max((p["p_home"], by_id[home_id]), (p["p_draw"], "Beraberlik"),
              (p["p_away"], by_id[away_id]))[1]
    when, kickoff = "", None
    for f in s["fixtures"]:
        if f["home"] == home_id and f["away"] == away_id:
            when = M.fmt_kickoff(f["kickoff"])
            kickoff = f["kickoff"]
            break
    teams = []
    for tid, venue, label in [(home_id, "home", "Evde"), (away_id, "away", "Deplasmanda")]:
        fa = M.team_form(matches, tid)
        fv = M.team_form(matches, tid, venue=venue)
        teams.append({"name": by_id[tid], "chips": form_chips(fa["form"]),
                      "spark": sparkline(pred, tid),
                      "absentees": s["injuries"].get(tid, {}).get("absentees", []),
                      "all": fa, "venue": fv, "venue_label": label})

    def named(lst):
        return [{**g, "opp_name": by_id[g["opponent"]]} for g in lst]

    analysis = []
    for tid, venue, label in [(home_id, "home", "Evde"), (away_id, "away", "Deplasmanda")]:
        g10 = M.team_match_list(matches, tid, 10)
        v10 = M.team_match_list(matches, tid, 10, venue=venue)
        analysis.append({
            "name": by_id[tid],
            "chips": form_chips(M.list_summary(g10)["form"]),
            "spark": sparkline(pred, tid),
            "venue_label": label,
            "genel": {"list": named(g10), "sum10": M.list_summary(g10),
                      "sum5": M.list_summary(g10[:5])},
            "venue": {"list": named(v10), "sum10": M.list_summary(v10),
                      "sum5": M.list_summary(v10[:5])},
            "halves": M.half_splits(matches, tid),
            "strength": M.strength_split(matches, tid, s["table_order"]),
        })
    h2h_key = tuple(sorted((home_id, away_id)))
    h2h = [{"home_name": by_id[g["home"]], "away_name": by_id[g["away"]],
            "hg": g["hg"], "ag": g["ag"], "date": g["date"]}
           for g in s["h2h"].get(h2h_key, [])][-5:][::-1]
    weather = M.fetch_weather(by_id[home_id], kickoff) if kickoff else None
    return render_template_string(
        DETAIL, home=by_id[home_id], away=by_id[away_id], p=p, fav=fav,
        when=when, teams=teams, groups=market_groups(mk),
        analysis=analysis, cmp_h=analysis[0]["venue"]["sum10"],
        cmp_a=analysis[1]["venue"]["sum10"],
        recommendations=enrich_recs(mk["recommendations"]),
        corners=mk["corners"], cards=mk["cards"], shots=mk["shots"],
        ht=mk["ht_expected"], value_rows=M.value_rows(mk, odds),
        referee=mk["referee"], h2h=h2h, weather=weather,
        rest_h=M.rest_info(matches, home_id, kickoff) if kickoff else {"rest_days": "—", "last14": 0},
        rest_a=M.rest_info(matches, away_id, kickoff) if kickoff else {"rest_days": "—", "last14": 0},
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
    odds = s["odds"].get((h, a))
    mk = M.markets(s["pred"], h, a, odds=odds)
    return jsonify({"home": s["by_id"][h], "away": s["by_id"][a],
                    **mk["prediction"], "markets": mk["markets"],
                    "recommendations": mk["recommendations"],
                    "value": M.value_rows(mk, odds),
                    "corners": mk["corners"], "cards": mk["cards"],
                    "shots": mk["shots"], "ht_expected": mk["ht_expected"],
                    "form_home": M.team_form(s["matches"], h),
                    "form_away": M.team_form(s["matches"], a)})


@app.route("/refresh")
def refresh():
    train(refresh=True)
    return redirect(url_for("index"))


if __name__ == "__main__":
    train()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
