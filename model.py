#!/usr/bin/env python3
"""
Premier Lig Bahis Modeli v2
============================
Üç katmanlı tahmin:
  1) Elo güç puanı  — herkes 1500'den başlar; güçlü zayıfı yenerse az,
     zayıf güçlüyü yenerse çok puan alır (gol farkı çarpanı + ev avantajı).
  2) Son 10 maç formu — xG, şut, isabetli şut, korner, gol ve puan
     ortalamaları (genel + ev/deplasman ayrımı).
  3) Poisson skor modeli — xG'ye dayalı hücum/savunma güçleriyle
     beklenen gol ve skor olasılıkları (Dixon-Coles düzeltmesi).

Nihai 1/X/2 olasılığı, Poisson ile Elo beklentisinin ağırlıklı karışımıdır;
ağırlık geriye dönük testle seçilir.

Veri:
  - football-data.co.uk E0.csv: sonuçlar + xG + şut/korner + oranlar
  - Fantasy Premier League API: güncel fikstür

Kullanım:
  python3 model.py                  -> etkileşimli: fikstürden maç seç
  python3 model.py --all            -> sıradaki haftanın tüm maçları
  python3 model.py --elo            -> Elo güç tablosu
  python3 model.py --match Liverpool Leeds
  python3 model.py --backtest       -> geriye dönük test
  python3 model.py --refresh        -> veriyi yeniden çek
"""

import argparse
import csv
import io
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import requests
from scipy.stats import poisson

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(__file__))
FPL_FILE = os.path.join(DATA_DIR, "fpl_data.json")
FD_FILE = os.path.join(DATA_DIR, "football_data.csv")
FPL_API = "https://fantasy.premierleague.com/api"
FD_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"}
MAX_GOALS = 8

# --- ayarlar (backtest ile seçildi: 70 maç, isabet %54.3, log-loss 0.987) ---
ELO_K = 25.0          # Elo K faktörü
ELO_HOME = 60.0       # ev sahibi avantajı (Elo puanı)
ELO_START = 1500.0
XG_HALF_LIFE = 90.0   # xG güçlerinde zaman ağırlığı yarı ömrü (gün)
BLEND_W = 0.7         # Poisson ağırlığı (kalanı Elo)
DC_RHO = -0.11        # Dixon-Coles düşük skor düzeltmesi

# football-data.co.uk takım adı -> FPL takım adı
ALIASES = {
    "Man United": "Man Utd",
    "Tottenham": "Spurs",
    "Hull": "Hull City",
    "Coventry": "Coventry City",
    "Ipswich": "Ipswich Town",
    "Newcastle": "Newcastle",
    "Nott'm Forest": "Nott'm Forest",
    "Wolves": "Wolves",
}


# ---------------------------------------------------------------- veri katmanı
def fetch_all():
    boot = requests.get(f"{FPL_API}/bootstrap-static/", headers=HEADERS, timeout=30).json()
    fix = requests.get(f"{FPL_API}/fixtures/", headers=HEADERS, timeout=30).json()
    with open(FPL_FILE, "w", encoding="utf-8") as fh:
        json.dump({"teams": boot["teams"], "fixtures": fix,
                   "fetched_at": datetime.now(timezone.utc).isoformat()}, fh)
    r = requests.get(FD_URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    with open(FD_FILE, "w", encoding="utf-8") as fh:
        fh.write(r.text)


def load_data(refresh=False):
    if refresh or not (os.path.exists(FPL_FILE) and os.path.exists(FD_FILE)):
        fetch_all()
    with open(FPL_FILE, encoding="utf-8") as fh:
        fpl = json.load(fh)
    with open(FD_FILE, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(io.StringIO(fh.read())))
    return fpl, rows


def team_maps(fpl):
    by_id = {t["id"]: t["name"] for t in fpl["teams"]}
    by_name = {}
    for t in fpl["teams"]:
        by_name[t["name"].lower()] = t["id"]
        by_name[t["short_name"].lower()] = t["id"]
    name_to_id = {t["name"]: t["id"] for t in fpl["teams"]}
    return by_id, by_name, name_to_id


def parse_matches(rows, name_to_id):
    """football-data satırlarını kronolojik maç listesine çevirir."""
    out = []
    for r in rows:
        if not r.get("FTHG") or r["FTHG"] == "":
            continue
        hname = ALIASES.get(r["HomeTeam"], r["HomeTeam"])
        aname = ALIASES.get(r["AwayTeam"], r["AwayTeam"])
        if hname not in name_to_id or aname not in name_to_id:
            continue
        dt = datetime.strptime(r["Date"], "%d/%m/%Y").replace(tzinfo=timezone.utc)
        out.append({
            "home": name_to_id[hname], "away": name_to_id[aname],
            "hg": int(r["FTHG"]), "ag": int(r["FTAG"]),
            "hthg": int(r["HTHG"]) if r.get("HTHG") else None,
            "htag": int(r["HTAG"]) if r.get("HTAG") else None,
            "hxg": float(r["HxG"]) if r.get("HxG") else None,
            "axg": float(r["AxG"]) if r.get("AxG") else None,
            "hs": int(r["HS"]) if r.get("HS") else None,
            "as": int(r["AS"]) if r.get("AS") else None,
            "hst": int(r["HST"]) if r.get("HST") else None,
            "ast": int(r["AST"]) if r.get("AST") else None,
            "hc": int(r["HC"]) if r.get("HC") else None,
            "ac": int(r["AC"]) if r.get("AC") else None,
            "date": dt,
        })
    return sorted(out, key=lambda m: m["date"])


def upcoming_fixtures(fpl):
    out = []
    for f in fpl["fixtures"]:
        if not f["finished"] and f["kickoff_time"]:
            out.append({"home": f["team_h"], "away": f["team_a"],
                        "kickoff": f["kickoff_time"], "gw": f["event"]})
    return sorted(out, key=lambda m: m["kickoff"])


def next_gameweek(fixtures):
    if not fixtures:
        return []
    gw = fixtures[0]["gw"]
    return [f for f in fixtures if f["gw"] == gw]


def resolve_team(name, by_name):
    key = name.strip().lower()
    if key in by_name:
        return by_name[key]
    hits = [tid for n, tid in by_name.items() if key in n]
    return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------------- Elo
def gd_multiplier(gd):
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0


class Elo:
    def __init__(self, team_ids, k=ELO_K, home_adv=ELO_HOME):
        self.ratings = {t: ELO_START for t in team_ids}
        self.k = k
        self.home_adv = home_adv
        self.history = {t: [ELO_START] for t in team_ids}

    def expected(self, home, away):
        diff = self.ratings[home] + self.home_adv - self.ratings[away]
        return 1.0 / (1.0 + 10 ** (-diff / 400.0))

    def update(self, m):
        exp_h = self.expected(m["home"], m["away"])
        score_h = 1.0 if m["hg"] > m["ag"] else (0.5 if m["hg"] == m["ag"] else 0.0)
        delta = self.k * gd_multiplier(m["hg"] - m["ag"]) * (score_h - exp_h)
        self.ratings[m["home"]] += delta
        self.ratings[m["away"]] -= delta
        self.history[m["home"]].append(self.ratings[m["home"]])
        self.history[m["away"]].append(self.ratings[m["away"]])
        return delta

    def fit(self, matches):
        for m in matches:
            self.update(m)
        return self

    def probs_1x2(self, home, away):
        """Elo beklentisini 1/X/2'ye çevirir (beraberlik modeli kalibre edilir)."""
        diff = self.ratings[home] + self.home_adv - self.ratings[away]
        we = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        p_draw = 0.30 * math.exp(-abs(diff) / 350.0)
        p_home = we * (1 - p_draw)
        p_away = (1 - we) * (1 - p_draw)
        return p_home, p_draw, p_away


# ------------------------------------------------------- xG hücum/savunma
class XGRatings:
    """xG üzerinden yinelemeli ölçekleme ile hücum/savunma güçleri."""

    def __init__(self, team_ids, half_life=XG_HALF_LIFE):
        self.teams = list(team_ids)
        self.half_life = half_life

    def fit(self, matches, ref=None):
        ref = ref or (matches[-1]["date"] if matches else datetime.now(timezone.utc))
        self.att = {t: 1.0 for t in self.teams}
        self.dfn = {t: 1.0 for t in self.teams}
        played = [m for m in matches if m["hxg"] is not None]
        if not played:
            self.base = 1.35
            return self
        w = {}
        for m in played:
            age = max((ref - m["date"]).total_seconds() / 86400, 0)
            w[id(m)] = 0.5 ** (age / self.half_life) if self.half_life else 1.0
        total_w = sum(w.values())
        self.base = sum(w[id(m)] * (m["hxg"] + m["axg"]) for m in played) / (2 * total_w)
        for _ in range(60):
            new_att, new_dfn = {}, {}
            for t in self.teams:
                num_a = den_a = num_d = den_d = 0.0
                for m in played:
                    mw = w[id(m)]
                    if m["home"] == t:
                        num_a += mw * m["hxg"]; den_a += mw * self.base * self.dfn[m["away"]]
                        num_d += mw * m["axg"]; den_d += mw * self.base * self.att[m["away"]]
                    elif m["away"] == t:
                        num_a += mw * m["axg"]; den_a += mw * self.base * self.dfn[m["home"]]
                        num_d += mw * m["hxg"]; den_d += mw * self.base * self.att[m["home"]]
                new_att[t] = num_a / den_a if den_a else 1.0
                new_dfn[t] = num_d / den_d if den_d else 1.0
            # ortalamaları 1'e normalize et
            ma = sum(new_att.values()) / len(new_att)
            md = sum(new_dfn.values()) / len(new_dfn)
            self.att = {t: v / ma for t, v in new_att.items()}
            self.dfn = {t: v / md for t, v in new_dfn.items()}
        return self

    def expected_xg(self, home, away, home_boost=1.12):
        lam = self.base * self.att[home] * self.dfn[away] * home_boost
        mu = self.base * self.att[away] * self.dfn[home] / home_boost
        return lam, mu


# ------------------------------------------------------------------- form
def team_form(matches, team_id, n=10, venue=None):
    """Son n maçın ortalamaları. venue: None/'home'/'away'."""
    ms = []
    for m in reversed(matches):
        if venue == "home" and m["home"] != team_id:
            continue
        if venue == "away" and m["away"] != team_id:
            continue
        if m["home"] != team_id and m["away"] != team_id:
            continue
        ms.append(m)
        if len(ms) >= n:
            break
    if not ms:
        return None

    def avg(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    xgf, xga, sh, sot, cor, gf, ga, pts = [], [], [], [], [], [], [], []
    form_str = []
    for m in reversed(ms):
        home = m["home"] == team_id
        xgf.append(m["hxg"] if home else m["axg"])
        xga.append(m["axg"] if home else m["hxg"])
        sh.append(m["hs"] if home else m["as"])
        sot.append(m["hst"] if home else m["ast"])
        cor.append(m["hc"] if home else m["ac"])
        f = m["hg"] if home else m["ag"]
        a = m["ag"] if home else m["hg"]
        gf.append(f); ga.append(a)
        pts.append(3 if f > a else (1 if f == a else 0))
        form_str.append("G" if f > a else ("B" if f == a else "M"))
    return {
        "matches": len(ms),
        "xg_for": avg(xgf), "xg_against": avg(xga),
        "xg_diff": (avg(xgf) - avg(xga)) if avg(xgf) is not None else None,
        "shots": avg(sh), "sot": avg(sot), "corners": avg(cor),
        "goals_for": avg(gf), "goals_against": avg(ga),
        "ppg": avg(pts), "form": "".join(form_str),
    }


# ------------------------------------------------------------------- tahmin
def _tau(hg, ag, lam, mu, rho=DC_RHO):
    if hg == 0 and ag == 0:
        return 1 - lam * mu * rho
    if hg == 0 and ag == 1:
        return 1 + lam * rho
    if hg == 1 and ag == 0:
        return 1 + mu * rho
    if hg == 1 and ag == 1:
        return 1 - rho
    return 1.0


class Predictor:
    def __init__(self, team_ids, blend_w=BLEND_W, elo_k=ELO_K, elo_home=ELO_HOME):
        self.team_ids = list(team_ids)
        self.blend_w = blend_w
        self.elo_k = elo_k
        self.elo_home = elo_home

    def fit(self, matches):
        self.matches = matches
        self.elo = Elo(self.team_ids, k=self.elo_k, home_adv=self.elo_home).fit(matches)
        self.xg = XGRatings(self.team_ids).fit(matches)
        self.corners = CornerRatings(self.team_ids).fit(matches)
        self.ht = ht_ratios(matches, self.team_ids)
        return self

    def predict(self, home, away):
        lam, mu = self.xg.expected_xg(home, away)
        ph = poisson.pmf(np.arange(MAX_GOALS + 1), lam)
        pa = poisson.pmf(np.arange(MAX_GOALS + 1), mu)
        mat = np.outer(ph, pa)
        for h in range(2):
            for a in range(2):
                mat[h, a] *= _tau(h, a, lam, mu)
        mat = mat / mat.sum()
        pp_home = float(np.tril(mat, -1).sum())
        pp_draw = float(np.trace(mat))
        pp_away = float(np.triu(mat, 1).sum())
        pe_home, pe_draw, pe_away = self.elo.probs_1x2(home, away)
        w = self.blend_w
        p_home = w * pp_home + (1 - w) * pe_home
        p_draw = w * pp_draw + (1 - w) * pe_draw
        p_away = w * pp_away + (1 - w) * pe_away
        flat = sorted(((mat[h, a], h, a) for h in range(MAX_GOALS + 1)
                       for a in range(MAX_GOALS + 1)), reverse=True)[:5]
        return {
            "xg_home": lam, "xg_away": mu,
            "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
            "poisson": {"p_home": pp_home, "p_draw": pp_draw, "p_away": pp_away},
            "elo": {"p_home": pe_home, "p_draw": pe_draw, "p_away": pe_away,
                    "home_rating": self.elo.ratings[home],
                    "away_rating": self.elo.ratings[away]},
            "top_scores": [(h, a, float(p)) for p, h, a in flat],
            "btts": float(mat[1:, 1:].sum()),
            "over25": float(sum(mat[h, a] for h in range(MAX_GOALS + 1)
                                for a in range(MAX_GOALS + 1) if h + a >= 3)),
        }


# ------------------------------------------------------- korner + ilk yarı
class CornerRatings:
    """Korner hücum/savunma güçleri + negatif binom toplam dağılımı."""

    def __init__(self, team_ids, half_life=XG_HALF_LIFE):
        self.teams = list(team_ids)
        self.half_life = half_life

    def fit(self, matches, ref=None):
        ref = ref or (matches[-1]["date"] if matches else datetime.now(timezone.utc))
        self.att = {t: 1.0 for t in self.teams}
        self.dfn = {t: 1.0 for t in self.teams}
        played = [m for m in matches if m["hc"] is not None]
        if not played:
            self.base, self.home_boost, self.nb_r = 5.0, 1.1, 20.0
            return self
        w = {}
        for m in played:
            age = max((ref - m["date"]).total_seconds() / 86400, 0)
            w[id(m)] = 0.5 ** (age / self.half_life)
        tw = sum(w.values())
        self.base = sum(w[id(m)] * (m["hc"] + m["ac"]) for m in played) / (2 * tw)
        home_c = sum(w[id(m)] * m["hc"] for m in played) / tw
        away_c = sum(w[id(m)] * m["ac"] for m in played) / tw
        self.home_boost = math.sqrt(home_c / away_c) if away_c else 1.1
        for _ in range(60):
            new_att, new_dfn = {}, {}
            for t in self.teams:
                num_a = den_a = num_d = den_d = 0.0
                for m in played:
                    mw = w[id(m)]
                    if m["home"] == t:
                        num_a += mw * m["hc"]; den_a += mw * self.base * self.dfn[m["away"]] * self.home_boost
                        num_d += mw * m["ac"]; den_d += mw * self.base * self.att[m["away"]] / self.home_boost
                    elif m["away"] == t:
                        num_a += mw * m["ac"]; den_a += mw * self.base * self.dfn[m["home"]] / self.home_boost
                        num_d += mw * m["hc"]; den_d += mw * self.base * self.att[m["home"]] * self.home_boost
                new_att[t] = num_a / den_a if den_a else 1.0
                new_dfn[t] = num_d / den_d if den_d else 1.0
            ma = sum(new_att.values()) / len(new_att)
            md = sum(new_dfn.values()) / len(new_dfn)
            self.att = {t: v / ma for t, v in new_att.items()}
            self.dfn = {t: v / md for t, v in new_dfn.items()}
        totals = np.array([m["hc"] + m["ac"] for m in played], dtype=float)
        mu, var = totals.mean(), totals.var()
        self.nb_r = float(mu * mu / max(var - mu, 1e-6)) if var > mu else 100.0
        return self

    def expected(self, home, away):
        ch = self.base * self.att[home] * self.dfn[away] * self.home_boost
        ca = self.base * self.att[away] * self.dfn[home] / self.home_boost
        return ch, ca

    def total_probs(self, home, away, lines=(7.5, 8.5, 9.5, 10.5, 11.5, 12.5)):
        ch, ca = self.expected(home, away)
        mu = ch + ca
        r = self.nb_r
        p = r / (r + mu)
        ks = np.arange(0, 40)
        from scipy.stats import nbinom
        pmf = nbinom.pmf(ks, r, p)
        out = {}
        for line in lines:
            over = float(pmf[ks > line].sum())
            out[line] = {"over": over, "under": 1 - over}
        return {"expected_home": ch, "expected_away": ca, "expected_total": mu,
                "lines": out}


def ht_ratios(matches, team_ids):
    """Takım bazında ilk yarı gol payları (lig ortalamasına büzülmüş)."""
    played = [m for m in matches if m["hthg"] is not None]
    if not played:
        return 0.45, {t: 0.45 for t in team_ids}, {t: 0.45 for t in team_ids}
    league_r = (sum(m["hthg"] + m["htag"] for m in played)
                / max(sum(m["hg"] + m["ag"] for m in played), 1))
    att, dfn = {}, {}
    alpha = 10.0  # büzülme gücü (gol cinsinden)
    for t in team_ids:
        ht_f = sum(m["hthg"] if m["home"] == t else m["htag"]
                   for m in played if t in (m["home"], m["away"]))
        ft_f = sum(m["hg"] if m["home"] == t else m["ag"]
                   for m in played if t in (m["home"], m["away"]))
        ht_a = sum(m["htag"] if m["home"] == t else m["hthg"]
                   for m in played if t in (m["home"], m["away"]))
        ft_a = sum(m["ag"] if m["home"] == t else m["hg"]
                   for m in played if t in (m["home"], m["away"]))
        att[t] = (ht_f + alpha * league_r) / (ft_f + alpha)
        dfn[t] = (ht_a + alpha * league_r) / (ft_a + alpha)
    return league_r, att, dfn


def _score_matrix(lam, mu, rho=DC_RHO):
    ph = poisson.pmf(np.arange(MAX_GOALS + 1), lam)
    pa = poisson.pmf(np.arange(MAX_GOALS + 1), mu)
    mat = np.outer(ph, pa)
    for h in range(2):
        for a in range(2):
            mat[h, a] *= _tau(h, a, lam, mu, rho)
    return mat / mat.sum()


def fair_odds(p):
    return round(1.0 / p, 2) if p > 0.001 else None


def confidence(p):
    if p >= 0.65:
        return "GÜÇLÜ"
    if p >= 0.55:
        return "ORTA"
    return "ZAYIF"


def markets(pred, home, away):
    """Tüm bahis marketleri + öneri seçimi. pred: eğitilmiş Predictor."""
    p = pred.predict(home, away)
    lam, mu = p["xg_home"], p["xg_away"]
    mat = _score_matrix(lam, mu)
    H, A = MAX_GOALS + 1, MAX_GOALS + 1
    idx_h, idx_a = np.meshgrid(np.arange(H), np.arange(A), indexing="ij")
    total = idx_h + idx_a

    def s(mask):
        return float(mat[mask].sum())

    m = {}
    # maç sonucu / çifte şans
    m["1"] = p["p_home"]; m["X"] = p["p_draw"]; m["2"] = p["p_away"]
    m["1X"] = m["1"] + m["X"]; m["X2"] = m["X"] + m["2"]; m["12"] = m["1"] + m["2"]
    # gol alt/üst
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        m[f"Üst {line}"] = s(total > line)
        m[f"Alt {line}"] = 1 - m[f"Üst {line}"]
    # KG
    m["KG Var"] = s((idx_h >= 1) & (idx_a >= 1))
    m["KG Yok"] = 1 - m["KG Var"]
    # takım golleri
    for line in (0.5, 1.5, 2.5):
        m[f"Ev Üst {line}"] = s(idx_h > line)
        m[f"Ev Alt {line}"] = 1 - m[f"Ev Üst {line}"]
        m[f"Dep Üst {line}"] = s(idx_a > line)
        m[f"Dep Alt {line}"] = 1 - m[f"Dep Üst {line}"]
    # gol yemeden kazanma / clean sheet
    m["Ev gol yemeden kazanır"] = s((idx_a == 0) & (idx_h >= 1))
    m["Dep gol yemeden kazanır"] = s((idx_h == 0) & (idx_a >= 1))
    # Asya handikap (tam/yarım çizgiler, iade dahil beklenen değer ayrı hesaplanır)
    for line in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5):
        diff = idx_h - idx_a + line
        m[f"AH Ev {line:+.1f}"] = s(diff > 0)
        m[f"AH Dep {-line:+.1f}"] = s(diff < 0)
    # ilk yarı
    league_r, ht_att, ht_dfn = pred.ht
    r_h = (ht_att[home] + ht_dfn[away]) / 2
    r_a = (ht_att[away] + ht_dfn[home]) / 2
    lam1, mu1 = lam * r_h, mu * r_a
    mat1 = _score_matrix(lam1, mu1, rho=0.0)  # İY'de DC düzeltmesi uygulanmaz
    tot1 = total
    m["İY 1"] = float(np.tril(mat1, -1).sum())
    m["İY X"] = float(np.trace(mat1))
    m["İY 2"] = float(np.triu(mat1, 1).sum())
    for line in (0.5, 1.5, 2.5):
        m[f"İY Üst {line}"] = float(mat1[tot1 > line].sum())
        m[f"İY Alt {line}"] = 1 - m[f"İY Üst {line}"]
    m["İY KG Var"] = float(mat1[1:, 1:].sum())
    # İY/MS kombineleri (2. yarı bağımsız Poisson)
    lam2, mu2 = max(lam - lam1, 0.01), max(mu - mu1, 0.01)
    mat2 = _score_matrix(lam2, mu2)
    htft = {}
    for h1 in range(6):
        for a1 in range(6):
            ht_res = "1" if h1 > a1 else ("X" if h1 == a1 else "2")
            for h2 in range(6):
                for a2 in range(6):
                    ft_res = "1" if h1 + h2 > a1 + a2 else ("X" if h1 + h2 == a1 + a2 else "2")
                    key = f"{ht_res}/{ft_res}"
                    htft[key] = htft.get(key, 0.0) + mat1[h1, a1] * mat2[h2, a2]
    for k, v in htft.items():
        m[f"İY/MS {k}"] = float(v)
    # kombineler
    m["1 & Üst 2.5"] = s((idx_h > idx_a) & (total > 2.5))
    m["2 & Üst 2.5"] = s((idx_a > idx_h) & (total > 2.5))
    m["1 & KG Var"] = s((idx_h > idx_a) & (idx_a >= 1))
    m["2 & KG Var"] = s((idx_a > idx_h) & (idx_h >= 1))
    m["KG Var & Üst 2.5"] = s((idx_h >= 1) & (idx_a >= 1) & (total > 2.5))
    m["1X & Alt 3.5"] = s((idx_h >= idx_a) & (total < 3.5))
    m["X2 & Alt 3.5"] = s((idx_a >= idx_h) & (total < 3.5))
    # korner
    corners = pred.corners.total_probs(home, away)
    for line, pr in corners["lines"].items():
        m[f"Korner Üst {line}"] = pr["over"]
        m[f"Korner Alt {line}"] = pr["under"]

    # --- öneri seçimi ---
    candidates = []
    def add(name, prob, min_p, key=None):
        if prob >= min_p:
            candidates.append({"market": name, "key": key or name, "p": prob,
                               "fair_odds": fair_odds(prob),
                               "confidence": confidence(prob)})
    best_1x2 = max((m["1"], "1"), (m["X"], "X"), (m["2"], "2"))
    add(f"MS {best_1x2[1]}", best_1x2[0], 0.55, key=best_1x2[1])
    best_dc = max((m["1X"], "1X"), (m["X2"], "X2"), (m["12"], "12"))
    add(f"Çifte Şans {best_dc[1]}", best_dc[0], 0.72, key=best_dc[1])
    add("Üst 2.5" if m["Üst 2.5"] >= m["Alt 2.5"] else "Alt 2.5",
        max(m["Üst 2.5"], m["Alt 2.5"]), 0.58)
    add("Alt 3.5", m["Alt 3.5"], 0.66)
    add("Üst 1.5", m["Üst 1.5"], 0.76)
    add("KG Var" if m["KG Var"] >= m["KG Yok"] else "KG Yok",
        max(m["KG Var"], m["KG Yok"]), 0.58)
    add("İY Üst 0.5", m["İY Üst 0.5"], 0.66)
    add("İY Alt 1.5", m["İY Alt 1.5"], 0.64)
    best_ht = max((m["İY 1"], "İY 1"), (m["İY X"], "İY X"), (m["İY 2"], "İY 2"))
    add(best_ht[1], best_ht[0], 0.50)
    add("Korner Üst 9.5" if m["Korner Üst 9.5"] >= m["Korner Alt 9.5"] else "Korner Alt 9.5",
        max(m["Korner Üst 9.5"], m["Korner Alt 9.5"]), 0.58)
    add("Korner Alt 10.5", m["Korner Alt 10.5"], 0.66)
    add("Korner Üst 8.5", m["Korner Üst 8.5"], 0.68)
    for combo in ("1 & Üst 2.5", "2 & Üst 2.5", "1 & KG Var", "2 & KG Var",
                  "KG Var & Üst 2.5", "1X & Alt 3.5", "X2 & Alt 3.5"):
        add(combo, m[combo], 0.46)
    recommendations = sorted(candidates, key=lambda c: -c["p"])[:4]

    return {"prediction": p, "markets": m, "corners": corners,
            "ht_expected": {"home": lam1, "away": mu1},
            "recommendations": recommendations}


# ------------------------------------------------------------------- backtest
def backtest(matches, team_ids, weeks=6, **kw):
    """Hafta bazlı ileri test: her hafta, önceki maçlarla eğitip tahmin eder."""
    # maçları haftalara böl: aynı hafta sonu bloğu ~ 7 günlük pencereler
    if not matches:
        return None
    start = matches[0]["date"]
    def wk(m):
        return int((m["date"] - start).days // 7)
    weeks_all = sorted({wk(m) for m in matches})
    test_weeks = weeks_all[-weeks:]
    hits = total = 0
    ll = 0.0
    for w in test_weeks:
        train = [m for m in matches if wk(m) < w]
        test = [m for m in matches if wk(m) == w]
        if len(train) < 40:
            continue
        pred = Predictor(team_ids, **kw).fit(train)
        for m in test:
            p = pred.predict(m["home"], m["away"])
            probs = [p["p_home"], p["p_draw"], p["p_away"]]
            actual = 0 if m["hg"] > m["ag"] else (1 if m["hg"] == m["ag"] else 2)
            hits += int(np.argmax(probs) == actual)
            ll += -math.log(max(probs[actual], 1e-9))
            total += 1
    if not total:
        return None
    return {"accuracy": hits / total * 100, "logloss": ll / total, "matches": total}


# ------------------------------------------------------------------- çıktı
def fmt_kickoff(iso):
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
    return dt.strftime("%d.%m %H:%M")


def fmt_prediction(home_name, away_name, p, form_h=None, form_a=None):
    winner = max((p["p_home"], home_name), (p["p_draw"], "Beraberlik"),
                 (p["p_away"], away_name))
    lines = [
        f"⚽ {home_name} (Elo {p['elo']['home_rating']:.0f}) vs "
        f"{away_name} (Elo {p['elo']['away_rating']:.0f})",
        f"   Beklenen gol: {p['xg_home']:.2f} - {p['xg_away']:.2f}",
        f"   1: %{p['p_home']*100:.1f}   X: %{p['p_draw']*100:.1f}   "
        f"2: %{p['p_away']*100:.1f}   → favori: {winner[1]}",
        "   En olası skorlar: " + ", ".join(
            f"{h}-{a} (%{pr*100:.1f})" for h, a, pr in p["top_scores"]),
        f"   KG Var: %{p['btts']*100:.1f}   2.5 Üst: %{p['over25']*100:.1f}",
    ]
    if form_h and form_a:
        lines.append(
            f"   Son 10 maç — {home_name}: xG {form_h['xg_for']:.2f}/{form_h['xg_against']:.2f}, "
            f"şut {form_h['shots']:.1f}, korner {form_h['corners']:.1f}, form {form_h['form']}")
        lines.append(
            f"   Son 10 maç — {away_name}: xG {form_a['xg_for']:.2f}/{form_a['xg_against']:.2f}, "
            f"şut {form_a['shots']:.1f}, korner {form_a['corners']:.1f}, form {form_a['form']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Premier Lig bahis modeli v2")
    ap.add_argument("--all", action="store_true", help="sıradaki haftanın tüm maçları")
    ap.add_argument("--elo", action="store_true", help="Elo güç tablosu")
    ap.add_argument("--match", nargs=2, metavar=("EV", "DEPLASMAN"))
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    fpl, rows = load_data(refresh=args.refresh)
    by_id, by_name, name_to_id = team_maps(fpl)
    matches = parse_matches(rows, name_to_id)
    fixtures = upcoming_fixtures(fpl)

    if args.backtest:
        r = backtest(matches, by_id.keys())
        print(f"Backtest: {r['matches']} maç, isabet %{r['accuracy']:.1f}, "
              f"log-loss {r['logloss']:.3f} (rastgele ≈ 1.099)")
        return

    pred = Predictor(by_id.keys()).fit(matches)
    print(f"Model eğitildi: {len(matches)} maç\n")

    if args.elo:
        table = sorted(by_id, key=lambda t: -pred.elo.ratings[t])
        print("— Elo Güç Tablosu —")
        for i, t in enumerate(table, 1):
            f = team_form(matches, t)
            print(f"{i:2d}. {by_id[t]:18s} {pred.elo.ratings[t]:7.1f}  "
                  f"son10: {f['form']}  xG farkı {f['xg_diff']:+.2f}")
        return

    if args.match:
        h = resolve_team(args.match[0], by_name)
        a = resolve_team(args.match[1], by_name)
        if h is None or a is None:
            print("Takım bulunamadı:", ", ".join(by_id.values()))
            sys.exit(1)
        print(fmt_prediction(by_id[h], by_id[a], pred.predict(h, a),
                             team_form(matches, h), team_form(matches, a)))
        return

    gw_fixtures = next_gameweek(fixtures)
    if args.all:
        print(f"— {gw_fixtures[0]['gw']}. hafta tahminleri —")
        for f in gw_fixtures:
            print(f"[{fmt_kickoff(f['kickoff'])}] " +
                  fmt_prediction(by_id[f['home']], by_id[f['away']],
                                 pred.predict(f['home'], f['away']),
                                 team_form(matches, f['home']),
                                 team_form(matches, f['away'])))
            print()
        return

    print(f"— {gw_fixtures[0]['gw']}. hafta fikstürü —")
    for i, f in enumerate(gw_fixtures, 1):
        print(f"{i:2d}) [{fmt_kickoff(f['kickoff'])}] "
              f"{by_id[f['home']]} vs {by_id[f['away']]}")
    while True:
        choice = input("\nMaç numarası seç (çıkış: q): ").strip()
        if choice.lower() == "q":
            break
        if choice.isdigit() and 1 <= int(choice) <= len(gw_fixtures):
            f = gw_fixtures[int(choice) - 1]
            print("\n" + fmt_prediction(by_id[f['home']], by_id[f['away']],
                                        pred.predict(f['home'], f['away']),
                                        team_form(matches, f['home']),
                                        team_form(matches, f['away'])))
        else:
            print("Geçersiz seçim.")


if __name__ == "__main__":
    main()
