#!/usr/bin/env python3
"""
Premier Lig Bahis Modeli
========================
Poisson gol modeli + Dixon-Coles düzeltmesi.

Nasıl çalışır:
  - Veriyi Fantasy Premier League'in resmi API'sinden çeker (anahtar gerekmez):
    takımlar, oynanmış maç sonuçları ve güncel fikstür.
  - Her takım için hücum ve savunma gücü + ev sahibi avantajı,
    oynanmış maçlardan maksimum olabilirlik (MLE) ile tahmin edilir.
  - Yakın tarihli maçlara üstel zaman ağırlığı verilir (form etkisi).
  - Düşük skorlar (0-0, 1-0, 0-1, 1-1) Dixon-Coles tau düzeltmesiyle ayarlanır.
  - Çıktı: beklenen goller, 1/X/2 olasılıkları, en olası skorlar,
    KG Var ve 2.5 Üst olasılıkları.

Kullanım:
  python3 model.py                  -> etkileşimli: fikstürden maç seç
  python3 model.py --all            -> sıradaki haftanın tüm maçları
  python3 model.py --match Liverpool Leeds
  python3 model.py --backtest       -> geçmiş haftalarda geriye dönük test
  python3 model.py --refresh        -> veriyi API'den yeniden çek
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import requests
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson

DATA_FILE = os.path.join(os.environ.get("DATA_DIR", os.path.dirname(__file__)), "fpl_data.json")
API = "https://fantasy.premierleague.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0"}
MAX_GOALS = 8          # skor matrisinin üst sınırı
HALF_LIFE_DAYS = 60    # zaman ağırlığı yarı ömrü (gün)
REG = 3.0              # hücum/savunma güçlerine L2 cezası (backtest ile seçildi)


# ---------------------------------------------------------------- veri katmanı
def fetch_data():
    boot = requests.get(f"{API}/bootstrap-static/", headers=HEADERS, timeout=30).json()
    fix = requests.get(f"{API}/fixtures/", headers=HEADERS, timeout=30).json()
    data = {"teams": boot["teams"], "fixtures": fix,
            "fetched_at": datetime.now(timezone.utc).isoformat()}
    with open(DATA_FILE, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return data


def load_data(refresh=False):
    if refresh or not os.path.exists(DATA_FILE):
        return fetch_data()
    with open(DATA_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def team_maps(data):
    by_id = {t["id"]: t["name"] for t in data["teams"]}
    by_name = {}
    for t in data["teams"]:
        by_name[t["name"].lower()] = t["id"]
        by_name[t["short_name"].lower()] = t["id"]
    return by_id, by_name


def played_matches(data):
    out = []
    for f in data["fixtures"]:
        if f["finished"] and f["team_h_score"] is not None:
            out.append({
                "home": f["team_h"], "away": f["team_a"],
                "hg": f["team_h_score"], "ag": f["team_a_score"],
                "kickoff": f["kickoff_time"], "gw": f["event"],
            })
    return sorted(out, key=lambda m: m["kickoff"])


def upcoming_fixtures(data):
    out = []
    for f in data["fixtures"]:
        if not f["finished"] and f["kickoff_time"]:
            out.append({"home": f["team_h"], "away": f["team_a"],
                        "kickoff": f["kickoff_time"], "gw": f["event"]})
    return sorted(out, key=lambda m: m["kickoff"])


# ------------------------------------------------------------------- model
class DixonColes:
    """Hücum/savunma gücü + ev avantajı + rho (düşük skor düzeltmesi)."""

    def __init__(self, team_ids):
        self.teams = list(team_ids)
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.n = len(self.teams)

    def _unpack(self, p):
        att = p[: self.n]
        dfn = p[self.n : 2 * self.n]
        home_adv, rho = p[2 * self.n], p[2 * self.n + 1]
        return att, dfn, home_adv, rho

    @staticmethod
    def _tau(hg, ag, lam, mu, rho):
        if hg == 0 and ag == 0:
            return 1 - lam * mu * rho
        if hg == 0 and ag == 1:
            return 1 + lam * rho
        if hg == 1 and ag == 0:
            return 1 + mu * rho
        if hg == 1 and ag == 1:
            return 1 - rho
        return 1.0

    @staticmethod
    def _logpmf(k, lam):
        return k * np.log(lam) - lam - gammaln(k + 1)

    def _neg_log_lik(self, p, arr):
        att, dfn, home_adv, rho = self._unpack(p)
        hi, ai, hg, ag, w = arr
        lam = np.exp(att[hi] + dfn[ai] + home_adv)
        mu = np.exp(att[ai] + dfn[hi])
        tau = np.ones_like(lam)
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)
        tau[m00] = 1 - lam[m00] * mu[m00] * rho
        tau[m01] = 1 + lam[m01] * rho
        tau[m10] = 1 + mu[m10] * rho
        tau[m11] = 1 - rho
        ll = self._logpmf(hg, lam) + self._logpmf(ag, mu) + np.log(np.maximum(tau, 1e-10))
        nll = -float(np.dot(w, ll))
        # tanımlanabilirlik için hücum güçlerinin ortalamasını 0'a sabitle
        nll += 1000 * (att.mean() ** 2)
        # aşırı uyumu frenleyen L2 cezası
        nll += REG * float((att ** 2).sum() + (dfn ** 2).sum())
        return nll

    def fit(self, matches, ref_time=None):
        ref = ref_time or datetime.now(timezone.utc)
        hi = np.array([self.idx[m["home"]] for m in matches])
        ai = np.array([self.idx[m["away"]] for m in matches])
        hg = np.array([m["hg"] for m in matches], dtype=float)
        ag = np.array([m["ag"] for m in matches], dtype=float)
        w = []
        for m in matches:
            t = datetime.fromisoformat(m["kickoff"].replace("Z", "+00:00"))
            age_days = max((ref - t).total_seconds() / 86400, 0)
            w.append(0.5 ** (age_days / HALF_LIFE_DAYS))
        arr = (hi, ai, hg, ag, np.array(w))

        p0 = np.concatenate([np.zeros(self.n), np.zeros(self.n), [0.25, -0.05]])
        bounds = [(-2, 2)] * (2 * self.n) + [(0, 1), (-0.3, 0.3)]
        res = minimize(self._neg_log_lik, p0, args=(arr,),
                       method="L-BFGS-B", bounds=bounds)
        self.att, self.dfn, self.home_adv, self.rho = self._unpack(res.x)
        self.train_matches = len(matches)
        return self

    def expected_goals(self, home_id, away_id):
        hi, ai = self.idx[home_id], self.idx[away_id]
        lam = math.exp(self.att[hi] + self.dfn[ai] + self.home_adv)
        mu = math.exp(self.att[ai] + self.dfn[hi])
        return lam, mu

    def score_matrix(self, home_id, away_id):
        lam, mu = self.expected_goals(home_id, away_id)
        ph = poisson.pmf(np.arange(MAX_GOALS + 1), lam)
        pa = poisson.pmf(np.arange(MAX_GOALS + 1), mu)
        mat = np.outer(ph, pa)
        for hg in range(2):
            for ag in range(2):
                mat[hg, ag] *= self._tau(hg, ag, lam, mu, self.rho)
        return mat / mat.sum(), lam, mu

    def predict(self, home_id, away_id):
        mat, lam, mu = self.score_matrix(home_id, away_id)
        p_home = float(np.tril(mat, -1).sum())
        p_draw = float(np.trace(mat))
        p_away = float(np.triu(mat, 1).sum())
        flat = [(mat[h, a], h, a) for h in range(MAX_GOALS + 1)
                for a in range(MAX_GOALS + 1)]
        top = sorted(flat, reverse=True)[:5]
        btts = float(mat[1:, 1:].sum())
        over25 = float(sum(mat[h, a] for h in range(MAX_GOALS + 1)
                           for a in range(MAX_GOALS + 1) if h + a >= 3))
        return {
            "xg_home": lam, "xg_away": mu,
            "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
            "top_scores": [(h, a, float(p)) for p, h, a in top],
            "btts": btts, "over25": over25,
        }


# ------------------------------------------------------------------- çıktı
def fmt_prediction(home_name, away_name, pred):
    winner = max((pred["p_home"], home_name), (pred["p_draw"], "Beraberlik"),
                 (pred["p_away"], away_name))
    lines = [
        f"⚽ {home_name} vs {away_name}",
        f"   Beklenen gol: {pred['xg_home']:.2f} - {pred['xg_away']:.2f}",
        f"   1: %{pred['p_home']*100:.1f}   X: %{pred['p_draw']*100:.1f}   "
        f"2: %{pred['p_away']*100:.1f}   → favori: {winner[1]}",
        "   En olası skorlar: " + ", ".join(
            f"{h}-{a} (%{p*100:.1f})" for h, a, p in pred["top_scores"]),
        f"   KG Var: %{pred['btts']*100:.1f}   2.5 Üst: %{pred['over25']*100:.1f}",
    ]
    return "\n".join(lines)


def fmt_kickoff(iso):
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone()
    return dt.strftime("%d.%m %H:%M")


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
    if len(hits) == 1:
        return hits[0]
    return None


# ------------------------------------------------------------------- backtest
def backtest(data, by_id, weeks=4):
    """Son `weeks` haftayı, her haftadan önceki veriyle eğitip tahmin eder."""
    matches = played_matches(data)
    gws = sorted({m["gw"] for m in matches if m["gw"]})
    test_gws = gws[-weeks:]
    hits, total, logloss = 0, 0, 0.0
    for gw in test_gws:
        train = [m for m in matches if m["gw"] and m["gw"] < gw]
        test = [m for m in matches if m["gw"] == gw]
        ref = datetime.fromisoformat(test[0]["kickoff"].replace("Z", "+00:00"))
        model = DixonColes(by_id.keys()).fit(train, ref_time=ref)
        for m in test:
            p = model.predict(m["home"], m["away"])
            probs = [p["p_home"], p["p_draw"], p["p_away"]]
            actual = 0 if m["hg"] > m["ag"] else (1 if m["hg"] == m["ag"] else 2)
            hits += int(np.argmax(probs) == actual)
            logloss += -math.log(max(probs[actual], 1e-9))
            total += 1
    print(f"Backtest: son {weeks} hafta, {total} maç")
    print(f"  1/X/2 isabet: %{hits/total*100:.1f} ({hits}/{total})")
    print(f"  Ortalama log-loss: {logloss/total:.3f} (düşük = iyi; rastgele ≈ 1.099)")


# ------------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser(description="Premier Lig bahis modeli")
    ap.add_argument("--all", action="store_true", help="sıradaki haftanın tüm maçları")
    ap.add_argument("--match", nargs=2, metavar=("EV", "DEPLASMAN"),
                    help="iki takım adı ver, tahmin al")
    ap.add_argument("--backtest", action="store_true", help="geriye dönük test")
    ap.add_argument("--refresh", action="store_true", help="veriyi API'den yenile")
    args = ap.parse_args()

    data = load_data(refresh=args.refresh)
    by_id, by_name = team_maps(data)
    matches = played_matches(data)
    fixtures = upcoming_fixtures(data)

    if args.backtest:
        backtest(data, by_id)
        return

    model = DixonColes(by_id.keys()).fit(matches)
    print(f"Model eğitildi: {len(matches)} maç, ev avantajı {model.home_adv:.2f}, "
          f"rho {model.rho:.3f}\n")

    if args.match:
        h = resolve_team(args.match[0], by_name)
        a = resolve_team(args.match[1], by_name)
        if h is None or a is None:
            print("Takım bulunamadı. Geçerli takımlar:", ", ".join(by_id.values()))
            sys.exit(1)
        print(fmt_prediction(by_id[h], by_id[a], model.predict(h, a)))
        return

    gw_fixtures = next_gameweek(fixtures)
    if args.all:
        print(f"— {gw_fixtures[0]['gw']}. hafta tahminleri —")
        for f in gw_fixtures:
            print(f"[{fmt_kickoff(f['kickoff'])}] " +
                  fmt_prediction(by_id[f['home']], by_id[f['away']],
                                 model.predict(f['home'], f['away'])))
            print()
        return

    # etkileşimli mod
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
                                        model.predict(f['home'], f['away'])))
        else:
            print("Geçersiz seçim.")


if __name__ == "__main__":
    main()
