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
import time
import unicodedata
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
from scipy.stats import poisson

DATA_DIR = os.environ.get("DATA_DIR", os.path.dirname(__file__))
FPL_FILE = os.path.join(DATA_DIR, "fpl_data.json")
FD_FILE = os.path.join(DATA_DIR, "football_data.csv")
ODDS_FILE = os.path.join(DATA_DIR, "fixtures_odds.csv")
PREV_FILE = os.path.join(DATA_DIR, "prev_season.csv")
FPL_API = "https://fantasy.premierleague.com/api"
FD_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
ODDS_URL = "https://www.football-data.co.uk/fixtures.csv"
PREV_URL = "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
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
    players = [{k: p.get(k) for k in
                ("id", "web_name", "team", "element_type", "minutes",
                 "expected_goals", "expected_assists", "goals_scored",
                 "assists", "chance_of_playing_next_round", "news", "status")}
               for p in boot["elements"]]
    with open(FPL_FILE, "w", encoding="utf-8") as fh:
        json.dump({"teams": boot["teams"], "fixtures": fix, "players": players,
                   "fetched_at": datetime.now(timezone.utc).isoformat()}, fh)
    for url, path in ((FD_URL, FD_FILE), (ODDS_URL, ODDS_FILE), (PREV_URL, PREV_FILE)):
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(r.text)


def _read_csv(path):
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    rows = list(csv.DictReader(io.StringIO(text)))
    # requests'in yazdığı BOM kalıntısını anahtarlardan temizle
    cleaned = []
    for r in rows:
        cleaned.append({(k or "").strip().lstrip("ï»¿\ufeff"): v for k, v in r.items()})
    return cleaned


def load_data(refresh=False):
    needed = (FPL_FILE, FD_FILE, ODDS_FILE, PREV_FILE)
    if refresh or not all(os.path.exists(p) for p in needed):
        fetch_all()
    with open(FPL_FILE, encoding="utf-8") as fh:
        fpl = json.load(fh)
    return fpl, _read_csv(FD_FILE), _read_csv(ODDS_FILE), _read_csv(PREV_FILE)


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
            "hy": int(r["HY"]) if r.get("HY") else None,
            "ay": int(r["AY"]) if r.get("AY") else None,
            "hr": int(r["HR"]) if r.get("HR") else None,
            "ar": int(r["AR"]) if r.get("AR") else None,
            "hcards": (int(r["HY"]) + int(r["HR"])) if r.get("HY") else None,
            "acards": (int(r["AY"]) + int(r["AR"])) if r.get("AY") else None,
            "referee": r.get("Referee") or None,
            "odds": {
                "avg_h": _f(r.get("AvgH")), "avg_d": _f(r.get("AvgD")),
                "avg_a": _f(r.get("AvgA")), "max_h": _f(r.get("MaxH")),
                "max_d": _f(r.get("MaxD")), "max_a": _f(r.get("MaxA")),
                "avg_over25": _f(r.get("Avg>2.5")), "avg_under25": _f(r.get("Avg<2.5")),
                "max_over25": _f(r.get("Max>2.5")), "max_under25": _f(r.get("Max<2.5")),
            },
            "date": dt,
        })
    return sorted(out, key=lambda m: m["date"])


def _f(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def supplement_with_fpl(matches, fpl, by_id):
    """football-data'nın henüz işlemediği oynanmış maçları FPL'den ekler
    (Elo tazeliği için; xG istatistikleri boş kalır)."""
    seen = {(m["home"], m["away"], m["date"].date()) for m in matches}
    extra = []
    for f in fpl["fixtures"]:
        if not f["finished"] or f["team_h_score"] is None:
            continue
        dt = datetime.fromisoformat(f["kickoff_time"].replace("Z", "+00:00"))
        if (f["team_h"], f["team_a"], dt.date()) in seen:
            continue
        extra.append({
            "home": f["team_h"], "away": f["team_a"],
            "hg": f["team_h_score"], "ag": f["team_a_score"],
            "hthg": None, "htag": None, "hxg": None, "axg": None,
            "hs": None, "as": None, "hst": None, "ast": None,
            "hc": None, "ac": None, "hy": None, "ay": None,
            "hr": None, "ar": None, "referee": None, "odds": {},
            "date": dt, "fpl_only": True,
        })
    return sorted(matches + extra, key=lambda m: m["date"])


def parse_odds(odds_rows, name_to_id, div="E0"):
    """fixtures.csv oranlarını (ev, dep) -> oran sözlüğü olarak verir."""
    out = {}
    for r in odds_rows:
        if r.get("Div") != div:
            continue
        hname = ALIASES.get(r["HomeTeam"], r["HomeTeam"])
        aname = ALIASES.get(r["AwayTeam"], r["AwayTeam"])
        if hname not in name_to_id or aname not in name_to_id:
            continue
        out[(name_to_id[hname], name_to_id[aname])] = {
            "referee": r.get("Referee") or None,
            "avg_h": _f(r.get("AvgH")), "avg_d": _f(r.get("AvgD")),
            "avg_a": _f(r.get("AvgA")), "max_h": _f(r.get("MaxH")),
            "max_d": _f(r.get("MaxD")), "max_a": _f(r.get("MaxA")),
            "avg_over25": _f(r.get("Avg>2.5")), "avg_under25": _f(r.get("Avg<2.5")),
            "max_over25": _f(r.get("Max>2.5")), "max_under25": _f(r.get("Max<2.5")),
            "ah_line": _f(r.get("AHh")), "ah_h": _f(r.get("AvgAHH")),
            "ah_a": _f(r.get("AvgAHA")),
        }
    return out


def parse_h2h(prev_rows, matches, name_to_id):
    """Geçen sezon + bu sezon sonuçlarından ikili karşılaşma geçmişi."""
    hist = {}
    def add(h, a, hg, ag, date):
        key = tuple(sorted((h, a)))
        hist.setdefault(key, []).append(
            {"home": h, "away": a, "hg": hg, "ag": ag, "date": date})
    for r in prev_rows:
        if not r.get("FTHG"):
            continue
        hname = ALIASES.get(r["HomeTeam"], r["HomeTeam"])
        aname = ALIASES.get(r["AwayTeam"], r["AwayTeam"])
        if hname in name_to_id and aname in name_to_id:
            add(name_to_id[hname], name_to_id[aname], int(r["FTHG"]),
                int(r["FTAG"]), r["Date"])
    for m in matches:
        add(m["home"], m["away"], m["hg"], m["ag"],
            m["date"].strftime("%d/%m/%Y"))
    return hist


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


# ------------------------------------------------------------- çok lig katmanı
# fd: football-data.co.uk lig kodu (sonuç + xG + şut/korner/kart + oran)
# tsdb: TheSportsDB lig id'si (fikstür/sonuç; TFF 1. Lig'in tek ücretsiz kaynağı)
LEAGUES = {
    "E0":  {"name": "Premier Lig", "country": "İngiltere", "fd": "E0", "tsdb": None, "fpl": True},
    "T1":  {"name": "Süper Lig", "country": "Türkiye", "fd": "T1", "tsdb": 4339, "fpl": False},
    "T2":  {"name": "TFF 1. Lig", "country": "Türkiye", "fd": None, "tsdb": 4676, "fpl": False},
    "SP1": {"name": "La Liga", "country": "İspanya", "fd": "SP1", "tsdb": 4335, "fpl": False},
    "D1":  {"name": "Bundesliga", "country": "Almanya", "fd": "D1", "tsdb": 4331, "fpl": False},
    "I1":  {"name": "Serie A", "country": "İtalya", "fd": "I1", "tsdb": 4332, "fpl": False},
    "F1":  {"name": "Ligue 1", "country": "Fransa", "fd": "F1", "tsdb": 4334, "fpl": False},
}
SEASON = "2627"
PREV_SEASON = "2526"
TSDB_KEY = "123"
TSDB_SEASON = "2026-2027"
TSDB_PREV_SEASON = "2025-2026"


def _league_file(code, kind):
    return os.path.join(DATA_DIR, f"league_{code}_{kind}.csv")


def _download(url, path):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(r.text)


def fetch_league_files(code):
    """Ligin ham dosyalarını indirir (fd csv'leri + ortak fixtures.csv)."""
    meta = LEAGUES[code]
    if meta["fpl"]:
        fetch_all()
        return
    if meta["fd"]:
        _download(f"https://www.football-data.co.uk/mmz4281/{SEASON}/{meta['fd']}.csv",
                  _league_file(code, "cur"))
        _download(f"https://www.football-data.co.uk/mmz4281/{PREV_SEASON}/{meta['fd']}.csv",
                  _league_file(code, "prev"))
    _download(ODDS_URL, ODDS_FILE)


def tsdb_events(league_id, season, refresh=False):
    """TheSportsDB'den tur tur tüm sezon maçlarını çeker (önbellekli, devamlı)."""
    path = os.path.join(DATA_DIR, f"tsdb_{league_id}_{season}.json")
    cached, done_rounds = [], set()
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                cached, done_rounds = data.get("events", []), set(data.get("rounds", []))
            else:
                cached = data
        except Exception:
            cached, done_rounds = [], set()
    def _ev_key(e):
        return e.get("idEvent") or (e.get("dateEvent"), e.get("strHomeTeam"),
                                     e.get("strAwayTeam"))
    # Eski liste-formatı önbellek tur bilgisi taşımaz; turları olaylardan
    # çıkar ve yinelenen olayları ayıkla (aksi halde tüm sezon iki kez
    # eklenip eğitim verisi ikiye katlanır).
    seen_ids, deduped = set(), []
    for e in cached:
        k = _ev_key(e)
        if k not in seen_ids:
            seen_ids.add(k)
            deduped.append(e)
    cached = deduped
    if not done_rounds:
        done_rounds = {int(e["intRound"]) for e in cached
                       if str(e.get("intRound") or "").isdigit()}
    if cached and not refresh and len(done_rounds) >= 10:
        return cached
    events = list(cached)
    empty_streak = 0
    for rnd in range(1, 45):
        if rnd in done_rounds and not refresh:
            continue
        evs = []
        for attempt in range(3):
            try:
                r = requests.get(
                    f"https://www.thesportsdb.com/api/v1/json/{TSDB_KEY}/eventsround.php",
                    params={"id": league_id, "r": rnd, "s": season},
                    headers=HEADERS, timeout=20)
                evs = (r.json() or {}).get("events") or []
                break
            except Exception:
                time.sleep(2 + attempt * 3)
        if not evs:
            empty_streak += 1
            if rnd > 3 and empty_streak >= 3:
                break
            continue
        empty_streak = 0
        for e in evs:
            k = _ev_key(e)
            if k not in seen_ids:
                seen_ids.add(k)
                events.append(e)
        done_rounds.add(rnd)
        # ilerlemeyi kaydet: yeniden başlatmada kaldığı yerden devam eder
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"events": events, "rounds": sorted(done_rounds)}, fh)
        time.sleep(1.0)
    return events


def tsdb_next_fixtures(league_id, from_round, rounds=3):
    """Yaklaşan turların fikstürünü az sayıda çağrıyla çeker."""
    out = []
    for rnd in range(from_round, from_round + rounds):
        for attempt in range(3):
            try:
                r = requests.get(
                    f"https://www.thesportsdb.com/api/v1/json/{TSDB_KEY}/eventsround.php",
                    params={"id": league_id, "r": rnd, "s": TSDB_SEASON},
                    headers=HEADERS, timeout=20)
                out.extend((r.json() or {}).get("events") or [])
                break
            except Exception:
                time.sleep(2 + attempt * 3)
        time.sleep(1.0)
    return out


def _tsdb_match(e, name_to_id):
    """TheSportsDB maçını model maç sözlüğüne çevirir (oynanmışsa)."""
    h, a = e.get("strHomeTeam"), e.get("strAwayTeam")
    if h not in name_to_id or a not in name_to_id:
        return None
    if e.get("intHomeScore") is None or e.get("intAwayScore") is None:
        return None
    try:
        dt = datetime.strptime(e["dateEvent"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except Exception:
        return None
    return {"home": name_to_id[h], "away": name_to_id[a],
            "hg": int(e["intHomeScore"]), "ag": int(e["intAwayScore"]),
            "hthg": None, "htag": None, "hxg": None, "axg": None,
            "hs": None, "as": None, "hst": None, "ast": None,
            "hc": None, "ac": None, "hy": None, "ay": None, "hr": None,
            "ar": None, "hcards": None, "acards": None, "referee": None,
            "odds": {}, "date": dt}


def _played_rounds(matches, by_id):
    """Oynanmış tur sayısını takım başına maç sayısının medyanıyla tahmin eder.
    Erken oynanan ileri tur maçları (örn. İspanya'da öne çekilen 23. hafta)
    ve ertelenen maçlar medyanı bozmaz; max kullanmak bir sonraki turu atlatır."""
    counts = sorted(sum(1 for m in matches if t in (m["home"], m["away"]))
                    for t in by_id)
    if not counts:
        return 0
    return counts[len(counts) // 2]


def _assign_rounds(fixtures, base=0):
    """Fikstüre hafta numarası atar: ilk maçtan itibaren 7 günlük bloklar;
    ilk blok 8 maçtan azsa pencere genişletilir. base, oynanmış tur sayısıdır;
    yaklaşan ilk blok base+1 olarak numaralanır (örn. 14 tur oynanmışsa 15)."""
    fixtures = sorted(fixtures, key=lambda f: f["kickoff"])
    if not fixtures:
        return fixtures
    t0 = datetime.fromisoformat(fixtures[0]["kickoff"].replace("Z", "+00:00"))
    window = 7
    while window <= 14:
        n = sum(1 for f in fixtures
                if (datetime.fromisoformat(f["kickoff"].replace("Z", "+00:00")) - t0).days < window)
        if n >= 8:
            break
        window += 3
    for f in fixtures:
        dt = datetime.fromisoformat(f["kickoff"].replace("Z", "+00:00"))
        f["gw"] = base + 1 + int((dt - t0).days // window)
    return fixtures


def _norm_name(s):
    """Takım adını karşılaştırma için sadeleştirir (aksan/boşluk farkları)."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ı", "i").replace("İ", "i")
    return "".join(ch for ch in s.lower() if ch.isalnum())


TSDB_ALIASES = {"amed": "Amedspor", "istanbulbasaksehir": "Buyuksehyr",
                "basaksehir": "Buyuksehyr",
                "athleticbilbao": "Ath Bilbao", "atleticomadrid": "Ath Madrid",
                "celtavigo": "Celta", "deportivoalaves": "Alaves",
                "deportivodeacoruna": "La Coruna", "espanyol": "Espanol",
                "racingdesantander": "Santander", "rayovallecano": "Vallecano",
                "realbetis": "Betis", "realsociedad": "Sociedad",
                "bayerleverkusen": "Leverkusen", "borussiadortmund": "Dortmund",
                "borussiamonchengladbach": "M'gladbach",
                "eintrachtfrankfurt": "Ein Frankfurt", "koln": "FC Koln",
                "acmilan": "Milan", "intermilan": "Inter",
                "parissaintgermain": "Paris SG"}


def _tsdb_name_map(name_to_id):
    """TSDB takım adını fd kaydına bağlayan normalize harita."""
    norm = {_norm_name(n): i for n, i in name_to_id.items()}
    for alias, fd_name in TSDB_ALIASES.items():
        if fd_name in name_to_id:
            norm[alias] = name_to_id[fd_name]
    return norm


# ------------------------------------------------------------- Flashscore katmanı
# Flashscore veri akışları (x-fsign başlığıyla): gün akışı f_1 + maç
# istatistiği df_st (xG, şut, korner, kart). Sofascore API'si veri merkezi
# IP'lerine 403 verdiği için backend'de Flashscore kullanılır.
FS_TOURNAMENTS = {"E0": "dYlOSQOD", "T1": "Opdcd08Q", "T2": "Spw6Az1D",
                  "SP1": "QVmLl54o", "D1": "W6BOzpK2", "I1": "COuk57Ci",
                  "F1": "KIShoMk3"}
FS_HEADERS = {**HEADERS, "x-fsign": "SW9D1eZo"}
FS_ALIASES = {"manchestercity": "Man City", "manchesterunited": "Man Utd",
              "tottenhamhotspur": "Spurs", "nottinghamforest": "Nott'm Forest",
              "wolverhamptonwanderers": "Wolves", "brightonhovealbion": "Brighton",
              "westhamunited": "West Ham", "newcastleunited": "Newcastle",
              "leedsunited": "Leeds", "igdirfk": "Iğdır", "vansporfk": "Vanspor",
              "manisafk": "Manisa", "bodrumfk": "Bodrum",
              "mardin1969spor": "Mardin 1969", "keciorengucu": "Ankara Keçiörengücü",
              "karagumruk": "Fatih Karagümrük", "amedspor": "Amed",
              "istanbulbasaksehir": "Buyuksehyr", "atleticomadrid": "Ath Madrid",
              "athleticbilbao": "Ath Bilbao", "realsociedad": "Sociedad",
              "realbetis": "Betis", "celtavigo": "Celta", "rayovallecano": "Vallecano",
              "racingdesantander": "Santander", "deportivoalaves": "Alaves",
              "deportivodeacoruna": "La Coruna", "bayerleverkusen": "Leverkusen",
              "borussiadortmund": "Dortmund", "borussiamonchengladbach": "M'gladbach",
              "eintrachtfrankfurt": "Ein Frankfurt", "1fckoln": "FC Koln",
              "acmilan": "Milan", "intermilan": "Inter", "internazionale": "Inter",
              "parissaintgermain": "Paris SG", "olympiquemarseille": "Marseille",
              "olympiquelyonnais": "Lyon", "asmonaco": "Monaco",
              "staderennais": "Rennes", "rcstrasbourg": "Strasbourg"}


def _fs_name_map(name_to_id):
    norm = {_norm_name(n): i for n, i in name_to_id.items()}
    for alias, target in FS_ALIASES.items():
        if target in name_to_id:
            norm[alias] = name_to_id[target]
    return norm


def _fs_parse_fields(block, first_key):
    fields = {}
    for part in (first_key + block).split("¬"):
        if "÷" in part:
            k, v = part.split("÷", 1)
            fields[k.strip()] = v
    return fields


def fs_fetch_day(offset):
    """Flashscore gün akışı (geçmiş günler önbellekten)."""
    day = (datetime.now(timezone.utc).date() +
           timedelta(days=offset))
    path = os.path.join(DATA_DIR, f"fs_day_{day.isoformat()}.txt")
    if offset < 0 and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    try:
        r = requests.get(f"https://www.flashscore.com/x/feed/f_1_{offset}_3_en_1",
                         headers=FS_HEADERS, timeout=25)
        r.raise_for_status()
        text = r.text
        time.sleep(0.25)
    except Exception:
        return ""
    if offset < 0 and text:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text


def fs_parse_day(text):
    """Gün akışını {turnuva_id: [maç,...]} olarak ayrıştırır."""
    out = {}
    for block in text.split("~ZA")[1:]:
        head = _fs_parse_fields(block.split("~AA")[0], "ZA")
        tid = head.get("ZEE")
        if not tid:
            continue
        matches = []
        for mb in block.split("~AA")[1:]:
            mf = _fs_parse_fields(mb, "AA")
            if not mf.get("AA") or not mf.get("AE"):
                continue
            matches.append(mf)
        out[tid] = matches
    return out


FS_PATHS = {"E0": "/football/england/premier-league/",
            "T1": "/football/turkey/super-lig/",
            "T2": "/football/turkey/1-lig/",
            "SP1": "/football/spain/laliga/",
            "D1": "/football/germany/bundesliga/",
            "I1": "/football/italy/serie-a/",
            "F1": "/football/france/ligue-1/"}


def fs_tournament_page(code, kind):
    """Turnuva sayfasına gömülü sonuç/fikstür akışını çeker (günlük önbellek)."""
    today = datetime.now(timezone.utc).date().isoformat()
    path = os.path.join(DATA_DIR, f"fs_page_{code}_{kind}_{today}.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    try:
        r = requests.get(f"https://www.flashscore.com{FS_PATHS[code]}{kind}/",
                         headers=HEADERS, timeout=25)
        html = r.text
    except Exception:
        return ""
    import re as _re
    m = _re.search(r"initialFeeds\['" + kind + r"'\]\s*=\s*\{\s*data:\s*`([^`]*)`",
                   html)
    if not m:
        m = _re.search(r'initialFeeds\["summary-' + kind +
                       r'"\]\s*=\s*\{\s*data:\s*`([^`]*)`', html)
    data = m.group(1) if m else ""
    if data:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(data)
    return data


def fs_collect(code, days_back=10, days_fwd=14):
    """Ligin maçlarını Flashscore'dan toplar (gün akışları + turnuva sayfası)."""
    tid = FS_TOURNAMENTS[code]
    by_mid = {}
    for offset in range(-days_back, days_fwd + 1):
        text = fs_fetch_day(offset)
        if not text:
            continue
        for mf in fs_parse_day(text).get(tid, []):
            by_mid[mf["AA"]] = mf
    for kind in ("results", "fixtures"):
        data = fs_tournament_page(code, kind)
        if data:
            for mf in fs_parse_day(data).get(tid, []):
                by_mid[mf["AA"]] = mf
    return list(by_mid.values())


def _fs_stats_cache():
    path = os.path.join(DATA_DIR, "fs_stats.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return {}
    return {}


def fs_match_stats(mid, cache):
    """Maç istatistiği (xG/şut/korner/kart); önbellekli."""
    if mid in cache:
        return cache[mid]
    stats = None
    try:
        r = requests.get(f"https://www.flashscore.com/x/feed/df_st_1_{mid}",
                         headers=FS_HEADERS, timeout=20)
        text = r.text if r.status_code == 200 else ""
    except Exception:
        text = ""
    if text and len(text) > 10:
        want = {"Expected goals (xG)": ("hxg", "axg"),
                "Total shots": ("hs", "as"),
                "Shots on target": ("hst", "ast"),
                "Corner kicks": ("hc", "ac"),
                "Yellow cards": ("hy", "ay"),
                "Red cards": ("hr", "ar")}
        stats = {}
        for seg in text.split("~SD")[1:]:
            f = _fs_parse_fields(seg, "SD")
            name = f.get("SG")
            if name in want and want[name][0] not in stats:
                try:
                    stats[want[name][0]] = float(f["SH"])
                    stats[want[name][1]] = float(f["SI"])
                except Exception:
                    pass
        if stats:
            for k in ("hs", "as", "hst", "ast", "hc", "ac", "hy", "ay", "hr", "ar"):
                if k in stats:
                    stats[k] = int(stats[k])
            if "hy" in stats:
                stats["hcards"] = stats.get("hy", 0) + stats.get("hr", 0)
                stats["acards"] = stats.get("ay", 0) + stats.get("ar", 0)
        else:
            stats = None
    cache[mid] = stats
    return stats


def _fs_to_match(mf, norm, stats):
    """Flashscore kaydını model maç sözlüğüne çevirir (bitmiş maç)."""
    h = norm.get(_norm_name(mf.get("AE") or ""))
    a = norm.get(_norm_name(mf.get("AF") or ""))
    if not h or not a or mf.get("AB") != "3":
        return None
    try:
        hg, ag = int(mf["AG"]), int(mf["AH"])
        dt = datetime.fromtimestamp(int(mf["AD"]), tz=timezone.utc)
    except Exception:
        return None
    # BC/BD ikinci yarı golleri; ilk yarı = toplam - ikinci yarı
    try:
        hthg = hg - int(mf.get("BC") or 0)
        htag = ag - int(mf.get("BD") or 0)
        if hthg < 0 or htag < 0:
            hthg = htag = None
    except Exception:
        hthg = htag = None
    m = {"home": h, "away": a, "hg": hg, "ag": ag, "hthg": hthg, "htag": htag,
         "hxg": None, "axg": None, "hs": None, "as": None, "hst": None,
         "ast": None, "hc": None, "ac": None, "hy": None, "ay": None,
         "hr": None, "ar": None, "hcards": None, "acards": None,
         "referee": None, "odds": {}, "date": dt, "fs_id": mf["AA"]}
    if stats:
        m.update(stats)
    return m


def fs_league_data(code, name_to_id, stats_budget=80):
    """Lig için Flashscore maçları + fikstürü; istatistik çekimi bütçeli."""
    norm = _fs_name_map(name_to_id)
    raw = fs_collect(code)
    cache = _fs_stats_cache()
    matches, fixtures, missing_stats = [], [], 0
    for mf in raw:
        if mf.get("AB") == "3":
            stats = cache.get(mf["AA"], "unset")
            if stats == "unset":
                if missing_stats < stats_budget:
                    stats = fs_match_stats(mf["AA"], cache)
                    missing_stats += 1
                    time.sleep(0.35)
                else:
                    stats = None
            m = _fs_to_match(mf, norm, stats if isinstance(stats, dict) else None)
            if m:
                matches.append(m)
        elif mf.get("AB") == "1":
            h = norm.get(_norm_name(mf.get("AE") or ""))
            a = norm.get(_norm_name(mf.get("AF") or ""))
            if h and a:
                dt = datetime.fromtimestamp(int(mf["AD"]), tz=timezone.utc)
                fixtures.append({"home": h, "away": a, "kickoff": dt.isoformat()})
    path = os.path.join(DATA_DIR, "fs_stats.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh)
    matches.sort(key=lambda m: m["date"])
    with_stats = sum(1 for m in matches if m["hxg"] is not None)
    coverage = with_stats / len(matches) if matches else 0.0
    return matches, fixtures, coverage


def sofa_matches(code, name_to_id):
    """Sofascore köprüsünden gelen maç istatistikleri (varsa).

    Repo içindeki tohum dosyası (data/sofa_<code>.json) taban alınır;
    DATA_DIR'deki çalışma kopyası (ingest ile gelenler) üzerine yazılır.
    Böylece Render yeniden başlasa bile backfill kaybolmaz."""
    store = {}
    seed = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", f"sofa_{code}.json")
    for path in (seed, os.path.join(DATA_DIR, f"sofa_{code}.json")):
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    store.update(json.load(fh))
            except Exception:
                pass
    if not store:
        return []
    norm = _fs_name_map(name_to_id)
    out = []
    for ev in store.values():
        h = norm.get(_norm_name(ev.get("home") or ""))
        a = norm.get(_norm_name(ev.get("away") or ""))
        if h is None or a is None or ev.get("hg") is None:
            continue
        try:
            dt = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
        except Exception:
            continue
        m = {"home": h, "away": a, "hg": ev["hg"], "ag": ev["ag"],
             "hthg": ev.get("hthg"), "htag": ev.get("htag"),
             "hxg": ev.get("hxg"), "axg": ev.get("axg"),
             "hs": ev.get("hs"), "as": ev.get("as"),
             "hst": ev.get("hst"), "ast": ev.get("ast"),
             "hc": ev.get("hc"), "ac": ev.get("ac"),
             "hy": ev.get("hy"), "ay": ev.get("ay"),
             "hr": ev.get("hr"), "ar": ev.get("ar"),
             "hcards": None, "acards": None,
             "referee": None, "odds": {}, "date": dt}
        if m["hy"] is not None:
            m["hcards"] = (m["hy"] or 0) + (m["hr"] or 0)
            m["acards"] = (m["ay"] or 0) + (m["ar"] or 0)
        out.append(m)
    return out


def _merge_fs(matches, fs_matches):
    """Ek kaynak maçlarını ana listeye ekler; eksik istatistikleri doldurur.

    Eşleştirme (ev, deplasman) + ±2 gün toleransıyla yapılır (kaynakların
    tarih/saat dilimi farkları yinelenen maç yaratmasın diye).
    """
    by_pair = {}
    for m in matches:
        by_pair.setdefault((m["home"], m["away"]), []).append(m)
    for fm in fs_matches:
        base = None
        for cand in by_pair.get((fm["home"], fm["away"]), []):
            if abs((cand["date"] - fm["date"]).days) <= 2:
                base = cand
                break
        if base is not None:
            for k in ("hxg", "axg", "hs", "as", "hst", "ast", "hc", "ac",
                      "hy", "ay", "hr", "ar", "hcards", "acards", "hthg", "htag"):
                if base.get(k) is None and fm.get(k) is not None:
                    base[k] = fm[k]
        else:
            matches.append(fm)
            by_pair.setdefault((fm["home"], fm["away"]), []).append(fm)
    return sorted(matches, key=lambda m: m["date"])


def build_league(code, refresh=False):
    """Ligi eğitir ve web katmanının beklediği durum sözlüğünü döndürür."""
    meta = LEAGUES[code]
    if meta["fpl"]:
        fpl, rows, odds_rows, prev_rows = load_data(refresh=refresh)
        by_id, by_name, name_to_id = team_maps(fpl)
        matches = supplement_with_fpl(parse_matches(rows, name_to_id), fpl, by_id)
        try:
            fs_matches, _fs_fix, coverage = fs_league_data(code, name_to_id)
            matches = _merge_fs(matches, fs_matches)
            matches = _merge_fs(matches, sofa_matches(code, name_to_id))
        except Exception:
            coverage = 1.0
        pred = Predictor(by_id.keys(), use_xg=True).fit(matches)
        injuries = injury_report(fpl.get("players", []), by_id.keys())
        pred.set_injuries(injuries)
        return {"code": code, "meta": meta, "pred": pred, "by_id": by_id,
                "by_name": by_name, "matches": matches,
                "fixtures": upcoming_fixtures(fpl),
                "odds": parse_odds(odds_rows, name_to_id, div="E0"),
                "h2h": parse_h2h(prev_rows, matches, name_to_id),
                "injuries": injuries, "use_xg": True, "has_odds": True,
                "stats_coverage": coverage}

    cur_path = _league_file(code, "cur") if meta["fd"] else None
    if refresh or (cur_path and not os.path.exists(cur_path)) or \
            not os.path.exists(ODDS_FILE):
        fetch_league_files(code)
    odds_rows = _read_csv(ODDS_FILE)

    if meta["fd"]:
        rows = _read_csv(cur_path)
        prev_rows = _read_csv(_league_file(code, "prev"))
        names = sorted({r["HomeTeam"] for r in rows if r.get("HomeTeam")} |
                       {r["AwayTeam"] for r in rows if r.get("AwayTeam")})
        name_to_id = {n: i + 1 for i, n in enumerate(names)}
        by_id = {i: n for n, i in name_to_id.items()}
        matches = parse_matches(rows, name_to_id)
        use_xg = any(m["hxg"] is not None for m in matches)
        # Flashscore: tazelik + eksik istatistik tamamlama
        fs_fixtures, coverage = [], 1.0
        try:
            fs_matches, fs_fixtures, coverage = fs_league_data(code, name_to_id)
            matches = _merge_fs(matches, fs_matches)
            matches = _merge_fs(matches, sofa_matches(code, name_to_id))
            use_xg = any(m["hxg"] is not None for m in matches)
        except Exception:
            pass
        # fikstür: fixtures.csv'de varsa oradan, yoksa TSDB'den
        fixtures = []
        for r in odds_rows:
            if r.get("Div") != meta["fd"]:
                continue
            h, a = r.get("HomeTeam"), r.get("AwayTeam")
            if h not in name_to_id or a not in name_to_id:
                continue
            try:
                dt = datetime.strptime(f"{r['Date']} {r.get('Time') or '15:00'}",
                                       "%d/%m/%Y %H:%M").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            fixtures.append({"home": name_to_id[h], "away": name_to_id[a],
                             "kickoff": dt.isoformat()})
        odds = parse_odds(odds_rows, name_to_id, div=meta["fd"])
        _today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0,
                                                    microsecond=0)
        fixtures = [f for f in fixtures
                    if datetime.fromisoformat(f["kickoff"].replace("Z", "+00:00")) >= _today]
        # Fikstürü her zaman Flashscore + TSDB yaklaşan turlarıyla tamamla:
        # fixtures.csv bir sonraki tura erken yuvarlanırsa bu hafta sonunun
        # turu sayfadan kaybolmasın (SP1'de 16. hafta böyle kayboldu).
        seen = {(f["home"], f["away"]) for f in fixtures}
        for f in fs_fixtures:
            if (f["home"], f["away"]) not in seen:
                fixtures.append(f)
                seen.add((f["home"], f["away"]))
        if meta["tsdb"]:
            norm = _tsdb_name_map(name_to_id)
            played_rounds = _played_rounds(matches, by_id)
            for e in tsdb_next_fixtures(meta["tsdb"], played_rounds + 1, rounds=3):
                h = norm.get(_norm_name(e.get("strHomeTeam") or ""))
                a = norm.get(_norm_name(e.get("strAwayTeam") or ""))
                if h and a and e.get("intHomeScore") is None and (h, a) not in seen:
                    fixtures.append({"home": h, "away": a,
                                     "kickoff": f"{e['dateEvent']}T{e.get('strTime') or '15:00:00'}+00:00"})
        h2h = parse_h2h(prev_rows, matches, name_to_id)
    else:
        # TFF 1. Lig: sonuçlar TheSportsDB + Flashscore (istatistikler
        # Flashscore'dan; id'ler biriktikçe kapsama büyür)
        events = tsdb_events(meta["tsdb"], TSDB_SEASON, refresh=refresh)
        prev_events = tsdb_events(meta["tsdb"], TSDB_PREV_SEASON, refresh=refresh)
        names = sorted({e["strHomeTeam"] for e in events} |
                       {e["strAwayTeam"] for e in events})
        name_to_id = {n: i + 1 for i, n in enumerate(names)}
        by_id = {i: n for n, i in name_to_id.items()}
        matches = sorted((m for m in (_tsdb_match(e, name_to_id) for e in events)
                          if m), key=lambda m: m["date"])
        fixtures = [{"home": name_to_id[e["strHomeTeam"]],
                     "away": name_to_id[e["strAwayTeam"]],
                     "kickoff": f"{e['dateEvent']}T{e.get('strTime') or '15:00:00'}+00:00"}
                    for e in events if e.get("intHomeScore") is None
                    and e.get("strHomeTeam") in name_to_id]
        coverage = 0.0
        try:
            fs_matches, fs_fixtures, coverage = fs_league_data(
                code, name_to_id, stats_budget=150)
            matches = _merge_fs(matches, fs_matches)
            matches = _merge_fs(matches, sofa_matches(code, name_to_id))
            if fs_fixtures:
                seen = {(f["home"], f["away"]) for f in fixtures}
                fixtures += [f for f in fs_fixtures
                             if (f["home"], f["away"]) not in seen]
        except Exception:
            pass
        use_xg = any(m["hxg"] is not None for m in matches)
        odds = {}
        h2h = {}
        for e in prev_events:
            m = _tsdb_match(e, name_to_id)
            if m:
                key = tuple(sorted((m["home"], m["away"])))
                h2h.setdefault(key, []).append(
                    {"home": m["home"], "away": m["away"], "hg": m["hg"],
                     "ag": m["ag"], "date": m["date"].strftime("%d/%m/%Y")})
        for m in matches:
            key = tuple(sorted((m["home"], m["away"])))
            h2h.setdefault(key, []).append(
                {"home": m["home"], "away": m["away"], "hg": m["hg"],
                 "ag": m["ag"], "date": m["date"].strftime("%d/%m/%Y")})

    by_name = {n.lower(): i for n, i in name_to_id.items()}
    now = datetime.now(timezone.utc)
    fixtures = [f for f in fixtures
                if datetime.fromisoformat(f["kickoff"].replace("Z", "+00:00"))
                >= now.replace(hour=0, minute=0, second=0, microsecond=0)]
    pred = Predictor(by_id.keys(), use_xg=use_xg).fit(matches)
    played_rounds = _played_rounds(matches, by_id)
    return {"code": code, "meta": meta, "pred": pred, "by_id": by_id,
            "by_name": by_name, "matches": matches,
            "fixtures": _assign_rounds(fixtures, base=played_rounds),
            "odds": odds, "h2h": h2h,
            "injuries": {}, "use_xg": use_xg, "has_odds": bool(odds),
            "stats_coverage": coverage}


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
    """xG (yoksa gol) üzerinden yinelemeli ölçekleme ile hücum/savunma güçleri."""

    def __init__(self, team_ids, half_life=XG_HALF_LIFE, use_xg=True):
        self.teams = list(team_ids)
        self.half_life = half_life
        self.hk, self.ak = ("hxg", "axg") if use_xg else ("hg", "ag")
        self.shrink = 0.0 if use_xg else 0.25  # gol gürültüsüne karşı büzülme

    def fit(self, matches, ref=None):
        ref = ref or (matches[-1]["date"] if matches else datetime.now(timezone.utc))
        self.att = {t: 1.0 for t in self.teams}
        self.dfn = {t: 1.0 for t in self.teams}
        played = [m for m in matches if m.get(self.hk) is not None]
        if not played:
            self.base = 1.35
            return self
        w = {}
        for m in played:
            age = max((ref - m["date"]).total_seconds() / 86400, 0)
            w[id(m)] = 0.5 ** (age / self.half_life) if self.half_life else 1.0
        total_w = sum(w.values())
        self.base = sum(w[id(m)] * (m[self.hk] + m[self.ak]) for m in played) / (2 * total_w)
        for _ in range(60):
            new_att, new_dfn = {}, {}
            for t in self.teams:
                num_a = den_a = num_d = den_d = 0.0
                for m in played:
                    mw = w[id(m)]
                    if m["home"] == t:
                        num_a += mw * m[self.hk]; den_a += mw * self.base * self.dfn[m["away"]]
                        num_d += mw * m[self.ak]; den_d += mw * self.base * self.att[m["away"]]
                    elif m["away"] == t:
                        num_a += mw * m[self.ak]; den_a += mw * self.base * self.dfn[m["home"]]
                        num_d += mw * m[self.hk]; den_d += mw * self.base * self.att[m["home"]]
                new_att[t] = num_a / den_a if den_a else 1.0
                new_dfn[t] = num_d / den_d if den_d else 1.0
            # ortalamaları 1'e normalize et
            ma = sum(new_att.values()) / len(new_att)
            md = sum(new_dfn.values()) / len(new_dfn)
            self.att = {t: v / ma for t, v in new_att.items()}
            self.dfn = {t: v / md for t, v in new_dfn.items()}
        if self.shrink:
            self.att = {t: 1 + (v - 1) * (1 - self.shrink) for t, v in self.att.items()}
            self.dfn = {t: 1 + (v - 1) * (1 - self.shrink) for t, v in self.dfn.items()}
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
    def __init__(self, team_ids, blend_w=BLEND_W, elo_k=ELO_K, elo_home=ELO_HOME,
                 use_xg=True):
        self.team_ids = list(team_ids)
        self.blend_w = blend_w
        self.elo_k = elo_k
        self.elo_home = elo_home
        self.use_xg = use_xg

    def fit(self, matches):
        self.matches = matches
        self.elo = Elo(self.team_ids, k=self.elo_k, home_adv=self.elo_home).fit(matches)
        self.xg = XGRatings(self.team_ids, use_xg=self.use_xg).fit(matches)
        self.corners = CornerRatings(self.team_ids).fit(matches)
        self.cards = CountRatings(self.team_ids, "hcards", "acards").fit(matches)
        self.shots = CountRatings(self.team_ids, "hs", "as").fit(matches)
        self.ref_factors = referee_card_factors(matches)
        self.ht = ht_ratios(matches, self.team_ids)
        self.injuries = {}
        # veri varlığı: olmayan marketler üretilmez
        self.has_corners = any(m.get("hc") is not None for m in matches)
        self.has_cards = any(m.get("hcards") is not None for m in matches)
        self.has_shots = any(m.get("hs") is not None for m in matches)
        self.has_ht = any(m.get("hthg") is not None for m in matches)
        return self

    def set_injuries(self, report):
        self.injuries = report or {}
        return self

    def predict(self, home, away):
        lam, mu = self.xg.expected_xg(home, away)
        if self.injuries:
            lam_f, mu_f = injury_factors(self.injuries, home, away)
            lam, mu = lam * lam_f, mu * mu_f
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


class CountRatings:
    """Sayım istatistikleri (kart, şut) için genel güç modeli + NB dağılımı.
    home_key/away_key: maç sözlüğündeki ev/deplasman sayım alanları."""

    def __init__(self, team_ids, home_key, away_key, half_life=XG_HALF_LIFE):
        self.teams = list(team_ids)
        self.hk, self.ak = home_key, away_key
        self.half_life = half_life

    def fit(self, matches, ref=None):
        ref = ref or (matches[-1]["date"] if matches else datetime.now(timezone.utc))
        self.att = {t: 1.0 for t in self.teams}
        self.dfn = {t: 1.0 for t in self.teams}
        played = [m for m in matches if m.get(self.hk) is not None]
        if not played:
            self.base, self.home_boost, self.nb_r = 1.0, 1.0, 20.0
            return self
        w = {}
        for m in played:
            age = max((ref - m["date"]).total_seconds() / 86400, 0)
            w[id(m)] = 0.5 ** (age / self.half_life)
        tw = sum(w.values())
        self.base = sum(w[id(m)] * (m[self.hk] + m[self.ak]) for m in played) / (2 * tw)
        home_v = sum(w[id(m)] * m[self.hk] for m in played) / tw
        away_v = sum(w[id(m)] * m[self.ak] for m in played) / tw
        self.home_boost = math.sqrt(home_v / away_v) if away_v else 1.0
        for _ in range(60):
            new_att, new_dfn = {}, {}
            for t in self.teams:
                num_a = den_a = num_d = den_d = 0.0
                for m in played:
                    mw = w[id(m)]
                    if m["home"] == t:
                        num_a += mw * m[self.hk]; den_a += mw * self.base * self.dfn[m["away"]] * self.home_boost
                        num_d += mw * m[self.ak]; den_d += mw * self.base * self.att[m["away"]] / self.home_boost
                    elif m["away"] == t:
                        num_a += mw * m[self.ak]; den_a += mw * self.base * self.dfn[m["home"]] / self.home_boost
                        num_d += mw * m[self.hk]; den_d += mw * self.base * self.att[m["home"]] * self.home_boost
                new_att[t] = num_a / den_a if den_a else 1.0
                new_dfn[t] = num_d / den_d if den_d else 1.0
            ma = sum(new_att.values()) / len(new_att)
            md = sum(new_dfn.values()) / len(new_dfn)
            self.att = {t: v / ma for t, v in new_att.items()}
            self.dfn = {t: v / md for t, v in new_dfn.items()}
        totals = np.array([m[self.hk] + m[self.ak] for m in played], dtype=float)
        mu, var = totals.mean(), totals.var()
        self.nb_r = float(mu * mu / max(var - mu, 1e-6)) if var > mu else 100.0
        return self

    def expected(self, home, away):
        eh = self.base * self.att[home] * self.dfn[away] * self.home_boost
        ea = self.base * self.att[away] * self.dfn[home] / self.home_boost
        return eh, ea

    def _nb_probs(self, mu, lines):
        from scipy.stats import nbinom
        r = self.nb_r
        p = r / (r + mu)
        ks = np.arange(0, 60)
        pmf = nbinom.pmf(ks, r, p)
        return {line: {"over": float(pmf[ks > line].sum()),
                       "under": float(pmf[ks <= line].sum())} for line in lines}

    def total_probs(self, home, away, lines):
        eh, ea = self.expected(home, away)
        return {"expected_home": eh, "expected_away": ea,
                "expected_total": eh + ea, "lines": self._nb_probs(eh + ea, lines)}


def referee_card_factors(matches):
    """Hakem başına kart ortalamasının lig ortalamasına oranı."""
    by_ref, totals = {}, []
    for m in matches:
        if m.get("hy") is None or not m.get("referee"):
            continue
        cards = m["hy"] + m["ay"] + m["hr"] + m["ar"]
        by_ref.setdefault(m["referee"], []).append(cards)
        totals.append(cards)
    if not totals:
        return {}
    league = sum(totals) / len(totals)
    out = {}
    for ref, vals in by_ref.items():
        # az maçlı hakemleri lig ortalamasına büz
        n = len(vals)
        avg = (sum(vals) + 4 * league) / (n + 4)
        out[ref] = {"factor": avg / league, "matches": n,
                    "avg_cards": sum(vals) / n}
    return out


# ------------------------------------------------------- sakatlık / kadro
def injury_report(players, team_ids):
    """FPL oyuncu verisinden takım bazında sakatlık etkisi.
    Dönen: {team_id: {"att_loss", "def_loss", "absentees": [...]}}"""
    report = {}
    for t in team_ids:
        squad = [p for p in players if p["team"] == t]
        team_xg = sum(float(p["expected_goals"] or 0) for p in squad) or 1.0
        team_xa = sum(float(p["expected_assists"] or 0) for p in squad) or 1.0
        def_minutes = sum(p["minutes"] for p in squad
                          if p["element_type"] in (1, 2)) or 1
        att_loss = def_loss = 0.0
        absentees = []
        for p in squad:
            chance = p["chance_of_playing_next_round"]
            if chance is None or chance >= 100:
                continue
            if p["minutes"] < 180:  # düzenli oynamayanı sayma
                continue
            miss = 1 - chance / 100.0
            if p["element_type"] in (3, 4):
                share = (float(p["expected_goals"] or 0) / team_xg
                         + float(p["expected_assists"] or 0) / team_xa) / 2
                att_loss += share * miss
            else:
                share = p["minutes"] / def_minutes
                def_loss += share * miss
            absentees.append({"name": p["web_name"], "chance": chance,
                              "news": p["news"] or "", "minutes": p["minutes"]})
        report[t] = {"att_loss": att_loss, "def_loss": def_loss,
                     "absentees": sorted(absentees, key=lambda x: -x["minutes"])}
    return report


def injury_factors(report, home, away):
    """Sakatlık kayıplarını λ çarpanlarına çevirir (üst sınırlı)."""
    rh = report.get(home, {"att_loss": 0, "def_loss": 0})
    ra = report.get(away, {"att_loss": 0, "def_loss": 0})
    lam_f = max(0.82, 1 - 0.8 * rh["att_loss"]) * min(1.15, 1 + 0.6 * ra["def_loss"])
    mu_f = max(0.82, 1 - 0.8 * ra["att_loss"]) * min(1.15, 1 + 0.6 * rh["def_loss"])
    return lam_f, mu_f


# ------------------------------------------------------- dinlenme / hava
def rest_info(matches, team_id, kickoff_iso):
    kick = datetime.fromisoformat(kickoff_iso.replace("Z", "+00:00"))
    past = [m for m in matches if team_id in (m["home"], m["away"])
            and m["date"] < kick]
    if not past:
        return {"rest_days": None, "last14": 0}
    last = max(m["date"] for m in past)
    return {"rest_days": (kick - last).days,
            "last14": sum(1 for m in past if (kick - m["date"]).days <= 14)}


STADIUMS = {  # takım adı -> (enlem, boylam)
    "Arsenal": (51.555, -0.108), "Aston Villa": (52.509, -1.885),
    "Bournemouth": (50.735, -1.838), "Brentford": (51.491, -0.289),
    "Brighton": (50.861, -0.083), "Chelsea": (51.482, -0.191),
    "Coventry City": (52.448, -1.495), "Crystal Palace": (51.398, -0.086),
    "Everton": (53.427, -3.004), "Fulham": (51.475, -0.222),
    "Hull City": (53.746, -0.367), "Ipswich Town": (52.055, 1.145),
    "Leeds": (53.778, -1.572), "Liverpool": (53.431, -2.961),
    "Man City": (53.483, -2.200), "Man Utd": (53.463, -2.291),
    "Newcastle": (54.975, -1.622), "Nott'm Forest": (52.940, -1.133),
    "Spurs": (51.604, -0.066), "Sunderland": (54.915, -1.388),
    "Wolves": (52.590, -2.130),
}


def fetch_weather(team_name, kickoff_iso):
    """met.no'dan maç saatine en yakın hava tahmini (başarısızsa None)."""
    coords = STADIUMS.get(team_name)
    if not coords:
        return None
    try:
        r = requests.get(
            "https://api.met.no/weatherapi/locationforecast/2.0/compact",
            params={"lat": coords[0], "lon": coords[1]},
            headers={"User-Agent": "pl-bahis-modeli/1.0 github.com/berkaysametsaatci"},
            timeout=15)
        r.raise_for_status()
        series = r.json()["properties"]["timeseries"]
        kick = datetime.fromisoformat(kickoff_iso.replace("Z", "+00:00"))
        best = min(series, key=lambda s: abs(
            (datetime.fromisoformat(s["time"].replace("Z", "+00:00")) - kick).total_seconds()))
        if abs((datetime.fromisoformat(best["time"].replace("Z", "+00:00")) - kick).total_seconds()) > 6 * 3600:
            return None
        det = best["data"]["instant"]["details"]
        precip = best["data"].get("next_1_hours", {}).get("details", {}).get("precipitation_amount")
        return {"temp": det.get("air_temperature"),
                "wind": det.get("wind_speed"), "precip": precip}
    except Exception:
        return None


# ------------------------------------------------------- value analizi
def value_rows(mk, odds):
    """Model olasılığı vs şirket oranı: EV ve Kelly."""
    if not odds:
        return []
    m = mk["markets"]
    specs = [
        ("MS 1", m["1"], odds.get("avg_h"), odds.get("max_h")),
        ("MS X", m["X"], odds.get("avg_d"), odds.get("max_d")),
        ("MS 2", m["2"], odds.get("avg_a"), odds.get("max_a")),
        ("Üst 2.5", m["Üst 2.5"], odds.get("avg_over25"), odds.get("max_over25")),
        ("Alt 2.5", m["Alt 2.5"], odds.get("avg_under25"), odds.get("max_under25")),
    ]
    rows = []
    for name, p, avg, mx in specs:
        price = mx or avg
        if not price:
            continue
        ev = p * price - 1
        kelly = max(0.0, ev / (price - 1)) if price > 1 else 0.0
        rows.append({"market": name, "p": p, "fair": fair_odds(p),
                     "avg_odds": avg, "max_odds": mx, "price": price,
                     "ev": ev, "kelly": kelly, "quarter_kelly": kelly / 4,
                     "is_value": ev >= 0.05})
    return rows


def value_backtest(matches, team_ids, weeks=6, edge=0.05, use_xg=True):
    """Kapanış oranlarıyla (Avg) value stratejisinin geriye dönük testi."""
    start = matches[0]["date"]
    def wk(m):
        return int((m["date"] - start).days // 7)
    weeks_all = sorted({wk(m) for m in matches})
    test_weeks = weeks_all[-weeks:]
    stats = {"bets": 0, "wins": 0, "profit": 0.0, "staked": 0.0,
             "bets_ou": 0, "wins_ou": 0, "profit_ou": 0.0}
    for w in test_weeks:
        train = [m for m in matches if wk(m) < w]
        test = [m for m in matches if wk(m) == w]
        if len(train) < 40:
            continue
        pred = Predictor(team_ids, use_xg=use_xg).fit(train)
        for m in test:
            o = m.get("odds") or {}
            if not o.get("avg_h"):
                continue
            p = pred.predict(m["home"], m["away"])
            cands = [(p["p_home"], o["avg_h"], m["hg"] > m["ag"]),
                     (p["p_draw"], o["avg_d"], m["hg"] == m["ag"]),
                     (p["p_away"], o["avg_a"], m["ag"] > m["hg"])]
            for prob, price, won in cands:
                if price and prob * price - 1 >= edge:
                    stats["bets"] += 1
                    stats["staked"] += 1
                    stats["wins"] += int(won)
                    stats["profit"] += (price - 1) if won else -1
            if o.get("avg_over25"):
                mk = markets(pred, m["home"], m["away"])["markets"]
                for prob, price, won in (
                        (mk["Üst 2.5"], o["avg_over25"], m["hg"] + m["ag"] >= 3),
                        (mk["Alt 2.5"], o["avg_under25"], m["hg"] + m["ag"] <= 2)):
                    if price and prob * price - 1 >= edge:
                        stats["bets_ou"] += 1
                        stats["wins_ou"] += int(won)
                        stats["profit_ou"] += (price - 1) if won else -1
    total_bets = stats["bets"] + stats["bets_ou"]
    total_profit = stats["profit"] + stats["profit_ou"]
    return {**stats, "total_bets": total_bets, "total_profit": total_profit,
            "roi": (total_profit / total_bets * 100) if total_bets else 0.0,
            "edge": edge, "weeks": weeks}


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


def markets(pred, home, away, odds=None):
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
    # ilk yarı (veri varsa)
    lam1 = mu1 = None
    if pred.has_ht:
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
    # korner / kart / şut (veri varsa)
    corners = cards = shots = None
    ref_name = (odds or {}).get("referee") if odds else None
    ref_factor = 1.0
    if pred.has_corners:
        corners = pred.corners.total_probs(home, away)
        for line, pr in corners["lines"].items():
            m[f"Korner Üst {line}"] = pr["over"]
            m[f"Korner Alt {line}"] = pr["under"]
    if pred.has_cards:
        cards = pred.cards.total_probs(home, away, lines=(2.5, 3.5, 4.5, 5.5, 6.5))
        if ref_name and ref_name in pred.ref_factors:
            ref_factor = 0.5 + 0.5 * pred.ref_factors[ref_name]["factor"]
            mu_c = cards["expected_total"] * ref_factor
            cards["lines"] = pred.cards._nb_probs(mu_c, (2.5, 3.5, 4.5, 5.5, 6.5))
            cards["expected_total"] = mu_c
        for line, pr in cards["lines"].items():
            m[f"Kart Üst {line}"] = pr["over"]
            m[f"Kart Alt {line}"] = pr["under"]
    if pred.has_shots:
        shots = pred.shots.total_probs(home, away, lines=(19.5, 21.5, 23.5, 25.5, 27.5))
        for line, pr in shots["lines"].items():
            m[f"Şut Üst {line}"] = pr["over"]
            m[f"Şut Alt {line}"] = pr["under"]
        eh_s, ea_s = pred.shots.expected(home, away)
        for label, mu_t in (("Ev Şut", eh_s), ("Dep Şut", ea_s)):
            base_line = math.floor(mu_t) + 0.5
            for line in (base_line - 2, base_line, base_line + 2):
                if line < 0.5:
                    continue
                pr = pred.shots._nb_probs(mu_t, (line,))[line]
                m[f"{label} Üst {line}"] = pr["over"]
                m[f"{label} Alt {line}"] = pr["under"]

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
    if pred.has_ht:
        add("İY Üst 0.5", m["İY Üst 0.5"], 0.66)
        add("İY Alt 1.5", m["İY Alt 1.5"], 0.64)
        best_ht = max((m["İY 1"], "İY 1"), (m["İY X"], "İY X"), (m["İY 2"], "İY 2"))
        add(best_ht[1], best_ht[0], 0.50)
    if pred.has_corners:
        add("Korner Üst 9.5" if m["Korner Üst 9.5"] >= m["Korner Alt 9.5"] else "Korner Alt 9.5",
            max(m["Korner Üst 9.5"], m["Korner Alt 9.5"]), 0.58)
        add("Korner Alt 10.5", m["Korner Alt 10.5"], 0.66)
        add("Korner Üst 8.5", m["Korner Üst 8.5"], 0.68)
    if pred.has_cards:
        add("Kart Üst 3.5" if m["Kart Üst 3.5"] >= m["Kart Alt 3.5"] else "Kart Alt 3.5",
            max(m["Kart Üst 3.5"], m["Kart Alt 3.5"]), 0.60)
        add("Kart Alt 4.5", m["Kart Alt 4.5"], 0.66)
    for combo in ("1 & Üst 2.5", "2 & Üst 2.5", "1 & KG Var", "2 & KG Var",
                  "KG Var & Üst 2.5", "1X & Alt 3.5", "X2 & Alt 3.5"):
        add(combo, m[combo], 0.46)
    recommendations = sorted(candidates, key=lambda c: -c["p"])[:4]

    return {"prediction": p, "markets": m, "corners": corners,
            "cards": cards, "shots": shots,
            "referee": {"name": ref_name, "factor": ref_factor,
                        "info": pred.ref_factors.get(ref_name) if ref_name else None},
            "ht_expected": {"home": lam1, "away": mu1},
            "recommendations": recommendations}


# ------------------------------------------------------- analiz motoru
def team_match_list(matches, team_id, n=10, venue=None):
    """Takımın son n maçı (en yeni üstte). venue: None/'home'/'away'."""
    out = []
    for m in reversed(matches):
        if venue == "home" and m["home"] != team_id:
            continue
        if venue == "away" and m["away"] != team_id:
            continue
        if team_id not in (m["home"], m["away"]):
            continue
        home = m["home"] == team_id
        gf = m["hg"] if home else m["ag"]
        ga = m["ag"] if home else m["hg"]
        out.append({
            "date": m["date"].strftime("%d.%m"),
            "opponent": m["away"] if home else m["home"],
            "venue": "Ev" if home else "Dep",
            "gf": gf, "ga": ga,
            "result": "G" if gf > ga else ("B" if gf == ga else "M"),
            "xgf": m["hxg"] if home else m["axg"],
            "xga": m["axg"] if home else m["hxg"],
            "shots": m["hs"] if home else m["as"],
            "sot": m["hst"] if home else m["ast"],
            "corners": m["hc"] if home else m["ac"],
            "cards": m["hcards"] if home else m["acards"],
            "htgf": (m["hthg"] if home else m["htag"]),
            "htga": (m["htag"] if home else m["hthg"]),
        })
        if len(out) >= n:
            break
    return out


def list_summary(match_list):
    """Maç listesinin özet istatistikleri."""
    if not match_list:
        return None
    n = len(match_list)
    def avg(key):
        vals = [m[key] for m in match_list if m[key] is not None]
        return sum(vals) / len(vals) if vals else None
    def rate(fn):
        return sum(1 for m in match_list if fn(m)) / n
    return {
        "matches": n,
        "w": sum(1 for m in match_list if m["result"] == "G"),
        "d": sum(1 for m in match_list if m["result"] == "B"),
        "l": sum(1 for m in match_list if m["result"] == "M"),
        "gf": avg("gf"), "ga": avg("ga"),
        "xgf": avg("xgf"), "xga": avg("xga"),
        "shots": avg("shots"), "corners": avg("corners"), "cards": avg("cards"),
        "btts": rate(lambda m: m["gf"] >= 1 and m["ga"] >= 1),
        "over25": rate(lambda m: m["gf"] + m["ga"] >= 3),
        "clean_sheet": rate(lambda m: m["ga"] == 0),
        "failed_score": rate(lambda m: m["gf"] == 0),
        "ppg": sum(3 if m["result"] == "G" else (1 if m["result"] == "B" else 0)
                   for m in match_list) / n,
        "form": "".join(m["result"] for m in reversed(match_list)),
    }


def half_splits(matches, team_id):
    """1. yarı / 2. yarı gol ortalamaları (attığı/yediği)."""
    ms = [m for m in matches if team_id in (m["home"], m["away"])
          and m["hthg"] is not None]
    if not ms:
        return None
    def avg(vals):
        return sum(vals) / len(vals) if vals else None
    h1f, h1a, h2f, h2a = [], [], [], []
    for m in ms:
        home = m["home"] == team_id
        f1 = m["hthg"] if home else m["htag"]
        a1 = m["htag"] if home else m["hthg"]
        f = m["hg"] if home else m["ag"]
        a = m["ag"] if home else m["hg"]
        h1f.append(f1); h1a.append(a1); h2f.append(f - f1); h2a.append(a - a1)
    return {"h1_for": avg(h1f), "h1_against": avg(h1a),
            "h2_for": avg(h2f), "h2_against": avg(h2a), "matches": len(ms)}


def strength_split(matches, team_id, table_order):
    """Üst yarı / alt yarı rakiplere karşı performans (puan tablosuna göre)."""
    top = set(table_order[:10])
    def summary(opps):
        ms = []
        for m in matches:
            if team_id not in (m["home"], m["away"]):
                continue
            opp = m["away"] if m["home"] == team_id else m["home"]
            if opp in opps:
                ms.append(m)
        if not ms:
            return None
        lst = []
        for m in ms:
            home = m["home"] == team_id
            gf = m["hg"] if home else m["ag"]
            ga = m["ag"] if home else m["hg"]
            lst.append({"gf": gf, "ga": ga,
                        "result": "G" if gf > ga else ("B" if gf == ga else "M"),
                        "xgf": m["hxg"] if home else m["axg"],
                        "xga": m["axg"] if home else m["hxg"],
                        "shots": None, "corners": None, "cards": None})
        return list_summary(lst)
    return {"vs_top": summary(top),
            "vs_bottom": summary(set(table_order[10:]))}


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

    fpl, rows, odds_rows, prev_rows = load_data(refresh=args.refresh)
    by_id, by_name, name_to_id = team_maps(fpl)
    matches = supplement_with_fpl(parse_matches(rows, name_to_id), fpl, by_id)
    fixtures = upcoming_fixtures(fpl)

    if args.backtest:
        r = backtest(matches, by_id.keys())
        print(f"Backtest: {r['matches']} maç, isabet %{r['accuracy']:.1f}, "
              f"log-loss {r['logloss']:.3f} (rastgele ≈ 1.099)")
        vb = value_backtest(matches, by_id.keys())
        print(f"Value testi (kapanış oranı, edge≥%5): {vb['total_bets']} bahis, "
              f"kar {vb['total_profit']:+.2f} birim, ROI %{vb['roi']:+.1f}")
        return

    pred = Predictor(by_id.keys()).fit(matches)
    pred.set_injuries(injury_report(fpl.get("players", []), by_id.keys()))
    odds_map = parse_odds(odds_rows, name_to_id)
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
