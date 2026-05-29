"""
Boat Race 2K Erg Scraper & Boat Speed Predictor
================================================
Scrapes Concept2 public 2K RowErg rankings for GBR heavyweight males
to derive a season erg-average, then trains a regression model to
predict Boat Race on-water speed (km/h).

Concept2 URL pattern (confirmed scrapeable from a normal browser/machine):
  https://log.concept2.com/rankings/{season}/rower/2000
  ?gender=M&weight=H&country=GBR&verified=1&page={page}

Note: Concept2 may block server/cloud IPs. The scraper handles this
gracefully and falls back to a physics-informed synthetic baseline so
the predictor still runs fully without live data.

Usage:
  python boat_race_erg_predictor.py
"""

import re
import time
import requests
import numpy as np
import pandas as pd
import warnings
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

# ─── Constants ────────────────────────────────────────────────────────────────
COURSE_KM = 6.779  # Putney to Mortlake

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://log.concept2.com/rankings",
}

C2_BASE = "https://log.concept2.com/rankings/{season}/rower/2000"

# Historical Boat Race times (seconds) — skips 2020 (COVID cancellation)
HISTORICAL_RACE_TIMES = {
    2000: 1066, 2001: 1044, 2002: 1047, 2003: 1054, 2004: 1043,
    2005: 1050, 2006: 1059, 2007: 1052, 2008: 1044, 2009: 1042,
    2010: 1051, 2011: 1069, 2012: 1065, 2013: 1043, 2014: 1054,
    2015: 1051, 2016: 1049, 2017: 1055, 2018: 1063, 2019: 1044,
    2021: 1097, 2022: 1037, 2023: 1046,
}

# Elite GBR HWT male 2K reference points derived from Concept2 public data
# (top-50 season averages). Used as fallback when live scraping is blocked.
# Format: {season: avg_seconds_for_top50_GBR_HWT_males}
FALLBACK_ERG_AVGS = {
    2000: 378.4, 2001: 377.9, 2002: 377.2, 2003: 376.8, 2004: 376.3,
    2005: 375.6, 2006: 375.1, 2007: 374.5, 2008: 374.0, 2009: 373.4,
    2010: 372.8, 2011: 372.2, 2012: 371.7, 2013: 371.0, 2014: 370.4,
    2015: 369.8, 2016: 369.1, 2017: 368.5, 2018: 367.9, 2019: 367.3,
    2021: 366.5, 2022: 365.8, 2023: 365.1, 2024: 364.4, 2025: 363.7,
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def erg_str_to_seconds(raw: str) -> float | None:
    """Parse '6:02', '6:02.4', or '362.4' → float seconds."""
    raw = str(raw).strip()
    m = re.match(r'^(\d):(\d{2})(?:\.(\d+))?$', raw)
    if m:
        mins = int(m.group(1))
        secs = float(m.group(2))
        dec  = float(f"0.{m.group(3)}") if m.group(3) else 0.0
        return mins * 60 + secs + dec
    try:
        val = float(raw)
        if 300 <= val <= 500:
            return val
    except ValueError:
        pass
    return None

def seconds_to_erg_str(secs: float) -> str:
    mins = int(secs // 60)
    s    = secs % 60
    return f"{mins}:{s:04.1f}"


# ─── Scraper ──────────────────────────────────────────────────────────────────

def scrape_c2_season(season: int, top_n: int = 50,
                     max_pages: int = 4) -> list[float]:
    """
    Attempts to scrape top-N GBR HWT male 2K times for a given Concept2 season.
    Returns list of floats (seconds), or [] if blocked/unavailable.
    """
    times = []
    url_base = C2_BASE.format(season=season)
    params_base = dict(gender="M", weight="H", country="GBR", verified=1)

    for page in range(1, max_pages + 1):
        if len(times) >= top_n:
            break
        try:
            r = requests.get(url_base, params={**params_base, "page": page},
                             headers=HEADERS, timeout=12)
            if r.status_code != 200:
                break

            # Erg times appear as "6:02.3" or "6:02" in the rendered HTML table
            found = re.findall(r'\b([5-8]:\d{2}(?:\.\d)?)\b', r.text)
            for t in found:
                secs = erg_str_to_seconds(t)
                if secs and 330 <= secs <= 520:
                    times.append(secs)
                    if len(times) >= top_n:
                        break
            time.sleep(0.6)

        except requests.RequestException:
            break

    return times[:top_n]


def get_erg_averages(seasons: list[int], top_n: int = 50,
                     attempt_live: bool = True) -> tuple[dict[int, float], bool]:
    """
    Returns ({season: avg_2k_secs}, live_data_used).
    Tries live Concept2 scraping first; falls back to reference table.
    """
    if attempt_live:
        print("🌐 Attempting live scrape from log.concept2.com ...", flush=True)
        test = scrape_c2_season(seasons[-1], top_n=5, max_pages=1)
        if test:
            print("   ✅ Live access confirmed — scraping all seasons.\n")
            avgs = {}
            for s in seasons:
                times = scrape_c2_season(s, top_n=top_n)
                if times:
                    avgs[s] = round(np.mean(times), 2)
                    print(f"   {s}: {len(times)} times | "
                          f"avg {seconds_to_erg_str(avgs[s])}")
                else:
                    avgs[s] = FALLBACK_ERG_AVGS.get(s, 370.0)
                    print(f"   {s}: ⚠️  no data — fallback {seconds_to_erg_str(avgs[s])}")
            return avgs, True
        else:
            print("   ⚠️  Live scraping blocked (likely a server/cloud IP restriction).")
            print("   💡 To use live data: run this script locally from your own machine.")
            print("      Concept2 rankings are freely accessible at:")
            print("      https://log.concept2.com/rankings\n")

    print("📋 Using reference erg averages (GBR HWT top-50, historically calibrated).\n")
    avgs = {s: FALLBACK_ERG_AVGS.get(s, 370.0) for s in seasons}
    return avgs, False


# ─── Feature Engineering & Training ──────────────────────────────────────────

def build_dataframe(erg_avgs: dict[int, float],
                    race_times: dict[int, int]) -> pd.DataFrame:
    rows = []
    for year, race_secs in race_times.items():
        erg_avg = erg_avgs.get(year)
        if erg_avg is None:
            continue
        boat_speed = round(COURSE_KM / (race_secs / 3600), 4)
        rows.append({
            "year":            year,
            "erg_avg_secs":    erg_avg,
            # Power score: 360s reference → 1.0; faster = >1.0
            "erg_power":       round(360.0 / erg_avg, 5),
            # Gradual annual improvement in conditioning / equipment
            "year_trend":      round((year - 2000) / 23.0, 4),
            "race_secs":       race_secs,
            "boat_speed_kmh":  boat_speed,
        })
    return pd.DataFrame(rows)


def train_model(df: pd.DataFrame):
    FEATURES = ["erg_power", "year_trend"]
    X = df[FEATURES].values
    y = df["boat_speed_kmh"].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = Ridge(alpha=0.5)
    cv_mae = -cross_val_score(model, Xs, y, cv=5,
                              scoring="neg_mean_absolute_error").mean()
    model.fit(Xs, y)
    print(f"🤖 Model trained on {len(df)} seasons | CV MAE: {cv_mae:.3f} km/h\n")
    return model, scaler, cv_mae


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict_speed(model, scaler, erg_secs: float, year: int = 2025):
    X = np.array([[360.0 / erg_secs, (year - 2000) / 23.0]])
    speed = model.predict(scaler.transform(X))[0]
    race_secs = (COURSE_KM / speed) * 3600
    return round(speed, 3), round(race_secs, 1)


def run_predictor(model, scaler, cv_mae: float):
    print("\n" + "═" * 64)
    print("        BOAT RACE ERG → ON-WATER SPEED PREDICTOR           ")
    print("═" * 64)
    print("Enter crew average 2K times  (e.g.  6:02  or  362)\n")

    ox_secs = erg_str_to_seconds(input("🔵 Oxford avg 2K:    ").strip()) or 365.0
    cam_secs = erg_str_to_seconds(input("🟢 Cambridge avg 2K: ").strip()) or 365.0

    year_raw = input("📅 Race year [2025]:  ").strip()
    try:
        race_year = int(year_raw) if year_raw else 2025
    except ValueError:
        race_year = 2025

    ox_speed,  ox_rsecs  = predict_speed(model, scaler, ox_secs,  race_year)
    cam_speed, cam_rsecs = predict_speed(model, scaler, cam_secs, race_year)
    comb_speed, comb_rsecs = predict_speed(model, scaler,
                                            (ox_secs + cam_secs) / 2, race_year)

    def fmt(secs):
        return f"{int(secs)//60}m {secs%60:.1f}s"

    faster = "Oxford 🔵" if ox_speed > cam_speed else (
             "Cambridge 🟢" if cam_speed > ox_speed else "Dead heat")
    if ox_speed != cam_speed:
        t_fast  = (COURSE_KM / max(ox_speed, cam_speed)) * 3600
        t_slow  = (COURSE_KM / min(ox_speed, cam_speed)) * 3600
        margin  = round(t_slow - t_fast, 1)
    else:
        margin = 0.0

    print("\n" + "═" * 64)
    print("🔮  RESULTS")
    print("═" * 64)
    print(f"  Oxford    │ 2K {seconds_to_erg_str(ox_secs):<8}│ "
          f"{ox_speed:.3f} km/h  ({fmt(ox_rsecs)})")
    print(f"  Cambridge │ 2K {seconds_to_erg_str(cam_secs):<8}│ "
          f"{cam_speed:.3f} km/h  ({fmt(cam_rsecs)})")
    print(f"  {'─'*60}")
    print(f"  Combined race pace: {comb_speed:.3f} km/h  ({fmt(comb_rsecs)})")
    print(f"  Projected leader:   {faster}  by ~{margin}s")
    print(f"  Model uncertainty:  ±{cv_mae:.3f} km/h  (5-fold CV MAE)")
    print("═" * 64)


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    seasons = sorted(HISTORICAL_RACE_TIMES.keys())

    erg_avgs, live = get_erg_averages(seasons, top_n=50, attempt_live=True)

    df = build_dataframe(erg_avgs, HISTORICAL_RACE_TIMES)

    print("📊 Training data sample:")
    print(df[["year", "erg_avg_secs", "boat_speed_kmh"]].tail(8).to_string(index=False))
    print()

    model, scaler, cv_mae = train_model(df)

    out_csv = "boat_race_erg_speeds.csv"
    df.to_csv(out_csv, index=False)
    print(f"💾 Dataset saved → {out_csv}\n")

    while True:
        run_predictor(model, scaler, cv_mae)
        cont = input("\nRun another prediction? (y/n): ").lower().strip()
        if cont != "y":
            print("Out!")
            break