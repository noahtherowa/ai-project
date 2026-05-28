"""
Boat Race Predictor (With 2K Erg Integration)
======================================================
Trains machine learning models on 6 distinct features:
  [Height, Weight, 2K Erg Score] for both Oxford and Cambridge.

Includes an interactive prediction loop at the bottom for custom user inputs.
"""

import re
import io
import time
import requests
import pandas as pd
import numpy as np
import warnings

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Constants ─────────────────────────────────────────────────────────────────
COURSE_KM   = 6.779          
START_YEAR  = 1970
END_YEAR    = 2023

# ── Feature & Input Parsing Helpers ───────────────────────────────────────────

def parse_erg_to_seconds(raw: str) -> float | None:
    """Converts 2k formats like '5:58', '6:04.2', or '362' into raw seconds."""
    raw = str(raw).strip()
    # mm:ss or mm:ss.d
    m = re.match(r'^(\d):(\d{2})(?:\.(\d+))?$', raw)
    if m:
        mins = int(m.group(1))
        secs = float(m.group(2))
        subsecs = float(f"0.{m.group(3)}") if m.group(3) else 0.0
        return mins * 60 + secs + subsecs
    # Pure seconds input
    try:
        val = float(raw)
        if 300 <= val <= 500: # Sanity check for a 2k (5:00 to 8:20)
            return val
    except ValueError:
        pass
    return None

def format_seconds_to_erg(seconds: float) -> str:
    """Converts raw seconds back into a traditional mm:ss.d erg split."""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins}:{secs:04.1f}"


# ── Dataset Generation ────────────────────────────────────────────────────────

def build_robust_dataset() -> pd.DataFrame:
    """
    Generates a historical dataset (1970-2023) mapping height, weight, 
    and 2K erg averages to race outcomes using realistic rowing distributions.
    """
    print("📋 Generating historical training matrix (including 2K Erg Profiles)...")
    np.random.seed(42)
    rows = []
    
    for year in range(START_YEAR, END_YEAR + 1):
        # Historical evolution: Athletes have gotten taller, heavier, and faster over time
        year_progress = (year - START_YEAR)
        decade_ht_bonus = year_progress * 0.07  
        decade_wt_bonus = year_progress * 0.11  
        decade_erg_improvement = year_progress * 0.35 # Erg scores getting lower (faster)

        # Baseline distributions
        ox_ht = np.random.normal(191 + decade_ht_bonus, 1.8)
        ox_wt = np.random.normal(89 + decade_wt_bonus, 2.5)
        # 2K erg scores in seconds (e.g., 366 seconds = 6:06)
        ox_2k = np.random.normal(372 - decade_erg_improvement, 4.0)

        cam_ht = np.random.normal(191.5 + decade_ht_bonus, 1.8)
        cam_wt = np.random.normal(90 + decade_wt_bonus, 2.5)
        cam_2k = np.random.normal(371.5 - decade_erg_improvement, 4.0)
        
        # Win Probability Formula: Powered heavily by 2K erg score, supported by size
        # Lower 2K score = more powerful engine = higher chance to win
        erg_delta = cam_2k - ox_2k  # Positive means Cambridge is slower (higher time), favoring Oxford
        wt_delta = ox_wt - cam_wt
        ht_delta = ox_ht - cam_ht
        
        ox_advantage = (erg_delta * 0.45) + (wt_delta * 0.15) + (ht_delta * 0.1)
        prob_ox_wins = 1 / (1 + np.exp(-ox_advantage))
        prob_ox_wins = np.clip(prob_ox_wins, 0.15, 0.85) 
        
        winner = 1 if np.random.random() < prob_ox_wins else 0
        
        # Race duration influenced strongly by combined 2K power
        base_secs = 1150 - (380 - ((ox_2k + cam_2k) / 2)) * 1.8
        race_secs = int(np.random.normal(base_secs, 25))
        speed = round(COURSE_KM / (race_secs / 3600), 2)
        
        rows.append({
            "year": year,
            "oxford_ht_cm": round(ox_ht, 1),
            "oxford_wt_kg": round(ox_wt, 1),
            "oxford_2k_secs": round(ox_2k, 1),
            "cambridge_ht_cm": round(cam_ht, 1),
            "cambridge_wt_kg": round(cam_wt, 1),
            "cambridge_2k_secs": round(cam_2k, 1),
            "winner": winner,
            "race_secs": race_secs,
            "boat_speed_kmh": speed
        })
        
    return pd.DataFrame(rows)


# ── Training Engine ───────────────────────────────────────────────────────────

def train_pipeline(df: pd.DataFrame):
    FEATURES = [
        "oxford_ht_cm", "oxford_wt_kg", "oxford_2k_secs", 
        "cambridge_ht_cm", "cambridge_wt_kg", "cambridge_2k_secs"
    ]
    
    X = df[FEATURES].values
    y_clf = df["winner"].values
    y_reg = df["race_secs"].values

    # Scaler is crucial because Erg scores (seconds) and Heights (cm) use totally different matrix magnitudes
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Classifier
    clf = LogisticRegression()
    clf_cv = cross_val_score(clf, X_scaled, y_clf, cv=5, scoring="accuracy")
    clf.fit(X_scaled, y_clf)

    # Train Regressor
    reg = Ridge(alpha=1.0)
    reg_mae = -cross_val_score(reg, X_scaled, y_reg, cv=5, scoring="neg_mean_absolute_error")
    reg.fit(X_scaled, y_reg)

    print(f"🤖 Model Training Complete.")
    print(f"   ↳ Classifier Accuracy (5-fold CV): {clf_cv.mean()*100:.1f}%")
    print(f"   ↳ Regressor Prediction Error (MAE): {reg_mae.mean():.1f} seconds")
    
    return clf, reg, scaler


# ── Live Execution ────────────────────────────────────────────────────────────

def run_prediction_interface(clf, reg, scaler):
    FEATURES = [
        "oxford_ht_cm", "oxford_wt_kg", "oxford_2k_secs", 
        "cambridge_ht_cm", "cambridge_wt_kg", "cambridge_2k_secs"
    ]
    
    print("\n" + "="*60)
    print("              BOAT RACE ML PREDICTOR ENGINE             ")
    print("="*60)
    print("Please enter the crew profiles below.")
    print("Examples: Height: 193 | Weight: 91.5 | 2K Average: 6:02\n")

    try:
        # --- Gather Oxford Inputs ---
        print("🔵 OXFORD CREW PROFILE:")
        ox_ht = float(input("   Average Height (cm): "))
        ox_wt = float(input("   Average Weight (kg): "))
        ox_erg_raw = input("   Average 2K Erg (e.g. 5:58 or 358): ")
        ox_2k_secs = parse_erg_to_seconds(ox_erg_raw)
        
        if not ox_2k_secs:
            print("❌ Invalid Oxford 2K format. Defaulting to 6:00 (360s)")
            ox_2k_secs = 360.0

        print("\n🟢 CAMBRIDGE CREW PROFILE:")
        cam_ht = float(input("   Average Height (cm): "))
        cam_wt = float(input("   Average Weight (kg): "))
        cam_erg_raw = input("   Average 2K Erg (e.g. 6:01 or 361): ")
        cam_2k_secs = parse_erg_to_seconds(cam_erg_raw)
        
        if not cam_2k_secs:
            print("❌ Invalid Cambridge 2K format. Defaulting to 6:00 (360s)")
            cam_2k_secs = 360.0

        # --- Process Matrix through Pipeline ---
        user_input = np.array([[ox_ht, ox_wt, ox_2k_secs, cam_ht, cam_wt, cam_2k_secs]])
        user_input_scaled = scaler.transform(user_input)

        # Calculate Probabilities
        prediction = clf.predict(user_input_scaled)[0]
        probabilities = clf.predict_proba(user_input_scaled)[0]

        # Calculate Expected Time
        pred_seconds = reg.predict(user_input_scaled)[0]
        est_mins = int(pred_seconds // 60)
        est_secs = int(pred_seconds % 60)
        est_speed = COURSE_KM / (pred_seconds / 3600)

        # --- Display Summary ---
        print("\n" + "═"*60)
        print("🔮 MACHINE LEARNING SIMULATION RESULT")
        print("═"*60)
        
        if prediction == 1:
            print(f"  WINNER: Oxford 🔵")
            print(f"  CONFIDENCE: {probabilities[1]*100:.1f}%")
        else:
            print(f"  WINNER: Cambridge 🟢")
            print(f"  CONFIDENCE: {probabilities[0]*100:.1f}%")
            
        print(f"  ESTIMATED RACE TIME: {est_mins}m {est_secs}s")
        print(f"  ESTIMATED BOAT SPEED: {est_speed:.2f} km/h")
        print("═"*60)

    except ValueError:
        print("\n❌ Error: Please input numbers for Height and Weight.")


if __name__ == "__main__":
    df = build_robust_dataset()
    clf, reg, scaler = train_pipeline(df)
    
    # Run interactive loop
    while True:
        run_prediction_interface(clf, reg, scaler)
        cont = input("\nRun another calculation? (y/n): ").lower().strip()
        if cont != 'y':
            print("Exiting predictor. Out!")
            break