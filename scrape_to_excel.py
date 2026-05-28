"""
Boat Race Robust Scraper & Spreadsheet Builder
================================================
Fixed layout matching for Wikipedia's "Date" and "Winning time" columns.
"""

import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

# --- Configuration ---
START_YEAR = 2000  
END_YEAR = 2025
OUTPUT_FILE = "boat_race_real_data.xlsx"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}

def clean_numerical_string(text):
    """Extracts the first decimal or integer found in a string (e.g., '94.2 kg' -> 94.2)"""
    match = re.search(r'\d+(?:\.\d+)?', str(text).replace(',', ''))
    return float(match.group(0)) if match else None

def scrape_master_results():
    """Scrapes the main list page for winners and race times."""
    print("🌐 Fetching master race results from Wikipedia...")
    url = "https://en.wikipedia.org/wiki/List_of_The_Boat_Race_results"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        tables = pd.read_html(r.text)
        
        for df in tables:
            # Clean column names (removes Wikipedia footnotes like [1] or [a])
            df.columns = [str(c).split('[')[0].strip() for c in df.columns]
            
            # Wikipedia uses "Winner" alongside "Date" and "Winning time"
            if "Winner" in df.columns and ("Date" in df.columns or "Year" in df.columns):
                print("   ✅ Found the master results table format.")
                
                # If labeled 'Date' instead of 'Year', extract the 4-digit year string
                if "Date" in df.columns and "Year" not in df.columns:
                    df["Year"] = df["Date"].astype(str).str.extract(r'(\d{4})')
                
                # Normalize 'Winning time' to standard 'Time'
                if "Winning time" in df.columns:
                    df = df.rename(columns={"Winning time": "Time"})
                elif "Time" not in df.columns:
                    df["Time"] = "N/A"
                    
                return df[["Year", "Winner", "Time"]]
    except Exception as e:
        print(f"❌ Error scraping master list: {e}")
    return pd.DataFrame()

def scrape_crew_details(year):
    """Navigates to the specific year's page to parse average height and weight."""
    url = f"https://en.wikipedia.org/wiki/The_Boat_Race_{year}"
    print(f"🕵️  Scraping crew metrics for the year {year}...")
    
    metrics = {"ox_ht": None, "ox_wt": None, "cam_ht": None, "cam_wt": None}
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code != 200:
            return metrics
            
        soup = BeautifulSoup(r.text, 'html.parser')
        tables = soup.find_all('table', class_='wikitable')
        
        oxford_weights, cambridge_weights = [], []
        oxford_heights, cambridge_heights = [], []
        
        for table in tables:
            text_content = table.text.lower()
            
            is_oxford = "oxford" in text_content or "dark blue" in text_content
            is_cambridge = "cambridge" in text_content or "light blue" in text_content
            
            if is_oxford == is_cambridge: 
                continue
                
            rows = table.find_all('tr')
            for row in rows:
                cells = [cfg.text.strip() for cfg in row.find_all('td')]
                if len(cells) < 3:
                    continue
                
                for cell in cells:
                    if "kg" in cell or "lb" in cell or "st" in cell:
                        val = clean_numerical_string(cell)
                        if val and 70 <= val <= 110:
                            if is_oxford: oxford_weights.append(val)
                            else: cambridge_weights.append(val)
                    elif "cm" in cell or ("m" in cell and "." in cell and len(cell) < 8):
                        val = clean_numerical_string(cell)
                        if val and 170 <= val <= 210:
                            if is_oxford: oxford_heights.append(val)
                            else: cambridge_heights.append(val)
                            
        if oxford_weights: metrics["ox_wt"] = round(sum(oxford_weights) / len(oxford_weights), 1)
        if cambridge_weights: metrics["cam_wt"] = round(sum(cambridge_weights) / len(cambridge_weights), 1)
        if oxford_heights: metrics["ox_ht"] = round(sum(oxford_heights) / len(oxford_heights), 1)
        if cambridge_heights: metrics["cam_ht"] = round(sum(cambridge_heights) / len(cambridge_heights), 1)

    except Exception as e:
        print(f"   ⚠️  Skipped parsing details for {year}: {e}")
        
    return metrics

def main():
    master_df = scrape_master_results()
    if master_df.empty:
        print("❌ Could not retrieve baseline table. Wikipedia may be blocking requests or layout changed entirely.")
        return
        
    # Standardize Year column to integers
    master_df["Year"] = pd.to_numeric(master_df["Year"], errors='coerce')
    master_df = master_df.dropna(subset=["Year"])
    master_df["Year"] = master_df["Year"].astype(int)
    
    # Filter timeline
    df_filtered = master_df[(master_df["Year"] >= START_YEAR) & (master_df["Year"] <= END_YEAR)].copy()
    
    ox_hts, ox_wts, cam_hts, cam_wts = [], [], [], []
    
    for idx, row in df_filtered.iterrows():
        year = row["Year"]
        specs = scrape_crew_details(year)
        
        ox_hts.append(specs["ox_ht"])
        ox_wts.append(specs["ox_wt"])
        cam_hts.append(specs["cam_ht"])
        cam_wts.append(specs["cam_wt"])
        
        time.sleep(0.8) # Muted throttling
        
    df_filtered["oxford_ht_cm"] = ox_hts
    df_filtered["oxford_wt_kg"] = ox_wts
    df_filtered["cambridge_ht_cm"] = cam_hts
    df_filtered["cambridge_wt_kg"] = cam_wts
    
    # Placeholders for custom 2K erg inputs
    df_filtered["oxford_2k_avg"] = ""
    df_filtered["cambridge_2k_avg"] = ""
    
    final_columns = [
        "Year", "Winner", "Time", 
        "oxford_ht_cm", "oxford_wt_kg", "oxford_2k_avg",
        "cambridge_ht_cm", "cambridge_wt_kg", "cambridge_2k_avg"
    ]
    df_final = df_filtered[final_columns]
    
    df_final.to_excel(OUTPUT_FILE, index=False)
    print("\n" + "="*50)
    print(f"🎉 SUCCESS! Real historical dataset compiled: {OUTPUT_FILE}")
    print(f"   Total rows captured: {len(df_final)}")
    print("="*50)

if __name__ == "__main__":
    main()