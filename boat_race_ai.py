import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("🔄 Step 1: Fetching master results to identify historical winners...")

# Setting a standard user-agent keeps Wikipedia from blocking automated requests
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

master_url = "https://en.wikipedia.org/wiki/List_of_The_Boat_Race_results"
response = requests.get(master_url, headers=headers)
soup = BeautifulSoup(response.text, "html.parser")

# Target the main historical results table
table = soup.find("table", {"class": "wikitable"})
rows = table.find_all("tr")[1:]  # Skip header row

winner_dict = {}
for row in rows:
    cols = row.find_all("td")
    if len(cols) >= 3:
        try:
            year_text = cols[0].text.strip()
            # Extract the 4-digit year format, ignoring footnotes
            year = int(re.search(r"\d{4}", year_text).group())
            winner = cols[2].text.strip()

            if "Oxford" in winner:
                winner_dict[year] = 1
            elif "Cambridge" in winner:
                winner_dict[year] = 0
        except (AttributeError, ValueError):
            continue

print(f"✅ Found winner data for {len(winner_dict)} historical races.")
print("\n🔄 Step 2: Scraping individual crew physical metrics (1950-2019)...")
print("⏳ Scraping decades of data. We pause briefly between pages to respect Wikipedia's servers.")

scraped_data = []

# Scraping the 70-year window where weight/height metrics were recorded
for year in range(1950, 2020):
    year_url = f"https://en.wikipedia.org/wiki/The_Boat_Race_{year}"
    
    try:
        # 0.5-second pause prevents hitting rate limits
        time.sleep(0.5) 
        
        req = requests.get(year_url, headers=headers)
        tables = pd.read_html(req.text)
        
        # Hunt for tables that likely contain crew physical stats
        crew_table = None
        for t in tables:
            col_string = " ".join([str(c) for c in t.columns.to_flat_index()])
            if "weight" in col_string.lower() or "st" in col_string.lower() or "lb" in col_string.lower():
                crew_table = t
                break

        if crew_table is not None:
            # Isolate rows containing the aggregated crew averages
            avg_rows = crew_table[
                crew_table.astype(str)
                .apply(lambda x: x.str.contains("Average", case=False))
                .any(axis=1)
            ]

            if len(avg_rows) >= 2:
                numbers = []
                for val in avg_rows.astype(str).values.flatten():
                    matches = re.findall(r"\d+\.?\d*", val)
                    for m in matches:
                        num = float(m)
                        # Isolate Metric Kg (80-105) and Metric Cm (180-205) from old Imperial units
                        if (80 <= num <= 105) or (180 <= num <= 205):
                            numbers.append(num)

                # Keep unique numbers while preserving left-to-right reading order
                unique_nums = list(dict.fromkeys(numbers))

                if len(unique_nums) >= 4 and year in winner_dict:
                    # Categorize numbers based on physical scale boundaries
                    hts = [n for n in unique_nums if n > 150]
                    wts = [n for n in unique_nums if n < 150]

                    # Ensure we successfully grabbed a height and weight for BOTH boats
                    if len(hts) >= 2 and len(wts) >= 2:
                        scraped_data.append({
                            "Year": year,
                            "Oxford_Ht": hts[0],
                            "Oxford_Wt": wts[0],
                            "Cambridge_Ht": hts[1],
                            "Cambridge_Wt": wts[1],
                            "Winner": winner_dict[year],
                        })
                        print(f" └─ Successfully Extracted: {year}")
    except Exception:
        # Gracefully skip any anomalous page structures to keep the process running
        pass

# Create the final machine learning dataframe
df = pd.DataFrame(scraped_data)
print(f"\n📊 Step 3: Dataset Compiled! Total usable rows: {len(df)}")
if df.empty:
    print("❌ Error: No data gathered. Check your internet connection or Wikipedia accessibility.")
    exit()

# Print a preview of what the data looks like
print(df.head())

# Train the Machine Learning Model
print("\n🤖 Step 4: Training Machine Learning Model with Expanded Data...")
X = df[["Oxford_Ht", "Oxford_Wt", "Cambridge_Ht", "Cambridge_Wt"]]
y = df["Winner"]

# Split data into 80% training and 20% validation sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

# Calculate performance metrics
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"🎯 Model Validation Accuracy: {accuracy * 100:.1f}%")

# Feature importance analysis
coefficients = model.coef_[0]
print("\n🧠 Step 5: What did the AI learn is most important?")
print(f" Oxford Height Impact: {coefficients[0]:.4f}")
print(f" Oxford Weight Impact: {coefficients[1]:.4f}")
print(f" Cambridge Height Impact: {coefficients[2]:.4f}")
print(f" Cambridge Weight Impact: {coefficients[3]:.4f}")

print("\n💡 Interpreting the Output:")
print("- Positive values mean an increase in that stat heavily favors an Oxford win.")
print("- Negative values mean an increase in that stat heavily favors a Cambridge win.")
