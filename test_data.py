
from pathlib import Path
import pandas as pd
import geopandas as gpd

# Project input directory
DATA_DIR = Path("data/input")

# Load the six CSV files
files = [
    "grocery_stores.csv",
    "median_income.csv",
    "poverty_rate.csv",
    "resources.csv",
    "total_population.csv",
    "vehicle_rate.csv"
]

for filename in files:
    filepath = DATA_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(f"Missing file: {filepath}")

    df = pd.read_csv(filepath)

    print(f"\n{filename}")
    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print(df.head())

# Load census tracts
shapefile = DATA_DIR / "YoungstownCensusTracts.shp"

tracts = gpd.read_file(shapefile)

print("\nCensus tract information")
print("Number of tracts:", len(tracts))
print("CRS:", tracts.crs)
print("Columns:", list(tracts.columns))

# Restrict analysis to the supplied 31 tracts
if len(tracts) != 31:
    raise ValueError(
        f"Expected exactly 31 tracts, but found {len(tracts)}"
    )

print("\nSUCCESS: All six CSV files and 31 census tracts loaded.")
