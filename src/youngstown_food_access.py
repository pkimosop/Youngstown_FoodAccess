
"""
Youngstown Food Access Information System 
The data used in this project include: 
  - YoungstownCensusTracts.shp 
  - grocery_stores.csv
  - median_income.csv
  - poverty_rate.csv
  - resources.csv
  - total_population.csv
  - vehicle_rate.csv
  - wrta_gfts.zip (GTFS transit data)

The four socioeconomic CSV files are joined to the census tract boundaries using
the 11-digit census tract ID (Tract_ID). 

This information system combines grocery access, transit access,
food-resource access, grocery availability, vehicle access, income, poverty,
and population density. It is a relative tract-level indicator, not
a direct measure of individual household food insecurity.
"""

from pathlib import Path
import os
import re
import sys
import zipfile
import tempfile
import shutil
import io

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
    import folium
    from folium import plugins
    from shapely.geometry import LineString
except ImportError as err:
    sys.exit(
        f"Missing package '{err.name}'. Install the required packages with:\n"
        "pip install geopandas pandas numpy folium shapely pyogrio"
    )


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

INPUT_DIR = SCRIPT_DIR

# Outputs are written separately; they are never read as model inputs.
OUT_DIR = Path(
    os.environ.get("FOOD_OUTPUT_DIR", SCRIPT_DIR / "output")
).resolve()

CRS_WGS84 = "EPSG:4326"
CRS_DISTANCE = "EPSG:3734"       # Ohio State Plane South, feet
FEET_PER_MILE = 5280

# Coordinate screening bounds for the supplied Youngstown-area data.
BBOX = {"lat": (40.5, 41.3), "lon": (-81.1, -80.3)}

FULL_SERVICE_TYPES = {
    "supermarket",
    "super store",
    "grocery store",
}

STORE_CATEGORY = {
    "supermarket": "Full-service grocery",
    "super store": "Full-service grocery",
    "grocery store": "Full-service grocery",
    "farmers market": "Farmers market",
    "farmers and markets": "Farmers market",
    "convenience store": "Convenience store",
    "specialty store": "Specialty store",
    "other": "Other food store",
}

WALK_TO_TRANSIT_MILES = 0.25
COUNT_RADIUS_MILES = 1.0
 
# These weights use only measures available in the data files used in this project.
# Higher distance and fewer nearby groceries indicate greater access concern.
# Model weights. Each component is normalized to a 0-1 scale before weighting.
# Higher values represent greater relative food-access concern.
WEIGHTS = {
    "dist_grocery": 0.20,
    "dist_bus": 0.10,
    "dist_food_resource": 0.05,
    "grocery_scarcity": 0.05,
    "no_vehicle": 0.20,
    "low_income": 0.15,
    "poverty": 0.15,
    "population_density": 0.10,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9

CATEGORY_LABELS = ["Lower", "Moderate", "High", "Very High"]
CATEGORY_COLORS = {
    "Lower": "#2ca25f",
    "Moderate": "#fee08b",
    "High": "#fc8d59",
    "Very High": "#d73027",
}


# ---------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------

def banner(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def read_csv_bytes(data, **kwargs):
    """Read supplied CSV bytes, accommodating the encoding used by resources.csv."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=encoding, **kwargs)
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode one of the supplied CSV files.")


def numeric(series):
    """Convert text to numbers; invalid values become missing."""
    cleaned = series.astype(str).str.replace(r"[,$%]", "", regex=True).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def valid_coordinates(lat, lon):
    return (
        lat.between(*BBOX["lat"]) &
        lon.between(*BBOX["lon"])
    ).fillna(False)


def make_points(df, lon_col="lon", lat_col="lat"):
    result = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=CRS_WGS84,
    )
    return result.to_crs(CRS_DISTANCE)


def tag_with_tract(points, tracts):
    joined = gpd.sjoin(
        points,
        tracts[["Tract_ID", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined.drop(columns=["index_right"], errors="ignore")
    joined = joined[~joined.index.duplicated(keep="first")].copy()
    joined["in_study_area"] = joined["Tract_ID"].notna()
    return joined


def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def extract_inputs():
    """Validate and use only the individual files supplied beside this script."""
    required = [
        "YoungstownCensusTracts.shp",
        "YoungstownCensusTracts.dbf",
        "YoungstownCensusTracts.prj",
        "grocery_stores.csv",
        "median_income.csv",
        "poverty_rate.csv",
        "resources.csv",
        "total_population.csv",
        "vehicle_rate.csv",
        "wrta_gfts.zip",
    ]

    missing = [name for name in required if not (INPUT_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Required attached input files must be in the same folder as this script:\\n- "
            + "\\n- ".join(missing)
        )

    os.environ.setdefault("SHAPE_RESTORE_SHX", "YES")

    print("Using ONLY the individually supplied input files in:", INPUT_DIR)
    print("No archive or external analytical data source will be read.")
    return INPUT_DIR


# STEP 1: CENSUS TRACT BOUNDARIES
# ---------------------------------------------------------------------

def load_tracts(work_dir):
    banner("STEP 1: Load the supplied Youngstown census tract boundaries")
    shp = work_dir / "YoungstownCensusTracts.shp"
    tracts = gpd.read_file(shp)

    if tracts.crs is None:
        raise ValueError("The supplied tract shapefile has no coordinate reference system.")

    id_col = "GEOID" if "GEOID" in tracts.columns else "tract_id"
    if id_col not in tracts.columns:
        raise ValueError("The tract shapefile does not contain GEOID or tract_id.")

    tracts["Tract_ID"] = (
        tracts[id_col].astype(str).str.extract(r"(\d{11})")[0]
    )
    tracts = tracts.dropna(subset=["Tract_ID"]).drop_duplicates("Tract_ID")
    tracts = tracts[tracts.geometry.notna() & ~tracts.geometry.is_empty].copy()

    if "NAMELSAD" in tracts.columns:
        tracts["Tract_Name"] = tracts["NAMELSAD"].astype(str)
    elif "NAME" in tracts.columns:
        tracts["Tract_Name"] = "Census Tract " + tracts["NAME"].astype(str)
    else:
        tracts["Tract_Name"] = "Census Tract " + tracts["Tract_ID"]

    if {"INTPTLAT", "INTPTLON"}.issubset(tracts.columns):
        tracts["int_lat"] = numeric(tracts["INTPTLAT"])
        tracts["int_lon"] = numeric(tracts["INTPTLON"])
    else:
        centers = tracts.geometry.representative_point().to_crs(CRS_WGS84)
        tracts["int_lat"] = centers.y.to_numpy()
        tracts["int_lon"] = centers.x.to_numpy()

    tracts = tracts.to_crs(CRS_DISTANCE)
    tracts["geometry"] = tracts.geometry.buffer(0)
    tracts["area_sqmi"] = tracts.geometry.area / (FEET_PER_MILE ** 2)

    print(f"Loaded {len(tracts)} census tracts.")
    print("Study area: supplied Youngstown census tract boundary file.")
    return tracts[
        ["Tract_ID", "Tract_Name", "area_sqmi", "int_lat", "int_lon", "geometry"]
    ].reset_index(drop=True)




# ---------------------------------------------------------------------
# STEP 1B: SOCIOECONOMIC CENSUS DATA
# ---------------------------------------------------------------------

def load_socioeconomic_data(work_dir, mapped_tracts):
    """Load socioeconomic data for mapped tracts only; exclude all other tracts."""
    banner("STEP 1B: Load income, poverty, population, and vehicle data")

    specifications = {
        "median_income.csv": "median_income",
        "poverty_rate.csv": "poverty_rate",
        "total_population.csv": "total_population",
        "vehicle_rate.csv": "no_vehicle_rate",
    }

    study_tract_ids = set(mapped_tracts["Tract_ID"].astype(str))
    print(f"Study-area tract IDs from boundary file: {len(study_tract_ids)}")

    combined = None
    for filename, value_column in specifications.items():
        raw = read_csv_bytes(
            (work_dir / filename).read_bytes(),
            dtype={"tract_id": str},
        )

        required_columns = {"tract_id", value_column}
        missing = required_columns - set(raw.columns)
        if missing:
            raise ValueError(
                f"{filename} is missing required columns: {sorted(missing)}"
            )

        table = raw[["tract_id", value_column]].copy()
        table["Tract_ID"] = table["tract_id"].astype(str).str.extract(
            r"(\d{11})"
        )[0]
        table[value_column] = numeric(table[value_column])
        table = table.dropna(subset=["Tract_ID"])
        table = table.drop_duplicates("Tract_ID")

        # Discard records outside the 31 tracts represented by the shapefile.
        source_count = len(table)
        table = table[table["Tract_ID"].isin(study_tract_ids)].copy()
        print(
            f"{filename}: retained {len(table)} mapped tracts; "
            f"excluded {source_count - len(table)} outside-study-area records."
        )

        if combined is None:
            combined = table[["Tract_ID", value_column]].copy()
        else:
            combined = combined.merge(
                table[["Tract_ID", value_column]],
                on="Tract_ID",
                how="outer",
                validate="one_to_one",
            )

    # A left join later preserves the 31 boundary tracts even if a CSV value is missing.
    combined = combined[combined["Tract_ID"].isin(study_tract_ids)].copy()
    print(f"Loaded socioeconomic records for study area: {len(combined)} census tracts")
    print("Socioeconomic variables:", ", ".join(specifications.values()))
    return combined


def attach_socioeconomic_data(tracts, socioeconomic):
    """Join socioeconomic variables to the mapped tract boundaries."""
    result = tracts.merge(
        socioeconomic,
        on="Tract_ID",
        how="left",
        validate="one_to_one",
    )

    missing = result[
        ["median_income", "poverty_rate", "total_population", "no_vehicle_rate"]
    ].isna().any(axis=1).sum()

    result["population_density"] = (
        result["total_population"] / result["area_sqmi"].replace(0, np.nan)
    )

    if missing:
        print(
            f"Warning: {missing} mapped tracts have one or more missing "
            "socioeconomic values."
        )
    else:
        print("All mapped census tracts matched socioeconomic records.")

    return result


# ---------------------------------------------------------------------
# STEP 2: GROCERY STORES
# ---------------------------------------------------------------------

def load_stores(work_dir):
    banner("STEP 2: Load grocery and food retail locations")
    raw = read_csv_bytes(
        (work_dir / "grocery_stores.csv").read_bytes(),
        dtype={"Tract_ID": str, "Zip_Code": str},
    )

    required = [
        "store_id", "store_name", "store_address", "city", "Store_Type",
        "Latitude", "Longitude",
    ]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"grocery_stores.csv is missing columns: {missing}")

    stores = pd.DataFrame({
        "Store_ID": raw["store_id"].astype(str).str.strip(),
        "Name": raw["store_name"].map(normalize_text),
        "Address": raw["store_address"].map(normalize_text),
        "City": raw["city"].map(normalize_text),
        "Zip": raw["Zip_Code"].map(normalize_text) if "Zip_Code" in raw else "",
        "Type": raw["Store_Type"].fillna("Unknown").map(normalize_text),
        "Tract_ID_source": raw["Tract_ID"].astype(str).str.strip()
            if "Tract_ID" in raw else "",
        "lat": numeric(raw["Latitude"]),
        "lon": numeric(raw["Longitude"]),
    })

    stores = stores.drop_duplicates("Store_ID")
    stores = stores[valid_coordinates(stores["lat"], stores["lon"])].copy()
    stores["Type_key"] = stores["Type"].str.lower().str.strip()
    stores["full_service"] = stores["Type_key"].isin(FULL_SERVICE_TYPES)
    stores["Category"] = stores["Type_key"].map(STORE_CATEGORY).fillna("Other food store")

    print(f"Usable store locations: {len(stores)}")
    print("Store types:")
    print(stores["Type"].value_counts().to_string())
    print("Note: the supplied file does not verify whether each store is currently open.")

    return stores.reset_index(drop=True)


# ---------------------------------------------------------------------
# STEP 3: COMMUNITY FOOD RESOURCES
# ---------------------------------------------------------------------

def classify_resource(details, name):
    text = f"{details} {name}".lower()
    if re.search(r"pantry|food bank", text):
        return "Food Pantry"
    if re.search(
        r"giveaway|distribution|food:|food and|food &|food assistance|"
        r"emergency|feeding|basket",
        text,
    ):
        return "Food Giveaway"
    if re.search(r"meal|kitchen|breakfast|lunch|dinner|dining|soup|cafe|café", text):
        return "Free Meals"
    return "Other / Call Ahead"


def load_resources(work_dir):
    banner("STEP 3: Load community food resources")
    raw = read_csv_bytes((work_dir / "resources.csv").read_bytes())

    required = [
        "resource_id", "resource_name", "longitude", "latitude",
        "details", "requirements",
    ]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"resources.csv is missing columns: {missing}")

    resources = pd.DataFrame({
        "Resource_ID": raw["resource_id"].astype(str).str.strip(),
        "Name": raw["resource_name"].map(normalize_text),
        "Address": raw["resource_address"].map(normalize_text)
            if "resource_address" in raw else "",
        "Phone": raw["phone"].map(normalize_text) if "phone" in raw else "",
        "Details": raw["details"].fillna("").astype(str)
            .str.replace(r"\s*\n\s*", " | ", regex=True).str.strip(),
        "Requirements": raw["requirements"].fillna("").astype(str).map(normalize_text),
        "lat": numeric(raw["latitude"]),
        "lon": numeric(raw["longitude"]),
    }).drop_duplicates("Resource_ID")

    resources["Type"] = [
        classify_resource(details, name)
        for details, name in zip(resources["Details"], resources["Name"])
    ]
    before = len(resources)
    resources = resources[
        valid_coordinates(resources["lat"], resources["lon"])
    ].copy()

    print(f"Usable mapped resources: {len(resources)} of {before}")
    print(resources["Type"].value_counts().to_string())
    return resources.reset_index(drop=True)


# ---------------------------------------------------------------------
# STEP 4: WRTA GTFS TRANSIT DATA
# ---------------------------------------------------------------------

def load_gtfs(work_dir):
    banner("STEP 4: Load WRTA GTFS transit data")
    gtfs_path = work_dir / "wrta_gfts.zip"
    tables = {}

    needed = {
        "stops": None,
        "routes": None,
        "trips": None,
        "shapes": None,
        "stop_times": ["trip_id", "stop_id"],
    }

    with zipfile.ZipFile(gtfs_path) as archive:
        available = {Path(n).name: n for n in archive.namelist()}
        for table, columns in needed.items():
            filename = f"{table}.txt"
            if filename not in available:
                raise FileNotFoundError(f"{filename} is missing inside wrta_gfts.zip.")
            with archive.open(available[filename]) as f:
                tables[table] = pd.read_csv(f, dtype=str, usecols=columns)

    print({name: len(df) for name, df in tables.items()})
    return tables


def build_transit(gtfs, tracts):
    stops = gtfs["stops"].copy()
    stops["lat"] = numeric(stops["stop_lat"])
    stops["lon"] = numeric(stops["stop_lon"])
    stops = stops[valid_coordinates(stops["lat"], stops["lon"])].copy()

    visits = (
        gtfs["stop_times"].groupby("stop_id").size()
        .rename("service_events").reset_index()
    )
    stops = stops.merge(visits, on="stop_id", how="left")
    stops["service_events"] = stops["service_events"].fillna(0).astype(int)
    stops = stops.rename(columns={
        "stop_id": "Stop_ID",
        "stop_name": "Stop_Name",
    })
    stops = make_points(
        stops[["Stop_ID", "Stop_Name", "service_events", "lat", "lon"]]
    )
    stops = tag_with_tract(stops, tracts)

    trips = gtfs["trips"][["trip_id", "route_id"]].drop_duplicates()
    stop_routes = (
        gtfs["stop_times"][["trip_id", "stop_id"]].drop_duplicates()
        .merge(trips, on="trip_id", how="inner")
        [["stop_id", "route_id"]].drop_duplicates()
        .rename(columns={"stop_id": "Stop_ID", "route_id": "Route_ID"})
    )

    shapes = gtfs["shapes"].copy()
    shapes["lat"] = numeric(shapes["shape_pt_lat"])
    shapes["lon"] = numeric(shapes["shape_pt_lon"])
    shapes["sequence"] = numeric(shapes["shape_pt_sequence"])
    shapes = shapes.dropna(subset=["lat", "lon", "sequence"])

    line_records = []
    for shape_id, points in shapes.sort_values("sequence").groupby("shape_id"):
        if len(points) >= 2:
            line_records.append({
                "shape_id": shape_id,
                "geometry": LineString(zip(points["lon"], points["lat"])),
            })

    if line_records:
        lines = gpd.GeoDataFrame(
            line_records, geometry="geometry", crs=CRS_WGS84
        )
        shape_routes = gtfs["trips"][["route_id", "shape_id"]].drop_duplicates()
        lines = lines.merge(shape_routes, on="shape_id", how="inner").to_crs(CRS_DISTANCE)
        routes = lines.dissolve(by="route_id", as_index=False)
    else:
        routes = gpd.GeoDataFrame(
            columns=["route_id", "geometry"], geometry="geometry",
            crs=CRS_DISTANCE,
        )

    route_names = gtfs["routes"].copy()
    for col in ["route_short_name", "route_long_name", "route_color"]:
        if col not in route_names:
            route_names[col] = np.nan

    if len(routes):
        routes = routes.merge(
            route_names[["route_id", "route_short_name", "route_long_name", "route_color"]],
            on="route_id", how="left",
        )
        routes["Route_Name"] = (
            routes["route_long_name"].fillna(routes["route_short_name"])
            .fillna(routes["route_id"])
        )
        routes["color"] = "#" + routes["route_color"].fillna("2b6cb0").astype(str).str.lstrip("#")
        routes = routes.rename(columns={"route_id": "Route_ID"})
        routes["geometry"] = routes.geometry.simplify(40)
        routes = routes[["Route_ID", "Route_Name", "color", "geometry"]]
    else:
        routes = gpd.GeoDataFrame(
            columns=["Route_ID", "Route_Name", "color", "geometry"],
            geometry="geometry", crs=CRS_DISTANCE,
        )

    print(f"Mapped bus stops: {len(stops)}")
    print(f"Mapped route geometries: {len(routes)}")
    return stops, routes, stop_routes


# ---------------------------------------------------------------------
# STEP 5: ACCESS INDICATORS
# ---------------------------------------------------------------------

def nearest_distance(origins, id_col, targets, distance_name, extra=None):
    extra = extra or []
    if targets.empty:
        result = origins[[id_col]].copy()
        result[distance_name] = np.nan
        for col in extra:
            result[col] = np.nan
        return result

    target_cols = extra + ["geometry"]
    joined = gpd.sjoin_nearest(
        origins[[id_col, "geometry"]],
        targets[target_cols],
        how="left",
        distance_col="_distance_feet",
    )
    joined = joined[~joined.index.duplicated(keep="first")].copy()
    joined[distance_name] = joined["_distance_feet"] / FEET_PER_MILE
    return joined[[id_col, distance_name] + extra]


def count_within(origins, id_col, targets, miles, output_name):
    if targets.empty:
        return pd.DataFrame({id_col: origins[id_col], output_name: 0})

    buffers = origins[[id_col, "geometry"]].copy()
    buffers["geometry"] = buffers.geometry.buffer(miles * FEET_PER_MILE)
    target_points = targets[["geometry"]].copy()
    target_points["_count"] = 1
    joined = gpd.sjoin(buffers, target_points, how="left", predicate="intersects")
    counts = joined.groupby(id_col)["_count"].sum().fillna(0).astype(int)
    return counts.rename(output_name).reset_index()


def compute_indicators(tracts, stores, resources, stops):
    banner("STEP 5: Calculate food access indicators")

    origins = gpd.GeoDataFrame(
        tracts[["Tract_ID"]].copy(),
        geometry=gpd.points_from_xy(tracts["int_lon"], tracts["int_lat"]),
        crs=CRS_WGS84,
    ).to_crs(CRS_DISTANCE)

    full_service = stores[stores["full_service"]].copy()
    food_resources = resources[
        resources["Type"].isin(["Food Pantry", "Food Giveaway"])
    ].copy()

    result = tracts[["Tract_ID"]].copy()

    nearest = nearest_distance(
        origins, "Tract_ID", full_service,
        "dist_grocery_mi", ["Store_ID", "Name"],
    ).rename(columns={
        "Store_ID": "nearest_store_id",
        "Name": "nearest_store_name",
    })
    result = result.merge(nearest, on="Tract_ID", how="left")

    for targets, col in [
        (stores, "dist_any_food_store_mi"),
        (stops, "dist_bus_stop_mi"),
        (food_resources, "dist_food_resource_mi"),
    ]:
        result = result.merge(
            nearest_distance(origins, "Tract_ID", targets, col),
            on="Tract_ID", how="left",
        )

    result = result.merge(
        count_within(origins, "Tract_ID", full_service,
                     COUNT_RADIUS_MILES, "n_groceries_1mi"),
        on="Tract_ID", how="left",
    )
    result = result.merge(
        count_within(origins, "Tract_ID", resources,
                     COUNT_RADIUS_MILES, "n_food_resources_1mi"),
        on="Tract_ID", how="left",
    )

    # Determine whether the nearest full-service grocery is near a bus stop.
    if not stores.empty and not stops.empty:
        store_near_stop = nearest_distance(
            stores, "Store_ID", stops, "store_to_bus_mi"
        )
        stores = stores.merge(store_near_stop, on="Store_ID", how="left")
        stores["near_transit"] = stores["store_to_bus_mi"] <= WALK_TO_TRANSIT_MILES
        transit_lookup = stores.set_index("Store_ID")["near_transit"]
        result["nearest_store_near_bus"] = (
            result["nearest_store_id"].map(transit_lookup)
            .map({True: "Yes", False: "No"}).fillna("Unknown")
        )
    else:
        result["nearest_store_near_bus"] = "Unknown"

    # Bus stops and routes assigned to each tract by spatial location.
    inside_stops = stops[stops["in_study_area"]].copy()
    if not inside_stops.empty:
        stop_counts = (
            inside_stops.groupby("Tract_ID")
            .agg(
                n_bus_stops=("Stop_ID", "size"),
                scheduled_stop_events=("service_events", "sum"),
            ).reset_index()
        )
    else:
        stop_counts = pd.DataFrame(
            columns=["Tract_ID", "n_bus_stops", "scheduled_stop_events"]
        )

    result = result.merge(stop_counts, on="Tract_ID", how="left")
    result[["n_bus_stops", "scheduled_stop_events"]] = (
        result[["n_bus_stops", "scheduled_stop_events"]].fillna(0).astype(int)
    )

    tracts = tracts.merge(result, on="Tract_ID", how="left")
    print(tracts[[
        "dist_grocery_mi", "dist_bus_stop_mi", "dist_food_resource_mi",
        "n_groceries_1mi", "n_bus_stops",
    ]].describe().round(2).to_string())

    return tracts, stores


# ---------------------------------------------------------------------
# STEP 6: RELATIVE FOOD ACCESS SCORE
# ---------------------------------------------------------------------

def scale_0_to_1(series):
    values = pd.to_numeric(series, errors="coerce")
    if values.notna().sum() == 0:
        return pd.Series(0.0, index=series.index)

    values = values.fillna(values.median())
    low, high = values.quantile(0.05), values.quantile(0.95)
    values = values.clip(lower=low, upper=high)
    if high <= low:
        return pd.Series(0.0, index=series.index)
    return (values - low) / (high - low)


def score_access(tracts):
    banner("STEP 6: Calculate relative food access concern score")
    tracts = tracts.copy()

    components = pd.DataFrame(index=tracts.index)
    components["dist_grocery"] = scale_0_to_1(tracts["dist_grocery_mi"])
    components["dist_bus"] = scale_0_to_1(tracts["dist_bus_stop_mi"])
    components["dist_food_resource"] = scale_0_to_1(
        tracts["dist_food_resource_mi"]
    )
    # Fewer nearby full-service groceries = greater access concern.
    components["grocery_scarcity"] = 1 - scale_0_to_1(
        tracts["n_groceries_1mi"]
    )

    # Socioeconomic vulnerability components.
    components["no_vehicle"] = scale_0_to_1(tracts["no_vehicle_rate"])
    components["low_income"] = 1 - scale_0_to_1(tracts["median_income"])
    components["poverty"] = scale_0_to_1(tracts["poverty_rate"])

    # Higher population density represents more residents potentially affected
    # by limited food access within a tract.
    components["population_density"] = scale_0_to_1(
        tracts["population_density"]
    )

    tracts["access_score"] = (
        sum(components[key] * weight for key, weight in WEIGHTS.items()) * 100
    ).round(1)

    tracts["access_rank"] = (
        tracts["access_score"].rank(ascending=False, method="min").astype(int)
    )
    ranks = tracts["access_score"].rank(method="first")
    tracts["access_category"] = pd.qcut(
        ranks, 4, labels=CATEGORY_LABELS
    ).astype(str)

    print("Tracts by relative access concern:")
    print(tracts["access_category"].value_counts().reindex(CATEGORY_LABELS).to_string())
    print("\nHighest access-concern tracts:")
    print(
        tracts.nsmallest(10, "access_rank")[
            ["Tract_Name", "access_score", "dist_grocery_mi",
             "dist_bus_stop_mi", "dist_food_resource_mi", "n_groceries_1mi"]
        ].round(2).to_string(index=False)
    )
    return tracts


# ---------------------------------------------------------------------
# STEP 7: SAVE SPATIAL AND TABULAR RESULTS
# ---------------------------------------------------------------------

def save_geopackage(path, layers):
    if path.exists():
        path.unlink()
    for layer_name, layer in layers.items():
        if layer is not None and len(layer):
            layer.to_file(path, layer=layer_name, driver="GPKG")
    print(f"Saved spatial layers: {path}")


# ---------------------------------------------------------------------
# STEP 8: BUILD THE INTERACTIVE FOLIUM DASHBOARD
# ---------------------------------------------------------------------

def format_value(value, pattern, missing="Not available"):
    return missing if pd.isna(value) else pattern.format(value)


def build_tract_profiles(tracts_wgs):
    t = tracts_wgs
    profile = pd.DataFrame({
        "Tract": t["Tract_Name"],
        "Access concern": (
            t["access_category"] + " (score " + t["access_score"].astype(str)
            + ", rank " + t["access_rank"].astype(str) + " of " + str(len(t)) + ")"
        ),
        "Population": t["total_population"].map(
            lambda v: format_value(v, "{:,.0f}")
        ),
        "Population density (people/sq. mi.)": t["population_density"].map(
            lambda v: format_value(v, "{:,.0f}")
        ),
        "Median household income": t["median_income"].map(
            lambda v: format_value(v, "${:,.0f}")
        ),
        "Poverty rate": t["poverty_rate"].map(
            lambda v: format_value(v, "{:.1f}%")
        ),
        "Households without vehicle": t["no_vehicle_rate"].map(
            lambda v: format_value(v, "{:.1f}%")
        ),
        "Nearest full-service grocery": (
            t["nearest_store_name"].fillna("Not available") + " ("
            + t["dist_grocery_mi"].map(lambda v: format_value(v, "{:.2f} miles"))
            + ")"
        ),
        "Nearest bus stop": t["dist_bus_stop_mi"].map(
            lambda v: format_value(v, "{:.2f} miles")
        ),
        "Nearest pantry / giveaway": t["dist_food_resource_mi"].map(
            lambda v: format_value(v, "{:.2f} miles")
        ),
        "Any food store distance": t["dist_any_food_store_mi"].map(
            lambda v: format_value(v, "{:.2f} miles")
        ),
        "Full-service groceries within 1 mile": t["n_groceries_1mi"].fillna(0).astype(int).astype(str),
        "Food resources within 1 mile": t["n_food_resources_1mi"].fillna(0).astype(int).astype(str),
        "Bus stops in tract": t["n_bus_stops"].fillna(0).astype(int).astype(str),
        "Scheduled stop events": t["scheduled_stop_events"].fillna(0).astype(int).astype(str),
        "Nearest grocery near a bus stop": t["nearest_store_near_bus"],
        "access_category": t["access_category"],
    })
    layer = gpd.GeoDataFrame(profile, geometry=t.geometry, crs=CRS_WGS84)
    fields = [c for c in profile.columns if c != "access_category"]
    return layer, fields


def add_tract_layer(world_map, profile_layer, fields):
    layer = folium.GeoJson(
        profile_layer,
        name="Food access concern by census tract",
        style_function=lambda feature: {
            "fillColor": CATEGORY_COLORS.get(
                feature["properties"]["access_category"], "#999999"
            ),
            "color": "#555555",
            "weight": 1,
            "fillOpacity": 0.58,
        },
        highlight_function=lambda feature: {"weight": 3, "color": "black"},
        tooltip=folium.GeoJsonTooltip(
            fields=["Tract", "access_category"],
            aliases=["Census tract", "Access concern"],
        ),
        popup=folium.GeoJsonPopup(
            fields=fields,
            aliases=[f"{field}:" for field in fields],
            max_width=360,
        ),
    ).add_to(world_map)

    plugins.Search(
        layer=layer,
        search_label="Tract",
        collapsed=False,
        placeholder="Search census tract",
        search_zoom=13,
    ).add_to(world_map)


def add_store_layers(world_map, stores_wgs):
    colors = {
        "Full-service grocery": "#1b7837",
        "Farmers market": "#e08214",
        "Convenience store": "#7b3294",
        "Specialty store": "#2166ac",
        "Other food store": "#999999",
    }
    for category, group in stores_wgs.groupby("Category"):
        fg = folium.FeatureGroup(
            name=f"Food stores: {category}",
            show=category == "Full-service grocery",
        )
        for store in group.itertuples():
            popup = (
                f"<b>{store.Name}</b><br>{store.Type}<br>"
                f"{store.Address}, {store.City}"
            )
            folium.CircleMarker(
                [store.geometry.y, store.geometry.x],
                radius=6 if store.full_service else 4,
                color=colors.get(category, "#999999"),
                fill=True,
                fill_color=colors.get(category, "#999999"),
                fill_opacity=0.9,
                popup=folium.Popup(popup, max_width=280),
            ).add_to(fg)
        fg.add_to(world_map)


def add_resource_layers(world_map, resources_wgs):
    colors = {
        "Food Pantry": "red",
        "Food Giveaway": "orange",
        "Free Meals": "blue",
        "Other / Call Ahead": "gray",
    }
    for resource_type, group in resources_wgs.groupby("Type"):
        fg = folium.FeatureGroup(name=f"Community resources: {resource_type}")
        for resource in group.itertuples():
            popup = (
                f"<b>{resource.Name}</b><br>{resource_type}<br>"
                f"{resource.Address}<br>{resource.Phone}<br>"
                f"{resource.Details}"
            )
            if resource.Requirements:
                popup += f"<br>Requirements: {resource.Requirements}"
            folium.Marker(
                [resource.geometry.y, resource.geometry.x],
                popup=folium.Popup(popup, max_width=320),
                icon=folium.Icon(
                    color=colors.get(resource_type, "gray"),
                    icon="cutlery",
                    prefix="glyphicon",
                ),
            ).add_to(fg)
        fg.add_to(world_map)


def add_transit_layers(world_map, routes_wgs, stops_wgs):
    if routes_wgs is not None and not routes_wgs.empty:
        folium.GeoJson(
            routes_wgs,
            name="WRTA bus routes",
            style_function=lambda feature: {
                "color": feature["properties"].get("color", "#2b6cb0"),
                "weight": 3,
                "opacity": 0.85,
            },
            tooltip=folium.GeoJsonTooltip(fields=["Route_Name"], aliases=["Route"]),
        ).add_to(world_map)

    stop_group = folium.FeatureGroup(name="WRTA bus stops", show=False)
    for stop in stops_wgs.itertuples():
        folium.CircleMarker(
            [stop.geometry.y, stop.geometry.x],
            radius=2,
            color="#333333",
            fill=True,
            fill_opacity=0.8,
            tooltip=str(stop.Stop_Name),
        ).add_to(stop_group)
    stop_group.add_to(world_map)


def add_dashboard_title_and_legend(world_map, tracts):
    top5 = tracts.nsmallest(5, "access_rank")
    top5_html = "".join(
        f"<li>{name} — {score:.1f}</li>"
        for name, score in zip(top5["Tract_Name"], top5["access_score"])
    )
    legend_html = "".join(
        f'<div><span style="background:{color};padding:0 10px;'
        f'margin-right:6px"></span>{label}</div>'
        for label, color in CATEGORY_COLORS.items()
    )

    html = (
        '<div style="position:fixed;bottom:20px;left:15px;z-index:9999;'
        'background:white;padding:10px 14px;border:1px solid #888;'
        'border-radius:6px;font-size:13px;max-width:270px">'
        '<b>Relative food access concern</b>'
        + legend_html
        + '<hr style="margin:6px 0"><b>Five highest-scoring tracts</b>'
        + f'<ol style="margin:4px 0 0 18px;padding:0">{top5_html}</ol>'
        + '<p style="font-size:11px;margin-bottom:0">'
        'Score uses only supplied store, resource, tract and transit data.'
        '</p></div>'
    )
    world_map.get_root().html.add_child(folium.Element(html))
    world_map.get_root().html.add_child(folium.Element(
        '<h3 style="position:fixed;top:8px;left:55px;z-index:9999;'
        'background:white;padding:4px 10px;border-radius:6px;margin:0;'
        'font-family:sans-serif">Youngstown Food Access Dashboard</h3>'
    ))


def build_map(tracts, stores, resources, stops, routes, output_file):
    banner("STEP 8: Build interactive map")
    tracts_wgs = tracts.to_crs(CRS_WGS84)
    min_x, min_y, max_x, max_y = tracts_wgs.total_bounds

    world_map = folium.Map(
        location=[(min_y + max_y) / 2, (min_x + max_x) / 2],
        zoom_start=12,
        tiles="OpenStreetMap",
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Light Gray",
        max_zoom=19,
    ).add_to(world_map)
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
        attr="Map data &copy; OpenStreetMap contributors, SRTM | OpenTopoMap",
        name="Topographic",
        max_zoom=17,
    ).add_to(world_map)
    world_map.fit_bounds([[min_y, min_x], [max_y, max_x]])

    profile_layer, fields = build_tract_profiles(tracts_wgs)
    add_tract_layer(world_map, profile_layer, fields)
    add_store_layers(world_map, stores.to_crs(CRS_WGS84))
    add_resource_layers(world_map, resources.to_crs(CRS_WGS84))
    add_transit_layers(
        world_map,
        routes.to_crs(CRS_WGS84) if routes is not None and len(routes) else routes,
        stops.to_crs(CRS_WGS84),
    )
    add_dashboard_title_and_legend(world_map, tracts)
    folium.LayerControl(collapsed=False).add_to(world_map)
    world_map.save(str(output_file))
    print(f"Interactive dashboard saved: {output_file}")


# ---------------------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = extract_inputs()

    print(f"Input folder (attached files only): {INPUT_DIR}")
    print(f"Output folder: {OUT_DIR}")

    tracts = load_tracts(work_dir)
    if len(tracts) != 31:
        raise ValueError(
            f"Expected exactly 31 study-area census tracts from "
            f"YoungstownCensusTracts.shp, but found {len(tracts)}. "
            "Check the supplied boundary shapefile before continuing."
        )
    socioeconomic = load_socioeconomic_data(work_dir, tracts)
    tracts = attach_socioeconomic_data(tracts, socioeconomic)

    stores_raw = load_stores(work_dir)
    resources_raw = load_resources(work_dir)
    gtfs = load_gtfs(work_dir)

    stores = tag_with_tract(make_points(stores_raw), tracts)
    resources = tag_with_tract(make_points(resources_raw), tracts)
    stops, routes, stop_routes = build_transit(gtfs, tracts)

    print(
        f"Stores located inside supplied tract boundaries: "
        f"{int(stores['in_study_area'].sum())} of {len(stores)}"
    )
    print(
        f"Community resources located inside supplied tract boundaries: "
        f"{int(resources['in_study_area'].sum())} of {len(resources)}"
    )

    tracts, stores = compute_indicators(
        tracts, stores, resources, stops
    )
    tracts = score_access(tracts)

    # Save the final tract results as CSV and all spatial layers as GeoPackage.
    csv_path = OUT_DIR / "youngstown_food_access_scores.csv"
    tracts.drop(columns="geometry").sort_values("access_rank").to_csv(
        csv_path, index=False
    )

    gpkg_path = OUT_DIR / "youngstown_food_access.gpkg"
    save_geopackage(gpkg_path, {
        "census_tracts_access": tracts,
        "food_stores": stores,
        "community_resources": resources,
        "wrta_stops": stops,
        "wrta_routes": routes,
    })

    map_path = OUT_DIR / "youngstown_food_access_dashboard.html"
    build_map(tracts, stores, resources, stops, routes, map_path)

    print("\nCOMPLETED")
    print(f"CSV results: {csv_path}")
    print(f"GeoPackage: {gpkg_path}")
    print(f"Interactive map: {map_path}")


if __name__ == "__main__":
    main()


# In[ ]:
