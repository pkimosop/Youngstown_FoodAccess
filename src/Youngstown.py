#!/usr/bin/env python
"""
Youngstown Food Access Information System

The census tract shapefile is the sole source of study-area boundaries.
Only features present in YoungstownCensusTracts.shp are analysed and mapped.
ACS records are joined to those features by tract GEOID; ACS does not add tracts.

Inputs:
    data/input/YoungstownCensusTracts.shp (+ .shx, .dbf, .prj)
    data/input/acs_data.csv
    data/input/grocery_stores.csv
    data/input/resources.csv
    data/input/wrta_gfts.zip

Outputs:
    site/index.html
    site/food_access_scores.csv
    data/output/youngstown_food_access.gpkg
"""

from pathlib import Path
import io
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium import plugins
from shapely.geometry import LineString


# ---------------------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "input"
OUTPUT_DIR = PROJECT_DIR / "data" / "output"
SITE_DIR = PROJECT_DIR / "site"

TRACT_FILE = DATA_DIR / "YoungstownCensusTracts.shp"
ACS_FILE = DATA_DIR / "acs_data.csv"
STORE_FILE = DATA_DIR / "grocery_stores.csv"
RESOURCE_FILE = DATA_DIR / "resources.csv"
GTFS_FILE = DATA_DIR / "wrta_gfts.zip"

CRS_WGS84 = "EPSG:4326"
CRS_DISTANCE = "EPSG:3734"  # Ohio State Plane South, feet
FEET_PER_MILE = 5280
NEARBY_DATA_BUFFER_MILES = 3.0
GROCERY_COUNT_RADIUS_MILES = 1.0

FULL_SERVICE_TYPES = {
    "supermarket",
    "super store",
    "grocery store",
}

STORE_CATEGORIES = {
    "supermarket": "Full-service grocery",
    "super store": "Full-service grocery",
    "grocery store": "Full-service grocery",
    "farmers market": "Farmers market",
    "farmers and markets": "Farmers market",
    "convenience store": "Convenience store",
    "specialty store": "Specialty store",
    "other": "Other food store",
}

# Relative spatial-access score. ACS variables are reported as context
# and are not included in this score.
WEIGHTS = {
    "grocery_distance": 0.40,
    "bus_distance": 0.25,
    "food_resource_distance": 0.20,
    "grocery_scarcity": 0.15,
}

CATEGORY_COLORS = {
    "Lower": "#2ca25f",
    "Moderate": "#fee08b",
    "High": "#fc8d59",
    "Very High": "#d73027",
}


# ---------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------

def log(message):
    print(f"\n{message}")


def clean_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def to_numeric(series):
    cleaned = series.astype(str).str.replace(r"[$,%]", "", regex=True).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_geoid(value):
    """Return an 11-digit tract GEOID without changing its identity."""
    if pd.isna(value):
        return None

    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]

    digits = re.sub(r"\D", "", text)
    if not digits:
        return None

    return digits.zfill(11)[-11:]


def read_csv(path, **kwargs):
    """Read CSV files while tolerating common Windows encodings."""
    last_error = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(path, encoding=encoding, **kwargs)
            frame.columns = [str(col).strip() for col in frame.columns]
            return frame
        except UnicodeDecodeError as error:
            last_error = error
    raise ValueError(f"Could not decode {path}") from last_error


def require_columns(frame, columns, filename):
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}")


def make_points(frame, longitude="lon", latitude="lat"):
    points = gpd.GeoDataFrame(
        frame.copy(),
        geometry=gpd.points_from_xy(frame[longitude], frame[latitude]),
        crs=CRS_WGS84,
    )
    return points.to_crs(CRS_DISTANCE)


def keep_near_study_area(points, study_area):
    """Keep points inside the study area or within a small outside buffer.

    Nearby stores and services just beyond a tract boundary can still be
    relevant to residents, so they remain eligible for nearest-distance
    calculations. The tract output itself is never expanded.
    """
    buffered_area = study_area.geometry.unary_union.buffer(
        NEARBY_DATA_BUFFER_MILES * FEET_PER_MILE
    )
    return points[points.geometry.intersects(buffered_area)].copy()


# ---------------------------------------------------------------------
# STEP 1: CENSUS TRACTS - SHAPEFILE IS THE STUDY-AREA AUTHORITY
# ---------------------------------------------------------------------

def load_tracts():
    log("STEP 1 - Read census tracts from the supplied shapefile")

    if not TRACT_FILE.exists():
        raise FileNotFoundError(f"Shapefile not found: {TRACT_FILE}")

    tracts = gpd.read_file(TRACT_FILE)

    if tracts.empty:
        raise ValueError("The census tract shapefile contains no features.")
    if tracts.crs is None:
        raise ValueError("The census tract shapefile has no defined CRS.")

    columns_lower = {column.lower(): column for column in tracts.columns}
    id_column = columns_lower.get("geoid") or columns_lower.get("tract_id")

    if id_column is None:
        raise ValueError(
            "The shapefile must contain a GEOID or tract_id field."
        )

    tracts["Tract_ID"] = tracts[id_column].map(normalize_geoid)
    tracts = tracts.dropna(subset=["Tract_ID"]).copy()
    tracts = tracts.drop_duplicates(subset="Tract_ID")
    tracts = tracts[
        tracts.geometry.notna() & ~tracts.geometry.is_empty
    ].copy()

    if tracts.empty:
        raise ValueError("No valid census tract features remain in the shapefile.")

    name_column = columns_lower.get("namelsad") or columns_lower.get("name")
    if name_column:
        tracts["Tract_Name"] = tracts[name_column].astype(str)
    else:
        tracts["Tract_Name"] = "Census Tract " + tracts["Tract_ID"]

    tracts = tracts.to_crs(CRS_DISTANCE)
    tracts["geometry"] = tracts.geometry.make_valid()
    tracts["area_sqmi"] = tracts.geometry.area / (FEET_PER_MILE ** 2)

    # Use a point guaranteed to fall inside each polygon.
    representative_points = tracts.geometry.representative_point()
    tracts["origin_geometry"] = representative_points

    print(f"Study-area tracts read from shapefile: {len(tracts)}")
    print("No additional census tracts are created or added.")

    return tracts[
        ["Tract_ID", "Tract_Name", "area_sqmi", "geometry", "origin_geometry"]
    ].reset_index(drop=True)


# ---------------------------------------------------------------------
# STEP 2: ACS DATA - JOIN ONLY TO SHAPEFILE TRACT IDS
# ---------------------------------------------------------------------

def join_acs(tracts):
    log("STEP 2 - Join ACS attributes to the shapefile tracts")

    if not ACS_FILE.exists():
        print("ACS file not found; continuing without ACS attributes.")
        return tracts

    acs = read_csv(ACS_FILE, dtype={"tract_id": str})
    require_columns(
        acs,
        [
            "tract_id", "total_population", "median_income",
            "poverty_rate", "no_vehicle_rate",
        ],
        ACS_FILE.name,
    )

    acs["Tract_ID"] = acs["tract_id"].map(normalize_geoid)

    for column in [
        "total_population", "median_income", "poverty_rate", "no_vehicle_rate"
    ]:
        acs[column] = to_numeric(acs[column])

    acs = acs[
        [
            "Tract_ID", "total_population", "median_income",
            "poverty_rate", "no_vehicle_rate",
        ]
    ].drop_duplicates("Tract_ID")

    # Left join preserves every feature from the shapefile and cannot add
    # any of the other county tracts present in the ACS CSV.
    result = tracts.merge(acs, on="Tract_ID", how="left", validate="one_to_one")

    matched = result["total_population"].notna().sum()
    print(f"ACS records matched to shapefile tracts: {matched} of {len(result)}")
    return result


# ---------------------------------------------------------------------
# STEP 3: FOOD STORES
# ---------------------------------------------------------------------

def load_stores(tracts):
    log("STEP 3 - Read grocery and food retail locations")

    stores = read_csv(STORE_FILE, dtype={"Tract_ID": str})
    require_columns(
        stores,
        [
            "store_id", "store_name", "store_address", "city",
            "Store_Type", "Latitude", "Longitude",
        ],
        STORE_FILE.name,
    )

    stores = pd.DataFrame({
        "Store_ID": stores["store_id"].astype(str).str.strip(),
        "Name": stores["store_name"].map(clean_text),
        "Address": stores["store_address"].map(clean_text),
        "City": stores["city"].map(clean_text),
        "Type": stores["Store_Type"].fillna("Unknown").map(clean_text),
        "lat": to_numeric(stores["Latitude"]),
        "lon": to_numeric(stores["Longitude"]),
    }).drop_duplicates("Store_ID")

    stores = stores.dropna(subset=["lat", "lon"]).copy()
    stores["Type_key"] = stores["Type"].str.lower().str.strip()
    stores["full_service"] = stores["Type_key"].isin(FULL_SERVICE_TYPES)
    stores["Category"] = stores["Type_key"].map(STORE_CATEGORIES).fillna(
        "Other food store"
    )

    stores = make_points(stores)
    stores = keep_near_study_area(stores, tracts)

    print(f"Food stores within/near the supplied study area: {len(stores)}")
    return stores.reset_index(drop=True)


# ---------------------------------------------------------------------
# STEP 4: COMMUNITY FOOD RESOURCES
# ---------------------------------------------------------------------

def classify_resource(name, details):
    text = f"{name} {details}".lower()

    if re.search(r"pantry|food bank", text):
        return "Food Pantry"
    if re.search(
        r"giveaway|distribution|food assistance|emergency|feeding|food basket",
        text,
    ):
        return "Food Giveaway"
    if re.search(r"meal|kitchen|breakfast|lunch|dinner|soup|cafe|café", text):
        return "Free Meals"
    return "Other / Call Ahead"


def load_resources(tracts):
    log("STEP 4 - Read community food resources")

    resources = read_csv(RESOURCE_FILE)
    require_columns(
        resources,
        [
            "resource_id", "resource_name", "longitude", "latitude",
            "details", "requirements",
        ],
        RESOURCE_FILE.name,
    )

    resources = pd.DataFrame({
        "Resource_ID": resources["resource_id"].astype(str).str.strip(),
        "Name": resources["resource_name"].map(clean_text),
        "Address": (
            resources["resource_address"].map(clean_text)
            if "resource_address" in resources else ""
        ),
        "Phone": (
            resources["phone"].map(clean_text)
            if "phone" in resources else ""
        ),
        "Details": resources["details"].fillna("").astype(str),
        "Requirements": resources["requirements"].fillna("").map(clean_text),
        "lat": to_numeric(resources["latitude"]),
        "lon": to_numeric(resources["longitude"]),
    }).drop_duplicates("Resource_ID")

    resources = resources.dropna(subset=["lat", "lon"]).copy()
    resources["Type"] = [
        classify_resource(name, details)
        for name, details in zip(resources["Name"], resources["Details"])
    ]

    resources = make_points(resources)
    resources = keep_near_study_area(resources, tracts)

    print(f"Food resources within/near the supplied study area: {len(resources)}")
    return resources.reset_index(drop=True)


# ---------------------------------------------------------------------
# STEP 5: WRTA GTFS
# ---------------------------------------------------------------------

def load_gtfs():
    log("STEP 5 - Read WRTA GTFS data")

    if not GTFS_FILE.exists():
        raise FileNotFoundError(f"GTFS archive not found: {GTFS_FILE}")

    tables = {}
    required_files = ["stops.txt", "stop_times.txt", "trips.txt"]

    with zipfile.ZipFile(GTFS_FILE) as archive:
        file_lookup = {
            Path(name).name.lower(): name
            for name in archive.namelist()
            if not name.endswith("/")
        }

        for filename in required_files:
            if filename not in file_lookup:
                raise FileNotFoundError(
                    f"{filename} was not found inside {GTFS_FILE.name}"
                )

        for table in ["stops", "stop_times", "trips"]:
            with archive.open(file_lookup[f"{table}.txt"]) as file:
                if table == "stop_times":
                    tables[table] = pd.read_csv(
                        file, dtype=str, usecols=["trip_id", "stop_id"]
                    )
                elif table == "trips":
                    # Keep shape_id when the feed provides it so route lines
                    # can be linked to the trips.
                    tables[table] = pd.read_csv(
                        file,
                        dtype=str,
                        usecols=lambda column: column in {
                            "trip_id", "route_id", "shape_id"
                        },
                    )
                else:
                    tables[table] = pd.read_csv(file, dtype=str)

        if "routes.txt" in file_lookup:
            with archive.open(file_lookup["routes.txt"]) as file:
                tables["routes"] = pd.read_csv(file, dtype=str)

        if "shapes.txt" in file_lookup:
            with archive.open(file_lookup["shapes.txt"]) as file:
                tables["shapes"] = pd.read_csv(file, dtype=str)

    return tables


def build_transit(gtfs, tracts):
    stops = gtfs["stops"].copy()
    require_columns(stops, ["stop_id", "stop_name", "stop_lat", "stop_lon"], "stops.txt")

    stops = pd.DataFrame({
        "Stop_ID": stops["stop_id"].astype(str),
        "Stop_Name": stops["stop_name"].fillna("").astype(str),
        "lat": to_numeric(stops["stop_lat"]),
        "lon": to_numeric(stops["stop_lon"]),
    }).dropna(subset=["lat", "lon"])

    stop_events = (
        gtfs["stop_times"].groupby("stop_id").size().rename("service_events")
    )
    stops = stops.merge(
        stop_events, left_on="Stop_ID", right_index=True, how="left"
    )
    stops["service_events"] = stops["service_events"].fillna(0).astype(int)

    stops = make_points(stops)
    stops = keep_near_study_area(stops, tracts)

    routes = gpd.GeoDataFrame(
        {"Route_ID": [], "Route_Name": [], "color": []},
        geometry=gpd.GeoSeries([], crs=CRS_DISTANCE),
        crs=CRS_DISTANCE,
    )

    if "shapes" in gtfs and "routes" in gtfs:
        shapes = gtfs["shapes"].copy()
        required_shape_cols = {
            "shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"
        }
        if required_shape_cols.issubset(shapes.columns):
            shapes["lat"] = to_numeric(shapes["shape_pt_lat"])
            shapes["lon"] = to_numeric(shapes["shape_pt_lon"])
            shapes["sequence"] = to_numeric(shapes["shape_pt_sequence"])
            shapes = shapes.dropna(subset=["lat", "lon", "sequence"])

            records = []
            for shape_id, group in shapes.sort_values("sequence").groupby("shape_id"):
                if len(group) >= 2:
                    records.append({
                        "shape_id": shape_id,
                        "geometry": LineString(zip(group["lon"], group["lat"])),
                    })

            if records:
                route_lines = gpd.GeoDataFrame(
                    records, geometry="geometry", crs=CRS_WGS84
                ).to_crs(CRS_DISTANCE)

                trips = gtfs["trips"]
                if "shape_id" in trips.columns:
                    route_lookup = trips[["route_id", "shape_id"]].drop_duplicates()
                    route_lines = route_lines.merge(
                        route_lookup, on="shape_id", how="inner"
                    )
                    routes = route_lines.dissolve(
                        by="route_id", as_index=False
                    )

                    route_info = gtfs["routes"].copy()
                    for column in ["route_short_name", "route_long_name", "route_color"]:
                        if column not in route_info:
                            route_info[column] = ""

                    routes = routes.merge(
                        route_info[
                            ["route_id", "route_short_name", "route_long_name", "route_color"]
                        ],
                        on="route_id",
                        how="left",
                    )
                    routes["Route_ID"] = routes["route_id"]
                    routes["Route_Name"] = routes["route_long_name"].replace(
                        "", np.nan
                    ).fillna(routes["route_short_name"]).fillna(routes["Route_ID"])
                    routes["color"] = "#" + routes["route_color"].fillna(
                        "2b6cb0"
                    ).astype(str).str.lstrip("#")
                    routes = routes[
                        ["Route_ID", "Route_Name", "color", "geometry"]
                    ]

    print(f"WRTA bus stops within/near the supplied study area: {len(stops)}")
    print(f"WRTA route geometries available: {len(routes)}")
    return stops.reset_index(drop=True), routes


# ---------------------------------------------------------------------
# STEP 6: SPATIAL ACCESS INDICATORS
# ---------------------------------------------------------------------

def nearest_distance(origins, targets, output_name, target_name=None):
    if targets.empty:
        result = origins[["Tract_ID"]].copy()
        result[output_name] = np.nan
        if target_name:
            result[target_name] = None
        return result

    target_columns = ["geometry"]
    if target_name:
        target_columns.append(target_name)

    joined = gpd.sjoin_nearest(
        origins[["Tract_ID", "geometry"]],
        targets[target_columns],
        how="left",
        distance_col="_distance_feet",
    )

    joined = joined[~joined.index.duplicated(keep="first")].copy()
    joined[output_name] = joined["_distance_feet"] / FEET_PER_MILE

    columns = ["Tract_ID", output_name]
    if target_name:
        columns.append(target_name)

    return joined[columns]


def count_within_radius(origins, targets, radius_miles, output_name):
    if targets.empty:
        return pd.DataFrame({
            "Tract_ID": origins["Tract_ID"],
            output_name: 0,
        })

    buffers = origins[["Tract_ID", "geometry"]].copy()
    buffers["geometry"] = buffers.geometry.buffer(
        radius_miles * FEET_PER_MILE
    )

    target_points = targets[["geometry"]].copy()
    target_points["_count"] = 1

    joined = gpd.sjoin(
        buffers, target_points, how="left", predicate="intersects"
    )

    counts = joined.groupby("Tract_ID")["_count"].sum()
    return (
        counts.reindex(origins["Tract_ID"], fill_value=0)
        .astype(int)
        .rename(output_name)
        .reset_index()
    )


def calculate_indicators(tracts, stores, resources, stops):
    log("STEP 6 - Calculate access indicators")

    origins = gpd.GeoDataFrame(
        tracts[["Tract_ID"]].copy(),
        geometry=tracts["origin_geometry"],
        crs=CRS_DISTANCE,
    )

    full_service = stores[stores["full_service"]].copy()
    food_support = resources[
        resources["Type"].isin(["Food Pantry", "Food Giveaway"])
    ].copy()

    result = tracts[["Tract_ID"]].copy()

    nearest_grocery = nearest_distance(
        origins, full_service, "dist_grocery_mi", "Name"
    ).rename(columns={"Name": "nearest_store_name"})

    result = result.merge(nearest_grocery, on="Tract_ID", how="left")

    for targets, field in [
        (stops, "dist_bus_stop_mi"),
        (food_support, "dist_food_resource_mi"),
        (stores, "dist_any_food_store_mi"),
    ]:
        result = result.merge(
            nearest_distance(origins, targets, field),
            on="Tract_ID",
            how="left",
        )

    result = result.merge(
        count_within_radius(
            origins, full_service, GROCERY_COUNT_RADIUS_MILES,
            "n_groceries_1mi",
        ),
        on="Tract_ID",
        how="left",
    )

    result = result.merge(
        count_within_radius(
            origins, resources, GROCERY_COUNT_RADIUS_MILES,
            "n_food_resources_1mi",
        ),
        on="Tract_ID",
        how="left",
    )

    stops_inside = gpd.sjoin(
        stops,
        tracts[["Tract_ID", "geometry"]],
        how="inner",
        predicate="within",
    ) if not stops.empty else gpd.GeoDataFrame()

    if not stops_inside.empty:
        stop_counts = (
            stops_inside.groupby("Tract_ID")
            .agg(
                n_bus_stops=("Stop_ID", "size"),
                scheduled_stop_events=("service_events", "sum"),
            )
            .reset_index()
        )
        result = result.merge(stop_counts, on="Tract_ID", how="left")
    else:
        result["n_bus_stops"] = 0
        result["scheduled_stop_events"] = 0

    for field in ["n_groceries_1mi", "n_food_resources_1mi",
                  "n_bus_stops", "scheduled_stop_events"]:
        result[field] = result[field].fillna(0).astype(int)

    return tracts.merge(result, on="Tract_ID", how="left", validate="one_to_one")


# ---------------------------------------------------------------------
# STEP 7: RELATIVE SPATIAL ACCESS SCORE
# ---------------------------------------------------------------------

def scale_0_to_1(values):
    values = pd.to_numeric(values, errors="coerce")
    if values.notna().sum() == 0:
        return pd.Series(0.0, index=values.index)

    values = values.fillna(values.median())
    low = values.quantile(0.05)
    high = values.quantile(0.95)

    if high <= low:
        return pd.Series(0.0, index=values.index)

    return (values.clip(low, high) - low) / (high - low)


def score_access(tracts):
    log("STEP 7 - Calculate relative spatial food-access concern")

    components = pd.DataFrame(index=tracts.index)
    components["grocery_distance"] = scale_0_to_1(
        tracts["dist_grocery_mi"]
    )
    components["bus_distance"] = scale_0_to_1(
        tracts["dist_bus_stop_mi"]
    )
    components["food_resource_distance"] = scale_0_to_1(
        tracts["dist_food_resource_mi"]
    )
    components["grocery_scarcity"] = 1 - scale_0_to_1(
        tracts["n_groceries_1mi"]
    )

    tracts = tracts.copy()
    tracts["access_score"] = sum(
        components[key] * weight for key, weight in WEIGHTS.items()
    ) * 100
    tracts["access_score"] = tracts["access_score"].round(1)

    tracts["access_rank"] = (
        tracts["access_score"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    # Percentile categories avoid qcut failures when there are few tracts
    # or tied scores.
    percentile = tracts["access_score"].rank(method="average", pct=True)
    tracts["access_category"] = pd.cut(
        percentile,
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=["Lower", "Moderate", "High", "Very High"],
        include_lowest=True,
    ).astype(str)

    return tracts


# ---------------------------------------------------------------------
# STEP 8: BUILD THE FOLIUM DASHBOARD
# ---------------------------------------------------------------------

def display_value(value, suffix=""):
    if pd.isna(value):
        return "Not available"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.1f}{suffix}"
    return f"{value:,}{suffix}" if isinstance(value, (int, np.integer)) else str(value)


def build_dashboard(tracts, stores, resources, stops, routes):
    log("STEP 8 - Build interactive Folium dashboard")

    tracts_wgs = tracts.to_crs(CRS_WGS84)
    stores_wgs = stores.to_crs(CRS_WGS84)
    resources_wgs = resources.to_crs(CRS_WGS84)
    stops_wgs = stops.to_crs(CRS_WGS84)
    routes_wgs = routes.to_crs(CRS_WGS84) if not routes.empty else routes

    min_x, min_y, max_x, max_y = tracts_wgs.total_bounds
    map_object = folium.Map(
        location=[(min_y + max_y) / 2, (min_x + max_x) / 2],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    folium.TileLayer(
        "CartoDB positron", name="Light basemap"
    ).add_to(map_object)

    # Tract polygons: exactly the features read from the supplied shapefile.
    # Drop the helper point geometry column before converting to GeoJSON.
    tract_map_data = tracts_wgs.drop(
        columns=["origin_geometry"], errors="ignore"
    ).copy()

    tract_features = folium.FeatureGroup(
        name="Food-access concern by supplied tract",
        show=True,
    )

    def style_tract(feature):
        category = feature["properties"].get("access_category", "Lower")
        return {
            "fillColor": CATEGORY_COLORS.get(category, "#999999"),
            "color": "#555555",
            "weight": 1,
            "fillOpacity": 0.60,
        }

    popup_fields = [
        "Tract_Name", "access_category", "access_score", "access_rank",
        "dist_grocery_mi", "dist_bus_stop_mi", "dist_food_resource_mi",
        "n_groceries_1mi", "total_population", "median_income",
        "poverty_rate", "no_vehicle_rate",
    ]
    popup_aliases = [
        "Census tract", "Access category", "Access score", "Access rank",
        "Nearest grocery (miles)", "Nearest bus stop (miles)",
        "Nearest pantry/giveaway (miles)", "Groceries within 1 mile",
        "Population", "Median household income ($)", "Poverty rate (%)",
        "Households without vehicle (%)",
    ]
    popup_fields = [field for field in popup_fields if field in tracts_wgs.columns]
    popup_aliases = [
        alias for field, alias in zip(
            [
                "Tract_Name", "access_category", "access_score", "access_rank",
                "dist_grocery_mi", "dist_bus_stop_mi", "dist_food_resource_mi",
                "n_groceries_1mi", "total_population", "median_income",
                "poverty_rate", "no_vehicle_rate",
            ],
            [
                "Census tract", "Access category", "Access score", "Access rank",
                "Nearest grocery (miles)", "Nearest bus stop (miles)",
                "Nearest pantry/giveaway (miles)", "Groceries within 1 mile",
                "Population", "Median household income ($)", "Poverty rate (%)",
                "Households without vehicle (%)",
            ],
        ) if field in popup_fields
    ]

    geojson = folium.GeoJson(
        tract_map_data,
        name="Supplied census tract polygons",
        style_function=style_tract,
        highlight_function=lambda feature: {
            "weight": 3, "color": "#111111"
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["Tract_Name", "access_category", "access_score"],
            aliases=["Census tract", "Concern", "Score"],
        ),
        popup=folium.GeoJsonPopup(
            fields=popup_fields,
            aliases=popup_aliases,
            localize=True,
            max_width=380,
        ),
    ).add_to(tract_features)

    plugins.Search(
        layer=geojson,
        search_label="Tract_Name",
        placeholder="Search a supplied census tract",
        collapsed=False,
        search_zoom=13,
    ).add_to(map_object)
    tract_features.add_to(map_object)

    store_colors = {
        "Full-service grocery": "green",
        "Farmers market": "orange",
        "Convenience store": "purple",
        "Specialty store": "blue",
        "Other food store": "gray",
    }

    for category, group in stores_wgs.groupby("Category"):
        feature_group = folium.FeatureGroup(
            name=f"Food stores: {category}",
            show=(category == "Full-service grocery"),
        )
        for row in group.itertuples():
            folium.CircleMarker(
                [row.geometry.y, row.geometry.x],
                radius=6 if row.full_service else 4,
                color=store_colors.get(category, "gray"),
                fill=True,
                fill_opacity=0.9,
                popup=folium.Popup(
                    f"<b>{row.Name}</b><br>{row.Type}<br>"
                    f"{row.Address}, {row.City}",
                    max_width=300,
                ),
            ).add_to(feature_group)
        feature_group.add_to(map_object)

    resource_colors = {
        "Food Pantry": "red",
        "Food Giveaway": "orange",
        "Free Meals": "blue",
        "Other / Call Ahead": "gray",
    }

    resource_group = folium.FeatureGroup(
        name="Community food resources", show=True
    )
    for row in resources_wgs.itertuples():
        popup = (
            f"<b>{row.Name}</b><br>{row.Type}<br>{row.Address}<br>"
            f"{row.Phone}<br>{row.Details}<br>"
            f"Requirements: {row.Requirements}"
        )
        folium.Marker(
            [row.geometry.y, row.geometry.x],
            popup=folium.Popup(popup, max_width=350),
            icon=folium.Icon(
                color=resource_colors.get(row.Type, "gray"),
                icon="cutlery",
                prefix="glyphicon",
            ),
        ).add_to(resource_group)
    resource_group.add_to(map_object)

    if not routes_wgs.empty:
        folium.GeoJson(
            routes_wgs,
            name="WRTA bus routes",
            style_function=lambda feature: {
                "color": feature["properties"].get("color", "#2b6cb0"),
                "weight": 3,
                "opacity": 0.85,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["Route_Name"], aliases=["WRTA route"]
            ),
        ).add_to(map_object)

    stop_group = folium.FeatureGroup(name="WRTA bus stops", show=False)
    for row in stops_wgs.itertuples():
        folium.CircleMarker(
            [row.geometry.y, row.geometry.x],
            radius=3,
            color="#222222",
            fill=True,
            fill_opacity=0.85,
            tooltip=row.Stop_Name,
        ).add_to(stop_group)
    stop_group.add_to(map_object)

    legend_items = "".join(
        f'<div><span style="display:inline-block;width:12px;height:12px;'
        f'background:{color};margin-right:7px"></span>{label}</div>'
        for label, color in CATEGORY_COLORS.items()
    )

    top_tracts = tracts.nsmallest(5, "access_rank")
    top_items = "".join(
        f"<li>{row.Tract_Name}: {row.access_score:.1f}</li>"
        for row in top_tracts.itertuples()
    )

    legend = f"""
    <div style="position:fixed;bottom:20px;left:15px;z-index:9999;
                background:white;padding:10px 14px;border:1px solid #888;
                border-radius:6px;font-size:12px;max-width:260px;">
      <b>Relative spatial food-access concern</b>
      {legend_items}
      <hr>
      <b>Five highest-scoring supplied tracts</b>
      <ol>{top_items}</ol>
      <small>Only census tracts in the supplied shapefile are included.</small>
    </div>
    """
    map_object.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(map_object)
    map_object.fit_bounds([[min_y, min_x], [max_y, max_x]])

    output_html = SITE_DIR / "index.html"
    map_object.save(str(output_html))
    print(f"Dashboard saved to: {output_html}")


# ---------------------------------------------------------------------
# STEP 9: SAVE RESULTS
# ---------------------------------------------------------------------

def save_results(tracts, stores, resources, stops, routes):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SITE_DIR.mkdir(parents=True, exist_ok=True)

    csv_output = SITE_DIR / "food_access_scores.csv"
    tracts.drop(columns=["geometry", "origin_geometry"], errors="ignore") \
        .sort_values("access_rank") \
        .to_csv(csv_output, index=False)

    gpkg_output = OUTPUT_DIR / "youngstown_food_access.gpkg"
    if gpkg_output.exists():
        gpkg_output.unlink()

    layers = {
        "census_tracts_access": tracts.drop(columns="origin_geometry"),
        "food_stores": stores,
        "community_resources": resources,
        "wrta_stops": stops,
        "wrta_routes": routes,
    }

    for layer_name, layer in layers.items():
        if layer is not None and not layer.empty:
            layer.to_file(
                gpkg_output,
                layer=layer_name,
                driver="GPKG",
            )

    print(f"CSV table saved to: {csv_output}")
    print(f"GeoPackage saved to: {gpkg_output}")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SITE_DIR.mkdir(parents=True, exist_ok=True)

    tracts = load_tracts()
    tracts = join_acs(tracts)

    stores = load_stores(tracts)
    resources = load_resources(tracts)

    gtfs = load_gtfs()
    stops, routes = build_transit(gtfs, tracts)

    tracts = calculate_indicators(
        tracts, stores, resources, stops
    )
    tracts = score_access(tracts)

    save_results(tracts, stores, resources, stops, routes)
    build_dashboard(tracts, stores, resources, stops, routes)

    print("\nPROCESS COMPLETED")
    print(f"Number of analysed census tracts: {len(tracts)}")
    print("The tract count is determined exclusively by the supplied shapefile.")
    print(f"Open the dashboard: {SITE_DIR / 'index.html'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise
