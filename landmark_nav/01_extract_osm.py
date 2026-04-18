"""
Module 1: OSM Data Extraction — Kigali Corridor
================================================
Landmark Nav Mini Capstone
Katia Gwaneza Nkurunziza · Minerva University · 2026

REAL USE:
    When you have internet access, uncomment the osmnx block and run:
        pip install osmnx geopandas
        python 01_extract_osm.py --real
    This will pull live data from OpenStreetMap for the KN3/KN5 corridor in Kigali.

OFFLINE USE (current mode):
    Generates a realistic synthetic dataset based on known Kigali POI types
    along the Kacyiru–Kimironko corridor. Replace google_review_count values
    with your manually collected counts from Google Maps.

OUTPUT:
    data/kigali_corridor_raw.csv  — raw extracted POIs
    data/kigali_pois.csv          — cleaned, feature-engineered dataset ready for modeling
"""

import argparse
import math
import random
import pandas as pd
import numpy as np

# ── Corridor definition ───────────────────────────────────────────────────────
# KN3 Ave / KN5 Ave corridor: Kacyiru junction → Kimironko market
# Approximate bounding box (lat/lon)
CORRIDOR_BBOX = {
    "north": -1.930,
    "south": -1.975,
    "east":  30.130,
    "west":  30.073,
}
CORRIDOR_NAME = "KN3-KN5 Kacyiru–Kimironko"

# ── Decision nodes (major intersections along route) ─────────────────────────
DECISION_NODES = [
    {"node_id": "N01", "name": "Kacyiru Junction",      "lat": -1.9350, "lon": 30.0780},
    {"node_id": "N02", "name": "UTC / Telecom Junction", "lat": -1.9400, "lon": 30.0850},
    {"node_id": "N03", "name": "Remera Roundabout",      "lat": -1.9455, "lon": 30.0920},
    {"node_id": "N04", "name": "Gisimenti Junction",     "lat": -1.9510, "lon": 30.0980},
    {"node_id": "N05", "name": "Sonatubes Junction",     "lat": -1.9560, "lon": 30.1040},
    {"node_id": "N06", "name": "Kimironko Market Gate",  "lat": -1.9620, "lon": 30.1100},
    {"node_id": "N07", "name": "Nyarutarama T-Junction", "lat": -1.9480, "lon": 30.1180},
]

# ── Realistic POI seed data for Kigali KN3/KN5 corridor ─────────────────────
# Each entry: (name, category, lat, lon, physical_size_m2,
#              visual_score, cultural_ind, functional_ut, google_review_count, node_id)
# google_review_count = -1 means "NOT YET COLLECTED — fill in manually"
SEED_POIS = [
    # Node N01 – Kacyiru Junction
    ("Ministry of Finance Building",    "government",    -1.9340, 30.0772, 4200, 0.85, 1, 0.3, 312,  "N01"),
    ("Kigali City Tower",               "commercial",    -1.9348, 30.0781, 3800, 0.90, 0, 0.6, 1847, "N01"),
    ("Kacyiru Police Station",          "police",        -1.9355, 30.0790, 900,  0.55, 1, 0.8, 87,   "N01"),
    ("Banque Populaire Kacyiru",        "bank",          -1.9342, 30.0784, 650,  0.60, 0, 0.9, 203,  "N01"),
    ("Total Petrol Station Kacyiru",    "fuel",          -1.9352, 30.0778, 500,  0.70, 0, 0.95, 156, "N01"),

    # Node N02 – UTC / Telecom
    ("MTN Center Kigali",               "telecom",       -1.9398, 30.0845, 2100, 0.88, 1, 0.7, 924,  "N02"),
    ("UTC Rwanda Office",               "commercial",    -1.9405, 30.0852, 1800, 0.75, 0, 0.5, 445,  "N02"),
    ("Equity Bank KN3",                 "bank",          -1.9395, 30.0860, 700,  0.62, 0, 0.9, 318,  "N02"),
    ("Nakumatt / Shoprite Remera",      "supermarket",   -1.9410, 30.0855, 3200, 0.82, 0, 0.85, 2341, "N02"),
    ("St. Joseph Parish Kacyiru",       "place_of_worship", -1.9388, 30.0840, 1200, 0.78, 1, 0.2, 534, "N02"),

    # Node N03 – Remera Roundabout
    ("Remera Roundabout Sculpture",     "landmark",      -1.9452, 30.0918, 80,   0.95, 1, 0.0, 289,  "N03"),
    ("Rubangura House",                 "commercial",    -1.9460, 30.0925, 2500, 0.80, 1, 0.5, 412,  "N03"),
    ("KCB Bank Remera",                 "bank",          -1.9448, 30.0912, 800,  0.65, 0, 0.9, 276,  "N03"),
    ("Nando's Remera",                  "restaurant",    -1.9455, 30.0930, 400,  0.72, 0, 0.75, 1203, "N03"),
    ("Remera Mosque",                   "place_of_worship", -1.9443, 30.0908, 950, 0.80, 1, 0.1, 178, "N03"),
    ("Mobil Station Remera",            "fuel",          -1.9465, 30.0935, 550,  0.68, 0, 0.95, 92,   "N03"),
    ("Pharmacy La Croix Rouge",         "pharmacy",      -1.9450, 30.0920, 120,  0.42, 0, 0.85, 167,  "N03"),

    # Node N04 – Gisimenti Junction
    ("Gisimenti Primary School",        "school",        -1.9505, 30.0975, 3500, 0.70, 1, 0.2, 98,   "N04"),
    ("Bank of Kigali Gisimenti",        "bank",          -1.9512, 30.0982, 750,  0.65, 0, 0.9, 445,  "N04"),
    ("Gisimenti Health Center",         "hospital",      -1.9498, 30.0970, 1800, 0.72, 1, 0.8, 234,  "N04"),
    ("Bourbon Coffee Gisimenti",        "cafe",          -1.9508, 30.0988, 350,  0.78, 0, 0.7, 1876, "N04"),
    ("RSSB Tower",                      "government",    -1.9515, 30.0978, 5500, 0.92, 1, 0.4, 723,  "N04"),
    ("Total Gisimenti",                 "fuel",          -1.9502, 30.0965, 520,  0.68, 0, 0.95, 143, "N04"),

    # Node N05 – Sonatubes Junction
    ("Sonatubes Roundabout",            "landmark",      -1.9558, 30.1038, 60,   0.82, 1, 0.0, 145,  "N05"),
    ("Access Bank Sonatubes",           "bank",          -1.9562, 30.1045, 680,  0.60, 0, 0.9, 198,  "N05"),
    ("EAX Rwanda (Commodity Exchange)", "commercial",    -1.9548, 30.1030, 2800, 0.85, 1, 0.3, 312,  "N05"),
    ("Evangelical Church Sonatubes",    "place_of_worship", -1.9555, 30.1035, 800, 0.74, 1, 0.1, 89, "N05"),
    ("Quick Supermarket Sonatubes",     "supermarket",   -1.9565, 30.1050, 900,  0.65, 0, 0.8, 567,  "N05"),
    ("Agip Station Sonatubes",          "fuel",          -1.9570, 30.1055, 480,  0.65, 0, 0.95, 78,  "N05"),

    # Node N06 – Kimironko Market
    ("Kimironko Market",                "market",        -1.9618, 30.1098, 8500, 0.95, 1, 0.85, 4231, "N06"),
    ("Kimironko Bus Park",              "transport",     -1.9625, 30.1105, 6000, 0.80, 1, 0.9, 567,  "N06"),
    ("BK Arena (Amahoro Stadium)",      "stadium",       -1.9600, 30.1088, 22000, 0.98, 1, 0.3, 8924, "N06"),
    ("Ecobank Kimironko",               "bank",          -1.9612, 30.1095, 700,  0.62, 0, 0.9, 289,  "N06"),
    ("KFC Kimironko",                   "restaurant",    -1.9620, 30.1100, 420,  0.75, 0, 0.75, 3421, "N06"),
    ("SOS Children's Village",          "social_facility", -1.9608, 30.1082, 4500, 0.72, 1, 0.4, 412, "N06"),

    # Node N07 – Nyarutarama
    ("Nyarutarama Rugby Stadium",       "stadium",       -1.9475, 30.1175, 15000, 0.96, 1, 0.3, 1234, "N07"),
    ("Radisson Blu Kigali",             "hotel",         -1.9482, 30.1182, 12000, 0.95, 1, 0.5, 5678, "N07"),
    ("Inema Arts Centre",               "arts_centre",   -1.9468, 30.1168, 1200, 0.88, 1, 0.4, 2341, "N07"),
    ("Cogebanque Nyarutarama",          "bank",          -1.9478, 30.1178, 720,  0.62, 0, 0.9, 156,  "N07"),
    ("Village Urugwiro Gate",           "government",    -1.9490, 30.1190, 200,  0.92, 1, 0.1, 892,  "N07"),
    ("GT Bank Nyarutarama",             "bank",          -1.9485, 30.1185, 680,  0.60, 0, 0.9, 134,  "N07"),
]


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between two lat/lon points."""
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def assign_node_distances(df_pois, nodes):
    """For each POI, compute distance to its assigned decision node."""
    node_lookup = {n["node_id"]: n for n in nodes}
    dists = []
    for _, row in df_pois.iterrows():
        node = node_lookup[row["node_id"]]
        d = haversine_m(row["lat"], row["lon"], node["lat"], node["lon"])
        dists.append(round(d, 1))
    return dists


def build_synthetic_dataset(seed=42):
    """
    Build the analysis-ready dataset from seed POIs.
    Physical size is log-normalised; all feature scores are standardised.
    """
    random.seed(seed)
    np.random.seed(seed)

    cols = ["name", "category", "lat", "lon", "physical_size_m2",
            "visual_score_raw", "cultural_ind", "functional_ut_raw",
            "google_review_count", "node_id"]
    df = pd.DataFrame(SEED_POIS, columns=cols)

    # ── Distance to assigned node ─────────────────────────────────────────
    df["dist_to_node_m"] = assign_node_distances(df, DECISION_NODES)

    # ── Log-transform review count ────────────────────────────────────────
    # Reviews are heavy-tailed; log+1 brings them into a regression-friendly range
    df["log_review"] = np.log1p(df["google_review_count"])

    # ── Standardise continuous predictors (zero mean, unit variance) ──────
    def zscore(series):
        return (series - series.mean()) / series.std()

    df["physical_size_z"]  = zscore(np.log1p(df["physical_size_m2"]))  # log then z
    df["visual_score_z"]   = zscore(df["visual_score_raw"])
    df["functional_ut_z"]  = zscore(df["functional_ut_raw"])
    # cultural_ind is binary; keep as-is (already 0/1)

    # ── Salience score weights (justified in README) ──────────────────────
    # w1=0.40  Visual: Lynch emphasises perceptual clarity as primary
    # w2=0.35  Cultural: institutional presence signals social importance
    # w3=0.25  Functional: utility attracts repeat visits / attention
    W1, W2, W3 = 0.40, 0.35, 0.25
    df["salience_score"] = (
        W1 * df["visual_score_z"] +
        W2 * df["cultural_ind"] +       # cultural_ind used directly; already unit-scale relative to others
        W3 * df["functional_ut_z"]
    )
    # Re-standardise salience for clean comparability
    df["salience_score_z"] = zscore(df["salience_score"])

    # Baseline score = standardised log(physical size)
    df["baseline_score_z"] = df["physical_size_z"]

    return df


def save_outputs(df):
    df.to_csv("data/kigali_pois.csv", index=False)
    nodes_df = pd.DataFrame(DECISION_NODES)
    nodes_df.to_csv("data/decision_nodes.csv", index=False)
    print(f"[✓] Saved {len(df)} POIs → data/kigali_pois.csv")
    print(f"[✓] Saved {len(nodes_df)} decision nodes → data/decision_nodes.csv")
    print("\nColumn summary:")
    print(df[["name", "category", "node_id", "physical_size_m2",
              "google_review_count", "log_review",
              "baseline_score_z", "salience_score_z"]].to_string(index=False))
    print(f"\n{'─'*60}")
    print("NOTE: Replace google_review_count values with real counts")
    print("      collected manually from Google Maps, then re-run the")
    print("      pipeline starting from module 02.")
    print(f"{'─'*60}")


# ── REAL OSM EXTRACTION (requires internet + osmnx) ──────────────────────────
def extract_from_osm():
    """
    Live OSM extraction. Run when internet is available.
    Pulls all amenity/shop/building POIs within CORRIDOR_BBOX.
    """
    try:
        import osmnx as ox
        import geopandas as gpd

        print("[→] Querying OpenStreetMap …")
        tags = {
            "amenity": True, "shop": True, "building": True,
            "tourism": True, "leisure": True, "office": True,
        }
        bbox = (CORRIDOR_BBOX["north"], CORRIDOR_BBOX["south"],
                CORRIDOR_BBOX["east"],  CORRIDOR_BBOX["west"])
        gdf = ox.features_from_bbox(*bbox, tags=tags)
        gdf = gdf[gdf.geometry.geom_type == "Point"].copy()
        gdf["lat"] = gdf.geometry.y
        gdf["lon"] = gdf.geometry.x
        gdf["name"] = gdf.get("name", "Unnamed")
        gdf["category"] = gdf.get("amenity", gdf.get("shop", gdf.get("building", "other")))

        # Approximate physical size from building:levels or area
        gdf["physical_size_m2"] = gdf.get("building:levels", 1).fillna(1).astype(float) * 500

        gdf.to_csv("data/kigali_corridor_raw.csv", index=False)
        print(f"[✓] Extracted {len(gdf)} POIs from OSM")
        return gdf
    except ImportError:
        print("[!] osmnx not installed. Run: pip install osmnx geopandas")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Pull live data from OSM (requires internet + osmnx)")
    args = parser.parse_args()

    import os
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    if args.real:
        extract_from_osm()
    else:
        print(f"[→] Building synthetic Kigali dataset ({CORRIDOR_NAME}) …")
        df = build_synthetic_dataset()
        save_outputs(df)
