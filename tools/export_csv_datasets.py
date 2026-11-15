"""
Export and Structure Dataset Files for AeroSense AI.
Converts JSON datasets and SQLite database tables into clean, readable CSV files
and formatted JSON files in data_store/ for easy viewing in VS Code and Excel.
"""

import sys
import json
import csv
import sqlite3
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config import DATA_DIR, GROUND_STATIONS, DB_PATH, AQI_CATEGORIES


def export_training_dataset_csv():
    json_path = DATA_DIR / "training_dataset.json"
    csv_path = DATA_DIR / "delhi_aqi_training_dataset.csv"
    pretty_json_path = DATA_DIR / "training_dataset_pretty.json"

    if not json_path.exists():
        print(f"Error: {json_path} does not exist.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    print(f"Loaded {len(records)} records from {json_path}")

    # Map station names
    st_name_map = {s["id"]: s["name"] for s in GROUND_STATIONS}

    fieldnames = [
        "record_id",
        "timestamp",
        "hour",
        "day_of_week",
        "is_station",
        "station_id",
        "location_name",
        "latitude",
        "longitude",
        "temp_c",
        "humidity_pct",
        "wind_speed_ms",
        "wind_direction_deg",
        "wind_u",
        "wind_v",
        "pressure_hpa",
        "boundary_layer_height_m",
        "satellite_aod",
        "pm25",
        "pm10",
        "no2",
        "so2",
        "co",
        "o3",
        "overall_aqi",
        "aqi_category",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, r in enumerate(records, start=1):
            w = r.get("weather", {})
            t = r.get("targets", {})
            aqi = float(r.get("aqi", 0.0))

            category = "Good"
            for item in AQI_CATEGORIES:
                low, high = item["range"]
                if low <= aqi <= high:
                    category = item["category"]
                    break

            st_id = r.get("station_id")
            loc_name = st_name_map.get(st_id, "Unmonitored Spatial Grid Point") if st_id else "Unmonitored Spatial Grid Point"

            row = {
                "record_id": idx,
                "timestamp": r.get("timestamp"),
                "hour": r.get("hour"),
                "day_of_week": r.get("day_of_week"),
                "is_station": r.get("is_station"),
                "station_id": st_id if st_id else "N/A",
                "location_name": loc_name,
                "latitude": r.get("lat"),
                "longitude": r.get("lon"),
                "temp_c": w.get("temperature_c"),
                "humidity_pct": w.get("relative_humidity_pct"),
                "wind_speed_ms": w.get("wind_speed_ms"),
                "wind_direction_deg": w.get("wind_direction_deg"),
                "wind_u": w.get("wind_u"),
                "wind_v": w.get("wind_v"),
                "pressure_hpa": w.get("pressure_hpa"),
                "boundary_layer_height_m": w.get("boundary_layer_height_m"),
                "satellite_aod": r.get("satellite_aod"),
                "pm25": t.get("pm25"),
                "pm10": t.get("pm10"),
                "no2": t.get("no2"),
                "so2": t.get("so2"),
                "co": t.get("co"),
                "o3": t.get("o3"),
                "overall_aqi": round(aqi, 1),
                "aqi_category": category,
            }
            writer.writerow(row)

    print(f"Exported clean CSV: {csv_path} ({csv_path.stat().st_size / 1024:.1f} KB)")

    # Also save a pretty-printed JSON sample (first 100 records) and full formatted JSON
    with open(pretty_json_path, "w", encoding="utf-8") as f:
        json.dump(records[:100], f, indent=2)
    print(f"Created pretty-printed JSON preview: {pretty_json_path}")


def export_stations_csv():
    csv_path = DATA_DIR / "delhi_ground_stations.csv"
    fieldnames = ["station_id", "station_name", "latitude", "longitude", "area_type"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in GROUND_STATIONS:
            writer.writerow({
                "station_id": s["id"],
                "station_name": s["name"],
                "latitude": s["lat"],
                "longitude": s["lon"],
                "area_type": s.get("type", "Urban Mixed"),
            })
    print(f"Exported ground stations CSV: {csv_path}")


def export_sqlite_tables_csv():
    if not DB_PATH.exists():
        print(f"Warning: SQLite database {DB_PATH} not found.")
        return

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    tables = ["stations_history", "hyperlocal_predictions", "whatif_simulations", "green_routes"]
    for tbl in tables:
        try:
            cursor.execute(f"SELECT * FROM {tbl}")
            rows = cursor.fetchall()
            if not rows:
                continue

            csv_file = DATA_DIR / f"sqlite_{tbl}.csv"
            cols = [desc[0] for desc in cursor.description]
            with open(csv_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(cols)
                for r in rows:
                    writer.writerow(list(r))
            print(f"Exported SQLite table '{tbl}' to {csv_file} ({len(rows)} rows)")
        except Exception as e:
            print(f"Error exporting table {tbl}: {e}")
    conn.close()


if __name__ == "__main__":
    print("--- AeroSense Dataset Exporter ---")
    export_training_dataset_csv()
    export_stations_csv()
    export_sqlite_tables_csv()
    print("All dataset files successfully exported to data_store/!")
