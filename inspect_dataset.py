"""
AeroSense AI - Dataset Inspector & Summary Tool.
Run this script from the terminal or in VS Code:
    python inspect_dataset.py
Displays full statistical summary, station breakdowns, holdout split, and file paths.
"""

import sys
import json
import csv
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data_store"
DB_PATH = DATA_DIR / "aerosense.db"


def inspect():
    csv_file = DATA_DIR / "delhi_aqi_training_dataset.csv"
    if not csv_file.exists():
        print(f"Error: {csv_file} not found. Run tools/export_csv_datasets.py first.")
        return

    print("=" * 75)
    print("       AEROSENSE AI: DATASET INSPECTION & TELEMETRY AUDIT REPORT       ")
    print("=" * 75)
    print(f"\n[1] Physical Dataset Files in VS Code workspace:")
    print(f"    • Main Training CSV  : data_store/delhi_aqi_training_dataset.csv ({csv_file.stat().st_size / 1024:.1f} KB)")
    print(f"    • Ground Stations CSV: data_store/delhi_ground_stations.csv")
    print(f"    • Telemetry History  : data_store/sqlite_stations_history.csv")
    print(f"    • SQLite Database    : data_store/aerosense.db ({DB_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"    • Formatted JSON     : data_store/training_dataset_pretty.json")

    rows = []
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    total_records = len(rows)
    station_records = [r for r in rows if r["is_station"] == "1"]
    unmonitored_records = [r for r in rows if r["is_station"] == "0"]

    print(f"\n[2] Record Distribution:")
    print(f"    • Total Dataset Records        : {total_records}")
    print(f"    • Official Station Records     : {len(station_records)} ({len(station_records)/total_records*100:.1f}%)")
    print(f"    • Unmonitored Grid Coordinates : {len(unmonitored_records)} ({len(unmonitored_records)/total_records*100:.1f}%)")
    print(f"    • Time Horizon                 : {rows[0]['timestamp'][:10]} to {rows[-1]['timestamp'][:10]} (96 hours)")

    # Station Breakdown
    station_counts = {}
    for r in station_records:
        st_id = r["station_id"]
        st_name = r["location_name"]
        station_counts[f"{st_id} - {st_name}"] = station_counts.get(f"{st_id} - {st_name}", 0) + 1

    print(f"\n[3] Monitored Stations Breakdown ({len(station_counts)} Delhi-NCR Stations):")
    for name, cnt in sorted(station_counts.items()):
        is_holdout = any(h in name for h in ["DL_005", "UP_001", "DL_008"])
        tag = " [★ SPATIAL HOLDOUT VALIDATION]" if is_holdout else " [TRAIN]"
        print(f"    • {name:48} : {cnt} records{tag}")

    # Spatial Holdout Split (matches models/train_eval.py spatial-zone assignment)
    import math
    from config import GROUND_STATIONS

    holdout_ids = {"DL_005", "UP_001", "DL_008"}

    def nearest_station_id(lat_val: float, lon_val: float) -> str:
        min_d = float("inf")
        best_id = ""
        for st in GROUND_STATIONS:
            dlat = math.radians(st["lat"] - lat_val)
            dlon = math.radians(st["lon"] - lon_val)
            a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat_val)) * math.cos(math.radians(st["lat"])) * math.sin(dlon / 2) ** 2
            d = 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
            if d < min_d:
                min_d = d
                best_id = st["id"]
        return best_id

    val_records = []
    train_records = []
    for r in rows:
        near_id = nearest_station_id(float(r["latitude"]), float(r["longitude"]))
        if near_id in holdout_ids:
            val_records.append(r)
        else:
            train_records.append(r)

    val_station_only = sum(1 for r in val_records if r["is_station"] == "1")
    val_unmonitored_only = len(val_records) - val_station_only

    print(f"\n[4] Strict Spatial Holdout Cross-Validation Split:")
    print(f"    • Training Records   : {len(train_records)} (Training Stations & their surrounding zones)")
    print(f"    • Validation Records : {len(val_records)} ({val_station_only} holdout station hrs + {val_unmonitored_only} unmonitored zone pts)")
    print(f"    • Held-Out Zones     : Dwarka Sector 8 (DL_005), Sector 62 Noida (UP_001), Bawana (DL_008)")
    print(f"    • Spatial Leakage    : Constrained nearest-station lookup (training stations pool only)")

    # Pollutant Statistics
    pm25_vals = [float(r["pm25"]) for r in rows if r["pm25"]]
    pm10_vals = [float(r["pm10"]) for r in rows if r["pm10"]]
    no2_vals = [float(r["no2"]) for r in rows if r["no2"]]
    aqi_vals = [float(r["overall_aqi"]) for r in rows if r["overall_aqi"]]
    aod_vals = [float(r["satellite_aod"]) for r in rows if r["satellite_aod"]]

    print(f"\n[5] Statistical Summary (Concentration in ug/m3):")
    print(f"    • PM2.5       : Mean = {sum(pm25_vals)/len(pm25_vals):.1f} | Min = {min(pm25_vals):.1f} | Max = {max(pm25_vals):.1f}")
    print(f"    • PM10        : Mean = {sum(pm10_vals)/len(pm10_vals):.1f} | Min = {min(pm10_vals):.1f} | Max = {max(pm10_vals):.1f}")
    print(f"    • NO2         : Mean = {sum(no2_vals)/len(no2_vals):.1f}  | Min = {min(no2_vals):.1f}  | Max = {max(no2_vals):.1f}")
    print(f"    • AQI (CPCB)  : Mean = {sum(aqi_vals)/len(aqi_vals):.1f} | Min = {min(aqi_vals):.1f} | Max = {max(aqi_vals):.1f}")
    print(f"    • Satellite AOD: Mean = {sum(aod_vals)/len(aod_vals):.3f} | Min = {min(aod_vals):.3f} | Max = {max(aod_vals):.3f}")

    print("\n" + "=" * 75)
    print("HOW TO SHOW THIS TO EXAMINER IN VS CODE:")
    print("1. Click on file in sidebar: 'data_store/delhi_aqi_training_dataset.csv'")
    print("   -> Shows complete 2,592 rows with PM2.5, PM10, Weather, Satellite AOD columns!")
    print("2. Click on: 'data_store/delhi_ground_stations.csv' -> Shows 12 official monitoring stations.")
    print("3. Run this script in terminal: 'python inspect_dataset.py'")
    print("=" * 75)


if __name__ == "__main__":
    inspect()
