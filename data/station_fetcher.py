"""
Ground Station Data Fetcher.
Retrieves real-time air quality monitoring data from Open-Meteo Air Quality API (CPCB-aligned criteria pollutants),
with seamless fallback to high-fidelity atmospheric physical simulation for offline mode.
"""

import requests
import datetime
import json
from pathlib import Path

from config import GROUND_STATIONS, CACHE_DIR, DEFAULT_REGION, AQI_CATEGORIES
from data.generator import AtmosphericSimulator, calculate_overall_aqi


class StationFetcher:
    def __init__(self, region: dict = None):
        self.region = region or DEFAULT_REGION
        self.cache_dir = CACHE_DIR / "stations"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.simulator = AtmosphericSimulator(self.region)

    def fetch_all_stations(self, mode: str = "auto") -> list[dict]:
        """
        Fetch real-time readings from all monitoring stations in the region.
        Mode options:
            - 'auto': Attempts live API call; falls back to simulator if offline
            - 'live': Forces live API call; falls back if unavailable
            - 'simulated': Forces atmospheric simulator mode
        """
        now = datetime.datetime.now()
        cache_key = "latest_stations_sim.json" if mode == "simulated" else "latest_stations_live.json"
        cache_file = self.cache_dir / cache_key
        
        # Check cache if under 10 minutes old
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                cached_time = datetime.datetime.fromisoformat(cached.get("timestamp", ""))
                if (now - cached_time).total_seconds() < 600:
                    return cached.get("stations", [])
            except Exception:
                pass

        # 1. Attempt Live Open-Meteo Air Quality API (unless simulated mode forced)
        if mode != "simulated":
            live_data = self._fetch_live_api_stations(now)
            if live_data:
                self._save_cache(cache_file, now, live_data)
                return live_data

        # 2. Fallback to physical simulation
        stations_data = self.simulator.generate_station_snapshot(now)
        for st in stations_data:
            st["source"] = "PHYSICS_SIMULATION"
            st["is_live"] = False
        
        self._save_cache(cache_file, now, stations_data)
        return stations_data

    def _fetch_live_api_stations(self, now: datetime.datetime) -> list[dict] | None:
        """Fetch live ambient criteria pollutants for all Delhi-NCR stations from Open-Meteo."""
        lats = ",".join(str(s["lat"]) for s in GROUND_STATIONS)
        lons = ",".join(str(s["lon"]) for s in GROUND_STATIONS)
        url = "https://air-quality-api.open-meteo.com/v1/air-quality"
        params = {
            "latitude": lats,
            "longitude": lons,
            "current": "pm10,pm2_5,nitrogen_dioxide,sulphur_dioxide,ozone,carbon_monoxide",
            "timezone": "auto",
        }

        try:
            resp = requests.get(url, params=params, timeout=5)
            if resp.status_code != 200:
                return None

            data = resp.json()
            items = data if isinstance(data, list) else [data]
            if len(items) != len(GROUND_STATIONS):
                return None

            weather = self.simulator.get_weather(now)
            results = []
            for st, obs in zip(GROUND_STATIONS, items):
                curr = obs.get("current", {})
                pm25 = float(curr.get("pm2_5") or 45.0)
                pm10 = float(curr.get("pm10") or 65.0)
                no2 = float(curr.get("nitrogen_dioxide") or 25.0)
                so2 = float(curr.get("sulphur_dioxide") or 15.0)
                o3 = float(curr.get("ozone") or 35.0)
                co_ug = float(curr.get("carbon_monoxide") or 700.0)
                co_mg = round(co_ug / 1000.0, 2)

                pollutants = {
                    "pm25": round(pm25, 1),
                    "pm10": round(pm10, 1),
                    "no2": round(no2, 1),
                    "so2": round(so2, 1),
                    "co": co_mg,
                    "o3": round(o3, 1),
                }

                aqi, prominent = calculate_overall_aqi(pollutants)
                
                # Estimate realistic optical AOD correlated with PM2.5 (AOD ≈ 0.2 + PM2.5 / 150)
                est_aod = round(min(2.5, max(0.2, 0.2 + pm25 / 140.0)), 3)

                results.append({
                    "station_id": st["id"],
                    "station_name": st["name"],
                    "station_type": st.get("type", "Urban Mixed"),
                    "lat": st["lat"],
                    "lon": st["lon"],
                    "timestamp": now.isoformat(),
                    "pollutants": pollutants,
                    "aqi": int(round(aqi)),
                    "prominent": prominent,
                    "satellite_aod": est_aod,
                    "weather": weather,
                    "source": "LIVE_OPEN_METEO_CPCB",
                    "is_live": True,
                })
            return results
        except Exception as e:
            # Silently fallback to simulator
            return None

    def _save_cache(self, path: Path, now: datetime.datetime, stations_data: list[dict]):
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": now.isoformat(),
                    "stations": stations_data
                }, f)
        except Exception:
            pass

    def get_station_by_id(self, station_id: str) -> dict:
        """Find a specific station by its unique identifier."""
        stations = self.fetch_all_stations()
        for st in stations:
            if st["station_id"] == station_id:
                return st
        return None

    def find_nearest_station(self, lat: float, lon: float, station_pool: list[dict] = None) -> tuple[dict, float]:
        """Find the nearest ground station and distance in km from an optional constrained station pool."""
        import math
        stations = station_pool if station_pool is not None else self.fetch_all_stations()
        min_dist = float("inf")
        nearest = None
        for st in stations:
            # Haversine distance
            dlat = math.radians(st["lat"] - lat)
            dlon = math.radians(st["lon"] - lon)
            a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat)) * math.cos(math.radians(st["lat"])) * math.sin(dlon / 2)**2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
            dist_km = 6371.0 * c
            if dist_km < min_dist:
                min_dist = dist_km
                nearest = st
        return nearest, round(min_dist, 2)
