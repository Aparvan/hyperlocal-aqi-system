# AeroSense AI: Hyperlocal Air Quality Prediction & Mapping System
### Using Multimodal Deep Learning, Geospatial Intelligence, and Explainable AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![Framework](https://img.shields.io/badge/V.E.T.S-Aligned-green.svg)](#vets-framework-alignment)
[![License](https://img.shields.io/badge/License-Academic-lightgrey.svg)]()

---

## 1. Executive Summary

Official Air Quality Index (AQI) monitoring stations are capital-intensive and sparse. In major metropolitan areas (such as Delhi-NCR), only a dozen official continuous monitoring stations exist to represent an area of over 1,500 km². However, ground-level air pollution exhibits extreme spatial and temporal heterogeneity due to localized vehicular corridors, industrial clusters, urban topography, and meteorological inversion trapping.

**AeroSense AI** is a multimodal GeoAI prototype that bridges the scale gap by downscaling coarse spatial features (AOD proxy, land-use, road density, elevation) and sparse station measurements into continuous ~2 km (`24×24` grid) ground-level pollution estimates across Delhi-NCR.

The platform features:
- **Multimodal Deep Learning + PINN Loss**: Fuses a 2D Spatial CNN, Bi-LSTM with temporal attention, and Tabular MLP via Cross-Modal Multi-Head Attention, regularized by a 2D Advection-Diffusion Physics-Informed Neural Network (`PINN`) loss over predicted `5×5` dispersion patches.
- **Spatio-Temporal Graph Attention Module (`ST-GAT`)**: Implemented and verified in `models/st_gat.py` (unit-tested experimental module; not yet wired into `train_eval.py`).
- **Rule-Based Tri-Agent Policy War Room**: Three deterministic diagnostic/simulation/policy Python classes (`DiagnosticAgent`, `SimulationAgent`, `PolicyOrchestratorAgent`) suggesting CAQM Graded Response Action Plan (GRAP I-IV) advisories.
- **Interactive What-If Scenario Sandbox**: Rule-based parameter sliders (traffic volume -50% to +50%, wind speed/direction, boundary layer height, industrial curbs) recalculating spatial fields in real time.
- **Cleanest Route / Green Path Optimizer**: Dijkstra pathfinding over a `20×20` spatial grid minimizing cumulative inhaled toxic particulate dose ($\mu g$) for pedestrians and cyclists.
- **24-Hour Diurnal Time-Lapse Dispersion Player**: Interactive hourly scrubbing showing diurnal inversion trapping and ventilation patterns.
- **Live Telemetry & Dataset Explorer**: Live Open-Meteo Delhi station feeds (`LIVE_OPEN_METEO_CPCB`) with atmospheric simulator fallback, embedded SQLite 3 database (`aerosense.db`), and a searchable 2,592-row CSV Dataset Explorer.

---

## 2. V.E.T.S Framework Alignment

| V.E.T.S Pillar | Project Implementation Details |
| :--- | :--- |
| **V — Viability** | Designed around public monitoring registries (CPCB/OpenAQ coordinates), live Open-Meteo weather/air-quality APIs, and Sentinel-5P AOD proxies. Built with Python 3, PyTorch, NumPy, SQLite 3, and Flask. Includes an offline physical atmospheric simulator to guarantee 100% test reproducibility and zero paid API lock-in. |
| **E — Engineering Depth** | Solves the complex spatial-temporal downscaling problem using a **Multimodal Deep Learning Architecture**: 2D-CNN for spatial raster context, Bi-LSTM with temporal attention for 24-hour meteorological sequences, and dense tabular projections, fused via **Cross-Modal Multi-Head Attention**. Evaluated against IDW and tree baseline models. |
| **T — Trend Alignment (2026 Edge Booster)** | Implements **GeoAI**, **Explainable AI (XAI)** using autograd feature attribution to explain *why* pollution spikes occur (e.g. boundary layer inversion vs. traffic surge), and an **Agentic Environmental Advisor** capable of multi-step diagnostic reasoning and what-if simulation. |
| **S — Social & Industrial Impact** | Empowers citizens with hyperlocal neighborhood-level exposure awareness (e.g., whether it is safe for asthmatics to jog in a specific block) and provides municipal authorities with automated hotspot cluster detection and Graded Response Action Plan (GRAP) interventions. |

---

## 3. Implementation Roadmap (16-Week Semester Plan)

```mermaid
gantt
    title Semester Implementation Roadmap (16 Weeks)
    dateFormat  YYYY-MM-DD
    section Phase 1: Arch & Data
    Problem Identification & Lit Review   :done,    p1_1, 2026-01-01, 2026-01-14
    Data Ingestion & Physical Simulator   :done,    p1_2, 2026-01-15, 2026-01-28
    section Phase 2: Core Models
    Baseline Spatial Models (IDW, Regr)  :done,    p2_1, 2026-01-29, 2026-02-11
    Spatial CNN & Temporal Bi-LSTM        :done,    p2_2, 2026-02-12, 2026-02-25
    Multimodal Cross-Attention Network   :done,    p2_3, 2026-02-26, 2026-03-05
    section Phase 3: Services & UI
    Hyperlocal Grid Downscaling Engine   :done,    p3_1, 2026-03-06, 2026-03-19
    Hotspot Detection & XAI Engine       :done,    p3_2, 2026-03-20, 2026-04-02
    REST API & Interactive Leaflet UI     :done,    p3_3, 2026-04-03, 2026-04-16
    section Phase 4: Optimization
    Agentic Environmental Advisor (Edge) :done,    p4_1, 2026-04-17, 2026-04-30
    Testing, Validation & Final Report   :done,    p4_2, 2026-05-01, 2026-05-14
```

---

## 4. System Architecture

```
                                  DATA INGESTION
               ┌───────────────────────┼───────────────────────┐
               ▼                       ▼                       ▼
      [Ground Stations]       [Satellite Rasters]      [Weather Series]
       OpenAQ / CPCB            Sentinel-5P AOD          Open-Meteo
               │                       │                       │
               └───────────────────────┼───────────────────────┘
                                       ▼
                       [Spatial-Temporal Synchronizer]
                                       │
            ┌──────────────────────────┼──────────────────────────┐
            ▼                          ▼                          ▼
     [Spatial Patch]            [Temporal Seq]             [Tabular Geo]
     (4, 5, 5) Tensor          (24, 8) Tensor             (12,) Vector
            │                          │                          │
            ▼                          ▼                          ▼
      [Spatial 2D-CNN]        [Temporal Bi-LSTM]         [Dense Tabular]
     Embedding: ℝ^32            Embedding: ℝ^32          Embedding: ℝ^32
            │                          │                          │
            └──────────────────────────┼──────────────────────────┘
                                       ▼
                     [Cross-Modal Multi-Head Attention]
                                       │
                                       ▼
                              [Fusion MLP Head]
                                       │
            ┌──────────────────────────┼──────────────────────────┐
            ▼                          ▼                          ▼
      [PM2.5 / PM10 / NO2]     [Explainable AI]       [Hyperlocal Grid]
      Concentrations & AQI       Feature Drivers       Downscaled Maps
            │                          │                      │
            └──────────────────────────┼──────────────────────┘
                                       ▼
                     [Agentic Environmental Advisor]
                     [Interactive Leaflet Dashboard]
```

---

## 5. Mathematical Formulation

### 1. Spatial Downscaling & Baseline IDW Interpolation
Traditional Inverse Distance Weighting estimates concentration $\hat{C}(x)$ at point $x$:
$$\hat{C}_{\text{IDW}}(x) = \frac{\sum_{i=1}^N d(x, x_i)^{-p} C_i}{\sum_{i=1}^N d(x, x_i)^{-p}}$$
Where $d(x, x_i)$ is the Euclidean distance and $p=2.0$.

### 2. Multimodal Cross-Attention Fusion
Given spatial representation $h_{\text{spat}} \in \mathbb{R}^d$, temporal representation $h_{\text{temp}} \in \mathbb{R}^d$, and tabular representation $h_{\text{tab}} \in \mathbb{R}^d$, we form token matrix $H = [h_{\text{spat}}, h_{\text{temp}}, h_{\text{tab}}]^\top \in \mathbb{R}^{3 \times d}$.

The cross-modal attention is computed as:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
where $Q = H W_Q, K = H W_K, V = H W_V$. The contextualized tokens are concatenated and projected through a multi-layer perceptron to predict multi-target concentrations.

### 3. Gradient-Based Explainable AI (XAI)
For any predicted output $\hat{y}$, feature attribution $A_i$ for input feature $x_i$ is computed via gradient-input sensitivity:
$$A_i = \left| \frac{\partial \hat{y}}{\partial x_i} \cdot x_i \right|$$
Attributions are grouped into physical factors: Boundary Layer Trapping, Vehicular Traffic, Industrial Emissions, Wind Ventilation, Satellite Optical Column, and Hygroscopic Humidity.

---

## 6. Project Directory Layout

```
hyperlocal-aqi-system/
├── config.py                      # Geographic bbox, 12 CPCB station coords, AQI breakpoints, paths
├── inspect_dataset.py             # CLI dataset audit & spatial holdout split verifier
├── requirements.txt               # Python & Render cloud dependencies
├── render.yaml                    # Render Blueprint deployment config (CPU PyTorch + Gunicorn)
├── Procfile                       # Cloud WSGI process entrypoint
├── README.md                      # Project documentation
│
├── data/                          # Data Ingestion & Preprocessing
│   ├── generator.py               # Atmospheric physics simulator & 2,592-record dataset generator
│   ├── weather_fetcher.py         # Open-Meteo live weather & caching (with simulator fallback)
│   ├── station_fetcher.py         # Live Open-Meteo station feed, simulator fallback & pool lookup
│   ├── satellite_fetcher.py       # Spatial AOD & geo-raster patch extractor (4x5x5)
│   └── preprocessor.py            # Leak-free spatial-temporal alignment & PyTorch Dataset
│
├── data_store/                    # Persistent Datasets & Embedded SQLite Database
│   ├── aerosense.db               # SQLite 3 database (WAL mode, 4 indexed audit tables)
│   ├── delhi_aqi_training_dataset.csv  # Full 2,592 training/validation records in CSV
│   ├── delhi_ground_stations.csv  # 12 Delhi-NCR monitoring station coordinates & types
│   ├── training_dataset.json      # Raw JSON dataset (2,592 records)
│   └── sqlite_*.csv               # CSV exports of SQLite tables
│
├── models/                        # AI, Physics & Baseline Modules
│   ├── baselines.py               # Nearest Station, IDW, and Tabular MLP baselines
│   ├── spatial_cnn.py             # 2D Convolutional branch (4x5x5 -> 32-d)
│   ├── temporal_lstm.py           # Bi-LSTM with temporal attention pooling (24x8 -> 32-d)
│   ├── multimodal_fusion.py       # Cross-Modal Multi-Head Attention + dispersion head
│   ├── pinn_loss.py               # 2D Advection-Diffusion Physics-Informed loss
│   ├── st_gat.py                  # Spatio-Temporal Graph Attention (experimental, unit-tested)
│   ├── xai_engine.py              # Grad×Input feature attribution engine
│   └── train_eval.py              # Leak-free spatial holdout training & benchmark script
│
├── saved_models/                  # Trained Model Weights & Holdout Metrics
│   ├── multimodal_model.pt        # Trained PyTorch MultimodalFusionNetwork checkpoint
│   └── benchmarks.json            # Comparative metrics across all 4 models (802 holdout records)
│
├── services/                      # Analytics, Persistence & Decision Services
│   ├── db_manager.py              # Thread-safe SQLite 3 persistence & audit manager
│   ├── grid_engine.py             # 24x24 grid batch inference & point prediction
│   ├── hotspot_detector.py        # 8-connected BFS hotspot spatial clustering
│   ├── scenario_simulator.py      # Rule-based What-If intervention simulator
│   ├── route_optimizer.py         # 20x20 grid Dijkstra inhaled-dose route optimizer
│   ├── advisor_agent.py           # Rule-based environmental Q&A advisor
│   └── multi_agent_war_room.py    # Deterministic 3-agent GRAP I-IV advisory council
│
├── api/                           # Backend Application
│   └── app.py                     # Flask REST API endpoints & static dashboard server
│
├── static/                        # Frontend UI (7-Tab Dashboard)
│   ├── index.html                 # Interactive Leaflet & Dataset Explorer dashboard
│   ├── styles.css                 # Modern dark glassmorphism styling
│   └── app.js                     # Map, XAI charts, What-If, Route, War Room, Dataset Explorer
│
├── tools/                         # Utility Scripts
│   └── export_csv_datasets.py     # Exports JSON & SQLite tables into CSVs inside data_store/
│
└── tests/                         # Automated Test Suite (37 Tests Passing)
    ├── test_data_pipeline.py      # Simulation & tensor alignment tests
    ├── test_models.py             # Model forward pass, PINN, ST-GAT & XAI tests
    ├── test_services.py           # Grid engine, hotspot detector & advisor tests
    ├── test_advanced.py           # Scenario simulator, route optimizer & war room tests
    ├── test_database.py           # SQLite persistence & audit logging tests
    └── test_api.py                # REST API & DB endpoint integration tests
```

---

## 7. Setup & Execution Instructions

### Prerequisites
- Python 3.10+
- PyTorch 2.0+

### Installation
```bash
cd hyperlocal-aqi-system
pip install -r requirements.txt
```

### Running Unit Tests
```bash
python -m unittest discover tests
```

### Training Models & Generating Benchmark Evaluation
```bash
python models/train_eval.py
```

### Live Cloud Deployment (Render)
- **Live Web Application:** **[https://aerosense-aqi-fpoz.onrender.com](https://aerosense-aqi-fpoz.onrender.com)**

### Launching the Interactive Web Dashboard Locally
```bash
python api/app.py
```
Open your browser and navigate to: **`http://localhost:5000`**

---

## 8. REST API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/status` | System configuration, bounding box, active device |
| `GET` | `/api/stations` | List of ground monitoring stations with live readings |
| `GET` | `/api/grid` | Dense continuous downscaling grid (`?pollutant=pm25\|aqi`) |
| `POST` | `/api/predict/point` | Predict AQI at any arbitrary unmonitored coordinate `{"lat", "lon"}` |
| `GET` | `/api/hotspots` | Active detected pollution hotspots and emergency advisories |
| `POST` | `/api/explain` | Explainable AI (XAI) feature attribution breakdown for a coordinate |
| `POST` | `/api/advisor/query` | Agentic AI environmental advisor query |
| `GET` | `/api/benchmarks` | Model comparative evaluation metrics (RMSE, MAE, R², Pearson r) |
| `GET` | `/api/db/stats` | SQLite database health, table record counts, and storage footprint |
| `GET` | `/api/db/history/stations` | Query historical station telemetry records stored in SQLite |
| `GET` | `/api/db/history/simulations`| Audit log of What-If scenario simulations |
| `GET` | `/api/db/history/routes` | Historical green commute pathfinding optimization logs |
| `GET` | `/api/dataset/summary` | Dataset metadata, record counts, and summary statistics |
| `GET` | `/api/dataset/records` | Paginated dataset records with filtering and search |
| `GET` | `/api/dataset/download/<file>`| Download dataset CSV files directly |

---

## 9. Spatiotemporal Database & Dataset Architecture

AeroSense AI includes a thread-safe, embedded **SQLite 3** relational storage engine (`data_store/aerosense.db`) configured with **WAL (Write-Ahead Logging)** mode for zero-latency concurrent reads and writes, alongside full CSV dataset exports in `data_store/`:
- **`data_store/delhi_aqi_training_dataset.csv`**: Complete 2,592 records with all weather, spatial, and criteria pollutant labels.
- **`data_store/delhi_ground_stations.csv`**: 12 official Delhi-NCR monitoring stations with coordinates and types.
- **`stations_history`**: Real-time and historical CPCB ground station telemetry (indexed by `station_id` and `timestamp`).
- **`hyperlocal_predictions`**: Downscaled model prediction snapshots across spatial grid points.
- **`whatif_simulations`**: Audit trail of environmental policy scenarios and GRAP action plans.
- **`green_routes`**: Commuter dose-minimization route optimization queries.

### Inspecting Dataset in VS Code
Run the dataset inspection utility:
```bash
python inspect_dataset.py
```

---

## 10. Research & Development Team

- **Aparvan Sharma** — Machine Learning Engineer & GIS Specialist
- **Annish Sen** — Deep Learning Researcher & Full-Stack Developer
