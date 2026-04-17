# 🚁 Smart-Evac: AI-Driven Disaster Routing & Tactical Command Portal

**Smart-Evac** is a production-grade Data Science, Operations Research, and GIS pipeline designed to modernize urban disaster response. By integrating OpenStreetMap (OSM) topological data, Machine Learning, and Graph Theory, this project simulates a highly realistic, capacity-constrained evacuation scenario. 

---

## 🌟 Master Feature List
Below is a complete breakdown of every technical feature, algorithm, and UI component integrated into the Smart-Evac pipeline:

**Geospatial & Synthetic Data Features:**
* Live OpenStreetMap (OSM) drivable network integration.
* Real-world topographical elevation fetching via the Open-Elevation DEM API.
* Mathematically Constrained Synthetic Data generation.
* Poisson Distribution sampling for realistic family size generation.
* Continuous Exponential Risk Grading formula ($e^{-kx}$).

**AI & Machine Learning Features:**
* 80/20 Train-Test data splitting for model validation.
* Random Forest Classifier for non-linear vulnerability prediction.
* Multi-feature triage based on Distance, Elevation, Building Type, and a continuous Dependents Ratio (Elderly & Children counts)

**Graph Theory & Routing Features:**
* K-Means Spatial Clustering for mathematical shelter optimization (5 centroids).
* "Flooded Road" Simulator (randomly severs 5% of network edges).
* Prioritized routing queue (Households with the highest number of dependents are routed first).
* Dynamic Traffic Congestion using a modified Bureau of Public Roads (BPR) algorithm (5% edge weight penalty per evacuee).
* Atomic Family Constraints (families are never split across shelters).
* Automated "Islanded Node" detection for unreachable households.
* Automated CSV export (`airlift_targets.csv`) for stranded populations.

**Command Dashboard (UI/UX) Features:**
* Dark-mode, tactical web interface built with Streamlit and Folium.
* Live "What-If" Continuous Risk Slider for dynamic triage recalculation.
* Plotly-powered stacked bar charts for real-time shelter capacity analytics.
* Split Dispatch Queues (Ground Units vs. Aerial Rescue).
* Dropdown-driven turn-by-turn route inspection for individual families.

---

## ⚠️ The Problem: Why Static Evacuations Fail
Standard evacuation models often rely on "as-the-crow-flies" distances and static road networks. This leads to four critical real-world failures during crises like flash floods or hurricanes:
1. **The Parking Lot Effect:** Routing everyone to the single shortest highway causes immediate gridlock.
2. **Stranded Populations:** Static maps cannot account for roads that are actively flooding.
3. **Inefficient Shelter Placement:** Placing shelters arbitrarily leaves entire city sectors stranded.
4. **Separated Families:** Basic algorithms assign individuals to shelters. If a shelter has 2 beds left, a family of 4 gets split up, causing logistical nightmares.

---

## 📊 Data Philosophy: Why Use Synthetic Data?
True household-level micro-data is highly classified to protect civilian privacy. Furthermore, publicly available open-source data is often severely outdated. Using 2011 census data for a 2024 flood simulation would route families to roads that no longer exist.

**The Smart-Evac Approach:**
Rather than relying on outdated aggregates, this pipeline maps **Mathematically Constrained Synthetic Data** to *actual* OpenStreetMap street intersections. By blending real API topography with Poisson-distributed demographics, we create a statistically valid, hyper-realistic simulation environment that perfectly mimics modern urban density without violating privacy laws.

---

## ⚙️ Core Modules & Detailed Feature Breakdown

The pipeline is split into a logical sequence of Python modules that feed data into one another. Here is exactly how the features listed above operate under the hood:

### **Module 1: Geospatial Setup & Synthetic Generation**
* **OSM Integration:** Uses `osmnx` to download the live, drivable road network for the target region, ensuring all routing happens on actual streets.
* **K-Means Shelter Optimization:** Uses spatial clustering (`scikit-learn`) on the geographic coordinates of the city to calculate 5 mathematical centers of gravity (centroids). Shelters are placed at these optimized hubs to minimize the average travel distance for the entire population.
* **Synthetic Population Generation:** Selects exactly 200 household nodes across the map. To ensure demographic realism, it applies a **Poisson Distribution** to generate family sizes (averaging 3-4 members, preventing unrealistic extremes).
* **Real-World DEM Integration:** Hits the **Open-Elevation API** to pull actual topographical elevation data (meters above sea level) for every household's exact coordinates.
* **Continuous Exponential Risk Grading:** Replaces basic "binary" risk thresholds with an exponential decay function ($e^{-kx}$). Flood danger is calculated continuously, calculating mathematical Ground Truth risk scores where danger drops exponentially as distance and elevation increase.

### **Module 2: AI Risk Classification**
* **80/20 Train-Test Split:** Prepares the data from Module 1 for rigorous machine learning evaluation.
* **Random Forest AI Triage:** A machine learning model learns the complex, non-linear relationships between a household's physical features (Elevation, Distance to Hazard) and social features (Building Type, Exact Counts of Elderly and Children).
* **Risk Filtering:** Runs inference on the entire city to instantly classify risk levels, filtering out the "Safe" households and passing only the strict list of "High-Risk Evacuees" to the routing module.

### **Module 3: Dynamic Graph Theory Routing**
* **Flooded Road Simulator:** Before routing begins, the algorithm randomly destroys (deletes) 5% of the road network's edges. This simulates disaster conditions and forces the routing engine to find complex detours.
* **Dependents Prioritization:** Sorts the evacuation queue so that households with the highest combined count of elderly and young children are mathematically prioritized and routed to shelters first.
* **Atomic Family Constraints:** Uses `networkx.shortest_path` to evaluate shelter capacity against the *entire family size*. If a shelter has 3 beds left but the family has 4 members, the algorithm preserves the family unit and seamlessly reroutes them to the next best option.
* **Dynamic Traffic Congestion (BPR Simulation):** Implements dynamic edge penalties. Every time a family is routed down a street, that specific street's mathematical "weight" increases by 5% per family member. This accurately simulates traffic buildup, forcing subsequent evacuees to utilize side streets!
* **Airlift Target Identification:** Automatically detects "islanded" nodes—families completely cut off because all connecting roads were deleted by the flood simulator. It aborts ground routing for these families and saves their coordinates to a dedicated `airlift_targets.csv` file.

### **Module 4: Tactical Command Dashboard**
* **Streamlit & Folium Interface:** A dark-mode, tactical web portal built for emergency commanders to visualize the data dynamically.
* **Live "What-If" Risk Slider:** Commanders can manually adjust the continuous risk threshold via a UI slider. Lowering the threshold dynamically recalculates who qualifies as "High-Risk" and updates the map instantly.
* **Interactive Analytics:** Utilizes `plotly` to render live, stacked bar charts showing real-time shelter capacity, total beds, and current fill rates.
* **Split Dispatch Queues:** The dashboard parses the backend data to display two distinct priority lists: Ground Units (high-risk, reachable families) and Aerial Rescue (the islanded targets from the CSV).
* **Specific Route Inspection:** Features a sidebar dropdown menu that allows commanders to select a specific household ID. The map will isolate and highlight the exact turn-by-turn route generated by the congestion algorithm for that specific family.

---

## 🛠️ Tech Stack
* **Data Science & ML:** `pandas`, `numpy`, `scikit-learn`
* **Geospatial & Graph Theory:** `osmnx`, `networkx`, `geopandas`
* **Visualization & Frontend:** `streamlit`, `streamlit-folium`, `folium`, `plotly`
* **External APIs:** Open-Elevation API (Topography)

---

## 🚀 Installation & Execution Guide

**1. Clone the Repository & Setup Environment**
```bash
git clone https://github.com/Aditya-164/Smart-Evac.git
cd Smart-Evac
python -m venv evac_env
evac_env\Scripts\activate  # On Mac/Linux use: source evac_env/bin/activate
```

**2. Install Dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the Pipeline**
Because the pipeline relies on dynamic traffic states and API calls, the modules must be run sequentially to generate the daily routing data:
```bash
python module1_setup.py      # Fetches map, runs K-Means, calls Elevation API
python module2_ml.py         # Trains Random Forest & isolates evacuees
python module3_routing.py    # Simulates floods & calculates dynamic traffic routes
```

**4. Launch the Command Portal**
```bash
streamlit run module4_dashboard.py
```
*The dashboard will automatically open in your default web browser at `http://localhost:8501`.*

---

## 🔮 Future Scope
* **Multi-Modal Routing:** Adding a `Vehicle_Ownership` binary feature to restrict non-owners to walking-speed routes or bus pickup waypoints.
* **Chronological Flood Expansion:** Transitioning the random road-blockages into a time-series model where the flood boundary expands hourly, forcing the routing algorithm to adapt chronologically.