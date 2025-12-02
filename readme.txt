# 🌐 Google Trends Analytics Suite  
**Advanced Trend Analysis • Forecasting • Interactive Dashboard • Full PyTrends Toolkit**

A complete Google Trends analytics project featuring:

- Multi-keyword trend comparison  
- Global & regional heatmaps  
- Trend decomposition (trend/seasonal/residual)  
- Anomaly detection  
- 30–365 day forecasting (Prophet/ARIMA fallback)  
- Related queries (Top + Rising)  
- Interactive Streamlit dashboard  
- Fully reproducible Jupyter/Colab notebook  
- Smart caching to avoid Google rate-limits  

This project is built for analysts, students, SEO specialists, marketers, and data scientists who want a **full Google Trends dashboard** with forecasting + AI-grade analysis.

---

## 🚀 Features

### 🔹 **1. Multi-Keyword Trend Comparison**
Compare search interest for multiple keywords simultaneously using interactive Plotly charts.

### 🔹 **2. Country-level Choropleth Heatmaps**
Visualize search popularity across regions with a robust mapping function that handles all PyTrends formats.

### 🔹 **3. Seasonal Decomposition**
Understand:
- Long-term trend  
- Seasonal patterns  
- Noise/residuals  

### 🔹 **4. Trend Forecasting**
Forecast future interest using:
- **Prophet** (if available)  
- **ARIMA fallback**  
- **Naive fallback**  

### 🔹 **5. Related Queries (Top + Rising)**
Automatically fetch subtopics and interest spikes related to your main keyword.

### 🔹 **6. Anomaly / Spike Detection**
Detect sudden jumps with configurable thresholds (week-over-week percent increase).

### 🔹 **7. Streamlit Dashboard**
Full graphical UI with:
- Sidebar controls  
- Interactive charts  
- Forecast charts  
- Region heatmaps  
- Exportable CSVs  

### 🔹 **8. Smart Caching**
All requests are cached in `pytrends_cache/` to:
- Reduce repeated API calls  
- Improve performance  
- Avoid rate-limiting  

---

## 📁 Project Structure


---

## ⚙️ Architecture Overview

```text
User Input (keywords, timeframe, geo)
            │
            ▼
    pytrends_utils.py
    ├── fetch_interest_over_time()
    ├── fetch_interest_by_region()
    ├── related_queries()
    ├── safe_decompose()
    ├── forecast_series()
            │
            ▼
    Data Processing & Caching
            │
   ┌────────┴───────────┐
   │                    │
Notebook (EDA)       Streamlit Dashboard
   │                    │
Interactive Charts     Interactive UI
Maps / Forecasts       Downloadable CSVs
Anomaly detection      Auto insights


🛠 Installation Guide
1. Clone Repository
git clone https://github.com/<your-username>/<repo-name>
cd <repo-name>

2. Create Virtual Environment
python -m venv venv
# activate:
venv\Scripts\activate       # Windows
source venv/bin/activate    # macOS/Linux

3. Install Dependencies
pip install -r requirements.txt


Note: Prophet installation may require
conda install -c conda-forge prophet
On Windows, ARIMA fallback will work automatically.

▶️ Usage
💻 1. Run Notebook (Exploratory Analysis)
jupyter notebook


Open Google-Trends-Explorer.ipynb and run cells in order.

🌐 2. Run Streamlit App
streamlit run streamlit_app.py


Then open:

http://localhost:8501


You will see:

Multi-keyword comparison chart

Country heatmap

Seasonal decomposition

Forecasting

Related queries

Download buttons