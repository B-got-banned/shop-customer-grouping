# 🛍️ Shop Customer Grouping (K-Means Clustering)

An unsupervised machine learning project that segments mall shoppers into distinct behavioral personas based on their **Annual Income** and **Spending Score**, complete with an interactive **Streamlit** dashboard for live customer classification.
### [🌐 Live Demo](https://shop-customer-grouping.streamlit.app/)

---

## 📁 Project Structure
- `data/` — Raw `Mall_Customers.csv` dataset and processed `customers_grouped.csv` with cluster assignments.
- `notebooks/` — Jupyter notebooks for Exploratory Data Analysis (`01_eda.ipynb`) and K-Means Modeling (`02_kmeans_model.ipynb`).
- `export/models/` — Serialized Scikit-Learn `Pipeline` (`kmeans_model.joblib`).
- `app/` — Interactive Python web frontend (`streamlit_app.py`).
- `docs/` — Customer persona analysis and marketing strategy (`insights_report.md`).

---

## 👥 Team Roles & Deliverables (Deadline: Sunday, Nov 29)

| Squad | Members | Assigned Files | Key Tasks |
| :--- | :--- | :--- | :--- |
| **1. Data & EDA** | *(Peace, Zeme)* | `notebooks/01_eda.ipynb` | Inspect dataset (`info`, `describe`, missing values), plot Age/Income/Spending distributions and Gender breakdown. |
| **2. Modeling & Validation** | *(Tanya, Tope)* | `notebooks/02_kmeans_model.ipynb`, `models/kmeans_model.joblib`, `data/customers_grouped.csv` | Document the K-Means pipeline, plot Silhouette & Elbow curves, test 3-feature (`Age` included) vs. 2-feature clustering, and finalize model artifacts. |
| **3. Business Insights** | *(Sunmola, Mark)* | `docs/insights_report.md` | Analyze `customers_grouped.csv` via `groupby` statistics, define the 5 customer personas, and write marketing recommendations. |
| **4. Python Frontend** | *(Bethel, Nifemi)* | `app/streamlit_app.py` | Build interactive dashboard displaying cluster visualizations, summary metrics, and a live new-customer predictor. |

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/B-got-banned/shop-customer-grouping.git
   cd shop-customer-grouping
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
3. **Launch the Streamlit frontend:**
   ```bash
   streamlit run app/streamlit_app.py

