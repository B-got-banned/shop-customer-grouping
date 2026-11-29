# 🛍️ Shop Customer Grouping (K-Means Clustering)

An unsupervised machine learning project that segments mall shoppers into **five behavioural customer groups** using their **Annual Income** and **Spending Score**. It includes two analysis notebooks, a saved model, and an interactive **Streamlit** dashboard for exploring the groups and classifying a new customer live.

### [🌐 Live Demo](https://shop-customer-grouping.streamlit.app/)

> Group project for **BU-CSC325 (Introduction to Machine Learning)**.

---

## 📌 Project Summary

| | |
| :--- | :--- |
| **Problem** | A shop wants to treat different customers differently, but has no labels saying which type each customer is. |
| **Type of ML** | Unsupervised learning (clustering). There is no target column to predict. |
| **Dataset** | [Mall Customers Segmentation (Kaggle)](https://www.kaggle.com/datasets/abdallahwagih/mall-customers-segmentation): 200 customers. |
| **Algorithm** | K-Means (`init="k-means++"`, `random_state=42`) |
| **Features used** | Annual Income (k$) and Spending Score (1-100), standardised with `StandardScaler` |
| **Number of groups** | **k = 5**, chosen with the elbow method and the silhouette score |
| **Result** | Silhouette score **0.5547** at k = 5 (the highest of k = 2 to 10) |

---

## 📊 Dataset

| Column | Description |
| :--- | :--- |
| `CustomerID` | Unique customer number (identifier only; **not** used as a feature) |
| `Genre` | Customer gender (Female / Male). Renamed to `Gender` in the notebooks. |
| `Age` | Age in years (18 to 70) |
| `Annual Income (k$)` | Annual income in thousand dollars (15 to 137) |
| `Spending Score (1-100)` | Score assigned by the mall: higher means more spending |

The data is complete: no missing values, no duplicate rows or IDs, and no invalid values. Income and spending score are essentially uncorrelated (r = 0.01), while age and spending score are moderately negatively correlated (r = -0.33).

---

## 🔬 Method

1. **Exploratory analysis** (`01_eda.ipynb`): check data quality, plot the distributions of age, income and spending score, the gender breakdown, and the income-vs-spending relationship.
2. **Feature selection and scaling** (`02_kmeans_model.ipynb`): K-Means uses distances, so features are standardised (mean 0, standard deviation 1).
3. **Choosing k**: K-Means was run for k = 2 to 10, and both the **inertia (elbow) curve** and the **silhouette score** were compared. Both support k = 5.
4. **Feature comparison**: a 2-feature model (Income + Spending Score) was compared with a 3-feature model (Age added).

| Features | Silhouette at k = 5 | Best silhouette |
| :--- | :--- | :--- |
| Income + Spending Score (**chosen**) | **0.5547** | 0.5547 (k = 5) |
| Age + Income + Spending Score | 0.4166 | 0.4274 (k = 6) |

   Adding age gave less well-separated groups, so age and gender are used only to **describe** the groups afterwards.

5. **Final model**: K-Means with k = 5 is fitted on the scaled income and spending score, and each cluster is named from the position of its centroid (high or low income and spending), so the names stay correct even if cluster numbers change.
6. **Export**: the model bundle and the grouped dataset are saved for the app and the insights report.

---

## 👥 The Five Customer Segments

| Segment | Customers | Avg. income (k$) | Avg. spending score | Mean age |
| :--- | :---: | :---: | :---: | :---: |
| **Standard / Core** | 81 | 55.3 | 49.5 | 42.7 |
| **High Value / VIP** | 39 | 86.5 | 82.1 | 32.7 |
| **High Income, Low Spend** | 35 | 88.2 | 17.1 | 41.1 |
| **Budget / Low Engagement** | 23 | 26.3 | 20.9 | 45.2 |
| **High Spend, Lower Income** | 22 | 25.7 | 79.4 | 25.3 |

Income and spending values are the cluster centroids (in original units). Mean age is a descriptive statistic and was not used to form the groups. The marketing strategy for each segment is in [`docs/insights_report.md`](docs/insights_report.md).

---

## 📁 Project Structure

```text
shop-customer-grouping/
├── app/
│   └── streamlit_app.py          # Interactive Streamlit dashboard
├── data/
│   ├── Mall_Customers.csv        # Raw dataset (never edited)
│   └── customers_grouped.csv     # Dataset with cluster and segment columns added
├── docs/
│   └── insights_report.md        # Customer personas and marketing recommendations
├── export/
│   └── models/
│       └── kmeans_model.joblib   # Saved model bundle (see below)
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   └── 02_kmeans_model.ipynb     # K-Means modelling, validation and export
├── README.md
└── requirements.txt
```

### What is inside `kmeans_model.joblib`?

The file is a **model bundle**: a Python dictionary saved with `joblib` (it is *not* a scikit-learn `Pipeline` object). It holds everything needed to classify a new customer:

| Key | Contents |
| :--- | :--- |
| `model` | The fitted `KMeans` model (k = 5) |
| `scaler` | The fitted `StandardScaler` (must be applied to new data before predicting) |
| `features` | The feature names in training order: `["Income", "Spending_Score"]` |
| `k` | Number of clusters (5) |
| `segment_names` | Mapping from cluster number to segment name |
| `centroids_original` | Cluster centres in original units (k$ and score) |

Example: classify one new customer.

```python
import joblib
import pandas as pd

bundle = joblib.load("export/models/kmeans_model.joblib")

customer = pd.DataFrame([[85.0, 82.0]], columns=bundle["features"])   # income 85k, spending score 82
scaled = bundle["scaler"].transform(customer)                         # scale first, then predict
cluster = int(bundle["model"].predict(scaled)[0])
print(bundle["segment_names"][cluster])                               # -> High Value / VIP
```

---

## 👥 Team Roles & Deliverables (Deadline: Sunday, 29 November)

| Squad | Members | Assigned files | Key tasks |
| :--- | :--- | :--- | :--- |
| **1. Data & EDA** | Peace, Zeme | `notebooks/01_eda.ipynb` | Inspect the dataset (`info`, `describe`, missing values); plot the age, income and spending distributions and the gender breakdown. |
| **2. Modeling & Validation** | Tanya, Tope | `notebooks/02_kmeans_model.ipynb`, `export/models/kmeans_model.joblib`, `data/customers_grouped.csv` | Document the K-Means pipeline; plot silhouette and elbow curves; compare 3-feature (Age included) and 2-feature clustering; finalise the model files. |
| **3. Business Insights** | Sunmola, Mark | `docs/insights_report.md` | Analyse `customers_grouped.csv` with `groupby` statistics; define the 5 customer personas; write marketing recommendations. |
| **4. Python Frontend** | Bethel, Nifemi | `app/streamlit_app.py` | Build the interactive dashboard: cluster visualisations, summary metrics, and a live new-customer predictor. |

---

## 🚀 How to Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/B-got-banned/shop-customer-grouping.git
cd shop-customer-grouping
```

**2. Install the dependencies** (Python 3.10 or newer recommended)

```bash
pip install -r requirements.txt
```

**3. Launch the Streamlit app** (run from the repository root)

```bash
streamlit run app/streamlit_app.py
```

### Re-running the notebooks

The notebooks use relative paths such as `../data/Mall_Customers.csv`, so **start Jupyter from inside the `notebooks/` folder**, and run them in order:

```bash
cd notebooks
jupyter notebook
```

1. `01_eda.ipynb`: explores the data (saves no files).
2. `02_kmeans_model.ipynb`: trains the model and **writes** `export/models/kmeans_model.joblib` and `data/customers_grouped.csv`.

The app reads those two generated files, so re-run notebook 02 if you change the model.

---

## ☁️ Deployment

The app is deployed on **Streamlit Community Cloud** from this repository (branch `main`, main file `app/streamlit_app.py`). Streamlit installs the packages listed in `requirements.txt`, and pushing new commits to GitHub redeploys the app. The model file (`export/models/kmeans_model.joblib`) and the data files must stay committed in the repository so the app can load them.

---

## ⚠️ Limitations

- Only **200 customers from a single mall**, so the segments may not generalise to other shops.
- The **spending score** is supplied with the dataset, and how it was calculated is not documented.
- K-Means assumes roughly round, similar-sized clusters and needs k chosen in advance.
- The data has no purchase history, products or dates (no RFM features).
- Segments describe **groups, not individuals**: a customer near a boundary could fit two groups.
- Marketing recommendations are hypotheses to test, not proven results.

### Possible improvements
- Add behavioural features such as Recency, Frequency and Monetary value (RFM).
- Compare Gaussian Mixture Models or DBSCAN.
- Re-train periodically to handle data drift, and pin exact package versions in `requirements.txt`.

---

## 📚 Tech Stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Plotly · joblib · Streamlit