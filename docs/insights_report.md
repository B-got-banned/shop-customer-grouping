# 📊 Mall Customer Segmentation — EDA & K-Means Modeling Insights

## 1. Executive Summary
An exploratory data analysis (EDA) and K-Means clustering pipeline was executed on the **Mall Customers dataset (200 records, 5 attributes)** to uncover distinct shopper personas and establish a validated segmentation model for downstream marketing and Streamlit deployment.

* **Data Integrity:** 100% complete dataset with zero missing values and zero duplicate records.
* **Optimal Model Selection:** A **2-feature K-Means model (`Annual Income` & `Spending Score`) with $k = 5$ clusters** provides the clearest structural separation, outperforming the 3-feature (`Age`-inclusive) baseline.
* **Actionable Business Outcome:** Five distinct, balanced customer segments emerge—ranging from high-income VIPs to budget-conscious impulsive buyers—enabling targeted promotional campaigns.[cite: 140, 141]

---

## 2. Exploratory Data Analysis (EDA) Key Findings

### 2.1 Dataset Overview & Summary Statistics
| Metric | Age (Years) | Annual Income (k$) | Spending Score (1–100) |
| :--- | :---: | :---: | :---: |
| **Count** | 200 | 200 | 200 |
| **Mean** | 38.85 | 60.56 | 50.20 |
| **Std. Dev.** | 13.97 | 26.26 | 25.82 |
| **Min** | 18.00 | 15.00 | 1.00 |
| **25% (Q1)** | 28.75 | 41.50 | 34.75 |
| **50% (Median)** | 36.00 | 61.50 | 50.00 |
| **75% (Q3)** | 49.00 | 78.00 | 73.00 |
| **Max** | 70.00 | 137.00 | 99.00 |

### 2.2 Demographic & Behavioral Patterns
* **Gender Distribution:** Female shoppers make up the majority at **56.0% (112 customers)** compared to **44.0% Male (88 customers)**.
* **Gender Parity in Spending & Income:** Both groups display nearly identical behavioral averages—Females average **38.10 years**, **$59.25k** income, and a **51.53** spending score, while Males average **39.81 years**, **$62.23k** income, and a **48.51** spending score. Gender is not a primary driver of spending differentiation.
* **Linear Independence (Correlation Matrix):**
  * `Annual Income` vs. `Spending Score`: **$r = 0.01$** (no linear correlation, confirming non-linear cluster groupings).
  * `Age` vs. `Annual Income`: **$r = -0.01$** (virtually zero linear relationship).
  * `Age` vs. `Spending Score`: **$r = -0.33$** (moderate negative correlation; younger customers tend to achieve higher spending scores, whereas older customers cluster in low-to-moderate spending tiers).
* **Visual Cluster Discovery:** Plotting `Annual Income` against `Spending Score` immediately reveals **5 natural, well-separated visual groupings** (four corner quadrants plus a dense central cluster).[cite: 140]

---

## 3. K-Means Modeling & Validation Insights

### 3.1 Feature Space Comparison (2D vs. 3D)
Features were standardized using `StandardScaler` prior to evaluating $k \in [2, 10]$ across two configurations:
1. **2-Feature Baseline (`Income`, `Spending_Score`):**
   * **Elbow Curve (Inertia):** Exhibits a sharp, unmistakable inflection point ("elbow") right at **$k = 5$**, after which marginal variance reduction flattens significantly.
   * **Silhouette Score:** Peaks decisively at **$k = 5$ ($\approx 0.555$)**, indicating strong intra-cluster cohesion and clear inter-cluster separation.
2. **3-Feature Setup (`Age`, `Income`, `Spending_Score`):**
   * **Elbow Curve & Silhouette Score:** Adding `Age` introduces variance across a third axis that dilutes the clean boundaries between income/spending tiers, resulting in a noticeably lower peak Silhouette Score ($\approx 0.417$ at $k = 6$) and a less pronounced inertia elbow.

> **Modeling Decision:** Retaining the **2-feature model (`Income`, `Spending_Score`) at $k = 5$** maximizes cluster quality and interpretability while keeping `Age` and `Gender` available as post-hoc descriptive profiling attributes.[cite: 141]

---

## 4. Customer Segment Profiles & Strategic Recommendations

Based on the 5 validated clusters in the `Income` vs. `Spending Score` plane, customers fall into the following actionable personas:

| Segment Persona | Income Profile | Spending Profile | Strategic Marketing Action |
| :--- | :---: | :---: | :--- |
| **1. VIP / Target Champions** | High | High | Prioritize retention via exclusive loyalty tiers, early product launches, and personalized concierge offers. |
| **2. Careful / Affluent Savers** | High | Low | Focus on value-driven messaging, quality guarantees, and targeted luxury/utility bundles to unlock untapped wallet share. |
| **3. Standard / Mainstream** | Medium | Medium | Maintain steady engagement with seasonal promotions, cross-selling, and point-based rewards. |
| **4. Careless / Impulsive Spenders** | Low | High | Capture high engagement through flash sales, BNPL (Buy Now, Pay Later) options, and trendy/affordable arrivals. |
| **5. Sensible / Budget-Conscious** | Low | Low | Target with discount coupons, clearance events, and essential everyday-value deals. |

---

## 5. Exported Artifacts Ready for Streamlit Integration
The modeling pipeline persists two production-ready assets for the interactive dashboard:
1. **Trained Model:** `./export/models/kmeans_model.joblib` (for real-time cluster prediction on new customer inputs).
2. **Labeled Dataset:** `./data/customers_grouped.csv` (200 customer records enriched with cluster assignments for interactive filtering and visualization).[cite: 141]