# E-Commerce Customer Lifetime Value & Churn Prediction

## Project Overview
This project is a full end-to-end data science pipeline focused on understanding customer behavior, segmenting users, and predicting future value. 

It combines **Unsupervised Learning (Customer Segmentation via K-Means)** with **Supervised Learning (Predictive Modeling via XGBoost)** to answer two key business questions:
1. *Who are our most valuable customers right now?*
2. *Who is statistically likely to abandon the brand in the next 90 days?*

The result is a fully deployable system that helps businesses move from reactive guesswork to proactive, data-driven marketing strategies.

---

## Data Cleaning & Feature Engineering
**Dataset:** UK Online Retail Dataset (540k+ E-commerce transactions).

**Key Preprocessing Steps:**
* Removed rows with missing `CustomerID` and eliminated system duplicate transactions.
* Filtered out invalid transactions (zero or negative spend / refunds).
* Engineered the **Total_Price** feature (`Quantity × UnitPrice`).

**The RFMT Framework:**
Customer behavior was transformed from 400,000+ raw receipt lines into four key behavioral metrics:
* **Recency:** Days since last purchase.
* **Frequency:** Number of unique transactions.
* **Monetary:** Total lifetime spend.
* **Tenure:** Customer lifespan (Days between first and last purchase).
* *Engineered Feature:* **Monthly Purchase Rate** to measure transaction velocity.

*Note: Applied Log Transformations to compress top 1% "Whale" outliers without dropping them, and standardized features using `StandardScaler` for distance-based clustering.*

---

## Phase 1: Customer Segmentation (K-Means)
Customers were grouped using clustering techniques to find natural marketing personas. Using the **Elbow Method** and **Silhouette Scoring**, the optimal number of clusters was mathematically determined to be **3**.

### The 3 Customer Personas
1. **High Value (VIP):** Frequent, high spenders with massive historical revenue.
2. **Mid Value (Stable):** The "Fresh Blood." Consistent but moderate customers with high monthly purchase rates but lower overall tenure.
3. **Low Value (At Risk):** The "Dormant" segment. Long tenure but massive recency gaps (averaging 175+ days since last purchase).

---

## Phase 2: Predictive Modeling (CLV & Churn)
Pivoted from descriptive clustering to predictive forecasting using **Time-Based Splitting** (Past 9 months as Features, Future 90 days as Target).

### Model A: Predicting Future Spend (Regression)
* **Model:** XGBoost Regressor 
* **Goal:** Predict future 90-day customer spending. 
* **Insight:** Feature Importance extraction revealed that historical *Monetary* value drove >60% of the model's predictive decision-making, followed closely by *Purchase Frequency*.

### Model B: Predicting Churn (Classification)
* **Model:** XGBoost Classifier
* **Target:** `1` (Will purchase again) vs. `0` (Will churn/spend $0).
* **Results:** The model successfully achieved a **63% Recall for Churners**, meaning it successfully identified almost two-thirds of all abandoning customers *before* they actually churned, using only their past behavior.

---

## Model Evaluation & Hyperparameter Tuning

To ensure our predictions drive actual business value, the models were evaluated on their ability to accurately segment customers and predict their 90-day future spend.

### 1. Churn Classification Performance
* The XGBoost Classifier achieved a baseline with a **63% Recall** for identifying actual churners.
* **Business Impact:** This model gives the marketing team the predictive power to identify and target over 60% of at-risk customers with automated win-back campaigns before they officially leave the platform.

### 2. CLV Regression & Bayesian Optimization
To predict the dollar amount of future spend, the continuous XGBoost Regressor underwent rigorous hyperparameter tuning using `BayesSearchCV` (via `skopt`), searching across 30 iterations to optimize the learning rate, tree depth, and pruning parameters.

* **Baseline Model:** MAE: `$630.54` | RMSE: `$3593.14`
* **Tuned Model:** MAE: `$621.31` | RMSE: `$2969.26`

### The "Whale" Insight & Architecture Pivot
### 💡 Key Insight: The "RMSE Trap" & Architecture Pivot

When we optimized the regressor for the average customer, it completely missed the VIPs. But when we forced the optimizer to target the VIPs using the RMSE metric, the model collapsed and predicted everyone was a VIP. 

This matrix is the empirical, mathematical proof that a single algorithm cannot predict $0 (churn) and $5,000 (VIPs) simultaneously. It formally justifies the necessity of deploying a **Two-Stage (Zero-Inflated) Architecture**, where a Classifier acts as a gatekeeper to catch the $0s before the Regressor ever sees the data.

**Future Recommendation:** Future iterations will utilize a **Two-Stage (Zero-Inflated) Architecture**, using the Classifier as a "gatekeeper" to filter out $0 spenders before passing the retained customers to the Regressor for highly accurate VIP dollar predictions.

---


## Business Action Plan
By segmenting the users and predicting their churn risk, the business can deploy automated, targeted strategies:

* **High Value Customers:** Deploy loyalty rewards, VIP treatment, and priority support. Do not offer deep discounts (protect profit margins).
* **Mid Value Customers:** Deploy upselling, cross-selling, and engagement campaigns to build habits.
* **Low Value / At Risk:** Deploy aggressive discounts and promotions via re-engagement emails.
* **Confirmed Churn Risk:** Immediate intervention with personalized, high-value "Win-Back" offers.

---

## Model Deployment
The pipeline natively exports serialized models for production environments:
* `clv_regressor.pkl` → Predict future spending amounts.
* `churn_classifier.pkl` → Predict 90-day retention probability.
* `rfm_scaler.pkl` → Scale raw data for clustering assignments.

### Example Prediction Function
```python
import joblib

# Load the trained models
xgb_reg = joblib.load('clv_regressor.pkl')
xgb_clf = joblib.load('churn_classifier.pkl')

def predict_customer_value(raw_rfmt_data):
    """
    Takes raw Recency, Frequency, Monetary, and Tenure data
    and returns predicted future spend and churn probability.
    """
    # XGBoost was trained on RAW features, so no scaling is needed here!
    future_spend = xgb_reg.predict(raw_rfmt_data)
    
    # Extract the percentage probability of churn (Class 0)
    churn_prob = xgb_clf.predict_proba(raw_rfmt_data)[:, 0] 
    
    return future_spend, churn_prob