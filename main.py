import seaborn as sns, matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import joblib
from src.data.load_data import load_dataset 
from src.data.clean_data import viz_dataset, clean_missing, drop_dup, remove_outlier, outlier
from src.features.feature import feature_engr, rfmt_data, pur_rate, multi_col, standard_scaler, vip_customers, final_kmeans, persona_attachment, feature_engineering
from src.models.train import train_data, model_tuning
#from src.models.hypertuning import model_tuning
from src.models.predict import pred_data, hyper_tune_prediction
from src.evaluation.evaluation_model import eval_data, hyper_tune_evaluation
from src.evaluation.importance import feature_importance
from src.evaluation.classification_pivot import classification_xgb


#How to use in Production:
def predict_customer_value(data):
    tuned_xgb = joblib.load('clv_regressor_tuned.pkl')
    churn_model = joblib.load('churn_classifier.pkl')
    future_spend = tuned_xgb.predict(data)
    churn_probability = churn_model.predict_proba(data)[:, 0] 
    return future_spend, churn_probability

if __name__ == '__main__':

    print("\n===== CUSTOMER LIFETIME VALUE PREDICTION ENGINE =====\n")
    print("Initializing dataset extraction from KaggleAPI...\n")
    print("Extrating dataset from KaggleAPI...\n")


    #Loading the dataset
    dataset_name = "carrie1/ecommerce-data"
    print(f"Fetching {dataset_name}...\n")
    df = load_dataset()
    print("Data successfully extracted!\n")

    #Identifying missing values
    missing_val_col = viz_dataset(df)

    #Dealing with missing values
    print("Because this analysis will rely solely on customers purchasing data, we will drop all rows without a customerID\n")
    print("Dealing with missing values...\n")
    print("Dropping rows of missing CustomerIDs")
    df = clean_missing(missing_val_col, df)
    print(f"Dataset size after dropping missing CustomerIDs: {len(df)} rows")
    print("\nRemaining missing values:")
    print(df.isnull().sum())

    #Dropping duplicates
    print("Convertin datatypes...\n")
    df = drop_dup(df)

    #Adding 'Total Price' feature
    print("Engineering the 'Total Price' feature...")
    df = feature_engr(df)

    #RFMT
    print("\n====== RFMT ======\n")
    print("Converting date to 'InvoiceDate' with datetime stamp...\n")
    rfmt_df = rfmt_data(df)

    #Handling outliers
    rfmt_df = remove_outlier(rfmt_df)
    print(f"Cleaned RFMT size: {len(rfmt_df)} customers\n")
    rfmt_ml = outlier(rfmt_df) #Logged data
    print(rfmt_ml.describe().round(2))

    #Adding purchace rate
    rfmt_rate = pur_rate(rfmt_df)

    #Multicollinearity check on the log_transformed data
    print("Checking for Multicollinearity (Redundant Features)...\n")
    corr_matrix = multi_col(rfmt_ml)

    #Visualizing the Corelation
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
    plt.title('RFMT Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.show()

    #Scaling:
    rfmt_scaled, scaler = standard_scaler(rfmt_ml)
    print("Standardizing the data to ensure equal feature weighting...")

    #KMeans
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(rfmt_scaled)
        wcss.append(kmeans.inertia_)
    cluster_options = [3, 4, 5, 6]
    silhouette_scores = []

    for k in cluster_options:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(rfmt_scaled)
        score = silhouette_score(rfmt_scaled, cluster_labels)
        silhouette_scores.append(score)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(range(1, 11), wcss, marker='o', linestyle='-', color='blue')
    axes[0].set_title('Elbow Method: Where is the bend?', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Number of Clusters (K)')
    axes[0].set_ylabel('Inertia (WCSS)')
    axes[0].grid(True, linestyle='--', alpha=0.6)

    axes[1].bar(cluster_options, silhouette_scores, color='teal')
    axes[1].set_title('Silhouette Score: Which is highest?', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Number of Clusters (K)')
    axes[1].set_ylabel('Score')

    for i, v in enumerate(silhouette_scores):
        axes[1].text(cluster_options[i], v + 0.005, f"{v:.3f}", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.show()

    print("Looking for the VIP Outliers (Top 1% of Spenders)...\n")
    vip_outliers = vip_customers(rfmt_rate)

    #Final KMeans
    print("Executing final K-Means clustering with k=3...")
    rfmt_final = final_kmeans(rfmt_scaled, rfmt_df)

    #Persona mapping
    print("\nMapping customer persona...\n")
    persona_summary = persona_attachment(rfmt_final)
    # Just add this right before you print the summary table:
    persona_summary = persona_summary.drop('Customer_Persona', axis=0, errors='ignore')
    print("\n====== THE 3 E-COMMERCE PERSONAS ======\n")
    print(persona_summary.T)

    ## ===== CLUSTER VISUALIZATION =====
    print("\n===== CLUSTER VISUALIZATION =====\n")
    plt.figure(figsize=(8,6))
    sns.scatterplot(
        x=rfmt_ml['Frequency'],
        y=rfmt_ml['Monetary'],
        hue=rfmt_final['Customer_Persona'],
        palette='Set1'
    )
    plt.title('Customer Segments (Frequency vs Monetary)')
    plt.xlabel('Frequency')
    plt.ylabel('Monetary')
    plt.show()

    #
    print("Initiating Time Splitting for Predictive CLV...")

    #Feature engineering for ML
    ml_data = feature_engineering(df)
    print("Calculating past behavior (X)...")
    print(f"Dataset ready for XGBoost: {len(ml_data)} customers mapped.\n")

    #Scaling the ml_data
    #ml_data_scaled, scaled = standard_scaler(ml_data)

    # --- XGBOOST MODELING ---
    print("Training XGBoost Regressor...")
    X_train, X_test, y_train, y_test, xgb = train_data(ml_data)

    predictions = pred_data(X_test, xgb)

    mae, rmse, r2 = eval_data(y_test, predictions)
    print("====== PREDICTION RESULTS ======")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"R-Squared (R2 Score): {r2:.2f}")
    print(f"RMSE: ${rmse:.2f}")

    #Feature Importance
    print("Extracting XGBoost Feature Importances...")
    importance_df = feature_importance(xgb)
    plt.figure(figsize=(10, 5))
    sns.barplot(x='Importance', y='Feature', data=importance_df, palette='magma', hue='Feature', legend=False)#hue='Feature' and legend=False to comply with the new Seaborn update
    #sns.barplot(x='Importance', y='Feature', data=importance_df, palette='magma')
    plt.title('What drives future spending? (XGBoost Feature Importance)', fontsize=14, fontweight='bold')
    plt.xlabel('Relative Importance Score')
    plt.ylabel('RFMT Feature')
    plt.tight_layout()
    plt.show()

    y_test_clf, predictions_clf, xgb_clf = classification_xgb(ml_data)

    #Confusion Matrix
    cm = confusion_matrix(y_test_clf, predictions_clf)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Predicted Churn', 'Predicted Retain'],
        yticklabels=['Actual Churn', 'Actual Retain']
    )
    plt.title('Churn Prediction Confusion Matrix', fontweight='bold')
    plt.show()

    #Improving the model
    print("\nThe model achieved moderate performance with ~64% accuracy. However, recall is ~63%, implying that our model missed a significant number of churners. This poses cost on the business, therefore improving recall would be priotized even at the expense of precision.\n")
    print("Improving the model...\n")
    print("=== HYPERPARAMETER TUNING ===\n")

    bayes_search = model_tuning(X_train, y_train)
    print(f"Best_params {bayes_search.best_params_}\n")

    #Tuning prediction
    pred_tuning = hyper_tune_prediction(X_test, bayes_search)

    #Evaluation of model improvement
    mae_tuning, rmse_tuning = hyper_tune_evaluation(y_test, pred_tuning)
    print("====== HYPERPARAMETER TUNING RESULTS ======")
    print("The traceback you may encounter is as a result of tinker and other softwares running simultaneously. Do well to ignore it since it does not affect the program!")
    print(pred_tuning)
    print(f"Mean Absolute Error (MAE): ${mae_tuning:.2f}")
    print(f"RMSE: ${rmse_tuning:.2f}")

    #Visualizing the tuning result
    threshold = 75
    y_truth_vis = pd.cut(y_test, bins=[-float('inf'), 0, threshold, float('inf')], labels=['Zero', 'Low', 'High'])
    y_pred_vis = pd.cut(pred_tuning, bins=[-float('inf'), 0, threshold, float('inf')], labels=['Zero', 'Low', 'High'])
    y_truth_vis = y_truth_vis.astype(str)
    y_pred_vis = y_pred_vis.astype(str)
    print("====== REGRESSOR SEGMENTATION REPORT ======")
    print(classification_report(y_truth_vis, y_pred_vis))

    print("INSIGHT: The model got slightly more accurate at predicting the regular, everyday buyers, but it completely underestimated the 'Whales'.")
    print("TRAP-ESCAPE: It was observed that the model was ignoring the 'Whales', so I changed the Bayesian Optimizer's scoring metric to neg_root_mean_squared_error (RMSE)")
    # --- CONFUSION MATRIX FOR TUNED REGRESSOR SEGMENTS ---
    print("Generating Confusion Matrix for the Tuned Regressor...")

    # 1. Calculate the matrix (Make sure to specify the labels so it formats correctly!)
    cm_tuned = confusion_matrix(y_truth_vis, y_pred_vis, labels=['Zero', 'Low', 'High'])
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_tuned,
        annot=True,
        fmt='d', # 'd' ensures it prints whole numbers, not scientific notation
        cmap='Purples',
        xticklabels=['Pred Zero (Churn)', 'Pred Low', 'Pred High'],
        yticklabels=['Actual Zero (Churn)', 'Actual Low', 'Actual High']
    )
    plt.title('Tuned Model: Predicted vs. Actual Customer Segments', fontweight='bold', fontsize=14)
    plt.xlabel('What the Model Guessed')
    plt.ylabel('What the Customer Actually Did')
    plt.show()

    print("""
    ===== BUSINESS ACTION =====

    1. High Value Customers:
       - Offer loyalty rewards
       - Priority support

    2. Medium Value Customers:
       - Upsell products
       - Increase engagement

    3. Low Value / At Risk:
       - Retarget with discounts
       - Email campaigns

    4. Churn Risk Customers:
       - Immediate intervention
       - Personalized offers
    """)

    #Rerunable script
    joblib.dump(xgb, 'clv_regressor.pkl')
    joblib.dump(bayes_search.best_estimator_, 'clv_regressor_tuned.pkl')
    joblib.dump(xgb_clf, 'churn_classifier.pkl')
    joblib.dump(scaler, 'rfm_scaler.pkl')

    plt.close('all')