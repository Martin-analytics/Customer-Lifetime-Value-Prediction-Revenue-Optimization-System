from xgboost import XGBRegressor
import pandas as pd

def feature_importance(xgb):
    features = ['Recency', 'Frequency', 'Monetary', 'Tenure']
    importances = xgb.feature_importances_
    # 2. Package them into a clean DataFrame
    importance_df = pd.DataFrame({
        'Feature': features, 
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    # 3. Print the raw numbers
    print("\n====== FEATURE IMPORTANCE SCORES ======")
    print(importance_df.to_string(index=False))
    return importance_df

    