from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix

def classification_xgb(ml_data):
    ml_data['Will_Buy_90_Days'] = (ml_data['Future_90_Day_Spend'] > 0).astype(int) #1 = "Will Buy" (Retained), 0 = "Won't Buy" (Churned)
    print("\nBaseline Split (0 = Churn, 1 = Retain):")
    print(ml_data['Will_Buy_90_Days'].value_counts(normalize=True).round(3))
    features = ['Recency', 'Frequency', 'Monetary', 'Tenure'] # Target Features to hide from the model
    
    X_train, X_test, y_train, y_test_clf = train_test_split(
        ml_data[features], 
        ml_data['Will_Buy_90_Days'], 
        test_size=0.2, 
        random_state=42,
        stratify=ml_data['Will_Buy_90_Days'] 
    ) #'stratify' to ensure the 80/20 split has the same ratio of churners in both sets

    print("\nTraining XGBoost Classifier...")
    print("Initializing...\n")
    xgb_clf = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=4, 
        random_state=42,
        eval_metric='logloss' # Standard metric for binary classification
    )
    xgb_clf.fit(X_train, y_train)
    
    predictions_clf = xgb_clf.predict(X_test)

    #Evaluating the Model
    print("\n====== CLASSIFICATION REPORT ======")
    print(classification_report(y_test_clf, predictions_clf, target_names=['Churned (0)', 'Retained (1)']))
    return y_test_clf, predictions_clf, xgb_clf
