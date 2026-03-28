from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from sklearn.metrics import mean_squared_error
import numpy as np
from xgboost import XGBRegressor as XGBR

#XGBoost training
def train_data(ml_data):
    features = ['Recency', 'Frequency', 'Monetary', 'Tenure']
    X_train, X_test, y_train, y_test = train_test_split(ml_data[features], ml_data['Future_90_Day_Spend'], test_size=0.2, random_state=42)
    xgb = XGBR(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=4, 
        random_state=42
    )
    xgb.fit(X_train, y_train)
    return X_train, X_test, y_train, y_test, xgb

def model_tuning(X_train, y_train):
    search_spaces = {
        'n_estimators': Integer(100, 1500),
        'max_depth': Integer(3, 10),
        'learning_rate': Real(0.05, 0.3, prior='log-uniform'),
        'gamma': Real(0, 5),
        'min_child_weight': Integer(1, 10)
    }
    #initializing the model
    xgb_tuned = XGBR(random_state=42)
    #setting up BayesSearchCV
    bayees = BayesSearchCV(
        estimator=xgb_tuned,
        search_spaces=search_spaces,
        n_iter=30, 
        scoring='neg_root_mean_squared_error', #neg_mean_absolute_error
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    #running the tuning
    bayes_search = bayees.fit(X_train, y_train)
    return bayes_search