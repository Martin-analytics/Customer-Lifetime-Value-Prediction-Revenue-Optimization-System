from skopt import BayesSearchCV
from sklearn.metrics import mean_squared_error
import numpy as np
from xgboost import XGBRegressor as XGBR

def model_tuning(X_train, y_train):
    search_spaces = {
        'n_estimators': (100, 1000, 10),
        'max_depth': (3, 10),
        'learnin_rate': (0.01, 0.3),
        'gamma': (0, 5),
        'main_child_weight': (1, 10, 2)
    }
    #initializing the model
    xgb_tuned = XGBR(random_state=42)
    #setting up BayesSearchCV
    bayees = BayesSearchCV(
        estimator=xgb_tuned,
        search_spaces=search_spaces,
        n_iter=30,
        scoring='neg_mean_squared_error',
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    #running the tuning
    bayes_search = bayees.fit(X_train, y_train)
    return bayes_search