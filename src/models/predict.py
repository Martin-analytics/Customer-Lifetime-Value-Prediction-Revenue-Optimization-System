import numpy as np
from skopt import BayesSearchCV
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor as XGBR
#ML Prediction

def pred_data(X_test, xgb):
    predictions = xgb.predict(X_test)
    predictions = np.clip(predictions, 0, None)
    return predictions

def hyper_tune_prediction(X_test, bayes_search):
    best_model = bayes_search.best_estimator_
    pred_tuning = best_model.predict(X_test)
    return pred_tuning