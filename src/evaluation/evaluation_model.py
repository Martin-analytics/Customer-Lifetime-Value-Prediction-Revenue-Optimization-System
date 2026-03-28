from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import numpy as np
from skopt import BayesSearchCV
from xgboost import XGBRegressor as XGBR
#RMSE, 

def eval_data(y_test, predictions):
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    return mae, rmse, r2

def hyper_tune_evaluation(y_test, pred_tuning):
    mae_tuning = mean_absolute_error(y_test, pred_tuning)
    mse_tuning = mean_squared_error(y_test, pred_tuning)
    rmse_tuning = np.sqrt(mse_tuning)
    return mae_tuning, rmse_tuning