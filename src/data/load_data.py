#data loading in pandas

from kaggle.api.kaggle_api_extended import KaggleApi
import pandas as pd

dataset_name = "carrie1/ecommerce-data"

def load_dataset():
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset_name, path=".", unzip=True)
    df = pd.read_csv('data.csv', encoding='ISO-8859-1')  #European encoding to avoid crashing
    return df