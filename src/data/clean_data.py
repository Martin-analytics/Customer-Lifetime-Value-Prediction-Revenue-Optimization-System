#Data cleaning
import numpy as np, seaborn as sns
import matplotlib.pyplot as plt

#Visualizing the missing values
def viz_dataset(df):
    print(df.dtypes)
    total_missing = df.isnull().sum().sum()
    print(f"\nTotal number of missing values in the dataset is {total_missing} out of {len(df)} of original dataset")
    missing_val_col = df.isnull().sum()
    print(f"\nColumns with missing values are given below:")
    print(missing_val_col)
    return missing_val_col

#Dealing with missing values
def clean_missing(missing_val_col, df):
    df = df.dropna(subset=['CustomerID'])
    return df

#Dropping duplicates
def drop_dup(df):
    df['CustomerID'] = df['CustomerID'].astype(int)
    dup = df.duplicated()   
    print("Accurate datatypes assigned!\n")
    print("Checking for duplicates...\n")
    print("Duplicate rows found:\n")
    print(dup.sum())
    print(dup.sort_values(ascending=False))
    df = df.drop_duplicates()
    dupl = df.duplicated().sum()
    print(f"\nRemaining duplicates: {dupl}")
    return df

#handling outliers
def remove_outlier(rfmt):
    rfmt = rfmt[rfmt['Monetary'] > 0]
    return rfmt

#outliers
def outlier(rfmt):
    rfmt_ml = rfmt.copy()
    for col in ['Recency', 'Frequency', 'Monetary', 'Tenure']:
        rfmt_ml[col] = np.log1p(rfmt_ml[col])
    print("====== CUSTOMER RFMT TABLE CREATED ======")
    plt.figure(figsize=(16, 4))
    colors = ['blue', 'green', 'red', 'purple']

    for i, col in enumerate(['Recency', 'Frequency', 'Monetary', 'Tenure']):
        plt.subplot(1, 4, i+1)
        sns.kdeplot(rfmt_ml[col], fill=True, color=colors[i])
        plt.title(f'Log {col}')

    plt.tight_layout()
    plt.show()
    return rfmt_ml