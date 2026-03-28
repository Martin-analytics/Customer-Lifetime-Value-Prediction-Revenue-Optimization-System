import pandas as pd, datetime as dt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

#Adding feature
def feature_engr(df):
    df['Total_Price'] = df['Quantity'] * df['UnitPrice']
    print("\nTop 5 Largest Single Line Transactions:")
    print(df.sort_values(by='Total_Price', ascending=False)[['CustomerID', 'InvoiceNo', 'Quantity', 'Total_Price']].head(5))
    print(df['CustomerID'].unique())
    return df
#RFMT features - Recency, Frequency, Monetary and Tenure
def rfmt_data(df):
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    snapshot_date = df['InvoiceDate'].max() + dt.timedelta(days=1)#Set "Today" (1 day after the very last transaction in the whole dataset)
    rfmt = df.groupby('CustomerID').agg({
        'InvoiceDate': ['min', 'max'], # RECENCY & Tenure(first and last order): Days since last order
        'InvoiceNo': 'nunique',        # FREQUENCY: Total unique orders
        'Total_Price': 'sum'           # MONETARY: Total money spent
    })
    rfmt.columns = ['FirstOrderDate', 'LastOrderDate', 'Frequency', 'Monetary']
    rfmt['Recency'] = (snapshot_date - rfmt['LastOrderDate']).dt.days
    rfmt['Tenure'] = (snapshot_date - rfmt['FirstOrderDate']).dt.days
    rfmt = rfmt[['Recency', 'Frequency', 'Monetary', 'Tenure']]
    return rfmt

#Adding feature
def pur_rate(rfmt):
    #Monthly Purchase Rate (Frequency / (Tenure in months))
    #We add a tiny number (0.1) to Tenure just in cases someone bought on day 0 to prevent a divide by zero error
    rfmt['Monthly_Purchase_Rate'] = rfmt['Frequency'] / ((rfmt['Tenure'] + 0.1) / 30)
    print(rfmt[['Frequency', 'Tenure', 'Monthly_Purchase_Rate']].head())
    print(rfmt.head())
    return rfmt

#Multicollinearity check
def multi_col(rfmt_ml):
    corr_matrix = rfmt_ml.corr()
    return corr_matrix

#Standard Scaler
def standard_scaler(rfmt_ml):
    scaler = StandardScaler()
    rfmt_scaled = scaler.fit_transform(rfmt_ml)
    return rfmt_scaled, scaler

#KMeans
def vip_customers(rfmt):
    vip_threshold = rfmt['Monetary'].quantile(0.99) #To find the exact dollar amount that separates the 99% from the 1%
    print(f"To be in the Top 1%, a customer must spend more than: ${vip_threshold:,.2f}\n")
    vip_outliers = rfmt[rfmt['Monetary'] >= vip_threshold] #Filtering the dataframe to only show these massive outliers
    print("====== THE TOP 5 WHALE OUTLIERS ======\n")
    print(vip_outliers.sort_values(by='Monetary', ascending=False).head())
    return vip_outliers

#Final KMeans
def final_kmeans(rfmt_scaled, rfmt):
    final_kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
    final_labels = final_kmeans.fit_predict(rfmt_scaled)
    rfmt_final = rfmt.copy()
    rfmt_final['Customer_Persona'] = final_labels #Attaching the kmeans label to the initial data
    return rfmt_final

#Persona attachment
def persona_attachment(rfmt_final):
    persona_map = {
        0: "Low Value / At Risk",
        2: "Mid Value / Stable",
        1: "High Value / VIP"
    }
    rfmt_final['Persona_Label'] = rfmt_final['Customer_Persona'].map(persona_map)
    persona_summary = rfmt_final.groupby('Persona_Label').mean(numeric_only=True).round(2)
    persona_summary['Total_Customers'] = rfmt_final['Persona_Label'].value_counts()
    return persona_summary

#Feature engineering for ML
def feature_engineering(df):
    end_date = df['InvoiceDate'].max() #gets the most recent date from the dataset
    cutoff_date = end_date - dt.timedelta(days=90) #Splitting by 90 days
    #Splitting the raw data into Past (Features) and Future (Target)
    past_data = df[df['InvoiceDate'] < cutoff_date] #Every receipt recorded before the 90-day cut off
    future_data = df[df['InvoiceDate'] >= cutoff_date] # Every receipt recorded after the 90-day cut off, used to predict the future
    snapshot_past = past_data['InvoiceDate'].max() + dt.timedelta(days=1) #pretending today is the cut off, exactly one day after today

    X = past_data.groupby('CustomerID').agg({
        'InvoiceDate': ['min', 'max'],
        'InvoiceNo': 'nunique',
        'Total_Price': 'sum'
    }) #calculating behahviour before the cutoff date
    X.columns = ['FirstOrderDate', 'LastOrderDate', 'Frequency', 'Monetary']
    X['Recency'] = (snapshot_past - X['LastOrderDate']).dt.days
    X['Tenure'] = (snapshot_past - X['FirstOrderDate']).dt.days
    X = X[['Recency', 'Frequency', 'Monetary', 'Tenure']]
    X = X[X['Monetary'] > 0]
    print("Calculating future truth (y)...")
    y = future_data.groupby('CustomerID').agg({'Total_Price': 'sum'}) #suming every dollar spent after cut off: the truth that XGBoost must learn to predict
    y.columns = ['Future_90_Day_Spend']
    
    ml_data = X.merge(y, left_index=True, right_index=True, how='left') #Join past and future; how(left)-keeps past customers even though they didnt buy in future
    ml_data['Future_90_Day_Spend'] = ml_data['Future_90_Day_Spend'].fillna(0) #To know when a customer stopped buying

    ml_data['CLV_Segment'] = pd.cut(
        ml_data['Future_90_Day_Spend'],
        bins=[-1, 0, 200, float('inf')],
        labels=['Low Value', 'Medium Value', 'High Value']
    )#Segments customers by value
    return ml_data

    