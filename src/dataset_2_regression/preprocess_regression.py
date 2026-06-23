import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

def handle_outliers_iqr(df, columns):
    df_out = df.copy()
    for col in columns:
        Q1 = df_out[col].quantile(0.25)
        Q3 = df_out[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_out[col] = np.clip(df_out[col], lower_bound, upper_bound)
    return df_out

def load_and_preprocess_data():
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / 'data' / 'raw' / 'midterm-regresi-dataset.csv'
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please place the file in data/raw/.")
    
    print("Loading Dataset 2 (Regression)...")
    # Read without headers to rename them properly
    df = pd.read_csv(data_path, header=0) # Assuming it has a header, let's just rename it. If no header, this might skip first row. But standard datasets usually have a header.
    
    print("Renaming columns...")
    new_columns = ['release_year'] + [f'feature_{i}' for i in range(1, len(df.columns))]
    df.columns = new_columns
    
    print("Handling missing values...")
    # Drop rows where target is missing
    df = df.dropna(subset=['release_year'])
    
    # Fill missing features with median
    feature_cols = df.columns.drop('release_year')
    for col in feature_cols:
        df[col] = df[col].fillna(df[col].median())
        
    print("Handling outliers...")
    df = handle_outliers_iqr(df, feature_cols)
    
    X = df.drop('release_year', axis=1)
    y = df['release_year']
    
    print("Splitting data into train/val/test...")
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_STATE)
    val_size = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size, random_state=RANDOM_STATE)
    
    print("Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

if __name__ == "__main__":
    load_and_preprocess_data()
