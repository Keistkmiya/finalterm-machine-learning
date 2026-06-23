import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.utils.class_weight import compute_class_weight

RANDOM_STATE = 42
SAMPLE_SIZE = 100000

def load_and_preprocess_data():
    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / 'data' / 'raw' / 'train_transaction.csv'
    
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please place the file in data/raw/.")
    
    print("Loading Dataset 1 (Fraud)...")
    df = pd.read_csv(data_path)
    
    if 'isFraud' not in df.columns:
        raise ValueError("Target column 'isFraud' not found in dataset!")
    
    if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
        print(f"Sampling {SAMPLE_SIZE} rows to reduce computation...")
        _, df = train_test_split(df, test_size=SAMPLE_SIZE, stratify=df['isFraud'], random_state=RANDOM_STATE)
    
    if 'TransactionID' in df.columns:
        df = df.drop('TransactionID', axis=1)
        
    print("Handling missing values...")
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.drop('isFraud')
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
        
    for col in cat_cols:
        df[col] = df[col].fillna("missing")
        
    print("Encoding categorical variables...")
    if len(cat_cols) > 0:
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        df[cat_cols] = encoder.fit_transform(df[cat_cols])
        
    X = df.drop('isFraud', axis=1)
    y = df['isFraud']
    
    print("Splitting data into train/val/test...")
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
    val_size = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=RANDOM_STATE)
    
    print("Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    print("Computing class weights...")
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))
    print(f"Class weights: {class_weights}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_weights

if __name__ == "__main__":
    load_and_preprocess_data()
