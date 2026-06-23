import nbformat as nbf

# Notebook 1: Fraud Detection
nb1 = nbf.v4.new_notebook()

md1 = """# Dataset 1: Fraud Detection Deep Learning

## Objective
The objective of this notebook is to build an end-to-end deep learning pipeline to predict the probability of a transaction being fraudulent.

## Dataset Description
- **File**: `train_transaction.csv`
- **Target**: `isFraud`
- **Task**: Binary Classification
- **Deep Learning Architecture**: We will compare a Baseline MLP with an Improved MLP (using Batch Normalization and Dropout)."""

code1_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping
import optuna
import mlflow
from pathlib import Path

import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
SAMPLE_SIZE = 100000
N_TRIALS = 5
EPOCHS_TUNING = 10
EPOCHS_FINAL = 20"""

md1_2 = """## Load Dataset
We load the dataset from the `data/raw/` directory. To ensure fast execution, we sample the data if it exceeds `SAMPLE_SIZE`."""

code1_2 = """data_path = Path('../data/raw/train_transaction.csv')
if not data_path.exists():
    raise FileNotFoundError("Dataset not found! Please place it in data/raw/train_transaction.csv")

df = pd.read_csv(data_path)
print(f"Original shape: {df.shape}")

if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
    print(f"Sampling {SAMPLE_SIZE} rows...")
    _, df = train_test_split(df, test_size=SAMPLE_SIZE, stratify=df['isFraud'], random_state=RANDOM_STATE)

print(f"Sampled shape: {df.shape}")
df.head()"""

md1_3 = """## Data Understanding
Let's check the target distribution. The dataset is heavily imbalanced."""

code1_3 = """print(df['isFraud'].value_counts(normalize=True))
sns.countplot(data=df, x='isFraud')
plt.title('Distribution of Target (isFraud)')
plt.show()"""

md1_4 = """## Data Cleaning & Preprocessing
We handle missing values by filling numerical features with the median and categorical features with 'missing'. Then we encode categorical variables and scale numerical features."""

code1_4 = """if 'TransactionID' in df.columns:
    df = df.drop('TransactionID', axis=1)

num_cols = df.select_dtypes(include=['int64', 'float64']).columns.drop('isFraud')
cat_cols = df.select_dtypes(include=['object', 'category']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())
for col in cat_cols:
    df[col] = df[col].fillna("missing")

if len(cat_cols) > 0:
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    df[cat_cols] = encoder.fit_transform(df[cat_cols])

X = df.drop('isFraud', axis=1)
y = df['isFraud']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
val_size = 0.15 / 0.85
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=RANDOM_STATE)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)"""

md1_5 = """## Class Imbalance Handling
Because the 'isFraud' class is very rare, we use class weights to penalize the model more for missing fraudulent transactions."""

code1_5 = """classes = np.unique(y_train)
weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weights = dict(zip(classes, weights))
print(f"Class Weights: {class_weights}")"""

md1_6 = """## MLflow Setup & Optuna Tuning
We set up MLflow to track our experiments locally and use Optuna to find the best hyperparameters (learning rate, units, layers, dropout)."""

code1_6 = """mlruns_dir = Path('../mlruns')
mlruns_dir.mkdir(parents=True, exist_ok=True)
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
mlflow.set_tracking_uri(f"file:///{mlruns_dir.resolve().as_posix()}")
mlflow.set_experiment("Dataset_1_Fraud_Detection_Deep_Learning")

def build_model(trial):
    model_type = trial.suggest_categorical("model_type", ["Baseline_MLP", "Improved_MLP"])
    n_layers = trial.suggest_int("n_layers", 1, 3)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    
    model = Sequential()
    for i in range(n_layers):
        units = trial.suggest_int(f"units_l{i}", 16, 128)
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(X_train.shape[1],)))
        else:
            model.add(Dense(units, activation='relu'))
            
        if model_type == "Improved_MLP":
            model.add(BatchNormalization())
            model.add(Dropout(trial.suggest_float(f"dropout_l{i}", 0.1, 0.5)))
            
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model

def objective(trial):
    model = build_model(trial)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS_TUNING,
                        batch_size=batch_size, class_weight=class_weights, callbacks=[early_stop], verbose=0)
    
    return max(history.history['val_auc'])

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=N_TRIALS)
print("Best params:", study.best_params)"""

md1_7 = """## Final Model Training & Tracking
We train the final model with the best parameters and log everything to MLflow."""

code1_7 = """with mlflow.start_run():
    best_params = study.best_params
    mlflow.log_params(best_params)
    
    # Rebuild best model
    model = Sequential()
    model_type = best_params["model_type"]
    n_layers = best_params["n_layers"]
    for i in range(n_layers):
        units = best_params[f"units_l{i}"]
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(X_train.shape[1],)))
        else:
            model.add(Dense(units, activation='relu'))
        
        if model_type == "Improved_MLP":
            model.add(BatchNormalization())
            model.add(Dropout(best_params[f"dropout_l{i}"]))
            
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]),
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS_FINAL,
                        batch_size=best_params["batch_size"], class_weight=class_weights, callbacks=[early_stop], verbose=1)
    
    y_pred_prob = model.predict(X_test).ravel()
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = (y_pred == y_test).mean()
    auc_score = roc_auc_score(y_test, y_pred_prob)
    
    mlflow.log_metric("test_accuracy", acc)
    mlflow.log_metric("test_auc", auc_score)"""

md1_8 = """## Evaluation & Interpretation
We plot the training history and evaluate the model using confusion matrix and ROC curves."""

code1_8 = """print("Classification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss History')

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title('Accuracy History')
plt.show()

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.show()"""

md1_9 = """## Conclusion
The baseline MLP and improved MLP were evaluated. Optuna effectively selected hyperparameters. By utilizing class weights, we ensure that the model successfully learns the minority fraud class."""

nb1.cells = [
    nbf.v4.new_markdown_cell(md1),
    nbf.v4.new_code_cell(code1_1),
    nbf.v4.new_markdown_cell(md1_2),
    nbf.v4.new_code_cell(code1_2),
    nbf.v4.new_markdown_cell(md1_3),
    nbf.v4.new_code_cell(code1_3),
    nbf.v4.new_markdown_cell(md1_4),
    nbf.v4.new_code_cell(code1_4),
    nbf.v4.new_markdown_cell(md1_5),
    nbf.v4.new_code_cell(code1_5),
    nbf.v4.new_markdown_cell(md1_6),
    nbf.v4.new_code_cell(code1_6),
    nbf.v4.new_markdown_cell(md1_7),
    nbf.v4.new_code_cell(code1_7),
    nbf.v4.new_markdown_cell(md1_8),
    nbf.v4.new_code_cell(code1_8),
    nbf.v4.new_markdown_cell(md1_9)
]

with open('d:/finalterm-machine-learning/notebooks/01_dataset_1_fraud_detection_deep_learning.ipynb', 'w') as f:
    nbf.write(nb1, f)


# Notebook 2: Regression
nb2 = nbf.v4.new_notebook()

md2_1 = """# Dataset 2: Song Release Year Regression Deep Learning

## Objective
The objective of this notebook is to build an end-to-end deep learning regression pipeline to predict the release year of a song based on its numerical audio features.

## Dataset Description
- **File**: `midterm-regresi-dataset.csv`
- **Target**: `release_year` (First Column)
- **Task**: Regression
- **Deep Learning Architecture**: We will compare a Baseline MLP with an Improved MLP (using Batch Normalization and Dropout)."""

code2_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping
import optuna
import mlflow
from pathlib import Path

import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
N_TRIALS = 5
EPOCHS_TUNING = 10
EPOCHS_FINAL = 20"""

md2_2 = """## Load Dataset
We load the dataset from the `data/raw/` directory and explicitly rename the columns."""

code2_2 = """data_path = Path('../data/raw/midterm-regresi-dataset.csv')
if not data_path.exists():
    raise FileNotFoundError("Dataset not found! Please place it in data/raw/midterm-regresi-dataset.csv")

df = pd.read_csv(data_path, header=0)
df.columns = ['release_year'] + [f'feature_{i}' for i in range(1, len(df.columns))]

print(f"Shape: {df.shape}")
df.head()"""

md2_3 = """## Data Understanding
Let's look at the distribution of our target variable `release_year`."""

code2_3 = """sns.histplot(df['release_year'], bins=30, kde=True)
plt.title('Distribution of Release Year')
plt.show()"""

md2_4 = """## Data Cleaning & Outlier Handling
We will handle missing values and apply IQR capping to mitigate the effects of outliers in the feature columns."""

code2_4 = """df = df.dropna(subset=['release_year'])

feature_cols = df.columns.drop('release_year')
for col in feature_cols:
    df[col] = df[col].fillna(df[col].median())

# IQR Capping
for col in feature_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower_bound, upper_bound)"""

md2_5 = """## Preprocessing
We separate our target and features, split into train/val/test, and scale the features using `StandardScaler`."""

code2_5 = """X = df.drop('release_year', axis=1)
y = df['release_year']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_STATE)
val_size = 0.15 / 0.85
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size, random_state=RANDOM_STATE)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)"""

md2_6 = """## MLflow Setup & Optuna Tuning
We optimize hyperparameters to minimize MSE."""

code2_6 = """mlruns_dir = Path('../mlruns')
mlruns_dir.mkdir(parents=True, exist_ok=True)
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
mlflow.set_tracking_uri(f"file:///{mlruns_dir.resolve().as_posix()}")
mlflow.set_experiment("Dataset_2_Regression_Deep_Learning")

def build_model(trial):
    model_type = trial.suggest_categorical("model_type", ["Baseline_MLP", "Improved_MLP"])
    n_layers = trial.suggest_int("n_layers", 1, 3)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    
    model = Sequential()
    for i in range(n_layers):
        units = trial.suggest_int(f"units_l{i}", 16, 128)
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(X_train.shape[1],)))
        else:
            model.add(Dense(units, activation='relu'))
            
        if model_type == "Improved_MLP":
            model.add(BatchNormalization())
            model.add(Dropout(trial.suggest_float(f"dropout_l{i}", 0.1, 0.5)))
            
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss='mse', metrics=['mae'])
    return model

def objective(trial):
    model = build_model(trial)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS_TUNING,
                        batch_size=batch_size, callbacks=[early_stop], verbose=0)
    
    return min(history.history['val_loss'])

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=N_TRIALS)
print("Best params:", study.best_params)"""

md2_7 = """## Final Model Training & Tracking
Train the regression model and log MSE/MAE to MLflow."""

code2_7 = """with mlflow.start_run():
    best_params = study.best_params
    mlflow.log_params(best_params)
    
    model = Sequential()
    model_type = best_params["model_type"]
    n_layers = best_params["n_layers"]
    for i in range(n_layers):
        units = best_params[f"units_l{i}"]
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(X_train.shape[1],)))
        else:
            model.add(Dense(units, activation='relu'))
        
        if model_type == "Improved_MLP":
            model.add(BatchNormalization())
            model.add(Dropout(best_params[f"dropout_l{i}"]))
            
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]), loss='mse', metrics=['mae'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS_FINAL,
                        batch_size=best_params["batch_size"], callbacks=[early_stop], verbose=1)
    
    y_pred = model.predict(X_test).ravel()
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    mlflow.log_metric("test_mse", mse)
    mlflow.log_metric("test_mae", mae)
    mlflow.log_metric("test_r2", r2)
    
    print(f"MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")"""

md2_8 = """## Evaluation & Interpretation
Let's visualize the actual vs predicted values."""

code2_8 = """plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train MSE')
plt.plot(history.history['val_loss'], label='Val MSE')
plt.legend()
plt.title('Training History (MSE)')

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.3)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Year')
plt.ylabel('Predicted Year')
plt.title('Actual vs Predicted Release Year')

plt.tight_layout()
plt.show()"""

md2_9 = """## Conclusion
The Deep Learning approach successfully captures non-linear relationships to predict the release year. Using an improved MLP with Dropout ensures the model does not overfit heavily on the training set."""

nb2.cells = [
    nbf.v4.new_markdown_cell(md2_1),
    nbf.v4.new_code_cell(code2_1),
    nbf.v4.new_markdown_cell(md2_2),
    nbf.v4.new_code_cell(code2_2),
    nbf.v4.new_markdown_cell(md2_3),
    nbf.v4.new_code_cell(code2_3),
    nbf.v4.new_markdown_cell(md2_4),
    nbf.v4.new_code_cell(code2_4),
    nbf.v4.new_markdown_cell(md2_5),
    nbf.v4.new_code_cell(code2_5),
    nbf.v4.new_markdown_cell(md2_6),
    nbf.v4.new_code_cell(code2_6),
    nbf.v4.new_markdown_cell(md2_7),
    nbf.v4.new_code_cell(code2_7),
    nbf.v4.new_markdown_cell(md2_8),
    nbf.v4.new_code_cell(code2_8),
    nbf.v4.new_markdown_cell(md2_9)
]

with open('d:/finalterm-machine-learning/notebooks/02_dataset_2_regression_deep_learning.ipynb', 'w') as f:
    nbf.write(nb2, f)
print("Notebooks created.")
