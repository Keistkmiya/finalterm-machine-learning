import pandas as pd
import numpy as np
from pathlib import Path
import mlflow
import optuna
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping
from preprocess_fraud import load_and_preprocess_data, RANDOM_STATE

N_TRIALS = 5
EPOCHS_TUNING = 10
EPOCHS_FINAL = 20

def build_model(trial, input_dim):
    model_type = trial.suggest_categorical("model_type", ["Baseline_MLP", "Improved_MLP"])
    n_layers = trial.suggest_int("n_layers", 1, 3)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    
    model = Sequential()
    for i in range(n_layers):
        units = trial.suggest_int(f"units_l{i}", 16, 128)
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(input_dim,)))
        else:
            model.add(Dense(units, activation='relu'))
            
        if model_type == "Improved_MLP":
            model.add(BatchNormalization())
            dropout_rate = trial.suggest_float(f"dropout_l{i}", 0.1, 0.5)
            model.add(Dropout(dropout_rate))
            
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model

def main():
    project_root = Path(__file__).resolve().parents[2]
    mlruns_dir = project_root / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    
    output_dir = project_root / "outputs" / "dataset_1_fraud"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import os
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    tracking_uri = f"file:///{mlruns_dir.resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Dataset_1_Fraud_Detection_Deep_Learning")
    
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_weights = load_and_preprocess_data()
    
    def objective(trial):
        model = build_model(trial, X_train.shape[1])
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
        early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        
        history = model.fit(X_train, y_train,
                            validation_data=(X_val, y_val),
                            epochs=EPOCHS_TUNING,
                            batch_size=batch_size,
                            class_weight=class_weights,
                            callbacks=[early_stop],
                            verbose=0)
        
        val_auc = max(history.history['val_auc'])
        return val_auc

    print("Starting Optuna tuning...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)
    
    print("Best params:", study.best_params)
    
    # Train final model with MLflow
    with mlflow.start_run():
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
        
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]),
                      loss='binary_crossentropy',
                      metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
        
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        print("Training final model...")
        history = model.fit(X_train, y_train,
                            validation_data=(X_val, y_val),
                            epochs=EPOCHS_FINAL,
                            batch_size=best_params["batch_size"],
                            class_weight=class_weights,
                            callbacks=[early_stop],
                            verbose=1)
        
        loss, acc, auc_metric = model.evaluate(X_test, y_test, verbose=0)
        mlflow.log_metric("test_loss", loss)
        mlflow.log_metric("test_accuracy", acc)
        mlflow.log_metric("test_auc", auc_metric)
        
        from evaluate_fraud import evaluate_model
        evaluate_model(model, X_test, y_test, history, output_dir)
        
        mlflow.log_artifacts(output_dir.as_posix())
        print(f"Training completed. Outputs saved to {output_dir}")

if __name__ == "__main__":
    main()
