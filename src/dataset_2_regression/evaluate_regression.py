import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import numpy as np
from pathlib import Path

def evaluate_model(model, X_test, y_test, history, output_dir):
    output_dir = Path(output_dir)
    y_pred = model.predict(X_test).ravel()
    
    # 1. Metrics JSON and CSV
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2_score": float(r2)
    }
    
    with open(output_dir / "metrics_regression.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics_regression.csv", index=False)
    
    # 2. Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Release Year')
    plt.ylabel('Predicted Release Year')
    plt.title('Actual vs Predicted')
    plt.savefig(output_dir / "actual_vs_predicted_regression.png")
    plt.close()
    
    # 3. Residual Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.3)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Predicted Release Year')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.savefig(output_dir / "residual_plot_regression.png")
    plt.close()
    
    # 4. Training History
    plt.figure(figsize=(6, 4))
    plt.plot(history.history['loss'], label='Train Loss (MSE)')
    plt.plot(history.history['val_loss'], label='Val Loss (MSE)')
    plt.legend()
    plt.title('Loss')
    plt.savefig(output_dir / "training_history_regression.png")
    plt.close()

    # 5. Prediction Sample
    sample_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
    sample_df.head(50).to_csv(output_dir / "prediction_sample_regression.csv", index=False)
