import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve, auc, roc_auc_score, average_precision_score
import pandas as pd
from pathlib import Path

def evaluate_model(model, X_test, y_test, history, output_dir):
    output_dir = Path(output_dir)
    y_pred_prob = model.predict(X_test).ravel()
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    # 1. Metrics JSON and CSV
    acc = (y_pred == y_test).mean()
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    pr_auc = average_precision_score(y_test, y_pred_prob)
    
    metrics = {
        "accuracy": float(acc),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc)
    }
    
    with open(output_dir / "metrics_fraud.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics_fraud.csv", index=False)
    
    # 2. Classification Report
    report = classification_report(y_test, y_pred)
    with open(output_dir / "classification_report_fraud.txt", "w") as f:
        f.write(report)
        
    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(output_dir / "confusion_matrix_fraud.png")
    plt.close()
    
    # 4. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig(output_dir / "roc_curve_fraud.png")
    plt.close()
    
    # 5. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
    plt.figure()
    plt.plot(recall, precision, label=f'PR curve (area = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig(output_dir / "precision_recall_curve_fraud.png")
    plt.close()
    
    # 6. Training History
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.legend()
    plt.title('Accuracy')
    
    plt.savefig(output_dir / "training_history_fraud.png")
    plt.close()
