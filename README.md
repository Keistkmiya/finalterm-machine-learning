# Final Term Machine Learning Project

## Student Identity
Nama: [ISI NAMA]
Kelas: [ISI KELAS]
NIM: [ISI NIM]

## Main Objective
The main objective of this project is to build an end-to-end deep learning pipeline using two different datasets. The project involves data preprocessing, model selection, model training, evaluation, comparison of performance across deep learning architectures, hyperparameter tuning using Optuna, and machine learning tracking using MLflow.

## Why Deep Learning in Machine Learning Course
Deep Learning is a subfield of Machine Learning. Although this is a Machine Learning course, the assignment explicitly requires the implementation and comparison of deep learning architectures, hyperparameter tuning with Optuna, and MLflow tracking. Therefore, this project utilizes Deep Learning approaches to fulfill the assignment objective.

## Project Overview
This project contains two distinct deep learning tasks based on two separate datasets:
1. **Fraud Detection Classification**
2. **Song Release Year Regression**

## Dataset Separation
The two datasets are entirely separate and must not be mixed. They have different objectives, targets, preprocessing steps, deep learning architectures, evaluations, and output destinations. 
- Dataset 1 focuses on binary classification.
- Dataset 2 focuses on continuous value regression.

## Dataset Description

### Dataset 1: Fraud Detection
- File: `train_transaction.csv`
- Target: `isFraud`
- Task: Binary Classification
- Output folder: `outputs/dataset_1_fraud/`
- Goal: Predict the probability of a transaction being fraudulent.

### Dataset 2: Regression
- File: `midterm-regresi-dataset.csv`
- Target: `release_year` (the first column of the dataset)
- Task: Regression
- Output folder: `outputs/dataset_2_regression/`
- Goal: Predict the continuous release year of a song based on its audio features.

## Folder Structure
```text
finalterm-machine-learning/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_dataset_1_fraud_detection_deep_learning.ipynb
│   └── 02_dataset_2_regression_deep_learning.ipynb
│
├── src/
│   ├── dataset_1_fraud/
│   │   ├── preprocess_fraud.py
│   │   ├── train_fraud_model.py
│   │   └── evaluate_fraud.py
│   │
│   └── dataset_2_regression/
│       ├── preprocess_regression.py
│       ├── train_regression_model.py
│       └── evaluate_regression.py
│
├── outputs/
│   ├── dataset_1_fraud/
│   └── dataset_2_regression/
│
└── mlruns/
```

## Installation
First, set up a virtual environment and install the required dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run Notebooks
After activating your virtual environment, launch Jupyter Notebook:
```bash
jupyter notebook
```
Then, navigate to the `notebooks/` directory and open:
- `01_dataset_1_fraud_detection_deep_learning.ipynb`
- `02_dataset_2_regression_deep_learning.ipynb`

## How to Run Training Scripts
You can execute the training scripts from the root directory of the project. These scripts handle preprocessing, MLflow tracking, Optuna tuning, and evaluation automatically.

```bash
python src/dataset_1_fraud/train_fraud_model.py
python src/dataset_2_regression/train_regression_model.py
```

## MLflow Tracking
This project uses MLflow to track experiments. Because we are using local file storage for MLflow (which requires an override in newer MLflow versions), run these commands in your PowerShell terminal:

```bash
$env:MLFLOW_ALLOW_FILE_STORE="true"
mlflow ui --backend-store-uri mlruns
```
Then, open your web browser and go to:
http://127.0.0.1:5000

## Model Explanation
We implemented and compared two deep learning architectures for both tasks:
- **Baseline MLP**: A simple feedforward neural network with Dense and ReLU layers.
- **Improved MLP**: An enhanced architecture utilizing Batch Normalization and Dropout layers to improve generalization and mitigate overfitting.

## Evaluation Results

### Dataset 1 (Fraud Detection)
After running the hyperparameter tuning and final model training, the best MLP model achieved the following metrics on the test set:
- **Accuracy**: 84.28%
- **ROC-AUC Score**: 0.8646
- **PR-AUC (Average Precision)**: 0.4564

*Note: For a highly imbalanced dataset, the ROC-AUC score is a strong indicator that the model successfully differentiates between fraud and non-fraud transactions.*

### Dataset 2 (Regression)
After running the tuning and final regression training, the model achieved the following metrics on predicting the song release year:
- **Mean Squared Error (MSE)**: 85.34
- **Root Mean Squared Error (RMSE)**: 9.24 years
- **Mean Absolute Error (MAE)**: 6.68 years
- **R2 Score**: 0.2768

## Interpretation
**Fraud Detection Model**: With an ROC-AUC of 0.8646, the model demonstrates a strong capability to distinguish the positive class (fraud) from the negative class despite the severe class imbalance. Using class weights and tracking via Optuna ensured that the improved MLP architecture generalizes well without simply predicting the majority class.

**Song Release Year Regression Model**: The model achieved an MAE of ~6.68 years, meaning its predictions are on average within a 6.7-year window of the actual release year. The modest R2 score (0.2768) indicates that while audio features do capture some historical trends, song release years possess high variance and non-linear complexities that limit absolute precision when relying purely on basic acoustic features.

## Conclusion
This project successfully demonstrates a comprehensive, end-to-end deep learning pipeline. By decoupling two distinct datasets, we applied suitable preprocessing, hyperparameter optimization via Optuna, and experiment tracking via MLflow. Deep Learning architectures proved effective; the MLP robustly detected fraud patterns in an imbalanced dataset and reasonably predicted continuous chronological values for music audio data.
