# Data Directory

This directory is used for storing project data. Due to file size limitations on GitHub, the actual dataset files (`.csv`) are ignored via `.gitignore` and should not be committed to the repository.

## Dataset Structure

The data directory is structured as follows:
- `raw/`: This folder should contain the raw datasets: `train_transaction.csv` and `midterm-regresi-dataset.csv`.
- `processed/`: This folder is for storing any intermediate or final cleaned datasets (if applicable).

## How to Get the Datasets

1. Download the datasets.
2. Copy `train_transaction.csv` and `midterm-regresi-dataset.csv` from your `Downloads` folder into `data/raw/`.

## Important Note: Dataset Separation

The two datasets in this project have completely different objectives and must **NEVER be mixed, merged, or concatenated**:
- **Dataset 1 (`train_transaction.csv`)**: Exclusively used for Fraud Detection (Binary Classification) using the `isFraud` target.
- **Dataset 2 (`midterm-regresi-dataset.csv`)**: Exclusively used for predicting the song release year (Regression) using the first column (`release_year`) as the target.
