
# ML Model Hosting Platform

A Flask-based machine-learning platform for uploading datasets, exploring and cleaning data, training machine-learning models, evaluating their performance, making live predictions, and managing active/historical models through a multi-user web interface.

The project started as a simple CSV-to-model proof of concept and has evolved into an interactive, database-backed end-to-end machine-learning hosting system under **1,000 lines of Python**.

> **Current release: v1.5**

---

## What's New in v1.5

* **Multi-User Authentication & Sessions**: SQLite-backed user accounts using `Flask-Login` and password hashing. Each user's datasets, trained models, and history logs are isolated into personal workspaces.
* **Persistent Training History**: Training runs are stored in an SQLite `history` database rather than acting as a static log.
* **Model Activation**: Users can switch active session models directly from the History tab, instantly loading historical model weights and preprocessing pipelines back into the prediction engine.
* **Dataset Restoration & Downloads**: One-click dataset downloads (`.csv`) for any historical training run.
* **JSON Metrics Serialization**: History records preserve full evaluation metrics across both classification and regression workflows.
* **Moments and Skewness**: Now in analyze page there is a option to explore first 4 moments and data related to skewness of all int columns with a skewness graph

---

## Project Overview

```text
CSV Dataset ──► Upload ──► Analyze & Clean ──► Train Model ──► Evaluate ──► Database History
                             ▼                                  │                │
                            NEW PAGE                            ▼                ▼
                                                           Prediction ◄─── Activate Model
The platform provides a lightweight, self-hosted web workspace for tabulating, cleaning, fitting, evaluating, and serving predictive ML models.

Features
User Authentication & Session Isolation
User registration and secure login.

Per-user workspace directory generation for dataset uploads and trained model artifacts (.pkl, metadata.json).

Dataset Management & Data Cleaning
Support for CSV dataset uploads.

Automatic data inspection (dimension, datatypes, missing values, duplicates).

Exploratory Data Analysis: Descriptive statistics (mean, median, quartiles, standard deviation) and correlation analysis (Pearson/Spearman).

Automated Data Cleaning:

Skewness-based imputation (mean/median for numerical data).

Most-frequent value replacement for boolean/categorical columns.

Identifier column handling (ID, UUID, etc.) using UNKNOWN fallback.

Finding first four moments and skewness of data of any integer column
Machine Learning & Preprocessing
Automated Problem Type Detection: Heuristic routing to classification or regression models based on target column properties.

Supported Algorithms:

Classification: Logistic Regression, Gradient Boosting Classifier, Random Forest Classifier.

Regression: Linear Regression, Gradient Boosting Regressor, Random Forest Regressor.

Evaluation Metrics:

Classification: Accuracy, Precision, Recall, F1-Score.

Regression: MAE, MSE, RMSE, R² Score.

Preprocessing Pipeline: Missing-value imputation, standard scaling, and one-hot encoding integrated into scikit-learn Pipelines.

Interactive Predictions & History Management
Dynamic Forms: HTML input form auto-generates field types (number inputs or select dropdowns) derived from target model metadata.

Interactive History: View past runs, activate older model checkpoints into the live prediction session, download associated datasets, or delete log entries.

Technology Stack
Category	Technologies
Backend	Python 3.12+, Flask, Flask-Login
Database	SQLite3
Data Processing	Pandas, NumPy
Machine Learning	Scikit-learn, Joblib
Frontend	HTML5, CSS3, Jinja2
Project Structure
Plaintext
ML-Model-Hosting-Platform-V-1.5-beta/
│
├── app.py                   # Main Flask application (<1,000 lines)
├── database.db              # SQLite database (stores user accounts & history)
├── requirements.txt         # Dependency declarations
│
├── templates/               # Jinja2 HTML UI templates
│   ├── base.html
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── analyze.html
    ├── distribution.html
│   ├── train.html
│   ├── results.html
│   ├── predict.html
│   └── history.html
│
├── uploads/                 # User uploaded datasets (isolated by User ID)
├── models/                  # Trained model serialized files (isolated by User ID)
└── static/
    └── style.css            # Custom layout & visual styles
Running Locally
1. Requirements
Ensure Python 3.10 or higher is installed.

2. Environment Setup & Dependencies
Bash
# Create and activate virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
3. Start Application
Bash
python app.py
Open http://127.0.0.1:8000 in your web browser.

Version History
Alpha: Initial proof of concept; basic CSV-to-model training.

Beta: UI redesign with a lab-notebook theme and Flask integration.

v1.0: Added EDA, data cleaning pipeline, metadata export, metrics evaluation, and predictions.

v1.1: UX polish, interactive graph-paper visual enhancements.

v1.5-beta: Added SQLite user authentication, isolated user sessions, database-backed history tracking, historical dataset downloads, and instant model switching/activation.

v1.5: Added moments and skenessm i.e distributin anlysis to analyze page, can show skewness of any int columns data on a graph, including the first four moments and related data.

License
Distributed under the MIT License.
captain i over and out