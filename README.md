# Customer Churn Predictor 🔄

An end-to-end MLOps project to predict customer churn for a telecom company using XGBoost, ZenML, and MLflow.

## 📌 Problem Statement

Customer churn is one of the biggest challenges in the telecom industry. This project builds a machine learning pipeline to predict whether a customer will leave (churn) based on their usage patterns and account information.

## 🏗️ Project Architecture
```
customer_churn/
├── pipelines/
│   ├── training_pipeline.py        # Training pipeline
│   └── deployment_pipeline.py      # Deployment + inference pipeline
├── steps/
│   ├── data_ingestion_step.py      # Load and extract data
│   ├── replace_value_step.py       # Handle missing values
│   ├── drop_column_step.py         # Drop unwanted columns
│   ├── feature_engineering_step.py # Label encoding
│   ├── data_splitter_step.py       # Train-test split
│   ├── over_sampling_step.py       # SMOTE balancing
│   ├── model_building_step.py      # XGBoost training
│   ├── model_evaluator_step.py     # Model evaluation
│   ├── dynamic_importer.py         # Import inference data
│   ├── prediction_service_loader.py# Load MLflow service
│   └── predictor.py                # Make predictions
├── src/
│   ├── ingest_data.py              # Data ingestion logic
│   ├── replace_values.py           # Missing value handling
│   ├── drop_columns.py             # Column dropping logic
│   ├── feature_engineering.py      # Encoding strategies
│   ├── data_splitter.py            # Splitting logic
│   ├── over_sampling.py            # SMOTE logic
│   ├── model_evaluater.py          # Evaluation logic
│   └── model_building.py           # Model building logic
├── analysis/
│   └── EDA.ipynb                   # Exploratory data analysis
├── run_pipeline.py                 # Run training pipeline
├── run_deployment.py               # Run deployment + inference
└── requirements.txt
```

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| XGBoost | Classification model |
| scikit-learn | Preprocessing, metrics |
| imbalanced-learn | SMOTE oversampling |
| ZenML | Pipeline orchestration |
| MLflow | Experiment tracking + model deployment |
| Pandas / NumPy | Data processing |
| Streamlit | (Optional) Web UI |

## 📊 Dataset

**Telco Customer Churn** from Kaggle  
- 7,043 customers  
- 21 features (contract type, monthly charges, tenure, internet service, etc.)  
- Target: `Churn` — Yes/No  

## 🚀 Getting Started

### Prerequisites

- Python 3.12
- WSL2 (Ubuntu) or Linux/Mac

### Installation
```bash
# Clone the repo
git clone https://github.com/Nikil-Ralson/customer-churn-predictor.git
cd customer-churn-predictor

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install ZenML integrations
zenml integration install mlflow -y
```

### ZenML Stack Setup
```bash
zenml experiment-tracker register mlflow_tracker_churn --flavor=mlflow
zenml model-deployer register mlflow_deployer_churn --flavor=mlflow
zenml stack register mlflow_stack_churn -a default -o default -d mlflow_deployer_churn -e mlflow_tracker_churn --set
```

### Start ZenML Server
```bash
zenml login --local
```

## 🔄 Running the Pipeline

### Train the model
```bash
python3 run_pipeline.py
```

### Deploy and run inference
```bash
# First time — train, deploy and predict
python3 run_deployment.py --retrain

# After that — just predict
python3 run_deployment.py

# Stop the service
python3 run_deployment.py --stop-service
```

### View MLflow UI
```bash
mlflow ui --backend-store-uri 'file:/home/<user>/.config/zenml/local_stores/<store-id>/mlruns'
```

## 📈 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 78.6% |
| Precision (Churn) | 58% |
| Recall (Churn) | 66% |
| F1 Score (Churn) | 62% |

## 🔧 Pipeline Steps

1. **Data Ingestion** — Load data from ZIP file
2. **Replace Values** — Fix blank spaces in `TotalCharges` column
3. **Drop Columns** — Remove `customerID` (not useful for prediction)
4. **Feature Engineering** — Label encode all categorical columns
5. **Data Splitting** — 80/20 train-test split
6. **SMOTE Oversampling** — Balance the imbalanced dataset
7. **Model Building** — Train XGBoost classifier with MLflow autologging
8. **Model Evaluation** — Evaluate on test set with accuracy, F1, confusion matrix
9. **Model Deployment** — Deploy as REST API using MLflow model server

## 🧠 Key Concepts Demonstrated

- Strategy design pattern for ML components
- MLOps pipeline with ZenML
- Experiment tracking with MLflow
- Handling class imbalance with SMOTE
- Model deployment as REST API
- Encoder persistence with pickle for inference

## 📁 Related Projects

- [House Price Predictor](https://github.com/Nikil-Ralson/prices-predictor-system) — Regression MLOps project with ZenML + MLflow
