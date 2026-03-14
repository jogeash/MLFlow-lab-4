
# MLflow Lab 1 — Experiment Tracking
### Use Case: Telecom Customer Churn Prediction

This lab demonstrates MLflow experiment tracking using a **Telecom Customer Churn Prediction** model. Instead of the standard Wine Quality dataset, this submission uses a synthetic telecom dataset to compare two classification model families across multiple hyperparameter configurations.

---

## 📌 Objective

Use MLflow to:
- Track multiple experiment runs with different models and hyperparameters
- Log parameters, metrics, tags, and artifacts for each run
- Compare model performance across runs using the MLflow UI
- Register the best model in the MLflow Model Registry

---

## 🗂️ Project Structure

```
mlflow_lab1/
├── mlflow_lab1_churn.py     # Main experiment script
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

---

## 🧠 Use Case

**Problem:** Predict whether a telecom customer will churn (cancel their subscription).

**Dataset:** Synthetic dataset generated using `sklearn.datasets.make_classification`
- 2,000 samples, 10 features, ~25% churn rate (realistic class imbalance)
- Features include: tenure, monthly charges, support calls, contract type, etc.

**Models compared:**

| Run Name | Model | Configuration |
|---|---|---|
| RandomForest_default | Random Forest | n_estimators=100, default params |
| RandomForest_tuned | Random Forest | n_estimators=200, max_depth=10, class_weight=balanced |
| GradientBoosting_default | Gradient Boosting | n_estimators=100, lr=0.1 |
| GradientBoosting_tuned | Gradient Boosting | n_estimators=200, lr=0.05, subsample=0.8 |

---

## 📊 MLflow Tracking Details

For each run, the following are logged:

**Parameters:** model type, n_estimators, max_depth, learning_rate, random_state, dataset info, scaling method

**Metrics:** accuracy, precision, recall, f1_score, roc_auc, train_accuracy

**Tags:** model_family, stage (baseline / tuned)

**Artifacts:** confusion matrix plot, feature importance plot

**Model Registry:** Best run (highest ROC-AUC) is automatically registered as `ChurnPredictor v1`

---

## ⚙️ Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/mlflow-lab1.git
cd mlflow-lab1
```

### 2. Create and activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the experiment
```bash
python mlflow_lab1_churn.py
```

### 5. Launch MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow_churn.db --port 5001
```

Open **http://127.0.0.1:5001** in your browser.

---