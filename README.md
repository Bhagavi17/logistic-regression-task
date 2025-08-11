# Task 4 - Logistic Regression (Full)
Trains and evaluates a Logistic Regression classifier.
Usage:
1. Setup env and install:
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
2. Run pipeline:
   python src/01_load_and_split.py --csv data/breast_cancer.csv
   python src/02_train_logistic_regression.py
   python src/03_evaluate_model.py
   python src/04_threshold_tuning.py
   python src/05_plot_sigmoid.py
Outputs:
- artifacts/logistic_model.joblib
- outputs/ (plots and report)
