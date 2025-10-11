# MLOps Assignment 1

# ML-Ops Assignment 1 — Boston Housing Regression

## Assignment Objective

This assignment focuses on implementing **ML-Ops practices** by:
- Building and training machine learning models on the **Boston Housing dataset**.
- Structuring the code for modularity and reusability.
- Using **Git branching workflows** for version control.
- Implementing **CI/CD automation with GitHub Actions**.

The assignment demonstrates reproducibility, automation, and collaborative project organization — essential concepts in modern **Machine Learning Operations**.

---

## Assignment Structure
mlops-a1/
│
├── misc.py # Common helper functions (data loading, preprocessing, evaluation)
├── train.py # Decision Tree Regressor implementation (dtree branch)
├── train2.py # Kernel Ridge Regressor implementation (kernelridge branch)
├── requirements.txt # Python dependencies
├── README.md # Project documentation
│
├── data/
│ └── boston.csv # Optional local dataset (for stable CI runs)
│
└── .github/
└── workflows/
└── ci.yml # GitHub Actions workflow file

## Requirements

| Package | Purpose |
|----------|----------|
| `numpy` | Array manipulation and numerical operations |
| `pandas` | Data handling and tabular transformations |
| `scikit-learn` | Model training, preprocessing, metrics |
| `joblib` | Model persistence (saving and loading) |


## Workflow Output

The GitHub Actions log shows:

Each model’s MSE values for all runs

The average test MSE for both models
Take a screenshot of this output for your report.

## Result Summary
Model	Average Test MSE (approx.)	Remarks
Decision Tree Regressor	~26–28	May overfit, lower bias, higher variance
Kernel Ridge Regressor	~20–22	Better generalization, smoother predictions

## Conclusion:
Kernel Ridge generally performs better than Decision Tree due to regularization and smooth kernel-based modeling.

## Key Learning Outcomes
Practical implementation of Git branching strategy
Use of modular Python scripts (misc.py for reusability)
Building CI/CD automation with GitHub Actions
Comparison of ML models using reproducible pipelines
Understanding how to structure ML projects for maintainability
