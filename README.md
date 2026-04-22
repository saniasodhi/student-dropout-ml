# 🎓 EduRisk AI

**Predicting student dropout risk using supervised machine learning on the UCI Student Dropout dataset.**

> A 4th-semester Machine Learning course project combining exploratory data analysis with three classification models to flag at-risk students early and identify the key factors behind dropout.

---

## 📊 Project Overview

Student dropout is a critical challenge that harms both learners — through lost time and opportunity — and institutions, through reduced completion rates and funding. Early identification of at-risk students enables timely, targeted interventions such as academic advising, financial aid allocation, and tutoring support. EduRisk AI is a classification pipeline that predicts dropout probability from demographic, socio-economic, and early-semester academic data, and surfaces the most important risk factors driving that prediction.

## 🎯 Problem Statement

- **Task**: Binary classification — Dropout vs Graduate
- **Why we excluded "Enrolled"**: Enrolled students have not yet reached the end of their course duration, so their final outcome is undetermined. Including them would introduce label noise. Filtering to Dropout vs Graduate produces well-defined labels — a standard approach in recent literature (e.g., Machine Learning and Knowledge Extraction, MDPI 2025).
- **Target variable**: `Target` → `Dropout` (1) vs `Graduate` (0)
- **Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC (F1 and Recall matter most given mild class imbalance)

## 📁 Dataset

| Field | Detail |
|---|---|
| Source | [UCI Machine Learning Repository — Dataset #697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) |
| Authors | Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021) |
| Institution | Polytechnic Institute of Portalegre, Portugal |
| Cohort period | Students enrolled between 2009–2017 |
| Size (original) | 4424 students × 37 columns |
| Size (after filtering Enrolled) | ~3630 students |
| License | CC BY 4.0 |
| Label timing | Assigned at end of normal course duration (3 years, 4 for Nursing) |

**Citation**:
> Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89

## 🗂️ Repository Structure

```
EduRisk-AI/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── data.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_supervised_modeling.ipynb
└── plots/
    └── (EDA and model plots saved by the notebooks)
```

## 🔧 Setup & Installation

1. Clone the repository
```bash
git clone https://github.com/<your-username>/EduRisk-AI.git
cd EduRisk-AI
```

2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Launch Jupyter
```bash
jupyter notebook
```

5. Open `notebooks/01_data_exploration.ipynb` first, then `notebooks/02_supervised_modeling.ipynb`. Run all cells in order.

## 📓 Notebooks

### `01_data_exploration.ipynb` — Exploratory Data Analysis
- Loads and validates the dataset (shape, dtypes, duplicates, missing values)
- Separates categorical-coded vs truly numeric features
- 11 visualizations covering target distribution, dropout rates by key demographic/financial features, grade distributions by outcome, and a correlation heatmap
- Markdown commentary on every finding
- Key findings: strongest dropout signals come from early-semester academic performance, tuition payment status, and age at enrollment

### `02_supervised_modeling.ipynb` — Classification Models
- Filters out Enrolled students (undetermined labels)
- Binarizes the target (Dropout = 1, Graduate = 0)
- Stratified 80/20 train-test split with `random_state=42`
- Standard scaling (fit on train only to avoid leakage)
- Trains and evaluates three models:
  - Logistic Regression (linear baseline)
  - Decision Tree (non-linear, interpretable)
  - Random Forest (ensemble, usually best on tabular data)
- Reports Accuracy, Precision, Recall, F1, ROC-AUC with confusion matrices
- Extracts Random Forest feature importances (top 15)
- Saves the trained Random Forest + scaler for future deployment

## 📈 Results

### Model Performance (test set, 20% holdout)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Decision Tree | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Random Forest | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

> _Update the TBD cells with your actual numbers after running notebook 02._

### Top Risk Factors (Random Forest feature importance)
1. _TBD — e.g., Curricular units 2nd sem (approved)_
2. _TBD_
3. _TBD_
4. _TBD_
5. _TBD_

## 🔮 Future Work
- **Unsupervised clustering** of dropouts into personas (K-Means) to enable targeted interventions
- **Hyperparameter tuning** via GridSearchCV
- **Cross-validation** (5-fold) for more robust metric estimates
- **Streamlit web app** exposing the model to non-technical users (admins, counselors)
- **Fairness audit** of model predictions across gender, age group, and scholarship status
- **Domain transfer study**: test generalization on an Indian institution's data

## 🛠️ Tech Stack
Python 3.10+ · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter

## 📄 License
This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
The dataset is CC BY 4.0 licensed and must be attributed to Realinho et al. (2021) if reused.

## 👥 Contributors

EduRisk AI was built as a collaborative 4th-semester Machine Learning course project.
- [@saniasodhi](https://github.com/saniasodhi/)
- [@mannatthareja](https://github.com/mannatthareja)
- _@TBD (to be added)_

---

<p align="center"><i>Built for a Supervised & Unsupervised ML course project, 4th semester.</i></p>

---
