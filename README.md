# 📱 Kaggle Playground Series s6e8: Predicting Smartphone Addiction

This repository contains the machine learning pipeline, exploratory data analysis (EDA), feature engineering, and modeling notebooks for the **Kaggle Playground Series (Season 6, Episode 8)** competition: **Predicting Smartphone Addiction**.

---

## 🎯 Competition Overview

- **Objective:** Predict whether an individual is addicted to smartphone usage (`addicted_label` $\in \{0, 1\}$) based on behavioral, lifestyle, and app usage metrics.
- **Evaluation Metric:** **Area Under the ROC Curve (ROC-AUC)**
- **Dataset Size:** 
  - `train.csv`: 691,369 rows × 14 columns
  - `test.csv`: 296,302 rows × 13 columns
  - `sample_submission.csv`: 296,302 rows × 2 columns

---

## 📊 Feature Reference

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `id` | Integer | Unique identifier |
| `age` | Numeric | Participant age |
| `daily_screen_time_hours` | Numeric | Daily screen time in hours |
| `social_media_hours` | Numeric | Hours spent on social media apps |
| `gaming_hours` | Numeric | Hours spent on mobile gaming |
| `work_study_hours` | Numeric | Screen hours dedicated to work/study |
| `sleep_hours` | Numeric | Average daily sleep hours |
| `notifications_per_day` | Numeric | Average number of notifications per day |
| `app_opens_per_day` | Numeric | Daily app unlock / open count |
| `weekend_screen_time` | Numeric | Screen time during weekends |
| `gender` | Categorical | Gender of participant |
| `stress_level` | Categorical | Reported stress level (e.g. Low, Medium, High) |
| `academic_work_impact`| Categorical | Negative impact on work/academics (Yes / No) |
| **`addicted_label`** | Binary (Target) | `1` = Addicted, `0` = Not Addicted |

---

## 🚀 Quick Start

### 1. Environment Setup
Clone the repository and install dependencies:
```bash
git clone https://github.com/sarathbabu123/SmartPhoneAddictionPrediction.git
cd SmartPhoneAddictionPrediction
pip install -r requirements.txt
```

### 2. Download Data via KaggleHub
If datasets are not present locally in `./data/`:
```python
import os
import kagglehub

# Set your Kaggle API token or ensure ~/.kaggle/kaggle.json exists
kagglehub.config.set_kaggle_api_token("YOUR_KAGGLE_API_TOKEN")
path = kagglehub.competition_download("playground-series-s6e8")
print(f"Data downloaded to: {path}")
```

### 3. Run the Starter Notebook
Open and run `notebook.ipynb` in VS Code or Jupyter:
```bash
jupyter lab notebook.ipynb
```

---

## 🏗️ Repository Structure

```
├── data/                       # Dataset files (ignored in git)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── notebook.ipynb              # Complete EDA, Feature Engineering & ML Modeling Pipeline
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules for secrets and large data
└── README.md                   # Project documentation
```

---

## 💡 Modeling Strategy & Insights

1. **Validation Scheme:** 5-Fold Stratified K-Fold (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) to prevent data leakage and ensure stable CV scores.
2. **Missing Values:** Missing data is present across multiple numeric and categorical columns. Tree models (LightGBM, XGBoost, CatBoost) handle missing values natively, while adding missing indicator flags can provide additional predictive signals.
3. **Feature Engineering Highlights:**
   - Ratio of social & gaming hours to total screen time.
   - Screen time vs sleep time balance.
   - Notification interaction frequency (`notifications_per_day / app_opens_per_day`).
   - Difference between weekend and weekday usage patterns.
4. **Ensembling:** Combining diverse gradient boosted trees (LightGBM, XGBoost, CatBoost) and neural baselines for maximum ROC-AUC.
