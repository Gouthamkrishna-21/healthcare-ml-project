# 🩺 HFR-MADM Based Healthcare Disease Prediction System
A Streamlit-based healthcare analytics and disease prediction system that automatically evaluates multiple medical datasets using **Hesitant Fuzzy Rough – Multi Attribute Decision Making (HFR-MADM)** and ranks datasets for **Logistic Regression–based clinical risk prediction**.

## 📌 Project Overview
This project helps in:
- Comparing multiple healthcare datasets on statistical quality and stability
- Ranking datasets based on quality using bootstrap-assisted HFR-MADM
- Automatically cleaning data and preventing identifier leakage
- Training a class-balanced machine learning model for disease prediction
- Providing an interactive **patient risk prediction interface** with human-readable inputs

## 🚀 Features
- Supports **multiple healthcare datasets** (pre-loaded + custom CSV upload)
- HFR-MADM dataset quality ranking with uncertainty-aware scoring
- Automated removal of non-predictive ID columns and blank columns
- Class-weight-balanced Logistic Regression model for prediction
- Interactive charts, feature weights, and quality score comparison
- Confusion matrix, classification report & 5-fold cross-validation
- Dynamic patient risk prediction form with calibrated probability tiers (**Low**, **Moderate**, **High**)

## 🗂️ Datasets Used
- `brain_stroke.csv`
- `diabetes.csv`
- `heartdisease.csv`
- `hypertension_dataset.csv`
- `indian_liver_patient.csv`
- `kidney_disease.csv`
- `healthcare-dataset-stroke-data.csv`

## ⚙️ Methodology

### 1. Dataset Preprocessing
- Strip completely empty columns and non-predictive identifier columns (`id`, `patient_id`, `sno`, `Unnamed:*`) to prevent data leakage
- Remove missing values and duplicate records while tracking row retention rate
- Encode categorical features using **One-Hot Encoding** (`pd.get_dummies`) and encode target labels using `LabelEncoder`
- Separate features ($X$) and target ($y$)

### 2. Dataset Ranking (HFR-MADM)
Each dataset is evaluated across 4 criteria — **sample size**, **normalized entropy class balance**, **feature richness**, and **data reliability** (share of rows retained after cleaning). The "hesitant fuzzy" component recomputes size, balance, and feature scores across multiple bootstrap resamples of the dataset, producing a range of plausible values rather than a single fixed number. The final ranking score is the weighted average of these criteria **minus** a penalty for resampling volatility — ensuring a dataset with an unstable signal ranks below an equally scored but more consistent one.

### 3. Model Training
- Train/Test split (80/20), stratified by target class
- Feature standardization using `StandardScaler`
- Class-weight-balanced Logistic Regression classifier to prevent majority-class bias on imbalanced clinical data
- Model evaluation using test-split accuracy, **5-fold cross-validation accuracy**, weighted F1-score, and confusion matrix (with CV accuracy serving as the primary reliability benchmark)

### 4. Risk Prediction
- Dynamically generates dropdown selectors for categorical variables and median-initialized numeric inputs for clinical biomarkers
- Computes calibrated risk probability (`predict_proba`) for the target condition
- Categorizes patients into **Low Risk (< 30%)**, **Moderate Risk (30%–60%)**, and **High Risk (≥ 60%)** tiers with actionable clinical guidance

## 🛠️ Technologies Used
- **Python 3**
- **Streamlit**
- **Pandas & NumPy**
- **Scikit-learn**
- **Matplotlib & Seaborn**
## 🌐 Live Demo
Interactive web application deployed using Streamlit Cloud.
👉 https://healthcare-ml-project-gvskcbxdfc37z84spyouwd.streamlit.app/
