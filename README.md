# T2DM Osteoporosis Risk Calculator (Streamlit Web App)

An interpretable machine learning clinical decision aid for osteoporosis risk stratification in patients with Type 2 Diabetes Mellitus (T2DM), accompanying the manuscript:

> *Development and External Validation of an Interpretable Machine Learning Model for Predicting Osteoporosis Risk in Patients with Type 2 Diabetes Mellitus*

## Features
- **7-Variable Logistic Regression Model** (`Sex`, `Age`, `BMI`, `P`, `ALB`, `HGB`, `LHR`), matching the manuscript's exact internal validation metrics (`AUC = 0.876`, `Brier score = 0.113`, locked cutoff = `0.37`) and external NHANES performance (`AUC = 0.757`, `Brier score = 0.058`).
- **Exact Probability-Scale SHAP Explanations**: Interactive waterfall and directional attribution plots computed deterministically across all $2^7 = 128$ feature coalitions in <1 ms.
- **Clinical Usability**: Automatic BMI calculator (from height & weight), automatic LHR calculator (from lymphocyte count & HDL-C), US-to-SI unit conversion reference, 1-click demo presets, and batch CSV prediction.
- **Privacy-Preserving**: Zero raw patient records are included in this repository—only model coefficients and 100 anonymized probability-decile-stratified summary centroids (`model_artifacts.json`).

## Local Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Free Deployment on Streamlit Community Cloud
1. Create a new public GitHub repository (e.g., `t2dm-osteoporosis-calculator`).
2. Upload all files inside this folder (`app.py`, `model_artifacts.json`, `requirements.txt`, `README.md`, and `.streamlit/config.toml`).
3. Visit [https://share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
4. Select your repository, branch (`main`), and main file path (`app.py`), then click **Deploy!**.
5. Once live, copy your permanent URL (e.g., `https://t2dm-osteoporosis-calculator.streamlit.app`) and paste it into the manuscript's Abstract and Introduction.
