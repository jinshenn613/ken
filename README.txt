================================================================================
BMDS2003 DATA SCIENCE ASSIGNMENT — CREDIT RISK ANALYTICS （RiskLens）
Programme / Group: RDS2S1/G2
Dataset: UCI Default of Credit Card Clients (N = 30,000, 23 Predictors + DEFAULT)
================================================================================

1. PROJECT DIRECTORY STRUCTURE
--------------------------------------------------------------------------------
RDS2S1_G2-<TeamReference>_Code/
├── app/
│   ├── app.py                     # Interactive Streamlit risk intelligence prototype
│   ├── model_ann.joblib           # Pre-trained Tuned Artificial Neural Network
│   ├── model_dt.joblib            # Pre-trained Tuned Decision Tree
│   ├── model_knn.joblib           # Pre-trained Tuned K-Nearest Neighbour
│   └── model_nb.joblib            # Pre-trained Tuned Gaussian Naive Bayes
├── data/
│   ├── raw/
│   │   └── default of credit card clients.xls   # Immutable original UCI dataset
│   └── processed/
│       └── credit_card_cleaned.csv              # Cleaned dataset (30,000 x 24)
├── notebooks/
│   ├── 02_preprocessing.ipynb          # Task 2: Data inspection, cleaning & export
│   ├── 03_eda.ipynb                    # Task 3: Descriptive statistics & EDA figures
|   ├── 04_modelling.ipynb              Shared model training & pre-trained artefact export
|   ├── 05_statistical_inference.ipynb  Combined statistical inference overview
│   ├── task4_member1_dt.ipynb          # Task 4 (Chan Hua Xun): Decision Tree Classifier
│   ├── task4_member2_gnb.ipynb         # Task 4 (Chen Zi Kian): Gaussian Naive Bayes
│   ├── task4_member3_knn.ipynb         # Task 4 (Chia Shi Ken): K-Nearest Neighbour
│   ├── task4_member4_ann.ipynb         # Task 4 (Hector Ho Rze Jun): Artificial Neural Network
│   ├── task5_member1_stat.ipynb        # Task 5 (Chan Hua Xun): Credit Limit Welch's t-Test
│   ├── task5_member2_stat.ipynb        # Task 5 (Chen Zi Kian): Payment Delay Two-Prop Z-Test
│   ├── task5_member3_stat.ipynb        # Task 5 (Chia Shi Ken): Education Chi-Square & Cramer's V
│   └── task5_member4_stat.ipynb        # Task 5 (Hector Ho Rze Jun): Population Default Rate Wilson CI
├── requirements.txt                    # Python package dependencies
└── README.txt                          # Execution instructions

2. ENVIRONMENT SETUP
--------------------------------------------------------------------------------
Ensure Python 3.9 or higher is installed. Open a terminal in the project root
folder and install all required dependencies:

    pip install -r requirements.txt

3. STEP-BY-STEP EXECUTION GUIDE
--------------------------------------------------------------------------------
Step 1 — Data Preparation (Task 2):
    Open and run `notebooks/02_preprocessing.ipynb` to audit the raw Excel file
    in `data/raw/` and generate `data/processed/credit_card_cleaned.csv`.

Step 2 — Exploratory Data Analysis (Task 3):
    Open and run `notebooks/03_eda.ipynb` to reproduce Table 3.1 and Figures 1–5.

Step 3 — Individual Machine Learning Models (Task 4):
    Run the four individual modelling notebooks (`task4_member1_dt.ipynb` through
    `task4_member4_ann.ipynb`). Each notebook uses a stratified 80/20 train-test
    split (random_state=42) and 5-Fold Cross-Validation inside a leak-free
    scikit-learn Pipeline, exporting `.joblib` artefacts into `app/`.

Step 4 — Individual Statistical Inference (Task 5):
    Run `task5_member1_stat.ipynb` through `task5_member4_stat.ipynb` to reproduce
    all hypothesis tests, confidence intervals, and diagnostic plots.

Step 5 — Launch the Interactive Deployment Prototype (Task 1 / Deployment):
    From the project root directory, run:

        streamlit run app/app.py

    The web application will open automatically in your default browser at
    http://localhost:8501.
================================================================================