"""
=========================================================
CyberShield AI
Configuration File
=========================================================
"""

import os

# =========================================================
# Project Paths
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(BASE_DIR, "reports")

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# =========================================================
# Dataset Paths
# =========================================================

TRAIN_DATASET = os.path.join(
    DATASET_DIR,
    "UNSW_NB15_training-set.csv"
)

TEST_DATASET = os.path.join(
    DATASET_DIR,
    "UNSW_NB15_testing-set.csv"
)

# =========================================================
# Model Output
# =========================================================

BEST_MODEL = os.path.join(
    MODEL_DIR,
    "best_model.pkl"
)

# =========================================================
# Training Parameters
# =========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

CV = 5

N_JOBS = -1

# =========================================================
# Models To Train
# =========================================================

MODELS = [

    "Logistic Regression",

    "Decision Tree",

    "Random Forest",

    "Extra Trees",

    "Gradient Boosting",

    "AdaBoost",

    "CatBoost"

]

# =========================================================
# Create Directories
# =========================================================

os.makedirs(MODEL_DIR, exist_ok=True)

os.makedirs(REPORT_DIR, exist_ok=True)

os.makedirs(UPLOAD_DIR, exist_ok=True)