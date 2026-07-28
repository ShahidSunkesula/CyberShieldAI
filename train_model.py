"""
=========================================================
CyberShield AI
Multi-Model Training Engine
=========================================================
"""

import os
import json
import time
import joblib
import warnings
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    TRAIN_DATASET,
    TEST_DATASET,
    MODEL_DIR,
    REPORT_DIR,
    BEST_MODEL,
    RANDOM_STATE,
)

from preprocess import DataPreprocessor

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

# ---------------- Models ---------------- #

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)

from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

# =========================================================
# Create Report Folder
# =========================================================

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# =========================================================
# Build Preprocessing Pipeline
# =========================================================

def build_preprocessor(categorical_features, numerical_features):
    """
    Create ColumnTransformer
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                numerical_features,
            ),

            (
                "cat",
                categorical_pipeline,
                categorical_features,
            ),
        ]
    )

    return preprocessor


# =========================================================
# Model Factory
# =========================================================

def get_models():
    """
    Returns all models.
    """

    return {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=RANDOM_STATE
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),

        "Extra Trees":
            ExtraTreesClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),

        "AdaBoost":
            AdaBoostClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=RANDOM_STATE
            ),

        "CatBoost":
            CatBoostClassifier(

                verbose=0,

                random_seed=RANDOM_STATE,

                iterations=300,

                learning_rate=0.1,

                depth=8

            ),
    }


# =========================================================
# Save Model
# =========================================================

def save_model(model, model_name):
    """
    Save trained model.
    """

    path = os.path.join(
        MODEL_DIR,
        f"{model_name}.pkl"
    )

    joblib.dump(model, path)


# =========================================================
# Save Classification Report
# =========================================================

def save_report(report, model_name):

    file_path = os.path.join(
        REPORT_DIR,
        f"{model_name}_classification_report.txt"
    )

    with open(file_path, "w") as file:
        file.write(report)


# =========================================================
# Save Confusion Matrix
# =========================================================

def save_confusion_matrix(
        model,
        X_test,
        y_test,
        model_name,
):

    fig, ax = plt.subplots(figsize=(12, 10))

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        xticks_rotation=90,
        ax=ax,
        colorbar=False,
    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            REPORT_DIR,
            f"{model_name}_confusion_matrix.png"
        )

    )

    plt.close()
# =========================================================
# Train All Models
# =========================================================

def train_models():

    print("=" * 70)
    print("Loading Dataset...")
    print("=" * 70)

    processor = DataPreprocessor()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_features,
        numerical_features,
    ) = processor.prepare_training_data(
        TRAIN_DATASET,
        TEST_DATASET,
    )

    preprocessor = build_preprocessor(
        categorical_features,
        numerical_features,
    )

    models = get_models()

    results = []

    best_model = None
    best_pipeline = None
    best_score = 0

    print("\nTraining Started...\n")

    for model_name, model in models.items():

        print("-" * 60)
        print(f"Training : {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model),
            ]
        )

        # ----------------------------
        # Training
        # ----------------------------

        start_train = time.time()

        pipeline.fit(
            X_train,
            y_train,
        )

        end_train = time.time()

        training_time = end_train - start_train

        # ----------------------------
        # Prediction
        # ----------------------------

        start_predict = time.time()

        predictions = pipeline.predict(
            X_test
        )

        end_predict = time.time()

        prediction_time = end_predict - start_predict

        # ----------------------------
        # Metrics
        # ----------------------------

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

        print(f"Training Time  : {training_time:.2f} sec")
        print(f"Prediction Time: {prediction_time:.2f} sec")

        # ----------------------------
        # Save Model
        # ----------------------------

        save_model(
            pipeline,
            model_name,
        )

        # ----------------------------
        # Save Report
        # ----------------------------

        report = classification_report(
            y_test,
            predictions,
            zero_division=0,
        )

        save_report(
            report,
            model_name,
        )

        # ----------------------------
        # Save Confusion Matrix
        # ----------------------------

        save_confusion_matrix(
            pipeline,
            X_test,
            y_test,
            model_name,
        )

        # ----------------------------
        # Store Results
        # ----------------------------

        results.append(

            {

                "Model": model_name,

                "Accuracy": accuracy,

                "Precision": precision,

                "Recall": recall,

                "F1 Score": f1,

                "Training Time": training_time,

                "Prediction Time": prediction_time,

            }

        )

        # ----------------------------
        # Best Model
        # ----------------------------

        if f1 > best_score:

            best_score = f1

            best_model = model_name

            best_pipeline = pipeline

        print()

    print("=" * 70)
    print("Training Completed")
    print("=" * 70)

    return (
        results,
        best_model,
        best_pipeline,
        best_score,
    )
# =========================================================
# Save Model Comparison
# =========================================================

def save_model_comparison(results):

    df = pd.DataFrame(results)

    df = df.sort_values(
        by="F1 Score",
        ascending=False
    )

    csv_path = os.path.join(
        REPORT_DIR,
        "model_comparison.csv"
    )

    df.to_csv(csv_path, index=False)

    return df


# =========================================================
# Save Comparison Chart
# =========================================================

def save_comparison_chart(df):

    plt.figure(figsize=(12, 6))

    plt.bar(
        df["Model"],
        df["F1 Score"]
    )

    plt.xticks(rotation=20)

    plt.ylabel("Weighted F1 Score")

    plt.title("Model Comparison")

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            REPORT_DIR,
            "model_comparison.png"
        )

    )

    plt.close()


# =========================================================
# Save Feature Importance
# =========================================================

def save_feature_importance(
        pipeline,
        feature_names,
        model_name
):

    model = pipeline.named_steps["classifier"]

    if not hasattr(model, "feature_importances_"):
        return

    try:

        preprocessor = pipeline.named_steps["preprocessor"]

        transformed_names = (
            preprocessor.get_feature_names_out()
        )

        importance = pd.DataFrame({

            "Feature": transformed_names,

            "Importance": model.feature_importances_

        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        importance.to_csv(

            os.path.join(
                REPORT_DIR,
                f"{model_name}_feature_importance.csv"
            ),

            index=False

        )

    except Exception as e:

        print(
            f"Feature importance skipped for {model_name}: {e}"
        )


# =========================================================
# Save Training Summary
# =========================================================

def save_training_summary(

        best_model,

        best_score,

        results

):

    summary = {

        "Best Model": best_model,

        "Best Weighted F1 Score": round(best_score, 4),

        "Models Trained": len(results)

    }

    with open(

        os.path.join(
            REPORT_DIR,
            "training_summary.json"
        ),

        "w"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )


# =========================================================
# Main Function
# =========================================================

def main():

    (

        results,

        best_model,

        best_pipeline,

        best_score,

    ) = train_models()

    comparison_df = save_model_comparison(
        results
    )

    save_comparison_chart(
        comparison_df
    )

    # Save best model

    joblib.dump(

        best_pipeline,

        BEST_MODEL

    )

    # Save feature importance
    # (Only supported by tree models)

    try:

        transformed_names = (

            best_pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()

        )

        save_feature_importance(

            best_pipeline,

            transformed_names,

            best_model

        )

    except Exception:

        pass

    save_training_summary(

        best_model,

        best_score,

        results

    )

    # Save Best Model Name

    with open(

        os.path.join(
            REPORT_DIR,
            "best_model.txt"
        ),

        "w"

    ) as file:

        file.write(best_model)

    print("\n")

    print("=" * 70)

    print("Training Finished Successfully")

    print("=" * 70)

    print(f"Best Model : {best_model}")

    print(f"Weighted F1 Score : {best_score:.4f}")

    print()

    print("Reports Saved To :")

    print(REPORT_DIR)

    print()

    print("Models Saved To :")

    print(MODEL_DIR)

    print("=" * 70)


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":

    main()