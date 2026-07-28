"""
=========================================================
CyberShield AI
Prediction Module
=========================================================
"""

import os
import joblib
import pandas as pd

from config import (
    BEST_MODEL,
    UPLOAD_DIR
)

from preprocess import DataPreprocessor


class CyberShieldPredictor:

    def __init__(self):

        if not os.path.exists(BEST_MODEL):
            raise FileNotFoundError(
                "Best model not found. Please train the models first."
            )

        self.model = joblib.load(BEST_MODEL)

        self.processor = DataPreprocessor()

    # -----------------------------------------------------
    # Load Uploaded Dataset
    # -----------------------------------------------------

    def load_dataset(self, file_path):

        return pd.read_csv(file_path)

    # -----------------------------------------------------
    # Predict
    # -----------------------------------------------------

    def predict(self, dataframe):

        original_df = dataframe.copy()

        # Store actual attack labels if available
        actual_attack = None

        if "attack_cat" in dataframe.columns:
            actual_attack = dataframe["attack_cat"]

        # Preprocess
        processed_df = self.processor.prepare_uploaded_dataset(
            dataframe
        )

        # Predict
        predictions = self.model.predict(processed_df)

        # Add prediction column
        original_df["Predicted Attack"] = predictions

        # Compare if actual label exists
        if actual_attack is not None:

            original_df["Status"] = (
                actual_attack == predictions
            )

            original_df["Status"] = original_df["Status"].map(
                {
                    True: "✅ Correct",
                    False: "❌ Wrong"
                }
            )

        return original_df

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    def generate_summary(self, dataframe):

        attack_counts = dataframe[
            "Predicted Attack"
        ].value_counts().to_dict()

        total_records = len(dataframe)

        normal = attack_counts.get("Normal", 0)

        attack = total_records - normal

        summary = {

            "Total Records": total_records,

            "Normal Traffic": normal,

            "Attack Traffic": attack,

            "Attack Distribution": attack_counts

        }

        # Calculate accuracy if available
        if "Status" in dataframe.columns:

            correct = (
                dataframe["Status"] == "✅ Correct"
            ).sum()

            summary["Accuracy"] = round(
                (correct / total_records) * 100,
                2
            )

        return summary

    # -----------------------------------------------------
    # Save Prediction
    # -----------------------------------------------------

    def save_prediction(self, dataframe):

        output_file = os.path.join(
            UPLOAD_DIR,
            "prediction_result.csv"
        )

        dataframe.to_csv(
            output_file,
            index=False
        )

        return output_file


# ---------------------------------------------------------
# Testing
# ---------------------------------------------------------

if __name__ == "__main__":

    predictor = CyberShieldPredictor()

    sample = input(
        "Enter dataset path: "
    )

    df = predictor.load_dataset(sample)

    result = predictor.predict(df)

    summary = predictor.generate_summary(result)

    output = predictor.save_prediction(result)

    print("\nPrediction Completed\n")

    print(summary)

    print("\nSaved to:\n")

    print(output)