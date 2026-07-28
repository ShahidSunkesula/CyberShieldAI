"""
=========================================================
CyberShield AI
Data Preprocessing Module
=========================================================
"""

import pandas as pd


class DataPreprocessor:
    """
    Handles dataset loading and preprocessing.
    """

    def __init__(self):

        self.target_column = "attack_cat"

        self.drop_columns = ["id", "label"]

    # ------------------------------------------------------
    # Load CSV
    # ------------------------------------------------------

    def load_dataset(self, file_path):

        return pd.read_csv(file_path)

    # ------------------------------------------------------
    # Clean Dataset
    # ------------------------------------------------------

    def clean_dataset(self, df):

        df = df.copy()

        # Remove unwanted columns
        columns = [
            c for c in self.drop_columns
            if c in df.columns
        ]

        df.drop(columns=columns, inplace=True)

        # Fill categorical missing values
        categorical_columns = df.select_dtypes(
            include=["object", "string"]
        ).columns

        for column in categorical_columns:

            df[column] = df[column].fillna("Unknown")

        # Fill numerical missing values
        numerical_columns = df.select_dtypes(
            include=["number"]
        ).columns

        for column in numerical_columns:

            df[column] = df[column].fillna(
                df[column].median()
            )

        return df

    # ------------------------------------------------------
    # Detect Feature Types
    # ------------------------------------------------------

    def get_feature_types(self, dataframe):

        categorical_features = dataframe.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        numerical_features = dataframe.select_dtypes(
            include=["number"]
        ).columns.tolist()

        if self.target_column in categorical_features:

            categorical_features.remove(self.target_column)

        return categorical_features, numerical_features

    # ------------------------------------------------------
    # Split Features and Target
    # ------------------------------------------------------

    def split_features_target(self, dataframe):

        X = dataframe.drop(
            columns=[self.target_column]
        )

        y = dataframe[self.target_column]

        return X, y

    # ------------------------------------------------------
    # Training Data
    # ------------------------------------------------------

    def prepare_training_data(
            self,
            train_path,
            test_path):

        train_df = self.load_dataset(train_path)

        test_df = self.load_dataset(test_path)

        train_df = self.clean_dataset(train_df)

        test_df = self.clean_dataset(test_df)

        X_train, y_train = self.split_features_target(
            train_df
        )

        X_test, y_test = self.split_features_target(
            test_df
        )

        categorical_features, numerical_features = \
            self.get_feature_types(X_train)

        return (

            X_train,

            X_test,

            y_train,

            y_test,

            categorical_features,

            numerical_features

        )

    # ------------------------------------------------------
    # Uploaded Dataset
    # ------------------------------------------------------

    def prepare_uploaded_dataset(self, dataframe):

        dataframe = self.clean_dataset(dataframe)

        if self.target_column in dataframe.columns:

            dataframe = dataframe.drop(
                columns=[self.target_column]
            )

        return dataframe


# ------------------------------------------------------
# Testing
# ------------------------------------------------------

if __name__ == "__main__":

    from config import TRAIN_DATASET
    from config import TEST_DATASET

    processor = DataPreprocessor()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        categorical,
        numerical
    ) = processor.prepare_training_data(
        TRAIN_DATASET,
        TEST_DATASET
    )

    print("=" * 50)

    print("Training Shape :", X_train.shape)

    print("Testing Shape  :", X_test.shape)

    print()

    print("Categorical Features :", len(categorical))

    print("Numerical Features   :", len(numerical))

    print("=" * 50)