# Import libraries

import pandas as pd
import joblib
import numpy as np

from scipy.sparse import issparse


class PredictionPipeline:

    def __init__(self, config):

        self.config = config

        # Load model and preprocessor only once

        self.model = self.load_model()

        self.preprocessor = self.load_preprocessor()

        # Get transformed feature names

        self.feature_names = (
            self.preprocessor.get_feature_names_out()
        )

        # Verify feature names and ordering

        if not np.array_equal(
            self.feature_names,
            self.model.feature_names_in_
        ):

            raise ValueError(
                "Preprocessor and model feature names "
                "or ordering do not match."
            )

    # LOAD MODEL

    def load_model(self):

        model = joblib.load(
            self.config.model_path
        )

        return model

    # LOAD PREPROCESSOR

    def load_preprocessor(self):

        preprocessor = joblib.load(
            self.config.preprocessor_unscaled_path
        )

        return preprocessor

    # MAKE PREDICTION

    def predict(self, input_data):

        # Convert user input into DataFrame

        input_df = pd.DataFrame([input_data])

        # Apply the SAME preprocessing used during
        # model training i.e., unscaled data

        transformed_input = (
            self.preprocessor.transform(
                input_df
            )
        )

        # Convert sparse matrix to dense array if needed

        if issparse(transformed_input):

            transformed_input = (
                transformed_input.toarray()
            )

        # Convert transformed data into a DataFrame
        # with the correct feature names

        transformed_df = pd.DataFrame(
            transformed_input,
            columns=self.feature_names
        )

        # Make prediction

        prediction = self.model.predict(
            transformed_df
        )[0]

        # Get prediction probability

        if hasattr(self.model, "predict_proba"):

            probability = self.model.predict_proba(
                transformed_df
            )[0][1]

        else:

            probability = None

        return prediction, probability