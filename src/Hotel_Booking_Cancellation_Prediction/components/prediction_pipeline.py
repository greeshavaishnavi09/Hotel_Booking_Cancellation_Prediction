# Import libraries

import pandas as pd
import joblib


class PredictionPipeline:

    def __init__(self, config):

        self.config = config

        # Load model and preprocessor only once

        self.model = self.load_model()

        self.preprocessor = self.load_preprocessor()

    # LOAD MODEL

    def load_model(self):

        model = joblib.load(self.config.model_path)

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

        # Make prediction

        prediction = self.model.predict(
            transformed_input
        )[0]

        # Get prediction probability

        if hasattr(self.model, "predict_proba"):

            probability = self.model.predict_proba(
                transformed_input
            )[0][1]

        else:

            probability = None

        return prediction, probability