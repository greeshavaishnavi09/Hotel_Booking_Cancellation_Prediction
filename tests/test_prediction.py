import math
from pathlib import Path

from Hotel_Booking_Cancellation_Prediction.pipeline.stage_06_predictionpipeline import (
    PredictionPipelineTrainingPipeline
)


# Test 1: Check required model artifacts

def test_model_artifacts():

    model_path = Path(
        "artifacts/model_trainer/model.pkl"
    )

    preprocessor_path = Path(
        "artifacts/data_transformation/preprocessor_unscaled.pkl"
    )

    assert model_path.is_file(), "Model file is missing"

    assert preprocessor_path.is_file(), "Preprocessor file is missing"


# Test 2: Test the complete prediction pipeline

def test_prediction_pipeline():

    input_data = {
        "hotel": "Resort Hotel",
        "lead_time": 50,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 27,
        "arrival_date_day_of_month": 10,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 3,
        "adults": 2,
        "children": 0.0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "deposit_type": "No Deposit",
        "agent": 9.0,
        "company": 0.0,
        "customer_type": "Transient",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "booking_changes": 0,
        "days_in_waiting_list": 0,
        "adr": 100.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
        "total_nights": 4,
        "total_guests": 2
    }

    pipeline = PredictionPipelineTrainingPipeline()

    prediction, probability = pipeline.main(input_data)

    assert prediction in [0, 1]

    assert probability is not None

    assert math.isfinite(probability)

    assert 0 <= probability <= 1