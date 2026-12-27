"""Shared data and artifact settings for training and serving."""

from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.getenv("DELHI_DATA_PATH", PROJECT_ROOT / "Delhi.csv"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "delhi_price_pipeline.joblib"))
METRICS_PATH = MODEL_PATH.with_suffix(".metrics.json")

TARGET = "Price"
NUMERIC_FEATURES = ["Area", "No. of Bedrooms", "Resale"]
AMENITY_FEATURES = [
    "MaintenanceStaff", "Gymnasium", "SwimmingPool", "LandscapedGardens",
    "JoggingTrack", "RainWaterHarvesting", "IndoorGames", "ShoppingMall",
    "Intercom", "SportsFacility", "ATM", "ClubHouse", "School", "24X7Security",
    "PowerBackup", "CarParking", "StaffQuarter", "Cafeteria", "MultipurposeRoom",
    "Hospital", "WashingMachine", "Gasconnection", "AC", "Wifi",
    "Children'splayarea", "LiftAvailable", "BED", "VaastuCompliant", "Microwave",
    "GolfCourse", "TV", "DiningTable", "Sofa", "Wardrobe", "Refrigerator",
]
CATEGORICAL_FEATURES = ["Location"]
FEATURES = NUMERIC_FEATURES + AMENITY_FEATURES + CATEGORICAL_FEATURES

# The source marks unreported amenity values with 9. This sentinel is only
# interpreted for amenities; a 9-bedroom home remains a legitimate numeric value.
UNKNOWN_AMENITY_SENTINEL = 9
# The bounds match the observed range in this checked-in Delhi training set.
# Predictions outside training support are rejected instead of extrapolated.
MIN_AREA_SQFT = 200
MAX_AREA_SQFT = 16000
MIN_BEDROOMS = 1
MAX_BEDROOMS = 8
