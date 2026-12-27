"""Delhi listing loading and input validation shared by training and Flask."""

import numpy as np
import pandas as pd

from .config import (
    AMENITY_FEATURES,
    DATA_PATH,
    FEATURES,
    MAX_AREA_SQFT,
    MAX_BEDROOMS,
    MIN_AREA_SQFT,
    MIN_BEDROOMS,
    TARGET,
    UNKNOWN_AMENITY_SENTINEL,
)


def load_listings(path=DATA_PATH):
    """Read and validate the Delhi training data without silently dropping rows."""
    frame = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing_columns = sorted(set(required) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing_columns)}")

    frame = frame[required].copy()
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame["Area"] = pd.to_numeric(frame["Area"], errors="coerce")
    frame["No. of Bedrooms"] = pd.to_numeric(frame["No. of Bedrooms"], errors="coerce")
    frame["Resale"] = pd.to_numeric(frame["Resale"], errors="coerce")
    frame[AMENITY_FEATURES] = frame[AMENITY_FEATURES].apply(pd.to_numeric, errors="coerce")
    frame["Location"] = frame["Location"].astype("string").str.strip()
    frame["Location"] = frame["Location"].replace("", pd.NA)

    # A missing target cannot train a regressor. Invalid feature values are left
    # for the fitted imputers, but rows without a price or location are unusable.
    frame = frame.dropna(subset=[TARGET, "Location"])
    frame = frame.loc[(frame[TARGET] > 0) & (frame["Area"] > 0)].copy()
    # A plain Python string column is accepted consistently by supported
    # scikit-learn versions and keeps the one-hot encoder's category type stable.
    frame["Location"] = frame["Location"].astype(str)
    frame[AMENITY_FEATURES] = frame[AMENITY_FEATURES].replace(UNKNOWN_AMENITY_SENTINEL, np.nan)
    if frame.empty:
        raise ValueError(f"No usable listings found in {path}")
    return frame.reset_index(drop=True)


def validate_prediction_input(values):
    """Return a one-row frame after applying the web form's domain checks."""
    row = dict(values)
    row["Area"] = float(row["Area"])
    row["No. of Bedrooms"] = int(row["No. of Bedrooms"])
    row["Resale"] = int(row["Resale"])
    row["Location"] = str(row["Location"]).strip()

    if not np.isfinite(row["Area"]) or not MIN_AREA_SQFT <= row["Area"] <= MAX_AREA_SQFT:
        raise ValueError(f"Area must be between {MIN_AREA_SQFT:,} and {MAX_AREA_SQFT:,} sq ft, the range covered by this Delhi dataset.")
    if not MIN_BEDROOMS <= row["No. of Bedrooms"] <= MAX_BEDROOMS:
        raise ValueError(f"Bedrooms must be between {MIN_BEDROOMS} and {MAX_BEDROOMS}, the range covered by this Delhi dataset.")
    if row["Resale"] not in (0, 1):
        raise ValueError("Choose a valid resale option.")
    if not row["Location"]:
        raise ValueError("Choose a Delhi location.")

    for column in AMENITY_FEATURES:
        try:
            value = int(row.get(column, 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid value for {column}.") from exc
        if value not in (0, 1):
            raise ValueError(f"Invalid value for {column}.")
        row[column] = value

    return pd.DataFrame([{column: row[column] for column in FEATURES}])
