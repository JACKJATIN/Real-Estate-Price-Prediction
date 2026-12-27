"""Leakage-aware model evaluation and the production Delhi price pipeline."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import (
    AMENITY_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET,
)
from .data import load_listings


def make_preprocessor():
    """Build preprocessing inside the model so train and serve stay identical."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ])
    amenities = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
    ])
    locations = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("amenities", amenities, AMENITY_FEATURES),
        ("location", locations, CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)


def candidate_models():
    """Compare standalone trees, boosting, and a measured equal-weight ensemble."""
    estimators = {
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.8,
            n_jobs=2, random_state=42,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.8,
            n_jobs=2, random_state=42,
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42,
        ),
    }
    candidates = {
        name: TransformedTargetRegressor(
            regressor=Pipeline([
                ("preprocess", make_preprocessor()),
                ("regressor", estimator),
            ]),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        for name, estimator in estimators.items()
    }
    # Each voting member gets its own preprocessing pipeline. The ensemble is
    # scored on the same held-out rows as every standalone candidate; it is not
    # assumed to be better just because it combines several models.
    voters = [
        (name.lower().replace(" ", "_"), Pipeline([
            ("preprocess", make_preprocessor()),
            ("regressor", estimator),
        ]))
        for name, estimator in estimators.items()
    ]
    candidates["Voting Ensemble (equal weight)"] = TransformedTargetRegressor(
        regressor=VotingRegressor(estimators=voters),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return candidates


def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = predicted - actual
    absolute_errors = np.abs(errors)
    absolute_percentage_errors = absolute_errors / np.maximum(actual, 1.0)
    return {
        "mae_rupees": float(mean_absolute_error(actual, predicted)),
        "median_absolute_error_rupees": float(median_absolute_error(actual, predicted)),
        "p80_absolute_error_rupees": float(np.quantile(absolute_errors, 0.80)),
        "rmse_rupees": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "mean_signed_error_rupees": float(np.mean(errors)),
        "median_absolute_percentage_error_pct": float(np.median(absolute_percentage_errors) * 100),
        "p80_absolute_percentage_error_pct": float(np.quantile(absolute_percentage_errors, 0.80) * 100),
    }


def evaluate_candidates(frame):
    """Evaluate duplicate-weighted training on one representative per listing.

    All copies of an identical full row are kept together in a fold, and each
    unique full row is scored once. Training folds retain the source copies so
    the evaluation does not assume identical rows are erroneous duplicates.
    """
    frame = frame.reset_index(drop=True)
    X = frame[FEATURES]
    y = frame[TARGET].astype(float)
    group_ids = pd.util.hash_pandas_object(frame[FEATURES + [TARGET]], index=False).to_numpy()
    representative_indices = np.flatnonzero(
        ~frame.duplicated(subset=FEATURES + [TARGET], keep="first").to_numpy()
    )
    unique_frame = frame.iloc[representative_indices]
    unique_group_ids = group_ids[representative_indices]
    unique_y = unique_frame[TARGET].astype(float)
    price_bands = pd.qcut(unique_y, q=10, labels=False, duplicates="drop")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    unique_folds = list(
        splitter.split(unique_frame[FEATURES], price_bands, groups=unique_group_ids)
    )
    folds = []
    for train_unique, test_unique in unique_folds:
        train_groups = unique_group_ids[train_unique]
        train_indices = np.flatnonzero(np.isin(group_ids, train_groups))
        test_indices = representative_indices[test_unique]
        folds.append((train_indices, test_indices))

    names = ["Median baseline", *candidate_models().keys()]
    out_of_fold = {name: np.full(len(unique_frame), np.nan, dtype=float) for name in names}
    fold_metrics = {name: [] for name in names}
    for fold_index, (train_unique, test_unique) in enumerate(unique_folds):
        train_indices, test_indices = folds[fold_index]
        X_test = unique_frame.iloc[test_unique][FEATURES]
        y_test = unique_y.iloc[test_unique]
        baseline = DummyRegressor(strategy="median").fit(X.iloc[train_indices], y.iloc[train_indices])
        fold_predictions = {
            "Median baseline": baseline.predict(X_test),
        }
        for name, estimator in candidate_models().items():
            estimator.fit(X.iloc[train_indices], y.iloc[train_indices])
            fold_predictions[name] = estimator.predict(X_test)

        for name, predictions in fold_predictions.items():
            out_of_fold[name][test_unique] = predictions
            fold_metrics[name].append(_metrics(y_test, predictions))

    results = {}
    for name in names:
        per_fold_mae = [metric["mae_rupees"] for metric in fold_metrics[name]]
        log_residuals = np.log1p(unique_y.to_numpy()) - np.log1p(out_of_fold[name])
        lower_log_offset, upper_log_offset = np.quantile(log_residuals, [0.10, 0.90])
        interval_coverage = np.mean(
            (log_residuals >= lower_log_offset) & (log_residuals <= upper_log_offset)
        )
        results[name] = {
            "out_of_fold_metrics": _metrics(unique_y, out_of_fold[name]),
            "mean_fold_mae_rupees": float(np.mean(per_fold_mae)),
            "std_fold_mae_rupees": float(np.std(per_fold_mae)),
            "approximate_80_percent_log_price_interval": {
                "lower_log_residual_quantile": float(lower_log_offset),
                "upper_log_residual_quantile": float(upper_log_offset),
                "empirical_oof_coverage_pct": float(interval_coverage * 100),
            },
            "fold_metrics": fold_metrics[name],
        }
    return results, folds


def train_and_save(data_path=None, model_path=None, metrics_path=None):
    """Evaluate candidates, refit the MAE winner on all rows, and persist it."""
    frame = load_listings(data_path) if data_path else load_listings()
    model_path = Path(model_path or MODEL_PATH)
    metrics_path = Path(metrics_path or METRICS_PATH)
    results, folds = evaluate_candidates(frame)
    # Keep the median baseline eligible: a more complex model should only ship
    # when it improves held-out MAE over the no-skill reference.
    winner = min(results, key=lambda name: results[name]["mean_fold_mae_rupees"])
    if winner == "Median baseline":
        production_model = DummyRegressor(strategy="median")
    else:
        production_model = candidate_models()[winner]
    production_model.fit(frame[FEATURES], frame[TARGET].astype(float))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Store the model and its metadata as one artifact. The app never rebuilds
    # encoders or imputers independently, preventing training/serving drift.
    bundle = {
        "model": production_model,
        "model_name": winner,
        "features": FEATURES,
        "prediction_interval_80": results[winner]["approximate_80_percent_log_price_interval"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    dump(bundle, model_path, compress=3)
    with open(data_path or DATA_PATH, "rb") as source:
        data_sha256 = hashlib.sha256(source.read()).hexdigest()

    report = {
        "city": "Delhi",
        "rows_used": int(len(frame)),
        "exact_listing_groups": int(pd.Series(pd.util.hash_pandas_object(frame[FEATURES + [TARGET]], index=False)).nunique()),
        "unique_rows_scored": int(frame[FEATURES + [TARGET]].drop_duplicates().shape[0]),
        "exact_duplicate_rows_retained_for_training": int(
            len(frame) - frame[FEATURES + [TARGET]].drop_duplicates().shape[0]
        ),
        "fold_count": len(folds),
        "train_rows_per_fold": [int(len(train)) for train, _ in folds],
        "validation_rows_per_fold": [int(len(test)) for _, test in folds],
        "validation_method": "5-fold StratifiedGroupKFold on unique full rows, stratified by price band; training folds retain exact row copies, while each unique validation row is scored once",
        "selection_metric": "mean cross-validation MAE in rupees",
        "selected_model": winner,
        "selected_model_oof_metrics": results[winner]["out_of_fold_metrics"],
        "selected_model_approximate_80_percent_interval": results[winner]["approximate_80_percent_log_price_interval"],
        "median_baseline_oof_metrics": results["Median baseline"]["out_of_fold_metrics"],
        "all_candidate_cross_validation_metrics": results,
        "data_sha256": data_sha256,
        "trained_at_utc": bundle["trained_at_utc"],
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_model_bundle(path=None):
    """Load the deployment artifact with a helpful build-step error."""
    path = path or MODEL_PATH
    if not path.exists():
        raise RuntimeError(
            f"Model artifact not found at {path}. Run `python pretrain_and_save.py` "
            "during the build step before starting the web server."
        )
    bundle = load(path)
    if "model" not in bundle or "model_name" not in bundle:
        raise RuntimeError(f"Model artifact at {path} has an unsupported format; retrain it.")
    return bundle
