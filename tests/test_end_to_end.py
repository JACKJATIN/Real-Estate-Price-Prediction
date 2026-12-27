"""End-to-end route and pairwise feature coverage for the Delhi estimator."""

import itertools
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

os.environ.pop("GOOGLE_MAPS_API_KEY", None)
os.environ.pop("GOOGLE_MAPS_BROWSER_API_KEY", None)
os.environ.pop("GOOGLE_MAPS_GEOCODING_API_KEY", None)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

from real_estate.config import AMENITY_FEATURES, FEATURES
from real_estate.config import METRICS_PATH
from real_estate.data import load_listings
from real_estate.modeling import load_model_bundle
from real_estate.web import FORM_FIELDS, create_app


class DelhiEstimatorEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model_bundle()
        cls.listings = load_listings()
        cls.locations = sorted(cls.listings["Location"].unique().tolist())
        cls.app = create_app(cls.bundle)
        cls.app.testing = True
        cls.client = cls.app.test_client()

    def test_all_pages_and_stylesheet_render(self):
        for path in ("/", "/inputs", "/aboutus"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b'name="viewport"', response.data)
                self.assertIn(b"/static/css/site.css", response.data)

        stylesheet = self.client.get("/static/css/site.css")
        self.assertEqual(stylesheet.status_code, 200)
        for breakpoint in (b"max-width: 850px", b"max-width: 640px", b"prefers-reduced-motion"):
            self.assertIn(breakpoint, stylesheet.data)
        stylesheet.close()

    def test_saved_model_is_the_cross_validation_winner(self):
        report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        candidates = report["all_candidate_cross_validation_metrics"]
        best = min(candidates, key=lambda name: candidates[name]["mean_fold_mae_rupees"])
        self.assertEqual(self.bundle["model_name"], report["selected_model"])
        self.assertEqual(report["selected_model"], best)
        self.assertIn("Voting Ensemble (equal weight)", candidates)
        self.assertEqual(report["rows_used"], 4998)
        self.assertEqual(report["unique_rows_scored"], 4109)
        self.assertEqual(report["exact_duplicate_rows_retained_for_training"], 889)
        self.assertGreater(
            report["selected_model_approximate_80_percent_interval"]["empirical_oof_coverage_pct"],
            79,
        )
        self.assertLess(
            report["selected_model_approximate_80_percent_interval"]["empirical_oof_coverage_pct"],
            81,
        )

    def test_all_amenity_fields_are_present_and_mapped(self):
        self.assertEqual(set(FORM_FIELDS), set(AMENITY_FEATURES))
        page = self.client.get("/inputs").get_data(as_text=True)
        for form_name in FORM_FIELDS.values():
            self.assertIn(f'name="{form_name}"', page)

    def test_pairwise_combinations_of_every_binary_control(self):
        # Thirty-six binary fields have 2**36 possible assignments. A 64-row
        # orthogonal array covers all four values for every pair of controls,
        # which catches interactions without attempting billions of requests.
        binary_names = ["Resale"] + [FORM_FIELDS[name] for name in AMENITY_FEATURES]
        rows = []
        for pattern in range(64):
            row = {
                "area": str((200, 1200, 16000)[pattern % 3]),
                "bedrooms": str((1, 2, 8)[(pattern // 3) % 3]),
                "location": "Noida",
            }
            for index, field in enumerate(binary_names, start=1):
                row[field] = str((pattern & index).bit_count() % 2)
            rows.append(row)

        for index, row in enumerate(rows):
            response = self.client.post("/predict", data=row, follow_redirects=True)
            with self.subTest(pattern=index):
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"ESTIMATED LISTING PRICE", response.data)
            self.assertIn(b"Approximate 80% validation range", response.data)

        for first, second in itertools.combinations(binary_names, 2):
            coverage = {
                (int(row[first]), int(row[second]))
                for row in rows
            }
            self.assertEqual(coverage, {(0, 0), (0, 1), (1, 0), (1, 1)}, (first, second))

    def test_every_delhi_locality_encodes_and_predicts(self):
        sample = {feature: 0 for feature in AMENITY_FEATURES}
        sample.update({"Area": 1200, "No. of Bedrooms": 2, "Resale": 0})
        frame = pd.DataFrame([{**sample, "Location": location} for location in self.locations])
        predictions = self.bundle["model"].predict(frame[FEATURES])
        self.assertEqual(len(predictions), len(self.locations))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions > 0).all())

    def test_bad_area_and_unknown_locality_show_feedback(self):
        cases = (
            ({"area": "100", "bedrooms": "2", "location": "Noida"}, b"Area must be between"),
            ({"area": "1200", "bedrooms": "2", "location": "NotARealLocality"}, b"Choose a locality"),
        )
        for payload, expected_message in cases:
            response = self.client.post("/predict", data=payload, follow_redirects=True)
            self.assertEqual(response.status_code, 200)
            self.assertIn(expected_message, response.data)

    def test_map_markup_renders_when_geocoding_returns_coordinates(self):
        with patch.dict(os.environ, {
            "GOOGLE_MAPS_BROWSER_API_KEY": "browser-test-key",
            "GOOGLE_MAPS_GEOCODING_API_KEY": "server-test-key",
        }):
            with patch("real_estate.web._map_coordinates", return_value=(28.6139, 77.2090)) as geocoder:
                response = self.client.post(
                    "/predict",
                    data={"area": "1200", "bedrooms": "2", "location": "Noida"},
                )
        geocoder.assert_called_once_with("Noida", "server-test-key")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="map"', response.data)
        self.assertIn(b"callback=initMap", response.data)
        self.assertIn(b'google.maps.importLibrary("places")', response.data)
        self.assertIn(b'google.maps.importLibrary("marker")', response.data)
        self.assertIn(b'"school", "primary_school", "secondary_school", "university"', response.data)
        self.assertIn(b'"atm"', response.data)
        self.assertIn(b'"restaurant"', response.data)
        self.assertIn(b"browser-test-key", response.data)
        self.assertNotIn(b"server-test-key", response.data)


if __name__ == "__main__":
    unittest.main()
