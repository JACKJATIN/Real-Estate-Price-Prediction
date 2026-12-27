"""Flask routes for the Delhi-only estimator."""

import os
from math import expm1, isfinite, log1p
import logging

import googlemaps
from flask import Flask, flash, redirect, render_template, request, url_for

from .config import AMENITY_FEATURES, PROJECT_ROOT
from .data import load_listings, validate_prediction_input
from .modeling import load_model_bundle


FORM_FIELDS = {
    "MaintenanceStaff": "maintenance",
    "Gymnasium": "gymnasium",
    "SwimmingPool": "SwimmingPool",
    "LandscapedGardens": "LandscapedGardens",
    "JoggingTrack": "jogging_track",
    "RainWaterHarvesting": "rainwater_harvesting",
    "IndoorGames": "indoor_games",
    "ShoppingMall": "shopping_mall",
    "Intercom": "intercom",
    "SportsFacility": "sports_facility",
    "ATM": "atm",
    "ClubHouse": "club_house",
    "School": "school",
    "24X7Security": "security",
    "PowerBackup": "power_backup",
    "CarParking": "car_parking",
    "StaffQuarter": "staff_quarter",
    "Cafeteria": "cafeteria",
    "MultipurposeRoom": "multipurpose_room",
    "Hospital": "hospital",
    "WashingMachine": "washing_machine",
    "Gasconnection": "gas_connection",
    "AC": "ac",
    "Wifi": "wifi",
    "Children'splayarea": "play_area",
    "LiftAvailable": "lift_available",
    "BED": "bed",
    "VaastuCompliant": "vaastu_compliant",
    "Microwave": "microwave",
    "GolfCourse": "golf_course",
    "TV": "tv",
    "DiningTable": "dining_table",
    "Sofa": "sofa",
    "Wardrobe": "wardrobe",
    "Refrigerator": "refrigerator",
}

AMENITY_SECTIONS = [
    {
        "title": "Community & recreation",
        "items": [
            ("MaintenanceStaff", "Maintenance staff"),
            ("Gymnasium", "Gym / fitness room"),
            ("SwimmingPool", "Swimming pool"),
            ("LandscapedGardens", "Landscaped gardens"),
            ("JoggingTrack", "Jogging track"),
            ("IndoorGames", "Indoor games"),
            ("SportsFacility", "Sports facilities"),
            ("ClubHouse", "Clubhouse"),
            ("Children'splayarea", "Children’s play area"),
            ("GolfCourse", "Golf course"),
        ],
    },
    {
        "title": "Safety & everyday convenience",
        "items": [
            ("24X7Security", "24/7 security"),
            ("RainWaterHarvesting", "Rainwater harvesting"),
            ("ShoppingMall", "Shopping mall"),
            ("Intercom", "Intercom"),
            ("ATM", "ATM"),
            ("PowerBackup", "Power backup"),
            ("CarParking", "Car parking"),
            ("StaffQuarter", "Staff quarters"),
            ("Cafeteria", "Cafeteria"),
            ("MultipurposeRoom", "Multipurpose room"),
            ("Hospital", "Hospital"),
            ("School", "School"),
            ("LiftAvailable", "Lift"),
            ("Gasconnection", "Gas connection"),
            ("Wifi", "Wi-Fi"),
            ("VaastuCompliant", "Vaastu compliant"),
        ],
    },
    {
        "title": "Furnishings & appliances",
        "items": [
            ("WashingMachine", "Washing machine"),
            ("AC", "Air conditioning"),
            ("BED", "Bed included"),
            ("Microwave", "Microwave"),
            ("TV", "Television"),
            ("DiningTable", "Dining table"),
            ("Sofa", "Sofa"),
            ("Wardrobe", "Wardrobe"),
            ("Refrigerator", "Refrigerator"),
        ],
    },
]


def _form_value(name, default=None):
    """Read the first submitted form value (checkbox precedes its hidden fallback)."""
    values = request.form.getlist(name)
    return values[0] if values else default


def _map_coordinates(location, api_key):
    """Maps are optional; prediction must still work without a maps key/service."""
    if not api_key:
        return None
    try:
        results = googlemaps.Client(key=api_key).geocode(f"{location}, Delhi, India")
        if not results:
            return None
        point = results[0]["geometry"]["location"]
        return point["lat"], point["lng"]
    except Exception:
        # Geocoding is an enhancement only. A transient maps outage must not
        # turn a valid model estimate into a failed prediction request.
        logging.getLogger(__name__).warning(
            "Google Maps geocoding failed; check the Geocoding API key and restrictions."
        )
        return None


def create_app(model_bundle=None):
    """Create an app instance; pass a bundle in tests or load the built artifact."""
    # This module lives in a package while the existing HTML and assets remain
    # at the repository root; use explicit paths so Flask finds them in dev and
    # under Gunicorn regardless of the current working directory.
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "local-development-key")
    bundle = model_bundle or load_model_bundle()
    listings = load_listings()
    locations = sorted(listings["Location"].dropna().unique().tolist())

    @app.get("/")
    def home():
        return render_template(
            "home.html",
            favicon_ico=url_for("static", filename="favicon.ico"),
        )

    @app.get("/inputs")
    def inputs():
        return render_template(
            "inputs.html", locations=locations,
            amenity_sections=[
                {
                    "title": section["title"],
                    "items": [
                        {"name": FORM_FIELDS[column], "label": label}
                        for column, label in section["items"]
                    ],
                }
                for section in AMENITY_SECTIONS
            ],
            favicon_ico=url_for("static", filename="favicon.ico"),
        )

    @app.get("/aboutus")
    def about():
        team_members = [
            {"name": "Jatin Jangid", "image_url": url_for("static", filename="profile-pic4.png"), "bio": "Python and backend development."},
            {"name": "Shreyansh Tiwari", "image_url": url_for("static", filename="profile-pic3.png"), "bio": "Flask, Django, and server-side integrations."},
            {"name": "Rishabh Jain", "image_url": url_for("static", filename="profile-pic2.png"), "bio": "Model evaluation and project testing."},
            {"name": "Chandra Pratap", "image_url": url_for("static", filename="profile-pic1.png"), "bio": "Frontend development and interface design."},
        ]
        return render_template(
            "aboutus.html", team_members=team_members,
            favicon_ico=url_for("static", filename="favicon.ico"),
        )

    @app.post("/predict")
    def predict():
        try:
            raw = {
                "Area": _form_value("area"),
                "No. of Bedrooms": _form_value("bedrooms"),
                "Resale": _form_value("Resale", "0"),
                "Location": _form_value("location", ""),
            }
            for feature in AMENITY_FEATURES:
                raw[feature] = _form_value(FORM_FIELDS[feature], "0")
            row = validate_prediction_input(raw)
        except (TypeError, ValueError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("inputs"))

        if row.iloc[0]["Location"] not in locations:
            flash("Choose a locality from the Delhi list.", "error")
            return redirect(url_for("inputs"))

        price = float(bundle["model"].predict(row)[0])
        if not isfinite(price) or price <= 0:
            flash("The model could not produce a valid estimate for those details.", "error")
            return redirect(url_for("inputs"))

        interval = bundle.get("prediction_interval_80")
        estimate_low = estimate_high = None
        if interval:
            predicted_log_price = log1p(price)
            estimate_low = max(
                0.0,
                expm1(predicted_log_price + float(interval["lower_log_residual_quantile"])),
            )
            estimate_high = max(
                estimate_low,
                expm1(predicted_log_price + float(interval["upper_log_residual_quantile"])),
            )

        # Geocoding is a server-side Web Service; the Maps JS key is public in
        # the rendered page. Keep separate restricted keys in production, while
        # retaining the old single variable as a local-development fallback.
        legacy_key = os.getenv("GOOGLE_MAPS_API_KEY")
        geocoding_key = os.getenv("GOOGLE_MAPS_GEOCODING_API_KEY") or legacy_key
        browser_key = os.getenv("GOOGLE_MAPS_BROWSER_API_KEY") or legacy_key
        coordinates = _map_coordinates(row.iloc[0]["Location"], geocoding_key)
        map_enabled = bool(coordinates and browser_key)
        latitude, longitude = coordinates if map_enabled else (None, None)
        if map_enabled:
            map_message = ""
        elif not browser_key or not geocoding_key:
            map_message = (
                "Add GOOGLE_MAPS_BROWSER_API_KEY and GOOGLE_MAPS_GEOCODING_API_KEY "
                "to the Render service environment."
            )
        else:
            map_message = (
                "The locality could not be geocoded. Check the Render server key has "
                "Geocoding API access and server-compatible restrictions."
            )
        return render_template(
            "result.html",
            model_name=bundle["model_name"],
            estimate=f"{round(price):,}",
            location=row.iloc[0]["Location"],
            area=f"{row.iloc[0]['Area']:,.0f}",
            bedrooms=int(row.iloc[0]["No. of Bedrooms"]),
            resale=bool(row.iloc[0]["Resale"]),
            estimate_low=f"{round(estimate_low):,}" if estimate_low is not None else None,
            estimate_high=f"{round(estimate_high):,}" if estimate_high is not None else None,
            latitude=latitude,
            longitude=longitude,
            key=browser_key if map_enabled else None,
            map_message=map_message,
            favicon_ico=url_for("static", filename="favicon.ico"),
            bg_image_=url_for("static", filename="bg.jpg"),
        )

    return app
