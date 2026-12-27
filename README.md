<div align="center">

# Gharwise · Delhi Home Price Estimator

<img src="https://readme-typing-svg.demolab.com?font=DM+Mono&weight=500&size=18&pause=900&color=5365E8&center=true&vCenter=true&width=740&lines=Explore+Delhi+home+listing+prices;A+student+machine+learning+project;Historical+2023%E2%80%9324-era+context" alt="Animated project tagline: explore Delhi home listing prices, a student machine learning project, historical 2023 to 2024 era context" />

**A Delhi-only estimator built around historical listing data.**

[Run locally](#run-locally) · [Model results](#model-results) · [How it works](#how-it-works) · [Deploy](#deploy-to-render)

</div>

---

> **Historical context:** Treat these estimates as a 2023–24-era project snapshot, not a current market quote. The bundled CSV has no listing-date column, so its exact collection period cannot be independently confirmed. Delhi prices may have changed substantially since the listings were recorded.

Gharwise takes a home’s area, bedrooms, resale status, amenities, and Delhi locality, then returns a model estimate in rupees. A responsive Flask interface makes the estimate easy to explore; an optional Google Map can mark the selected locality.

## Example result

[![Gharwise estimate, approximate validation range, and nearby places map for Dwarka Sector 11](docs/images/gharwise-result.webp)](https://realestate-price-estimator.onrender.com/)

The example shows a listing price estimate for a two-bedroom home and an approximate range based on validation errors. The optional map shows nearby places around the locality center.

## At a glance

| | |
|:--|:--|
| **Scope** | Delhi localities present in the bundled dataset |
| **Training rows** | 4,998 valid dataset rows |
| **Inputs** | Area, bedrooms, resale flag, 35 amenity fields, locality |
| **Evaluation** | Five-fold stratified group cross-validation |
| **Selected model** | Hist Gradient Boosting |
| **Map** | Optional; locality marker only |
| **Stack** | Python · Flask · scikit-learn · HTML/CSS |

## Model results

Every candidate was evaluated on the same five folds. Selection uses mean fold MAE in rupees; the median-price baseline is included as a no-skill reference.

| Candidate | Mean 5-fold MAE ↓ | Result |
|:--|--:|:--|
| Median-price baseline | ₹1,45,79,362 | Reference |
| Extra Trees | ₹1,14,04,083 | |
| Random Forest | ₹1,12,83,690 | |
| **Hist Gradient Boosting** | **₹1,10,54,784** | **Selected** |
| Equal-weight voting ensemble | ₹1,11,02,324 | |

The selected model’s out-of-fold metrics are calculated once per unique full listing row. The raw CSV has 4,998 rows and 4,109 unique full rows:

| Metric | Value |
|:--|--:|
| Mean absolute error (MAE) | ₹1.11 crore |
| Median absolute error | ₹18.73 lakh |
| 80th-percentile absolute error | ₹73.71 lakh |
| Root mean squared error (RMSE) | ₹4.82 crore |
| R² | 0.087 |
| Median absolute percentage error | 20.75% |
| 80th-percentile absolute percentage error | 69.86% |

The model lowered mean fold MAE by about **24.2%** against the median baseline. The out-of-fold log-price residuals covered about **80%** of unique validation rows between the 10th and 90th percentiles. Applying those multiplicative offsets to a ₹1 crore point estimate gives an approximate range of **₹46 lakh–₹2.02 crore**. This is a broad empirical guide, not a guaranteed interval for an individual home. The 80th-percentile absolute error was ₹73.71 lakh, so “80% accurate” or “usually within ₹20 lakh” would overstate what this dataset supports. The low R² and much larger RMSE show that expensive listings can produce very large misses. The equal-weight ensemble remains in the comparison and performed slightly worse than Hist Gradient Boosting on the selection metric.

### Data quality and limits

The CSV contains 4,998 usable rows and 4,109 distinct full rows; 889 rows repeat an exact feature-and-price combination. There are no listing IDs, source links, or listing dates to tell whether those repetitions are duplicate imports, separate homes with identical recorded values, or legitimate repeated observations. The repeated rows therefore remain in training, are kept together during validation, and each distinct full row is counted once when scoring. The file also includes 94 prices above ₹10 crore and a maximum near ₹85.46 crore. Without source records, those high values cannot be verified as errors, so they remain in the data and are reflected in the reported metrics. The dataset has no dates, so this evaluation cannot establish accuracy on future market listings.

## How it works

1. **Load Delhi data only.** Locality choices come from `Delhi.csv`; no other city file is used for training or the form.
2. **Validate the form.** Area and bedroom counts are constrained to the ranges represented in the data. Unknown amenity values are imputed rather than treated as real amenities.
3. **Compare models.** A median baseline, Extra Trees, Random Forest, Hist Gradient Boosting, and an equal-weight voting ensemble share five `StratifiedGroupKFold` splits over unique full rows. Copies of an exact row stay in one fold, are retained in the training fold, and count once in validation. The file has no IDs or dates that prove identical rows are erroneous.
4. **Select and refit.** The lowest mean fold MAE wins. The winning preprocessing and regression pipeline is refit on all valid Delhi rows and saved for serving.
5. **Optionally show nearby places.** Google Maps geocodes the chosen locality to an approximate center, then places colored pins for nearby schools, ATMs, and restaurants. These are Google Places results, not individual property listings from the training CSV.

The generated metrics report is written to `models/delhi_price_pipeline.metrics.json`. It includes the dataset hash, fold results, candidate metrics, selected model, and an approximate central 80% prediction interval calibrated from out-of-fold log-price residuals. The interval summarizes validation errors; it is not a guarantee for an individual home. The model artifact itself is generated locally or during deployment and is not committed.

## Run locally

Requires Python 3.12.

```bash
git clone https://github.com/JACKJATIN/Real-Estate-Price-Prediction.git
cd Real-Estate-Price-Prediction
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python pretrain_and_save.py
python app.py
```

Open <http://127.0.0.1:5000>. Training evaluates each candidate and saves the model plus metrics before the server starts.

### Run the checks

```bash
python -m unittest discover -s tests -v
```

The suite checks the routes, prediction inputs, all locality values, each amenity control, pairwise amenity/resale combinations, and the optional map result flow. Pairwise coverage checks each pair of binary controls; it is not an exhaustive test of every possible combined form.

## Google Maps setup

Maps are optional; predictions still work if Google Maps is not configured. For separate, restricted keys, set:

```bash
export GOOGLE_MAPS_BROWSER_API_KEY="your-browser-key"
export GOOGLE_MAPS_GEOCODING_API_KEY="your-server-key"
```

- Restrict the **browser key** to Maps JavaScript API and Places API (New), and to website referrers including your local address and deployed domain. Nearby pins make one Places search each for schools, ATMs, and restaurants. Google bills Places usage by request and requested fields, so review current pricing and quotas before deployment.
- Restrict the **server key** to Geocoding API. Use fixed outbound IP restrictions if your host provides stable egress addresses.
- Never commit either key. Configure deployment values in the host’s environment settings.

The legacy `GOOGLE_MAPS_API_KEY` remains a local compatibility fallback. If a map is missing, inspect the browser console for errors such as `RefererNotAllowedMapError`, `ApiNotActivatedMapError`, `BillingNotEnabledMapError`, or `InvalidKeyMapError`.

## Deploy to Render

The included [`render.yaml`](render.yaml) defines a Render web service. Connect the GitHub repository, create the service from the Blueprint, and set `GOOGLE_MAPS_BROWSER_API_KEY` and `GOOGLE_MAPS_GEOCODING_API_KEY` in the service environment settings. Replace the old single `GOOGLE_MAPS_API_KEY` value with these two restricted keys, then save so Render redeploys. The build command installs the dependencies and creates the model artifact; Gunicorn serves the Flask app.

Keep the model inputs and evaluation context in mind after deployment: hosting the app does not make the underlying listing data current.

## Project structure

```text
├── app.py                    # Local and Gunicorn entry point
├── pretrain_and_save.py      # Train, compare, and persist the model
├── real_estate/
│   ├── config.py             # Delhi features, paths, and input bounds
│   ├── data.py               # Data loading and form validation
│   ├── modeling.py           # Preprocessing, CV, model selection
│   └── web.py                # Flask routes and optional map handling
├── templates/                # Responsive Jinja pages
├── static/css/site.css       # Shared responsive styles
├── tests/                    # End-to-end and input checks
├── Delhi.csv                 # Training data used by this project
└── render.yaml               # Render Blueprint configuration
```

<div align="center">

**Built as a student project · Delhi · Historical 2023–24-era context**

</div>
