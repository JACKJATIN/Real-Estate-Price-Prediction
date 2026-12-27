<div align="center">

# Gharwise · Delhi Home Price Estimator

<img src="https://readme-typing-svg.demolab.com?font=DM+Mono&weight=500&size=18&pause=900&color=5365E8&center=true&vCenter=true&width=740&lines=Explore+Delhi+home+listing+prices;A+student+machine+learning+project;Historical+2023%E2%80%9324-era+context" alt="Animated project tagline: explore Delhi home listing prices, a student machine learning project, historical 2023 to 2024 era context" />

**A Delhi-only estimator built around historical listing data.**

[Run locally](#run-locally) · [Model results](#model-results) · [How it works](#how-it-works) · [Deploy](#deploy-to-render)

</div>

---

> **Historical context:** Treat these estimates as a 2023–24-era project snapshot, not a current market quote. The bundled CSV has no listing-date column, so its exact collection period cannot be independently confirmed. Delhi prices may have changed substantially since the listings were recorded.

Gharwise takes a home’s area, bedrooms, resale status, amenities, and Delhi locality, then returns a model estimate in rupees. A responsive Flask interface makes the estimate easy to explore; an optional Google Map can mark the selected locality.

## At a glance

| | |
|:--|:--|
| **Scope** | Delhi localities present in the bundled dataset |
| **Training rows** | 4,998 valid listings |
| **Inputs** | Area, bedrooms, resale flag, 35 amenity fields, locality |
| **Evaluation** | Five-fold stratified group cross-validation |
| **Selected model** | Hist Gradient Boosting |
| **Map** | Optional; locality marker only |
| **Stack** | Python · Flask · scikit-learn · HTML/CSS |

## Model results

Every candidate was evaluated on the same five folds. Selection uses mean fold MAE in rupees; the median-price baseline is included as a no-skill reference.

| Candidate | Mean 5-fold MAE ↓ | Result |
|:--|--:|:--|
| Median-price baseline | ₹1,27,43,017 | Reference |
| Extra Trees | ₹95,97,753 | |
| Random Forest | ₹95,16,262 | |
| **Hist Gradient Boosting** | **₹93,23,280** | **Selected** |
| Equal-weight voting ensemble | ₹93,37,475 | |

The selected model’s out-of-fold metrics across all 4,998 rows:

| Metric | Value |
|:--|--:|
| Mean absolute error (MAE) | ₹93.15 lakh |
| Median absolute error | ₹14.35 lakh |
| Root mean squared error (RMSE) | ₹4.36 crore |
| R² | 0.107 |
| Median absolute percentage error | 18.62% |

The model lowered mean fold MAE by about **26.8%** against the median baseline. Results still have substantial error: the low R² and much larger RMSE show that a small number of expensive listings create large misses. Use the output as a rough historical guide, not as a valuation, negotiation target, or guarantee. The equal-weight ensemble was tested and retained in the comparison, but Hist Gradient Boosting performed slightly better on the selection metric.

## How it works

1. **Load Delhi data only.** Locality choices come from `Delhi.csv`; no other city file is used for training or the form.
2. **Validate the form.** Area and bedroom counts are constrained to the ranges represented in the data. Unknown amenity values are imputed rather than treated as real amenities.
3. **Compare models.** A median baseline, Extra Trees, Random Forest, Hist Gradient Boosting, and an equal-weight voting ensemble share five `StratifiedGroupKFold` splits. Target-price bands are stratified, and exact duplicate full listing rows stay in the same fold.
4. **Select and refit.** The lowest mean fold MAE wins. The winning preprocessing and regression pipeline is refit on all valid Delhi rows and saved for serving.
5. **Optionally show nearby places.** Google Maps geocodes the chosen locality to an approximate center, then places colored pins for nearby schools, ATMs, and restaurants. These are Google Places results, not individual property listings from the training CSV.

The generated metrics report is written to `models/delhi_price_pipeline.metrics.json`. It includes the dataset hash, fold results, candidate metrics, and selected model. The model artifact itself is generated locally or during deployment and is not committed.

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

The included [`render.yaml`](render.yaml) defines a Render web service. Connect the GitHub repository, create the service from the Blueprint, and add the two optional Google Maps variables in the service environment settings. The build command installs the dependencies and creates the model artifact; Gunicorn serves the Flask app.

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
