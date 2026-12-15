# Vehicle CO2 Emissions Prediction

A regression project that predicts vehicle CO2 emissions from engine specifications.

## Inputs
- `engine`: engine size in litres
- `cylandr`: number of cylinders
- `fuelcomb`: combined fuel consumption

The target column in `co21.csv` is `out1`.

## Setup
Use Python 3.10 or newer.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Train
Run from the repository root:

```bash
python train.py
```

The training script evaluates a held-out test split and saves the fitted model to
`models/co2_model.joblib`.

## Start the API

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` to use the interactive API documentation.

## Prediction request

Send a POST request to `/predict`:

```json
{
  "engine": 1.8,
  "cylandr": 4,
  "fuelcomb": 7.5
}
```

The response contains a numeric `prediction`. The API returns HTTP 503 with
instructions to train the model if the model file does not exist.

## Frontend

Open `index.html` in a browser while the API is running. Restrict CORS origins
before deploying the demo publicly.
