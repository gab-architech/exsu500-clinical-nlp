# Interface: Specialty Router

Live demo: https://specialty-router-demo.onrender.com (hosted on Render).

> **Course prototype for research/educational purposes. Not a medical device. Not for clinical use.**

This folder holds the code of the deployed interface. It runs the team's TF-IDF + logistic
regression model (`src/train_baselines.py`) and shows the predicted specialty, its confidence,
the words that pushed the prediction, and the other likely specialties.

## What goes here (Karman)

- The app code exactly as deployed on Render (entry point, templates, static files).
- `requirements.txt` for the app, with pinned versions.
- A **Run locally** section below: install, where the model file comes from, start command.
- A **Deploy** section: the Render settings used (build and start commands, Python version).

## What must not go here (the repo is public)

- No MTSamples note text, including as built-in examples: use synthetic notes only.
- No model file over about 100 MB. The logistic-regression `.joblib` is small; if it is
  committed, say which commit of `src/train_baselines.py` produced it.
- No API keys, tokens or `.env` files.

## Course requirements (checked Dec 4, see issue #32)

- [x] Disclaimer always and prominently visible
- [x] Runs our own trained model
- [x] Prediction, confidence and interpretability output
- [x] No login
- [ ] Invalid input: text with no recognizable words should get a message, not a prediction
- [ ] Live with no login until at least May 1, 2027

## Run locally

(to fill)

## Deploy

(to fill)
