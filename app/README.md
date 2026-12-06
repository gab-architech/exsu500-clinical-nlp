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

The app uses our trained TF-IDF + logistic regression model to classify clinical transcriptions into 11 medical specialties. The trained model is included in models/tfidf_lr_42.joblib.

To run the app locally:

1. Clone the repository and navigate to the app/ directory.
2. Install the required Python dependencies:

pip install -r requirements.txt

3. Start the application:

python app.py --port 7860

4. Open http://localhost:7860 in your browser. (Without `--port`, the app uses port 8000, or the `PORT` environment variable if set.)

The app loads the trained model from models/tfidf_lr_42.joblib. It displays the predicted specialty, confidence scores, the top three predictions, and the terms influencing the classification.

No API keys or external services are required for local predictions.

## Deploy

The interface is publicly hosted on Render using Docker.

Live demo: https://specialty-router-demo.onrender.com

Deployment repository: https://github.com/karman27/specialty-router-demo

Deployment configuration:

- Hosting platform: Render (free tier)
- Service type: Web Service
- Runtime: Docker
- Dockerfile: Dockerfile in the deployment repository
- Build command: Handled automatically by Docker using the Dockerfile
- Start command: Defined in the Dockerfile
- Application port: 7860
- Python version: Defined by the Dockerfile's base image

The deployed application uses the same TF-IDF + logistic regression model included in this directory. The model is loaded locally, so no external model API is required.

Render's free tier automatically suspends services after periods of inactivity. The first visit may therefore take longer while the application restarts. Once running, the interface is accessible without an account or login.

The live demo is intended to remain publicly accessible until at least May 1, 2027.

Disclaimer: Course prototype for research/educational purposes. Not a medical device. Not for clinical use.
