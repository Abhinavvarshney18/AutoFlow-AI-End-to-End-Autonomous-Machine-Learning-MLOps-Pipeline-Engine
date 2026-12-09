# AutoFlow AI

AutoFlow AI trains, evaluates, releases, and monitors supervised models for tabular CSV data. The dashboard and API share a self-hosted workspace. Each trained model can be deployed directly, released behind a stable endpoint, or exported as a standalone FastAPI service.

## Run on Windows

Use Python 3.11 from this project folder in PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

Open [the dashboard](http://127.0.0.1:8000/) or [the API documentation](http://127.0.0.1:8000/docs). A fresh start queues real training jobs for a churn champion, a churn challenger, a house-price model, and an Iris classifier. The churn and house datasets are synthetic. The churn champion also gets a stable release endpoint.

## Demo a gated release

1. Open **Model registry** and wait for **Customer churn neural challenger** to complete. Open that version to see its metrics, feature explanations, and training manifest.
2. Open **Releases → Customer churn → Evaluate candidate**. Select the neural challenger and the shared holdout. Both models are scored on the same labeled rows. The demo uses a 0.06 Macro F1 tolerance, shown in **Release checks**. Set a tighter tolerance to see the gate reject a weaker candidate.
3. Start **Shadow** and replay sample requests. The champion answers requests while the candidate records separate telemetry.
4. Start **Canary** at 50% for the demo and replay another batch. Use **Promote candidate** after the minimum sample count and budget checks pass. The prediction URL stays the same as the champion changes.
5. Select **Restore previous** to roll the promoted version back. To demo automatic rollback, evaluate the challenger again with a very tight p95 budget such as 0.01 ms. Start another canary and replay traffic. The timeline records the measured budget breach and the champion takes all new traffic.

Release monitoring also offers **Queue retraining** when the champion has a drift signal. Upload a fresh labeled CSV and select it there. The queued experiment becomes a candidate version after training. Promotion follows the same evaluation and rollout checks.

## Try the complete workflow

1. Open **Datasets** and upload a UTF-8 CSV or select a built-in sample. The profiler reports columns, inferred types, missing cells, and duplicate rows.
2. Select **New experiment**, choose the target column, and pick a budget of 10 to 40 trials. Classification and regression can be inferred or selected explicitly. Leave automatic deployment enabled to create a prediction endpoint when training finishes.
3. Open a completed run to see cross-validation scores, held-out metrics, feature importance, trial parameters, and the confusion matrix for classification.
4. Under **Deployments**, choose **Test endpoint** and send the sample JSON. The response includes predictions, classification probabilities where applicable, and optional local explanations.
5. Open **Monitoring** for request counts, inference latency, and feature drift. Drift scores start after 30 prediction rows. Metrics refresh automatically.
6. Download **Model bundle** for the fitted pipeline, FastAPI service, input schema, evaluation, example request, and Dockerfile. New runs also include a manifest with dataset, training engine, and artifact SHA-256 digests, dependency versions, the random seed, and the saved search plan. **Replay training** verifies the original inputs before starting a new run with that search plan.

## Engine design

~~~mermaid
flowchart LR
    CSV[CSV dataset] --> Profile[Validate and profile]
    Profile --> Queue[SQLite training queue]
    Queue --> Split[Training and holdout split]
    Split --> Search[Cross-validation and Optuna TPE]
    History[Previous experiments] --> Search
    Search --> Winner[Winning fitted pipeline]
    Winner --> Evaluation[Holdout metrics and explanations]
    Winner --> Bundle[Standalone model bundle]
    Winner --> EvaluationGate[Shared labeled evaluation]
    EvaluationGate --> Shadow[Shadow requests]
    Shadow --> Canary[Limited candidate traffic]
    Canary --> API[Stable release endpoint]
    Canary --> Rollback[Champion fallback]
    API --> Monitor[Traffic and feature drift]
~~~

- **Data preparation.** Removes duplicate rows and rows missing the target. The fitted pipeline generates date parts and bounded numeric interactions, imputes numeric values, scales them, and encodes frequent categorical values. Feature fitting takes place inside each validation fold.
- **Model search.** Benchmarks linear models, random forests, histogram gradient boosting, and MLPs. Optuna's TPE sampler tunes each model family. The neural search tests hidden layer count, width, shape, activation, and other parameters within a bounded tabular MLP search space. An experiment can select the best trial overall or the best trial in a specified model family.
- **Meta-learning.** Uses nearest completed experiments with the same task type to prioritize model families and reuse strong configurations as starting points. Cold starts use predefined configurations.
- **Validation.** The ranking uses mean cross-validated Macro F1 for classification and R² for regression. The winner is fitted on the training partition and evaluated separately on the holdout. Classification splits retain all classes in the holdout and in cross-validation.
- **Explainability.** Global permutation importance measures how shuffling a feature changes held-out performance. Local explanations report how the prediction changes when an input feature is replaced with a missing value.
- **Monitoring.** The service tracks successful API requests and compares the latest 500 prediction rows with the training distributions using Population Stability Index. A PSI of 0.25 or higher flags a feature. The traffic log stores bin IDs and timing metadata. Prediction inputs are not stored verbatim in the traffic log.
- **Release control.** Each endpoint keeps one champion and at most one active rollout. The gate requires a compatible task, input schema, target, and class labels. Models fitted on different training snapshots require a separate labeled evaluation dataset. Candidate promotion requires a minimum number of real canary requests within the configured error-rate and p95 inference budgets. Candidate failures fall back to the champion, and budget breaches close the rollout automatically. The rollout journal records routing and promotion decisions.
- **External evaluation data.** The release gate compares normalized input rows with both training snapshots. It removes overlaps, repeated inputs, and unlabeled rows, then scores both models on the same remaining rows. At least 20 distinct labeled rows must remain. Conflicting labels for identical remaining inputs require correction. The Release Console shows the exclusion counts.

## Run with Docker

Build the workspace image from this folder.

~~~sh
docker build -t autoflow-ai .
docker run --rm -p 127.0.0.1:8000:8000 -v autoflow-data:/data autoflow-ai
~~~

For an exported model, extract its ZIP to a separate directory and run the following from there.

~~~sh
docker build -t autoflow-model .
docker run --rm -p 127.0.0.1:8001:8000 autoflow-model
~~~

The standalone service exposes [interactive docs](http://127.0.0.1:8001/docs) with `POST /predict`, `GET /explain`, and `GET /monitor`. It can also run directly with Python using the README included in the bundle.

## Runtime and inputs

- The workspace accepts comma-separated UTF-8 files up to 15 MB, up to 50,000 rows, and up to 80 feature columns plus the target. Classification requires 2–30 labels and at least three usable rows per class. The engine supports supervised learning on independent tabular rows.
- `AUTOFLOW_DATA_DIR` controls the workspace storage folder, which defaults to `data/`. Set `AUTOFLOW_SEED_DEMO=0` before starting for an empty workspace. Daily prediction totals use the server time zone. Set `AUTOFLOW_TIMEZONE` to an IANA zone such as `Asia/Kolkata` to choose a consistent reporting time zone when provisioning the workspace. Use one FastAPI worker process per workspace directory.
- The default workspace is configured for local loopback use. For key-protected access, set `AUTOFLOW_WORKSPACE_KEY` to a strong 32-character-or-longer token. Set a separate `AUTOFLOW_VIEWER_KEY` to enable read-only access. The dashboard prompts for a key and the API accepts `Authorization: Bearer <key>`. Use an HTTPS gateway for network deployments and wrap standalone model bundles with gateway authentication. Each model bundle contains fitted statistics and category metadata from its dataset. Treat bundles as data-bearing artifacts and only load trusted joblib files.
- This deployment uses one SQLite workspace and one CPU training worker per instance. Cancel is applied to queued runs immediately and checked between training stages for running jobs. Retrying creates a new run. Starting the service again requeues interrupted runs.

## Verify

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

The integration tests cover CSV upload, classification and regression, model export, repeatable training, read-only permissions, shadow traffic, canary promotion, manual and automatic rollback, and drift-triggered retraining. The GitHub Actions workflow runs the tests, validates JavaScript syntax, builds the workspace image, and checks the container endpoints.

## Dashboard artwork

The dashboard banner lives in [app/static/flow-banner.webp](app/static/flow-banner.webp). It was generated with built-in ImageGen and compressed to WebP for the dashboard.

~~~text
Wide 3:2 abstract hero artwork for the right side of a polished AutoML software dashboard banner. A single elliptical, folded loop made of many ultra-fine electric lavender and pale violet parallel fiber-optic threads, curving diagonally back through itself, like a high-end scientific flow simulation; a handful of violet data particles around the ring. Deep nearly black ink violet #19132f background across the entire canvas with especially uniform dark edges and extra dark negative space on the left for seamless blending. Restrained luminous glow, precise dense threads, high contrast, editorial 3D render. No text, no letters, no logos, no UI, no frame. Center loop slightly right, all of it in frame.
~~~
