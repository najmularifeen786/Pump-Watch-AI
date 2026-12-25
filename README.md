# Pump Watch AI

**What condition was a waterpoint in when it was inspected?** Pump Watch AI uses a Tanzanian survey to distinguish working waterpoints, working waterpoints needing repair and non-functional waterpoints. The data contain one recorded status per ID and no later failure event or forecast horizon. A breakdown date cannot be inferred from these labels.

The local application gives students, instructors and water-service analysts a way to examine an inspection, compare three model scores and investigate uncertain decisions. Its objectives are to compare five classifiers fairly, make minority-class errors visible and show how to interpret an individual prediction. Field decisions still require human judgment.

[Academic report](reports/final_project_report.md) · [Live demonstration](notebooks/10_final_project_demonstration.ipynb) · [Four diagrams](docs/workflows.md) · [System validation](reports/phase9_validation.md) · [Submission checks](reports/submission_readiness.md)

## Present the project

1. Start the API and frontend using the two terminals below. Check **API online** on the [dashboard](http://127.0.0.1:5173/).
2. Choose **New assessment → Load sample → Run assessment**. With this synthetic inspection, the non-functional score leads at 49.79%, closely followed by functional at 44.72%. Discuss why the application recommends review despite zero input warnings.
3. Choose **Explain prediction**. Read contributions as shifts to the selected class's raw margin.
4. Return to the survey. Set construction year to 0, region to Shinyanga and extraction type to gravity. The repair score now leads at 35.75%. The 0.60 gate selects functional. These examples demonstrate decisions without known outcomes.

## Windows setup

Use Python 3.11, Node.js 24, npm, VS Code with Python and Jupyter support, and Chrome for the browser tests. The checked environment used Python 3.11.9, Node 24.12.0 and npm 11.6.2. Run commands from the extracted project root, the directory containing this README.

**Runtime files matter.** A source-only checkout omits ignored data and models. Keep the trusted files `models/final/xgboost.ubj`, `models/final/preprocessor.joblib`, `models/final/config.json`, `models/final/config.sha256` and `data/splits/train.csv` in place. The last file supplies the training reference and SHAP background. The live walkthrough also reads the EDA summary and the included diagram. No original CSV or evaluation archive is required to run the application.

### First setup in a fresh directory

Skip environment creation and installation when using the prepared project. The backend requirements include the pinned ML and notebook dependencies through the phase requirements chain. Install only trusted packages and artifacts.

```powershell
python -c "import sys; assert sys.version_info[:2] == (3, 11), 'Select Python 3.11 first'"
if ($LASTEXITCODE -ne 0) { throw 'Select Python 3.11 before continuing' }
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name pumpwatch --display-name "PumpWatch AI (Python 3.11)"
Push-Location frontend
npm.cmd ci
Pop-Location
```

### Terminal 1 · FastAPI

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Wait for startup. Check [health](http://127.0.0.1:8000/api/v1/health) and [Swagger UI](http://127.0.0.1:8000/docs). A 503 at startup warrants checking the runtime files and environment. Keep the classifier and matching transformer together. Never retrain to bypass an integrity error.

### Terminal 2 · React and Vite

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1 --strictPort
```

Open [Pump Watch AI](http://127.0.0.1:5173/). Vite proxies the relative API prefix to `http://127.0.0.1:8000/api/v1`. Use the default for the notebook and tests. For proxy configuration see the [frontend guide](frontend/README.md). If the service disconnects, restart it and retry the retained draft. Refreshing the page clears the draft and result. Stop each process with Ctrl+C.

### Notebook route

Keep Terminal 1 running. Open [Notebook 10](notebooks/10_final_project_demonstration.ipynb), select **PumpWatch AI (Python 3.11)** and choose **Run All**. It sends live loopback HTTP requests. Terminal 2 is optional. A connection or schema error stops execution.

The full workspace retains ten notebooks. The earlier stages cover EDA (01), preparation (02), baselines (03), optimization and evaluation (04), SHAP (05), reliability (06), FastAPI (07), React integration (08) and system validation (09). Preserve historical outputs. Running early notebooks may fit models, regenerate files or read protected evidence. For an in-memory demonstration without servers, use [Notebook 09](notebooks/09_end_to_end_system_validation.ipynb) with the same kernel. Only the final walkthrough needs a live server.

## Dataset and decisions

The supplied Taarifa survey files describe Tanzanian waterpoints. The [EDA summary](reports/eda_summary.md) records 59,400 rows and 40 columns in `Taarifa Main Dataset.csv` and 59,400 rows and two columns in `Taarifa Status Dataset.csv`. A validated one-to-one outer join on `id` matched every record. The identifier supports auditing and never enters the predictors. The target is `status_group`.

| Code | Status | Count | Share |
|---:|---|---:|---:|
| 0 | functional | 32,259 | 54.31% |
| 1 | functional needs repair | 4,317 | 7.27% |
| 2 | non functional | 22,824 | 38.42% |

- **Quality and leakage.** Blank fields, zero construction years, implausible coordinates, repeated descriptions and sparse categories require explicit treatment. Both quantity fields were excluded because a supply reading taken during an operational check could reveal the label.
- **Preparation.** Derive pump age, recording year, cyclic month values and quality indicators. Fit median imputation, log transformations for population and amount, and rare-category pooling with one-hot encoding on training data. Standardize numerical features only for Logistic Regression. The final tree pipeline transforms 31 logical predictors into 382 sparse float32 columns.
- **Comparison.** Seed 42 kept repeated descriptions together while preserving class proportions across training, validation and reserved partitions (70/15/15). Compare weighted Logistic Regression, Decision Tree, Random Forest, Extra Trees and XGBoost. Macro F1 gives each class equal weight. Random Forest led the baselines at 0.65963.
- **Selection.** Three profiles per family were compared on three grouped training folds. Selected XGBoost achieved validation macro F1 0.67209, accuracy 0.75915 and repair F1 0.45021. Random Forest had slightly higher accuracy but lower macro and repair F1. The pre-existing Phase 4 summary records **0.68152 macro F1** from the single final evaluation. This is historical evidence. No new evaluation was performed.
- **Decision.** The frozen model uses 260 boosting rounds, CSR float32 input and temperature 1.0. If the repair score is at least 0.60 the decision is repair. Otherwise the higher of the other two scores wins. The separate calibration experiment does not change the live scores.

## System architecture

![Survey, model, review and explanation paths](docs/figures/workflow-1.png)

React collects 23 inputs. FastAPI validates a shared schema, prepares the inspection and calls the same frozen inference and reliability functions on each POST. The explanation route also invokes interventional TreeSHAP against 200 training references. The API verifies reconstructed margins and probabilities. See [Mermaid sources and workflows](docs/workflows.md).

## REST contract

All routes share the prefix `/api/v1`. The [complete recorded examples](backend/app/examples.json) contain a sample survey and the five response objects. The [backend guide](backend/README.md) contains the full JSON body. [OpenAPI](http://127.0.0.1:8000/openapi.json) and [ReDoc](http://127.0.0.1:8000/redoc) are available while the server runs.

| Method | Route | Input and purpose | Example response fields |
|---|---|---|---|
| GET | /health | No body. Check readiness | `status`, `model_loaded`, `preprocessor_loaded`, `api_version` |
| GET | /model-info | No body. Inspect the model | `algorithm`, `classes`, `transformed_features`, `repair_threshold`, `temperature` |
| POST | /predict | Survey. Classify the inspection | `prediction`, `probabilities`, `decision_probability`, `argmax_label`, `override`, `repair_pass` |
| POST | /reliability | Same survey. Add review context | Prediction plus `confidence`, `entropy`, `margin`, `abstain`, `ood_flag`, `ood_reasons`, `review` |
| POST | /explain | Same survey. Explain the selected class | Prediction plus `contributions`, `empirical_base`, `contribution_sum`, `raw_margin`, `max_reconstruction_error` |

All 23 keys are required. Supply JSON null for missing values, numbers for numerical fields and M/D/YY for the source date. The literal category `unknown` differs from null. In another root PowerShell terminal, send the approved request without editing any files.

```powershell
$api = 'http://127.0.0.1:8000/api/v1'
$survey = Get-Content -Raw frontend/src/sample.json | ConvertFrom-Json
$body = $survey | ConvertTo-Json
Invoke-RestMethod "$api/predict" -Method Post -ContentType 'application/json' -Body $body
```

A 422 response identifies a field error. A busy explanation can return 503 while a different explanation holds the lock. Wait and retry. A 500 indicates an internal failure.

## Focused tests

Stop manual servers before testing. From the root run these commands sequentially. New output directories preserve earlier builds and screenshots.

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
Push-Location frontend
$run = Get-Date -Format yyyyMMddHHmmss
npm.cmd test -- --reporter=list --output="phase9-browser-$run"
node integration/recovery.mjs
npm.cmd run build -- --outDir "phase9-build-$run"
Pop-Location
```

The [Phase 9 report](reports/phase9_validation.md) documents 57 distinct passing tests and separate live recovery probes. Avoid unrestricted test discovery across older experiment suites.

## Interpretation and limits

- A 0.70 confidence screen illustrates review workload. It deferred 318 of 648 actual repairs on validation. No operational cutoff is approved. Uncertainty indicators do not guarantee correctness, and OOD flags indicate unfamiliar inputs rather than proven mistakes.
- Signed SHAP values change raw margins. They carry no percentage or causal interpretation. The empirical reference addresses a documented SHAP 0.51.0 multiclass intercept issue.
- Validation informed selection. Fresh inspections would be needed to judge geographic or temporal transfer. This local academic application has no authentication, persistent database or production hosting.
- Phase 9 verified Chrome at four viewport widths. Firefox and WebKit remain unverified. Physical devices, screen readers and sustained load require further checks.

## Repository map

`src/pumpwatch/` contains the ML services. `backend/` contains FastAPI and tests. `frontend/` contains React, the Vite proxy and Playwright checks. `docs/` contains diagrams. `reports/` and `notebooks/` contain the academic evidence. Local datasets and model artifacts stay in their original locations. The compact demonstration archive is intended for private academic use. Its scope and exclusions are listed in the [submission guide](submission/README.md).
