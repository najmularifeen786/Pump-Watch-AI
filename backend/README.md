# Pump Watch AI · Local inspection API

One request describes one raw waterpoint inspection. The frozen XGBoost model assigns **functional**, **functional needs repair** or **non functional** at inspection. The scores do not predict a breakdown date.

## Run locally

Use Python 3.11 and the project's existing virtual environment. Run the following in PowerShell from the directory containing the [root README](../README.md). See that guide for fresh environment creation. A source-only checkout also needs the frozen bundle and training CSV.

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Wait for startup, then open [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc) or the [OpenAPI schema](http://127.0.0.1:8000/openapi.json). Swagger's **Try it out** uses the example below. Interactive documentation may need internet access for browser assets. Stop the local server with Ctrl+C.

| Method and route | Result |
|---|---|
| GET /api/v1/health | Complete bundle readiness. HTTP 503 if initialization failed |
| GET /api/v1/model-info | Class order, training configuration metadata, dimensions and inspection task |
| POST /api/v1/predict | Original probabilities, argmax, gate and final decision |
| POST /api/v1/reliability | Decision plus ambiguity, data quality, OOD and illustrative review signals |
| POST /api/v1/explain | Decision plus strongest signed transformed contributions for the final class |

## Try one inspection

All three POST routes accept the same JSON. All 23 keys are required. Explicit nulls represent unknown values. Numeric strings, extra keys, thresholds, class maps, vector inputs and invalid dates are rejected. Use source month/day/two-digit year. Meeting and permit flags accept booleans or the source true/false strings. Categories are open to novel names. Coordinates must be within global limits. The source zero-coordinate sentinel is handled by the shared cleaner.

```json
{
  "date_recorded": "3/14/13",
  "longitude": 35.8,
  "latitude": -6.2,
  "amount_tsh": 0,
  "gps_height": 1100,
  "population": 250,
  "construction_year": 2005,
  "scheme_name": null,
  "funder": "Government Of Tanzania",
  "installer": "DWE",
  "basin": "Internal",
  "region": "Dodoma",
  "lga": "Kondoa",
  "ward": "Kolo",
  "public_meeting": true,
  "scheme_management": "VWC",
  "permit": true,
  "extraction_type": "india mark ii",
  "management": "vwc",
  "payment_type": "never pay",
  "water_quality": "soft",
  "source": "shallow well",
  "waterpoint_type": "hand pump"
}
```

From a second PowerShell window at the project root, submit the saved synthetic example.

```powershell
$api = 'http://127.0.0.1:8000/api/v1'
$examples = Get-Content -Raw backend/app/examples.json | ConvertFrom-Json
$body = $examples.request | ConvertTo-Json
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/model-info"
Invoke-RestMethod "$api/predict" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$api/reliability" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$api/explain" -Method Post -ContentType 'application/json' -Body $body
```

### Recorded prediction response

```json
{
  "prediction": "non functional",
  "probabilities": {
    "functional": 0.4471832513809204,
    "functional needs repair": 0.054885730147361755,
    "non functional": 0.4979310631752014
  },
  "decision_probability": 0.4979310631752014,
  "argmax_label": "non functional",
  "override": false,
  "repair_pass": false,
  "repair_threshold": 0.6,
  "decision_explanation": "The repair score is below 0.60. The stronger non-repair alternative wins."
}
```

[Full recorded responses](app/examples.json) include health, metadata, reliability and explanation. The sample's top-two gap is 0.05075 and entropy is 0.8664 nats. The illustrative review rule triggers despite zero OOD warnings. For a gate reversal, change construction_year to 0, region to Shinyanga and extraction_type to gravity. The repair score leads at 0.35745 but falls below 0.60, so the final class is functional.

## Architecture and interpretation

- **app/main.py** controls startup and shutdown, validation responses and documentation. **app/api/routes.py** handles HTTP and **app/schemas/** validates request and response data. Recorded examples supply documentation only.
- **app/services/model_service.py** uses Phase 5 verified_bundle and the existing inference loader. It verifies the approved configuration and artifact hashes and loads the frozen preprocessor and classifier once per application lifespan. It builds both the Phase 6 reference and Phase 5 background from training only. Failed initialization publishes no partial resources.
- **app/services/prediction_service.py** calls inference.prepare_raw, the preparation step shared with predict_raw. Phase 6 assess invokes the frozen transform and predict_matrix functions for all three POST routes. CSR float32 preserves sparse semantics. Temperature 1 leaves scores unchanged. Repair requires a score of at least 0.60. Otherwise the stronger other class wins. The final score may differ from the maximum. No experimental calibration mapping is applied.
- **Reliability** exposes the Phase 6 default 0.70 confidence screen, OOD warnings and threshold disagreement. The operational cutoff is null. Review is a suggestion. Unusual categories, geographic combinations, missing inputs and numerical tails can trigger checks. The count measures triggered checks only. A flagged prediction may be correct, and an unflagged prediction may be wrong.
- **src/pumpwatch/local_explanation.py** reuses Phase 5 sampling, column mapping, sparse missing view, interventional TreeExplainer and verification. It retains all 200 stratified training background rows with seed 42. SHAP 0.51.0 treats the multiclass XGBoost intercept as scalar. Both the original library base and empirical mean training margin are exposed. The latter plus all 382 unchanged signed values must reproduce each raw margin within 0.00005 and the resulting softmax must match scores within 0.00001. Up to five columns per sign are displayed. Inactive one-hot columns can contribute through absence. These contributions explain the final class margin, without causal or percentage meaning.

## Validation and limits

HTTP 422 reports invalid fields or malformed JSON. HTTP 500 reports an internal operation failure without stack traces. HTTP 503 indicates unavailable resources or a busy explainer. A nonblocking lock allows one synchronous explanation per process. Retry a busy explanation after the Retry-After interval. The model still incurs CPU and memory costs, including fresh transformation for SHAP. Multiple worker processes would each load their own bundle.

Use this local academic service with synthetic or appropriate non-sensitive inputs. No authentication, production capacity guarantees, field calibration guarantees or deployed review policy are provided. The installed Starlette version warns that its httpx TestClient integration is deprecated. The pinned environment currently passes the demonstrations.

## Tests and classroom demonstration

From the project root, with no running server required, use

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

The controlled failure tests intentionally emit sanitized error log entries. The [executed notebook](../notebooks/07_fastapi_backend_and_ml_integration.ipynb) uses the PumpWatch AI (Python 3.11) kernel and TestClient. It compares live responses to direct inference, demonstrates review and explanation, and closes the application lifespan.

## Phase 9 integration checks

The discovery command above includes five tests in [test_integration.py](tests/test_integration.py).
For just these tests, from the project root run

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest -v backend.tests.test_integration
```

These checks use the frontend sample, compare the three POST contracts, repeat two
different inspections, distinguish JSON null from a named category, and verify recovery
after 422 responses. The overlapping-request test pauses one real computation inside
the existing lock. The other explanation should return 503 with Retry-After while
prediction still works. A subsequent explanation must succeed.

If health returns 503, verify the existing artifact bundle, training reference and
Python environment. Restart the API after correcting the cause. For a busy explanation
wait for the first request to finish and retry. For 422 errors supply all keys, use
JSON numbers and inspect the returned field locations. Never substitute a new model
to work around a checksum failure.

The [Phase 9 notebook](../notebooks/09_end_to_end_system_validation.ipynb) runs in
the PumpWatch AI (Python 3.11) kernel without a manually started server. The
[browser guide](../frontend/README.md) covers actual connection loss and recovery.
