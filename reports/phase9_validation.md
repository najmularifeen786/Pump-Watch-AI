# Pump Watch AI · Phase 9 system validation

**Verdict — PASS WITH LIMITATIONS**

The full local workflow passed in headless Chrome. Two connection-status defects were reproduced and corrected. This report concerns inspection-time system behavior. It makes no new estimate of model accuracy.

## Executed checks

| Layer | Observed result | What this establishes |
|---|---|---|
| Existing backend tests | 14 passed | Health, contract, frozen inference, direct consistency, startup failure, validation and docs |
| New backend integration tests | 5 passed | Shared UI fixture, class order, repeated requests, null handling, errors and overlapping SHAP |
| Selected earlier regressions | 23 passed | 5 baseline, 3 optimization, 7 explanation and 8 reliability checks |
| Chrome Playwright | 15 passed | 13 existing and 2 new browser tests. Complete suite took about 1.1 minutes |
| Independent Uvicorn smoke | 5/5 HTTP 200 | Parsed responses matched all five saved synthetic examples. Temporary server stopped |
| Live restart and two tabs | Passed | Outage, retained draft, same-document recovery, real SHAP 200 and 503 followed by success |
| Vite production build | Passed | 2,262 modules, 5.14 seconds, isolated phase9-build output |
| Executed notebook | Passed | 13 Markdown cells and 12 executed code cells. Each code cell has prior Markdown. Five integration tests rerun inside the notebook |

The 57 distinct suite tests exclude smoke requests, the recovery script and the notebook repeat. Expected sanitized errors from deliberate service failures appeared in backend test logs. Jupyter emitted nonfatal Windows event-loop, HTTPX TestClient deprecation and optional IProgress warnings.

## Evidence from the workflow

The UI fixture contained all 23 required keys. The first live sample returned functional 44.72%, functional needs repair 5.49% and non functional 49.79%. The final class was non functional. The browser rendered the corresponding scores, decision probability, entropy, top-two margin, advisory review and zero OOD triggers. The separate gate variation returned a leading repair score of 35.75% and a functional action under the unchanged 0.60 gate.

The 1440 px session test returned to the dashboard and submitted a second survey with a novel ward, null population and permit, a zero construction year and a literal unknown water quality. The browser sent nulls intact to all three services. The category remained distinct from missing data. The prior explanation cleared. For both surveys, the test matched each probability to the correct label, compared reliability metrics and verified every displayed signed SHAP value, feature, empirical baseline, contribution sum, raw margin and maximum reconstruction error against live JSON. The backend also verified reconstruction for an override.

The 768, 390 and 320 px workflows exercised the dashboard, survey, novel input warnings and live SHAP charts with horizontal overflow checks. Desktop coverage included keyboard navigation. The UI describes inspection-time status, the illustrative abstention rule, limitations of OOD and raw-margin contributions. No client-side classifier or recalibration was added.

## Defects and recovery

1. **Refresh during model metadata loading.** Delaying model-info and clicking the header after health succeeded left the label at API checking after metadata arrived. The focused test failed before the change. The button now checks the existing in-flight flag before updating the label. The same test passed.
2. **Stale offline banner after a successful retry.** The restart probe stopped its own backend, confirmed a visible error and unlocked submission, and restarted on the same port. Initially the new OOD result appeared while the header remained offline beyond six seconds. A successful retry from offline now requests fresh health and metadata. The same document retained the edited ward, displayed the new warning and returned online without refreshing or rebuilding. The probe verified an unchanged browser time origin.

The API integration suite holds the first computation inside the real lock to make overlap deterministic. It checks 503, Retry-After of two seconds, availability of prediction and subsequent successful explanation. The separate Uvicorn probe released two real browser requests together. One returned 200, the other 503. The busy tab showed a retry and recovered. Responses were not substituted in that probe. The ordinary browser suite separately uses controlled faults for timeout, offline, 422, 500 and 503 paths. Genuine malformed JSON, missing and extra fields, numeric strings and invalid permit values returned 422 without test sentinel values or internal paths.

## Reproduction

Follow the [root instructions](../README.md), [backend guide](../backend/README.md) and [browser guide](../frontend/README.md). Run browser checks sequentially. An initial concurrent runner launch failed when another Vite process occupied port 5173. The complete sequential rerun passed. Use [the notebook](../notebooks/09_end_to_end_system_validation.ipynb) for the in-process demonstration.

The independent smoke run used a loopback socket, Uvicorn and Python urllib. It requested health and model-info and posted the request from backend/app/examples.json to predict, reliability and explain, comparing each decoded response with its recorded counterpart.

The following PowerShell selection reproduces the earlier regression scope from the project root. The validation run also installed a Python audit hook to reject test CSV and archived evaluation opens. Avoid repository-wide discovery, which includes training or restricted evaluation paths.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD\tests"
.\.venv\Scripts\python.exe -B -m unittest -v test_reliability test_explain `
  test_baselines.Baselines.test_inputs test_baselines.Baselines.test_labels `
  test_baselines.Baselines.test_balanced_training_and_parameters `
  test_baselines.Baselines.test_reload_and_verify_metrics test_baselines.Baselines.test_figures `
  test_optimization.OptimizationTests.test_profiles_and_folds `
  test_optimization.OptimizationTests.test_fold_weights_and_oof `
  test_optimization.OptimizationTests.test_candidates_and_rules
```

## Preservation and limits

All 82 explicitly selected SHA-256 checks matched before and after validation. They covered the frozen model, preprocessor, configuration and checksum file, earlier preprocessing artifacts, both original CSVs, training and validation splits, seven earlier notebooks, selected backend and ML code, Phase 5 and 6 outputs and two prior frontend artifacts. The Phase 4 notebook was checked by size and last-write time only to avoid reading embedded evaluation results. No prior notebook was edited. No held-out split or archived evaluation content was accessed. No data partitions were written. The held-out file was deliberately excluded from verification reads. There was no fitting, tuning, deployment or change to the ML methods.

Chrome was the only validated browser engine. Stock Firefox 147.0.1 was present but could not launch through the installed Playwright driver. Playwright Firefox and WebKit binaries were unavailable. Physical devices, assistive technologies, long-duration load and production infrastructure were outside the checks. Browser timing and busy behavior can depend on the host. The overlap test verifies one process and does not imply a distributed lock.
