# Pump Watch AI · Phase 8

React displays inspection-time waterpoint status, class scores, review signals and local SHAP contributions. All ML computations run in the existing FastAPI service. There is no history database or login.

## Run on Windows

Open two PowerShell terminals in the directory containing the [root README](../README.md). The project uses Python 3.11 with the existing virtual environment. The frontend was tested with Node 24.12.0 and npm 11.6.2. Dependencies are pinned in package-lock.json.

**Terminal 1 · API**

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Wait for startup. See the [backend guide](../backend/README.md) for initial Python installation. The local service needs its frozen artifacts and training reference data.

**Terminal 2 · browser application**

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1 --strictPort
```

Run npm ci only for initial setup or to restore locked dependencies. Open [the dashboard](http://127.0.0.1:5173/). Stop both processes with Ctrl+C.

### Connection settings

The browser requests the relative prefix `/api/v1`. Vite forwards that prefix to `http://127.0.0.1:8000/api/v1` in development and preview. This avoids cross-origin changes to the backend. To point at another compatible local API, set `$env:API_BASE_URL = 'http://127.0.0.1:8001/api/v1'` before starting Vite. Include the version path. Restart Vite after a change. Only use a trusted destination because it receives the survey.

## Classroom walkthrough

1. **Dashboard** checks GET health and model-info on load, on refresh and every 30 seconds. It shows model metadata and describes the three outcomes. A working frontend alone cannot establish backend readiness.
2. **Assessment** starts empty. Select Load sample for a clearly labeled synthetic inspection or fill the 23 required controls. Unknown sends JSON null. The literal category unknown is a named category. Text suggestions come from training categories and allow novel values. Yes/no flags use JSON booleans. The date control uses 1969–2068 to retain the source two-digit year convention. The form groups inspection and location, construction and supply, management and community, funding and payment.
3. **Results** calls POST predict and then POST reliability using the same submitted survey. Read the probability bars, highest class and final action separately. The existing 0.60 repair gate can change the decision. Try the sample with construction year 0, region Shinyanga and extraction type gravity to see an override. A novel ward can trigger an input warning. Review is advisory and the 0.70 confidence cutoff is illustrative.
4. **Explain prediction** calls POST explain on demand. Teal bars raise and orange bars lower the final class raw margin. The sum includes all columns, even though the chart shows only selected contributions. Encoded categories can contribute through absence. The panel displays the empirical reference and the SHAP 0.51.0 intercept limitation. Interpretations do not establish causes.
5. **Model guide** describes the frozen configuration and limitations. Return to Assessment to edit a draft. Results refer to the last submitted survey until another successful submission. Refresh clears in-memory drafts and predictions. No survey is written to browser storage by this app.

## Implementation

- React and React DOM 19.3.1 render hash-based navigation, local state and accessible form controls. Lucide React 1.96.0 supplies icons. Manrope Variable 5.3.2 and the original SVG landscape load locally.
- Vite 7.3.8 and its React plugin 5.2.0 handle development, the proxy and bundling. The API client in src/api.js centralizes JSON transport, basic response checks, HTTP errors and timeouts (15 seconds or 60 seconds for SHAP).
- src/App.jsx owns navigation, connectivity and session state. Dashboard.jsx contains the overview and guide. Survey.jsx converts control types to the HTTP contract. Results.jsx displays the decision and independently retryable review and explanation panels. style.css implements responsive layouts, focus indicators and reduced motion.
- src/sample.json contains only the backend's example request. src/categories.json contains unique training suggestions for nine fields. Neither file contains predictions. The [integration notebook](../notebooks/08_frontend_and_api_integration.ipynb) exercises the actual backend without a browser.

## Testing and building

Stop manual servers and leave ports 5173 and 8000 free. Use the default API base. From the frontend directory run

```powershell
$run = Get-Date -Format yyyyMMddHHmmss
npm.cmd test -- --reporter=list --output="phase9-browser-$run"
node integration/recovery.mjs
npm.cmd run build -- --outDir "phase9-build-$run"
```

Playwright 1.66.1 launches the real local services and installed Chrome in headless mode. Set `$env:BROWSER_CHANNEL = 'msedge'` to use installed Edge instead. The suite covers live decisions, chart values, an override, review flags, SHAP, keyboard navigation, validation, reset, refresh and responsive widths. The commands above send screenshots to per-test folders in phase9-browser and the production build to phase9-build, preserving earlier outputs. Building does not deploy the app. A standalone static server would require its own API forwarding.

## Phase 9 recovery checks

Run the three commands sequentially. The browser suite and standalone recovery probe
both start Vite. Running them concurrently can cause a port conflict. Close only
your own manual servers before retrying. The probe starts a loopback Uvicorn child
on an available port and directs Vite to it. It stops that child, submits a survey,
starts a fresh process on the same port and retries with the same browser document.
Two tabs then issue real concurrent SHAP requests. Their outbound requests are
synchronized and the responses come from FastAPI. One must be busy and retry successfully.

If the dashboard is offline, verify GET /api/v1/health and the configured target,
then use Retry connection. After restarting FastAPI you can resubmit the retained
draft without refreshing the page. For a slow request, wait for the timeout and
retry. Correct highlighted invalid inputs before resubmission. An explanation
failure leaves the prediction available.

See the [Phase 9 report](../reports/phase9_validation.md) for tested browser coverage.
The [notebook](../notebooks/09_end_to_end_system_validation.ipynb) runs the shared
contract and backend checks with TestClient. Run the commands above for actual UI checks.

The review indicators are diagnostic. They cannot certify safety or identify every unusual input. SHAP handles one explanation at a time per backend process. A busy response can be retried. The app handles 422 input errors, 500 failures and 503 unavailability. Browser tests cover Chromium viewport emulation, without physical device or screen-reader certification.
