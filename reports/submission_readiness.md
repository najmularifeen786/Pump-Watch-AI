# Pump Watch AI · Academic submission checks

**Verdict — PASS WITH LIMITATIONS**

The project is ready for a local instructor walkthrough using the prepared environment. Start with the [project guide](../README.md), [academic report](final_project_report.md), [live notebook](../notebooks/10_final_project_demonstration.ipynb) and [private archive instructions](../submission/README.md).

## Scope and evidence

| Check | Phase 10 evidence |
|---|---|
| Academic narrative | 23 numbered report sections. Survey counts, baseline and selected scores, calibration and referral figures come from prior project summaries. The final macro F1 was carried forward from the pre-existing approved README. |
| Diagrams | Mermaid 11.17.2 parsed three flowcharts and a sequence diagram and rendered all four in headless Chrome. Static PNGs accompany the [Mermaid source](../docs/workflows.md). No new application dependency was installed. |
| Setup | Python 3.11.9, Node 24.12.0, npm 11.6.2 and the pumpwatch kernel were present. The installed Python packages satisfied an offline dry run of backend requirements and pip check. npm listed the pinned direct dependencies. The local py launcher did not resolve 3.11, so instructions check python directly. |
| Startup | The existing Playwright startup commands launched local Uvicorn and Vite. The dashboard readiness, metadata and keyboard navigation check passed in Chrome. Both servers stopped after the check. |
| API contract | All five documented method/path pairs matched OpenAPI. The 23-field sample matched the request schema and examples. Recorded response keys matched the five published schemas. |
| Notebook | Executed against live Uvicorn on 127.0.0.1 port 8000. Two GET routes, OpenAPI, two predictions, reliability and explain returned HTTP 200. All ten code cells executed in sequence with saved output. Eleven Markdown cells include an introduction, explanations immediately before each code cell and a conclusion. Notebook format validation passed. |
| Historical evidence | Phase 9 recorded 57 passing suite tests, plus independent smoke and restart probes. Phase 10 used a targeted startup check and the walkthrough. It did not repeat full suites, training, tuning or scoring. |
| Workspace | No project tree was moved or deleted. Source folders, original inputs and trusted model files remain in their existing locations. No duplicate project folder was found. |

## Integrity and packaging

The before-and-after allowlist matched for 93 SHA-256 digests. These cover the original two CSV files, training and validation partitions, frozen configuration and artifacts, earlier preprocessing bundles, selected ML and backend modules, eight earlier notebooks, prior reports and figures and selected frontend outputs. Notebook 04 was checked using file size and last-write time only because it contains evaluation evidence. Its contents, the held-out partition and archived evaluation material were excluded from reads. No previous notebook, data split, experiment output or existing build was edited.

Root and frontend ignore rules cover Python environments, bytecode, notebook checkpoints, cache and temporary files, common local credentials, local datasets, models, dependency folders, build directories, browser output and private ZIPs. A separate explicit packaging list provides the actual inclusion boundary. The training table and frozen bundle are intentional exceptions to the source checkout exclusions. There is no dependency on Git publication.

Run `python -B scripts/package_demo.py --check` using the project environment to verify all allowed paths, JSON, included notebook structure, Markdown links and common credential patterns. The writer rejects duplicate, missing and redirected paths, refuses name collisions and checks each archived member against the source digest. It creates an internal manifest and a separate archive checksum. The original project remains the source of historical experiment evidence.

## Limits and submission decisions

- Keep the package private. The application depends on training rows, and historical output can include local paths. Review redistribution permissions before sharing. A pattern scan cannot guarantee the absence of every form of sensitive content.
- A clean installation on another computer was not tested. Use the existing trusted artifacts, Python 3.11, compatible Node tooling and an available loopback port. Interactive Swagger assets may require internet access.
- The historical Firefox, WebKit, physical-device and screen-reader limitations still apply. The notebook uses real HTTP, whereas the Phase 9 classroom checks use TestClient. Neither establishes production readiness.
- A Windows event-loop warning during notebook conversion did not prevent execution. If a live cell fails, check server readiness and rerun the failed cell after addressing the error.
- No university cover sheet, author identifiers, institutional declaration or external submission was supplied. Add institution-specific material separately if required. The project uses internal evidence references. It makes no additional claim of data licensing, ownership or public hosting.
