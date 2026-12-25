# Private academic demonstration package

**Pump Watch AI** classifies waterpoint condition at inspection. For a presentation, extract `Pump-Watch-AI-demo.zip`, open its root folder in VS Code, follow the [setup guide](../README.md), start the backend, then open [Notebook 10](../notebooks/10_final_project_demonstration.ipynb). Start Vite for a separate browser demonstration. Use the synthetic survey.

**For the reader:** [academic report](../reports/final_project_report.md) · [diagrams](../docs/workflows.md) · [system validation](../reports/phase9_validation.md) · [packaging checks](../reports/submission_readiness.md).

## Contents and boundaries

The ZIP includes the local application source and required Python modules, backend and browser checks, locked frontend packages, Python requirements, figures, selected reports and the executed walkthrough. Notebooks 01 and 07–09 are included for linked evidence. Treat historical notebooks as read-only. Prior notebook outputs may show the original Windows project path. The fresh-environment instructions use relative paths.

The service needs the trusted frozen XGBoost model, serialized transformer, configuration, checksum and the **41,580-row training CSV**. That CSV includes IDs, predictors and historical training labels. The OOD reference needs the predictors and the SHAP background sampler uses the labels. Keep this archive private. Confirm data-sharing permission before sending it outside the approved academic setting. Nothing has been uploaded or published.

The archive excludes both original CSVs, validation and held-out splits, archived evaluation material, earlier model candidates, experiment caches, build outputs, temporary environments and browser screenshots. The full workspace retains those materials. The archive is designed for demonstration and scoped application tests. It is not a training reproduction kit. Full-workspace references in the academic bibliography and historical regression instructions identify the evidence used during development.

## Integrity and repeatability

The ZIP contains `MANIFEST.sha256` listing the SHA-256 digest of every other member. Compare the archive's digest against a separately trusted copy of the adjacent checksum before using serialized artifacts. In PowerShell from the full project root, run

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\submission\Pump-Watch-AI-demo.zip
Get-Content .\submission\Pump-Watch-AI-demo.zip.sha256
```

The allowlist in `scripts/package_demo.py` contains explicit paths. From the project root run the following for a local check or to create a separately named copy. The script refuses to replace an existing ZIP or checksum.

```powershell
.\.venv\Scripts\python.exe -B scripts/package_demo.py --check
.\.venv\Scripts\python.exe -B scripts/package_demo.py --name Pump-Watch-AI-review
```

No archive includes itself. Keep the ZIP together with its external checksum. Replace the project-root path in any historical instructions with your extraction directory.
