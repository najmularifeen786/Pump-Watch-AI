"""Check and package explicit classroom files. Never traverse datasets or model folders."""
import argparse
import hashlib
import json
import posixpath
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = """
README.md .gitignore submission/README.md scripts/package_demo.py
requirements-phase1.txt requirements-phase2.txt requirements-phase3.txt
requirements-phase5.txt requirements-phase6.txt
docs/workflows.md docs/figures/workflow-1.png docs/figures/workflow-2.png
docs/figures/workflow-3.png docs/figures/workflow-4.png
notebooks/01_dataset_understanding_and_eda.ipynb
notebooks/07_fastapi_backend_and_ml_integration.ipynb
notebooks/08_frontend_and_api_integration.ipynb
notebooks/09_end_to_end_system_validation.ipynb
notebooks/10_final_project_demonstration.ipynb
reports/eda_summary.md reports/phase9_validation.md reports/final_project_report.md
reports/submission_readiness.md
reports/figures/eda/01_status.png reports/figures/eda/02_missing.png
reports/figures/eda/03_construction_year.png reports/figures/eda/04_cohort_status.png
reports/figures/eda/05_extraction.png reports/figures/eda/06_waterpoint.png
reports/figures/eda/07_quantity.png reports/figures/eda/08_region.png
reports/figures/eda/09_locations.png reports/figures/eda/10_numeric.png
reports/figures/shap/grouped_overall.png reports/figures/reliability/02_classes.png
models/final/xgboost.ubj models/final/preprocessor.joblib
models/final/config.json models/final/config.sha256 data/splits/train.csv
backend/__init__.py backend/README.md backend/requirements.txt
backend/app/__init__.py backend/app/main.py backend/app/examples.json
backend/app/api/__init__.py backend/app/api/routes.py
backend/app/schemas/__init__.py backend/app/schemas/requests.py backend/app/schemas/responses.py
backend/app/services/__init__.py backend/app/services/model_service.py
backend/app/services/prediction_service.py backend/tests/__init__.py
backend/tests/test_api.py backend/tests/test_integration.py
frontend/.gitignore frontend/README.md frontend/index.html frontend/package.json
frontend/package-lock.json frontend/playwright.config.js frontend/vite.config.js
frontend/assets/landscape.svg frontend/src/api.js frontend/src/App.jsx
frontend/src/categories.json frontend/src/Dashboard.jsx frontend/src/main.jsx
frontend/src/Results.jsx frontend/src/sample.json frontend/src/style.css frontend/src/Survey.jsx
frontend/integration/recovery.mjs frontend/tests/session.spec.js frontend/tests/ui.spec.js
src/pumpwatch/__init__.py src/pumpwatch/baselines.py src/pumpwatch/decisions.py
src/pumpwatch/explain.py src/pumpwatch/inference.py src/pumpwatch/local_explanation.py
src/pumpwatch/optimization.py src/pumpwatch/reliability.py
src/pumpwatch/preprocessing/__init__.py src/pumpwatch/preprocessing/cleaning.py
src/pumpwatch/preprocessing/feature_engineering.py src/pumpwatch/preprocessing/partition.py
src/pumpwatch/preprocessing/pipeline.py src/pumpwatch/preprocessing/prepare.py
""".split()


def inspect():
    import nbformat
    links = 0
    hashes = {}
    # Pattern scan covers common credentials. It cannot certify absence of all secrets.
    secret = re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|AKIA[A-Z0-9]{16}|"
                        r"gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{32,}|"
                        r"(?i:(?:password|api[_-]?key|secret|access_token)\s*[:=]\s*['\"][^'\"]{8,})")
    for name in FILES:
        path = ROOT/name
        if not path.is_file() or path.resolve()!=path or name in hashes:
            raise ValueError(f"Missing, redirected or repeated file: {name}")
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if path.suffix in {'.png','.ubj','.joblib'}:
            continue
        text = raw.decode('utf-8-sig')
        if secret.search(text):
            raise ValueError(f"Review possible credential in {name}")
        if name.endswith('.json'):
            json.loads(text)
        if name.endswith('.ipynb'):
            notebook = nbformat.reads(text,as_version=4)
            nbformat.validate(notebook)
            text = '\n'.join(c.source for c in notebook.cells if c.cell_type=='markdown')
        if name.endswith(('.md','.ipynb')):
            for link in re.findall(r'\]\(([^)]+)\)', text):
                if link.startswith(('https://','http://','#')):
                    continue
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name),link.split('#')[0]))
                if target not in FILES:
                    raise ValueError(f"Unresolved reference: {name} -> {link}")
                links += 1
    print(f"{len(hashes)} unique files, {links} local references, no credential pattern matches")
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--name',default='Pump-Watch-AI-demo')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',args.name):
        parser.error('Use a simple archive name')
    hashes = inspect()
    if args.check:
        return
    archive = ROOT/'submission'/(args.name+'.zip')
    sidecar = archive.with_suffix('.zip.sha256')
    if archive.exists() or sidecar.exists():
        parser.error('Choose a new archive name')
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name in FILES:
            z.write(ROOT/name,name)
        z.writestr('MANIFEST.sha256',''.join(f'{h}  {n}\n' for n,h in hashes.items()))
    with ZipFile(archive) as z:
        if z.testzip() or any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in hashes.items()):
            raise ValueError('Archive verification failed')
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with sidecar.open('x',encoding='ascii') as stream:
        stream.write(f'{digest}  {archive.name}\n')
    print(archive.name,archive.stat().st_size,digest)


if __name__=='__main__':
    main()
