import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request, Response
from ..schemas.requests import Survey
from ..schemas.responses import Health, Info, Prediction, Reliability, Explanation
from ..services import model_service as models, prediction_service as service

router = APIRouter(prefix="/api/v1", responses={503: {"description":"Resources unavailable or SHAP busy"}})
examples = json.loads((Path(__file__).parents[1]/"examples.json").read_text())


def responses(name):
    return {200: {"content":{"application/json":{"example":examples[name]}}},
            500: {"description":"Internal operation failed"}}


def ready(request):
    resources = getattr(request.app.state, "resources", None)
    if resources is None:
        raise HTTPException(503, "Model resources unavailable")
    return resources


@router.get("/health", response_model=Health, responses={**responses("health"),503:{"model":Health}})
def health(request: Request, response: Response):
    """Check readiness of the complete inference, reference and explanation bundle."""
    ok = getattr(request.app.state, "resources", None) is not None
    if not ok:
        response.status_code = 503
    return Health(status="healthy" if ok else "unhealthy", model_loaded=ok,
                  preprocessor_loaded=ok, model_name="XGBoost", api_version=request.app.version)


@router.get("/model-info", response_model=Info, responses=responses("model-info"))
def information(request: Request):
    """Describe the frozen inspection-time classifier and its ordered classes."""
    return models.information(ready(request))


@router.post("/predict", response_model=Prediction, responses=responses("predict"))
def predict(request: Request, survey: Survey):
    """Report original scores, their argmax and the final decision after the 0.60 repair gate."""
    resources = ready(request)
    _, decision = service.evaluate(resources, survey)
    return service.prediction(resources, decision)


@router.post("/reliability", response_model=Reliability, responses=responses("reliability"))
def reliability(request: Request, survey: Survey):
    """Add ambiguity and training-reference warnings. Review is illustrative, not proof of failure."""
    resources = ready(request)
    features, decision = service.evaluate(resources, survey)
    return {**service.prediction(resources, decision), **service.diagnostics(features, decision)}


@router.post("/explain", response_model=Explanation, responses=responses("explain"))
def explain(request: Request, survey: Survey):
    """Explain the final class margin with interventional TreeSHAP. One active explanation per process."""
    resources = ready(request)
    features, decision = service.evaluate(resources, survey)
    return dict(**service.prediction(resources, decision),
                **resources.explainer.explain(features, decision),
                interpretation="Up to five transformed columns per direction. Signed SHAP values "
                               "shift the final class raw margin. They are neither probabilities "
                               "nor causal effects. The sum includes all 382 columns.",
                limitation="SHAP 0.51.0 uses a scalar XGBoost intercept. Reconstruction uses "
                           "empirical training margins and leaves contributions unchanged.")
