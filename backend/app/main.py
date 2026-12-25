"""Run from the root with src on PYTHONPATH."""
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pumpwatch.local_explanation import Busy
from .api.routes import router, examples
from .services import model_service
from .schemas.requests import Survey


@asynccontextmanager
async def lifespan(app):
    app.state.resources = None
    try:
        app.state.resources = model_service.load()
    except Exception as exc:
        logging.error("Initialization failed (%s)", type(exc).__name__)
    try:
        yield
    finally:
        app.state.resources = None


app = FastAPI(title="Pump Watch AI", version="1.0.0", lifespan=lifespan,
              description="Inspection-time classification of functional, functional needs repair "
                          "and non functional waterpoints. Scores are model estimates, without "
                          "guarantees about future breakdowns. The repair gate is independent "
                          "of the illustrative review policy. SHAP describes raw score contributions.")
app.include_router(router)

# FastAPI's schema serialization drops nulls in examples, including required keys.
# Restore the recorded examples after serialization so Swagger sends valid JSON.
generate_schema = app.openapi


def documented_schema():
    schema = generate_schema()
    schema["components"]["schemas"]["Survey"]["examples"] = [examples["request"]]
    for path, operations in schema["paths"].items():
        for operation in operations.values():
            media = operation["responses"]["200"]["content"]["application/json"]
            media["example"] = examples[path.rsplit("/", 1)[-1]]
            if "requestBody" in operation:
                operation["requestBody"]["content"]["application/json"]["example"] = examples["request"]
    return schema


app.openapi = documented_schema


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    # Never echo raw input, unknown field names or exception context.
    issues = []
    for err in exc.errors()[:25]:
        loc = [key for key in err["loc"] if key == "body" or key in Survey.model_fields]
        issues.append(dict(loc=loc, type=err["type"], msg=(
            "Use a valid M/D/YY date" if err["type"] == "value_error" else err["msg"])))
    return JSONResponse(status_code=422, content={"detail":issues})


@app.exception_handler(Busy)
async def busy(request, exc):
    return JSONResponse(status_code=503, headers={"Retry-After":"2"},
                        content={"detail":"Explanation busy. Retry shortly."})


@app.middleware("http")
async def safe_failures(request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        logging.error("API operation failed (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail":"Unable to complete request"})
