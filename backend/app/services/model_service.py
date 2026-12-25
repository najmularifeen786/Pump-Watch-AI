"""One fully initialized set of resources per application lifespan."""
from dataclasses import dataclass
from pumpwatch import explain, reliability
from pumpwatch.local_explanation import LocalExplainer


@dataclass(frozen=True)
class Resources:
    bundle: tuple
    reference: dict
    explainer: LocalExplainer


def load():
    if explain.digest(explain.FINAL/"config.json") != explain.CONFIG_HASH:
        raise ValueError("Unexpected configuration")
    bundle = explain.verified_bundle()
    return Resources(bundle, reliability.training_reference(), LocalExplainer(bundle))


def information(resources):
    cfg, _, model = resources.bundle
    return dict(algorithm=cfg["model"], classification="three-class classification",
                classes=list(cfg["labels"]), transformed_features=model.n_features_in_,
                estimators=cfg["parameters"]["n_estimators"], representation="CSR float32",
                repair_threshold=cfg["threshold"], temperature=cfg["temperature"],
                frozen_utc=cfg["frozen_utc"], task="Inspection-time waterpoint status classification")
