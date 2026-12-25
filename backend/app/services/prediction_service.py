"""Adapt Phase 6's frozen prediction and diagnostic fields to JSON."""
from pumpwatch import inference, reliability


def evaluate(resources, survey):
    features = inference.prepare_raw(survey.model_dump())
    decision = reliability.assess(resources.bundle, features, resources.reference)
    return features, decision


def prediction(resources, decision):
    row = decision.iloc[0]
    cutoff = resources.bundle[0]["threshold"]
    reason = (f"The repair score meets the {cutoff:.2f} threshold." if row.repair_pass else
              f"The repair score is below {cutoff:.2f}. The stronger non-repair alternative wins.")
    return dict(prediction=row.prediction, probabilities=row[inference.LABELS].to_dict(),
                decision_probability=row.decision_probability, argmax_label=row.argmax_label,
                override=bool(row.override), repair_pass=bool(row.repair_pass),
                repair_threshold=cutoff, decision_explanation=reason)


def diagnostics(features, decision):
    row = decision.iloc[0]
    keys = ["confidence","entropy","margin","confidence_cutoff","abstain","ood_flag",
            "ood_score","review"]
    return dict(**row[keys].to_dict(), operational_cutoff=None,
                policy="Illustrative review only. No operational cutoff is configured. "
                       "Unusual inputs do not establish error or danger.",
                ood_features=row.ood_features.split("|") if row.ood_features else [],
                ood_reasons=row.ood_reasons.split(" | ") if row.ood_reasons else [],
                missing_fields=row.missing_fields.split("|") if row.missing_fields else [],
                input_indicators={key:bool(features[key].iloc[0]) for key in reliability.FLAGS})
