from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pumpwatch.inference import LABELS

Label = Literal["functional", "functional needs repair", "non functional"]
Score = Annotated[float, Field(ge=0, le=1)]


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Health(Response):
    status: Literal["healthy","unhealthy"]
    model_loaded: bool
    preprocessor_loaded: bool
    model_name: str
    api_version: str


class Info(Response):
    algorithm: str
    classification: str
    classes: list[Label]
    transformed_features: int
    estimators: int
    representation: str
    repair_threshold: float
    temperature: float
    frozen_utc: str
    task: str


class Prediction(Response):
    prediction: Label
    probabilities: dict[Label, Score]
    decision_probability: Score
    argmax_label: Label
    override: bool
    repair_pass: bool
    repair_threshold: float
    decision_explanation: str

    @model_validator(mode="after")
    def consistent(self):
        p = self.probabilities
        if (list(p) != LABELS or abs(sum(p.values())-1) > 1e-6
                or self.decision_probability != p[self.prediction]
                or self.override != (self.argmax_label != self.prediction)):
            raise ValueError("Inconsistent decision")
        return self


class Reliability(Prediction):
    confidence: Score
    entropy: float
    margin: Score
    confidence_cutoff: float
    operational_cutoff: None
    policy: str
    abstain: bool
    ood_flag: bool
    ood_score: int
    ood_features: list[str]
    ood_reasons: list[str]
    missing_fields: list[str]
    input_indicators: dict[str, bool]
    review: bool


class Contribution(Response):
    feature: str
    predictor: str
    value: float
    direction: Literal["raises","lowers"]


class Explanation(Prediction):
    contributions: list[Contribution]
    background_size: int
    empirical_base: float
    library_base: float
    raw_margin: float
    contribution_sum: float
    max_reconstruction_error: float
    interpretation: str
    limitation: str
