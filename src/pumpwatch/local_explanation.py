"""Single-record adapter for the existing Phase 5 interventional method."""
from threading import Lock
import numpy as np
from . import explain as e


class Busy(Exception):
    """A local explanation is already in progress."""


class LocalExplainer:
    def __init__(self, bundle):
        self.bundle = bundle
        self.mapping = e.feature_map(bundle[1])
        self.lock = Lock()
        x = e.transform(bundle, e.sample("train", 200))
        view = e.missing_view(x)
        model = bundle[2]
        margins = model.predict(x, output_margin=True)
        np.testing.assert_array_equal(margins, model.predict(view, output_margin=True))
        self.base = margins.astype(float).mean(axis=0)
        self.tree = e.explainer(model, view)
        self.size = x.shape[0]

    def explain(self, features, decision):
        """Return both signs for the final class after checking all three margins."""
        if not self.lock.acquire(blocking=False):
            raise Busy()
        try:
            x = e.transform(self.bundle, features)
            view = e.missing_view(x)
            model = self.bundle[2]
            margins = model.predict(x, output_margin=True)
            np.testing.assert_array_equal(margins, model.predict(view, output_margin=True))
            phi = self.tree.shap_values(view, check_additivity=False)
            errors = e.verify(phi, self.base, margins, decision[e.LABELS].to_numpy())
            k = e.LABELS.index(decision.prediction.iloc[0])
            values = phi[0, :, k]
            items = []
            for sign, direction in [(1,"raises"), (-1,"lowers")]:
                order = np.argsort(-sign * values)
                for j in order[sign * values[order] > 0][:5]:
                    entry = self.mapping.iloc[j]
                    items.append(dict(feature=entry.feature, predictor=entry.predictor,
                                      value=float(values[j]), direction=direction))
            return dict(contributions=items, background_size=self.size,
                        empirical_base=float(self.base[k]),
                        library_base=float(self.tree.expected_value[k]),
                        raw_margin=float(margins[0,k]), contribution_sum=float(values.sum()),
                        max_reconstruction_error=float(errors.max()))
        finally:
            self.lock.release()
