"""Phase 3 tests use training and validation only. Run after the saved notebook."""
import hashlib
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted

from pumpwatch.baselines import (CODES, LABELS, NAMES, PARAMS,
                                 candidates, decode, encode, load_candidate, run)
from pumpwatch.preprocessing.prepare import ROOT, FEATURES, TARGET, OUT, read_split, check_sources


class Baselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = ROOT / "models/candidates"
        cls.config = json.loads((cls.directory/"config.json").read_text())
        cls.metrics = pd.read_csv(ROOT/"reports/model_metrics.csv", index_col="model")
        cls.train = read_split("train")
        cls.valid = read_split("validation")
        cls.transformers = {k:joblib.load(OUT/f"{k}.joblib") for k in ["tree","linear"]}
        cls.X = {k:p.transform(cls.valid[FEATURES]) for k,p in cls.transformers.items()}

    def test_inputs(self):
        check_sources()
        self.assertTrue(set(self.train.id).isdisjoint(self.valid.id))
        self.assertEqual((len(self.train),len(self.valid)), (41580,8910))
        self.assertFalse({"id", TARGET, "quantity", "quantity_group"}.intersection(FEATURES))
        for file,digest in self.config["sha256"].items():
            self.assertNotIn("test.csv",file)
            self.assertEqual(hashlib.sha256((ROOT/file).read_bytes()).hexdigest(),digest)
        for x in self.X.values():
            self.assertEqual(x.shape,(8910,382))
            self.assertTrue(np.isfinite(x.data).all())

    def test_labels(self):
        self.assertEqual(self.config["labels"], CODES)
        np.testing.assert_array_equal(decode(encode(self.train[TARGET])), self.train[TARGET])
        with self.assertRaises(ValueError):
            decode([3])

    def test_balanced_training_and_parameters(self):
        self.assertEqual(len(NAMES),5)
        self.assertEqual(self.config["parameters"],PARAMS)
        weights = compute_sample_weight("balanced",self.train[TARGET].to_numpy(dtype=str))
        np.testing.assert_allclose(weights,self.train[TARGET].map(self.config["weights"]))
        for name, model in candidates().items():
            self.assertEqual(model.random_state,42)
            if name != "XGBoost":
                self.assertEqual(model.class_weight,"balanced")

    def test_training_helper(self):
        # Exercise the real training path on training rows only. No benchmark refit.
        rows = self.train.groupby(TARGET).head(50)
        x = self.transformers["tree"].transform(rows[FEATURES])
        model = candidates()["Decision Tree"]
        result = run(model,x,rows[TARGET],x)
        check_is_fitted(model)
        self.assertEqual(len(result["pred"]),len(rows))
        self.assertEqual(model.tree_.n_node_samples[0],len(rows))

    def test_reload_and_verify_metrics(self):
        self.assertEqual(list(self.metrics.index),NAMES)
        self.assertTrue(np.isfinite(self.metrics.to_numpy()).all())
        self.assertTrue((self.metrics[["fit_s","predict_s"]]>0).all().all())
        for name in NAMES:
            with self.subTest(model=name):
                model = load_candidate(self.directory,name)
                check_is_fitted(model)
                predicted = model.predict(self.X[self.config["pipeline"][name]])
                if name == "XGBoost":
                    predicted = decode(predicted)
                    self.assertEqual(model.get_booster().num_boosted_rounds(),300)
                elif name in ("Extra Trees","Random Forest"):
                    self.assertEqual(len(model.estimators_),200)
                self.assertEqual(len(predicted),8910)
                truth = self.valid[TARGET].to_numpy(dtype=str)
                cm = pd.crosstab(truth,predicted).loc[LABELS,LABELS].to_numpy()
                np.testing.assert_array_equal(cm,self.config["confusion"][name])
                report = classification_report(truth,predicted,output_dict=True,zero_division=0)
                row = self.metrics.loc[name]
                self.assertAlmostEqual(row.accuracy,report["accuracy"])
                self.assertAlmostEqual(row.balanced_accuracy,report["macro avg"]["recall"])
                for group in [*LABELS,"macro","weighted"]:
                    key = group if group in LABELS else group+" avg"
                    for metric in ["precision","recall","f1"]:
                        label = "f1-score" if metric=="f1" else metric
                        self.assertAlmostEqual(row[group+"_"+metric],report[key][label])
        self.assertEqual(self.metrics.macro_f1.idxmax(),self.config["provisional"])

    def test_figures(self):
        from PIL import Image
        folder = ROOT/"reports/figures/model_comparison"
        self.assertEqual(len(list(folder.glob("*.png"))),9)
        for path in folder.glob("*.png"):
            with Image.open(path) as image:
                image.verify()
