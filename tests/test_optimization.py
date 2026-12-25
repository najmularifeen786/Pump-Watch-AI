"""Validate from saved results. Never load the held-out split or score it again."""
import json
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight

from pumpwatch.baselines import NAMES, LABELS, CODES, REPAIR, encode, decode, load_candidate
from pumpwatch.decisions import decide, R, rescale
from pumpwatch.optimization import PROFILES, OPT, REPORT, read_split, TARGET, ROOT
from pumpwatch.inference import FINAL, load_bundle, predict_raw, digest
from pumpwatch.validation import ranking, threshold_trials
from pumpwatch.preprocessing.partition import KEYS
from pumpwatch.freeze import EXPECTED


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = read_split("train")
        cls.valid = read_split("validation")
        cls.bundle = load_bundle()
        cls.cfg = cls.bundle[0]

    def test_profiles_and_folds(self):
        self.assertEqual(set(PROFILES),set(NAMES))
        saved = pd.read_csv(OPT/"folds.csv",dtype={"id":str})
        self.assertEqual(saved.id.tolist(),self.train.id.tolist())
        self.assertTrue(set(saved.id).isdisjoint(self.valid.id))
        group = self.train.groupby(KEYS,dropna=False,sort=False).ngroup()
        self.assertEqual(saved.fold.groupby(group).nunique().max(),1)
        counts = pd.crosstab(saved.fold,self.train[TARGET])
        self.assertTrue(((counts.max()-counts.min())<=1).all())
        for name in NAMES:
            cv = pd.read_csv(OPT/(name+".csv"))
            self.assertEqual(len(cv),9)
            mean = cv.groupby("profile").macro_f1.mean()
            winner = json.loads((OPT/(name+".json")).read_text())
            self.assertEqual(winner["profile"],mean.idxmax())
            self.assertAlmostEqual(winner["cv_f1"],mean.max())
            self.assertEqual(winner["parameters"]["random_state"],42)
            self.assertTrue((cv.fit_rows+cv.score_rows==len(self.train)).all())

    def test_fold_weights_and_oof(self):
        assignments = pd.read_csv(OPT/"folds.csv")
        for fold in range(3):
            y = self.train.loc[assignments.fold.ne(fold),TARGET].to_numpy(dtype=str)
            w = compute_sample_weight("balanced",y)
            for label in LABELS:
                np.testing.assert_allclose(w[y==label].sum(),len(y)/3)
        for n in NAMES:
            oof = np.load(OPT/(n+".npy"))
            self.assertEqual(oof.shape,(41580,3))
            np.testing.assert_allclose(oof.sum(axis=1),1,atol=1e-5)

    def test_candidates_and_rules(self):
        self.assertEqual(self.cfg["labels"],CODES)
        self.assertEqual(self.cfg["model"],ranking().index[0])
        np.testing.assert_array_equal(decode(encode(LABELS)),LABELS)
        settings = json.loads((OPT/"config.json").read_text())
        for n in NAMES:
            model = load_candidate(OPT,n)
            self.assertEqual(model.n_features_in_,382)
            p = np.load(OPT/(n+"_validation.npz"))
            np.testing.assert_allclose(rescale(p["original"],settings[n]["temperature"]),p["chosen"])
            _,chosen = threshold_trials(self.valid[TARGET],p["chosen"])
            self.assertEqual(chosen,settings[n]["threshold"])
            if chosen is not None:
                np.testing.assert_array_equal(decide(p["chosen"],chosen)==REPAIR,p["chosen"][:,R]>=chosen)
            np.testing.assert_array_equal(decide(p["chosen"]),decide(p["original"]))

    def test_raw_validation_reproduction(self):
        source = pd.read_csv(ROOT/"Taarifa Main Dataset.csv",dtype=str,keep_default_na=False).set_index("id")
        archive = pd.read_csv(OPT/"frozen_validation.csv",dtype={"id":str})
        self.assertEqual(archive.id.tolist(),self.valid.id.tolist())
        p = predict_raw(source.loc[archive.id.tolist()],self.bundle)
        np.testing.assert_allclose(p[LABELS].sum(axis=1),1,atol=1e-5)
        self.assertTrue(p[LABELS].ge(0).all().all())
        np.testing.assert_array_equal(p.prediction,archive.prediction)
        np.testing.assert_allclose(p[LABELS],archive[LABELS],atol=1e-6)
        with self.assertRaises(ValueError):
            predict_raw({},self.bundle)

    def test_freeze_and_receipt(self):
        when,config_hash = (FINAL/"evaluation.lock").read_text().split()
        self.assertGreater(when,self.cfg["frozen_utc"])
        self.assertEqual(config_hash,digest(FINAL/"config.json"))
        self.assertEqual(self.cfg["validation_sha256"],digest(REPORT/"optimization_metrics.csv"))
        evidence = json.loads((FINAL/"evaluation.json").read_text())
        self.assertEqual(evidence["input_sha256"],EXPECTED)
        self.assertEqual(evidence["predictions_sha256"],digest(FINAL/"evaluation.csv"))
        self.assertEqual(evidence["metrics_sha256"],digest(REPORT/"final_test_metrics.csv"))

    def test_cached_evaluation_replay(self):
        # Replay only the decision layer on stored probabilities. No second model call.
        saved = pd.read_csv(FINAL/"evaluation.csv",float_precision="round_trip")
        self.assertEqual(saved.id.nunique(),8910)
        np.testing.assert_array_equal(decide(saved[LABELS].to_numpy(),self.cfg["threshold"]),saved.prediction)
        stats = classification_report(saved.actual,saved.prediction,output_dict=True,zero_division=0)
        actual = pd.read_csv(REPORT/"final_test_metrics.csv").iloc[0]
        self.assertAlmostEqual(stats["accuracy"],actual.accuracy)
        self.assertAlmostEqual(stats["macro avg"]["recall"],actual.balanced_accuracy)
        for group in [*LABELS,"macro","weighted"]:
            values = stats[group if group in LABELS else group+" avg"]
            for key in ["precision","recall","f1"]:
                self.assertAlmostEqual(values["f1-score" if key=="f1" else key],actual[group+"_"+key])
        self.assertEqual(actual.correct+actual.missed,stats[REPAIR]["support"])
