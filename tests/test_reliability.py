"""Isolated Phase 6 unit and frozen validation regression tests."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from pumpwatch import reliability as r
from pumpwatch import reliability_analysis as a
from pumpwatch.inference import FINAL, digest, load_bundle, transform, LABELS
from pumpwatch.preprocessing.prepare import read_split


class Maths(unittest.TestCase):
    def test_signals(self):
        u = r.uncertainty([[1,0,0],[1/3]*3,[.2,.7,.1]])
        np.testing.assert_allclose(u.confidence, [1,1/3,.7])
        np.testing.assert_allclose(u.margin, [1,0,.5])
        np.testing.assert_allclose(u.entropy[:2], [0,np.log(3)])
        for bad in ([[0,0,0]], [[-1,1,1]], [[np.nan,1,0]], [[.5,.5]]):
            with self.assertRaises(ValueError):
                r.uncertainty(bad)

    def test_scores(self):
        s, bins = a.calibration(LABELS[:2], [[.75,.25,0]]*2)
        self.assertAlmostEqual(s["log_loss"], -np.log(.75*.25)/2)
        self.assertAlmostEqual(s["brier"], .625)
        self.assertEqual(s["ece_top"], .25)
        self.assertEqual(s["ece_functional"], .25)
        self.assertEqual(s["brier_functional"], .3125)
        perfect, table = a.calibration(LABELS, np.eye(3))
        self.assertEqual(max(perfect.values()), 0)
        self.assertEqual(table.n.sum(), 12)

    def test_selection(self):
        d = pd.DataFrame(dict(actual=LABELS+[LABELS[1]],prediction=LABELS[:2]+[LABELS[0]]*2))
        s = a.selective(d,[1,1,1,0])
        self.assertEqual(s["coverage"],.75)
        self.assertAlmostEqual(s["risk"],1/3)
        self.assertAlmostEqual(s["macro_f1"],(2/3+1)/3)
        self.assertEqual(s["repair_detection"],.5)
        self.assertEqual(s["recall_"+LABELS[1]],1)
        self.assertTrue(np.isnan(a.selective(d,[0]*4)["accuracy"]))


class Frozen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle()
        cls.valid = read_split("validation")
        cls.ref = r.training_reference()
        cls.d = r.assess(cls.bundle,cls.valid,cls.ref)

    def test_contract(self):
        cfg = self.bundle[0]
        self.assertEqual(digest(FINAL/"config.json"),
                         "f6bfc4a5453b446a35d1b793a404007f1505ed24067c182b307fa920995c7c0f")
        for file,sha in cfg["hashes"].items():
            self.assertEqual(digest(FINAL/file),sha)
        self.assertEqual(cfg["labels"],{"functional":0,"functional needs repair":1,"non functional":2})
        self.assertEqual((cfg["threshold"],cfg["temperature"]),(.6,1.))
        x = transform(self.bundle,self.valid.head())
        self.assertEqual((x.format,x.dtype,x.shape),("csr",np.float32,(5,382)))

    def test_no_other_splits(self):
        def guarded(name):
            self.assertIn(name,("train","validation"))
            return read_split(name)
        with patch.object(r,"read_split",side_effect=guarded) as ref_read, \
                patch.object(a,"read_split",side_effect=guarded) as diag_read:
            d, table, _, b = a.diagnostics()
            ref_read.assert_called_once_with("train")
            self.assertEqual([c.args[0] for c in diag_read.call_args_list],["train","validation"])
        np.testing.assert_allclose(d[LABELS],self.d[LABELS])
        self.assertEqual(b[0],0)
        self.assertAlmostEqual(table.log_loss.iloc[0],.6071724356)

    def test_reference(self):
        t = read_split("train")
        self.assertEqual(self.ref["n"],41580)
        self.assertEqual(self.ref["levels"]["ward"], set(t.ward.dropna()))
        np.testing.assert_allclose(self.ref["bounds"]["population"],t.population.quantile([.005,.995]))
        x = self.valid.head(1).assign(ward="new ward",population=10**10,coordinates_valid=0)
        row = r.detect(x,self.ref).iloc[0]
        self.assertTrue(row.ood_flag)
        for key in ["ward","population","coordinates_valid"]:
            self.assertIn(key,row.ood_features)

    def test_archive(self):
        prev = pd.read_csv(a.OPT/"frozen_validation.csv",dtype={"id":str},float_precision="round_trip")
        np.testing.assert_array_equal(self.valid.id,prev.id)
        np.testing.assert_array_equal(self.d.prediction,prev.prediction)
        np.testing.assert_array_equal(r.probabilities(self.d[LABELS]),prev[LABELS])
        np.testing.assert_array_equal(self.d.prediction.eq(LABELS[1]),self.d[LABELS[1]].ge(.6))
        np.testing.assert_array_equal(self.d.repair_pass,self.d.prediction.eq(LABELS[1]))

    def test_review(self):
        d = self.d
        np.testing.assert_array_equal(d.abstain,d.confidence.lt(.70))
        np.testing.assert_array_equal(d.ood_flag,d.ood_reasons.ne(""))
        np.testing.assert_array_equal(d.review,d.abstain | d.ood_flag | d.override)
        self.assertTrue(d.loc[d.override,"decision_probability"].lt(d.loc[d.override,"confidence"]).all())
