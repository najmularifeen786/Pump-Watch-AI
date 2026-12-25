"""Phase 5 checks on sampled training and validation data only."""
import unittest
import numpy as np
import pandas as pd
import shap
from scipy.special import softmax

from pumpwatch.explain import (CONFIG_HASH, FINAL, REPORT, FEATURES, LABELS, TARGET, REPAIR,
                               digest, explainer, importance, local_table, missing_view,
                               sample, transform)
from pumpwatch.shap_analysis import load_evidence


class Explanations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle,cls.bg,cls.valid,cls.x,cls.pred,cls.mapping,cls.a = load_evidence()
        cls.phi = cls.a["values"]

    def test_frozen_contract(self):
        cfg,pipe,model = self.bundle
        self.assertEqual(digest(FINAL/"config.json"),CONFIG_HASH)
        for key,h in cfg["hashes"].items():
            self.assertEqual(digest(FINAL/key),h)
        self.assertEqual(cfg["threshold"],.60)
        self.assertEqual(cfg["labels"],{"functional":0,"functional needs repair":1,"non functional":2})
        np.testing.assert_array_equal(model.classes_,np.arange(3))
        self.assertEqual(cfg["representation"],"csr")
        self.assertEqual(cfg["temperature"],1.0)

    def test_samples(self):
        self.assertEqual((len(self.bg),len(self.valid)),(200,400))
        self.assertTrue(set(self.bg.id).isdisjoint(self.valid.id))
        np.testing.assert_array_equal(sample("validation",400).id,self.valid.id)
        with self.assertRaises(ValueError):
            sample("unsupported",1)

    def test_tree_explainer_and_live_contributions(self):
        bg = transform(self.bundle,self.bg)
        tree = explainer(self.bundle[2],missing_view(bg))
        self.assertIsInstance(tree,shap.TreeExplainer)
        self.assertEqual(tree.data.shape,(200,382))
        current = tree.shap_values(missing_view(self.x[:2]),check_additivity=False)
        self.assertEqual(current.shape,(2,382,3))
        np.testing.assert_allclose(current,self.phi[:2],atol=1e-7)
        np.testing.assert_allclose(tree.expected_value,self.a["original"],atol=1e-7)

    def test_sparse_equivalence_and_reconstruction(self):
        self.assertEqual(self.phi.shape,(400,382,3))
        for x in [self.x,transform(self.bundle,self.bg)]:
            np.testing.assert_array_equal(self.bundle[2].predict(x,output_margin=True),
                                          self.bundle[2].predict(missing_view(x),output_margin=True))
        margins = self.a["base"]+self.phi.sum(axis=1)
        np.testing.assert_allclose(margins,self.a["margins"],rtol=0,atol=5e-5)
        np.testing.assert_allclose(softmax(margins,axis=1),self.pred[LABELS],rtol=0,atol=1e-5)

    def test_feature_ownership(self):
        np.testing.assert_array_equal(self.mapping.feature,self.bundle[1].get_feature_names_out())
        self.assertEqual(self.mapping.feature.nunique(),382)
        self.assertEqual(set(self.mapping.predictor),set(FEATURES))
        # Independent check: shift one categorical field across the validation
        # sample, then check the ownership of changed output positions.
        from pumpwatch.preprocessing.feature_engineering import CATEGORICAL
        for field in CATEGORICAL:
            probe = self.valid[FEATURES].copy()
            probe[field] = probe[field].shift(1)
            changed = (self.x!=transform(self.bundle,probe)).nonzero()[1]
            self.assertEqual(set(self.mapping.predictor.iloc[changed]),{field})

    def test_grouped_importance(self):
        table,groups = importance(self.phi,self.mapping)
        saved = pd.read_csv(REPORT/"shap_grouped_importance.csv",index_col="predictor")
        pd.testing.assert_frame_equal(groups,saved)
        for field in FEATURES:
            mask = self.mapping.predictor.eq(field).to_numpy()
            expected = np.abs(self.phi[:,mask,:]).sum(axis=1).mean(axis=0)
            np.testing.assert_allclose(saved.loc[field,LABELS],expected)
        np.testing.assert_allclose(table[LABELS].sum(),groups[LABELS].sum())
        self.assertAlmostEqual(saved.overall.sum(),np.abs(self.phi).sum(axis=1).mean())

    def test_local_consistency(self):
        local = local_table(self.valid,self.pred,self.phi,self.mapping)
        saved = pd.read_csv(REPORT/"shap_local_examples.csv",dtype={"id":str})
        pd.testing.assert_frame_equal(local,saved,check_dtype=False)
        self.assertEqual(len(local),5)
        self.assertTrue(local.changed.any())
        for _,case in local.iterrows():
            i = case["row"]
            self.assertEqual(case.actual,self.valid[TARGET].iloc[i])
            self.assertEqual(case.prediction,self.pred.prediction.iloc[i])
            self.assertEqual(case.prediction==LABELS[REPAIR],case[LABELS[REPAIR]]>=.6)
            self.assertEqual(case.changed,case["argmax"]!=case.prediction)
            self.assertEqual(case["argmax"],LABELS[np.argmax(case[LABELS].to_numpy(dtype=float))])
