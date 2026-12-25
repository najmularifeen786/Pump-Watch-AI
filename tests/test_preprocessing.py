"""Integration checks using only the actual CSVs and Phase 2 outputs."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd

from pumpwatch.preprocessing.cleaning import check_sources, load_data, clean, LABELS, TARGET
from pumpwatch.preprocessing.feature_engineering import engineer, FEATURES, CATEGORICAL
from pumpwatch.preprocessing.prepare import OUT, read_split
from pumpwatch.preprocessing.partition import PARTS, partition
from pumpwatch.preprocessing.pipeline import build_pipeline


class PhaseTwo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_data()
        cls.data = engineer(clean(cls.raw))
        cls.frames = {k: read_split(k) for k in PARTS}
        cls.train = cls.frames["train"][FEATURES]
        cls.fitted = {k: joblib.load(OUT / f"{k}.joblib") for k in ("linear", "tree")}
        cls.mapping = pd.concat([v.set_index("id").assign(part=k) for k,v in cls.frames.items()])
        cls.parts = cls.raw.id.map(cls.mapping.part)

    def test_snapshot_and_labels(self):
        check_sources()
        self.assertTrue(self.mapping.index.is_unique)
        self.assertEqual(len(self.mapping), 59400)
        self.assertEqual(set(self.mapping.index), set(self.raw.id))
        self.assertTrue(self.raw.id.map(self.mapping[TARGET]).eq(self.raw[TARGET]).all())
        saved = pd.read_csv(OUT / "cleaned.csv", dtype={"id": str})
        self.assertTrue(saved.id.eq(self.raw.id).all())
        self.assertTrue(saved[TARGET].eq(self.raw[TARGET]).all())

    def test_disjoint_and_stratified(self):
        actual, groups = partition(self.data)
        self.assertTrue(actual.eq(self.parts).all())
        self.assertEqual(self.parts.groupby(groups).nunique().max(), 1)
        self.assertEqual([len(self.frames[k]) for k in PARTS], [41580, 8910, 8910])
        total = self.raw[TARGET].value_counts(normalize=True)
        for frame in self.frames.values():
            self.assertEqual(set(frame[TARGET]), set(LABELS))
            self.assertLess((frame[TARGET].value_counts()-total*len(frame)).abs().max(), 1)

    def test_exact_groups_and_conflict(self):
        columns = self.raw.columns.difference(["id", TARGET]).tolist()
        group = self.raw.groupby(columns, sort=False).ngroup()
        repeats = group[group.duplicated(False)]
        self.assertEqual((repeats.nunique(), len(repeats)), (35, 72))
        self.assertEqual(self.parts.groupby(group).nunique().max(), 1)
        self.assertEqual((self.raw.groupby(group)[TARGET].nunique()>1).sum(), 1)
        conflict = self.mapping.loc[["58343","498"]]
        self.assertEqual(conflict.part.nunique(), 1)
        self.assertEqual(conflict[TARGET].nunique(), 2)

    def test_engineering(self):
        d = self.data
        self.assertEqual(d.year_conflict.sum(), 9)
        self.assertEqual(d.pump_age.isna().sum(), 20718)
        self.assertTrue(d.pump_age.dropna().ge(0).all())
        self.assertTrue(d.pump_age.isna().eq(d.age_unknown).all())
        self.assertEqual(d.longitude.isna().sum(), 1812)
        self.assertTrue(d.latitude.isna().eq(d.coordinates_valid.eq(0)).all())
        self.assertTrue(d.longitude.isna().eq(self.raw.longitude.eq("0")).all())
        self.assertEqual(d.population_zero.sum(), 21381)
        np.testing.assert_allclose(d.month_sin**2 + d.month_cos**2, 1)
        row = d.loc[d.id=="69572"].iloc[0]
        self.assertEqual((row.pump_age, row.recorded_month, row.recorded_year), (12,3,2011))

    def test_predictor_contract(self):
        config = json.loads((OUT / "preprocessing.json").read_text())
        forbidden = {"id", TARGET, "quantity", "quantity_group", "wpt_name"}
        self.assertFalse(forbidden.intersection(FEATURES))
        for pipe in self.fitted.values():
            self.assertEqual(list(pipe.feature_names_in_), FEATURES)
            self.assertEqual(list(pipe.get_feature_names_out()), config["output_names"])
            source = self.frames["validation"].iloc[:25]
            self.assertEqual((pipe.transform(source) != pipe.transform(source[FEATURES])).nnz, 0)

    def test_finite_and_no_identical_encoded_rows_across_splits(self):
        for pipe in self.fitted.values():
            seen = set()
            for frame in self.frames.values():
                matrix = pipe.transform(frame[FEATURES]).tocsr()
                matrix.eliminate_zeros()
                matrix.sort_indices()
                self.assertTrue(np.isfinite(matrix.data).all())
                self.assertEqual(matrix.shape[0], len(frame))
                rows = {(matrix.indices[a:b].tobytes(), matrix.data[a:b].tobytes())
                        for a,b in zip(matrix.indptr, matrix.indptr[1:])}
                self.assertTrue(seen.isdisjoint(rows))
                seen.update(rows)

    def test_unseen_and_missing_categories(self):
        # Use actual validation records with a provider absent from training.
        val = self.frames["validation"]
        unknown = val.loc[val.installer.notna() & ~val.installer.isin(self.train.installer)]
        self.assertGreater(len(unknown), 0)
        missing = val.loc[val.funder.isna()]
        self.assertGreater(len(missing), 0)
        for pipe in self.fitted.values():
            for frame in [unknown, missing]:
                matrix = pipe.transform(frame[FEATURES])
                self.assertTrue(np.isfinite(matrix.data).all())
                self.assertEqual(matrix.shape[0], len(frame))

    def test_only_training_statistics(self):
        for kind, pipe in self.fitted.items():
            fresh = build_pipeline(kind).fit(self.train)
            for field in ["numeric", "skewed"]:
                steps = pipe.named_transformers_[field]
                reference = fresh.named_transformers_[field]
                np.testing.assert_array_equal(steps["median"].statistics_,
                                              reference["median"].statistics_)
                if kind == "linear":
                    self.assertEqual(steps["scale"].n_samples_seen_, len(self.train))
                    np.testing.assert_allclose(steps["scale"].mean_, reference["scale"].mean_)
                else:
                    self.assertNotIn("scale", steps.named_steps)
            encoder = pipe.named_transformers_["categories"]["encode"]
            expected = fresh.named_transformers_["categories"]["encode"]
            for i in range(len(CATEGORICAL)):
                np.testing.assert_array_equal(encoder.categories_[i], expected.categories_[i])
                np.testing.assert_array_equal(encoder.infrequent_categories_[i],
                                              expected.infrequent_categories_[i])
