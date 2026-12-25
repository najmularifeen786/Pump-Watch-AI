"""Cross-endpoint checks using the UI fixture and one real application lifespan."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.requests import Survey
from backend.app.schemas.responses import Prediction, Reliability, Explanation

BASE = "/api/v1/"
SAMPLE = json.loads((Path(__file__).resolve().parents[2]/"frontend/src/sample.json").read_text())
CHANGED = dict(SAMPLE, construction_year=0, region="Shinyanga", extraction_type="gravity")


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(app))
        cls.resources = app.state.resources

    def post(self, name, data):
        return self.client.post(BASE+name, json=data)

    def test_live_contract(self):
        health = self.client.get(BASE+"health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"] and health.json()["preprocessor_loaded"])
        info = self.client.get(BASE+"model-info").json()
        self.assertEqual((info["repair_threshold"], info["temperature"]), (.60, 1))
        self.assertEqual(info["classes"], ["functional", "functional needs repair", "non functional"])
        spec = self.client.get("/openapi.json").json()
        required = spec["components"]["schemas"]["Survey"]["required"]
        self.assertEqual(len(required), 23)
        self.assertEqual(set(required), set(SAMPLE))
        Survey.model_validate(SAMPLE, strict=True)
        for route in ["predict","reliability","explain"]:
            media = spec["paths"][BASE+route]["post"]["requestBody"]["content"]["application/json"]
            self.assertEqual(media["schema"]["$ref"], "#/components/schemas/Survey")

    def test_decisions_across_requests(self):
        results = []
        for body in [SAMPLE, CHANGED, SAMPLE]:
            p = Prediction.model_validate(self.post("predict",body).json())
            r = Reliability.model_validate(self.post("reliability",body).json())
            self.assertEqual(r.model_dump(include=set(Prediction.model_fields)), p.model_dump())
            self.assertEqual(list(p.probabilities), self.client.get(BASE+"model-info").json()["classes"])
            self.assertAlmostEqual(sum(p.probabilities.values()), 1, places=6)
            self.assertEqual(p.argmax_label, max(p.probabilities,key=p.probabilities.get))
            self.assertEqual(r.ood_score,len(r.ood_reasons))
            self.assertIsNone(r.operational_cutoff)
            results.append(r)
        self.assertEqual(results[0],results[2])
        self.assertFalse(results[0].override)
        self.assertTrue(results[1].override and results[1].ood_flag)
        self.assertNotEqual(results[0].prediction,results[1].prediction)
        self.assertIs(self.resources,app.state.resources)

    def test_explicit_nulls_and_categorical_unknown(self):
        body = dict(SAMPLE, population=None, permit=None, ward=None, water_quality="unknown")
        r = Reliability.model_validate(self.post("reliability",body).json())
        self.assertTrue({"population","permit","ward"}.issubset(r.missing_fields))
        self.assertNotIn("water_quality",r.missing_fields)
        self.assertEqual(r.probabilities,self.post("predict",body).json()["probabilities"])

    def test_error_recovery(self):
        cases = [dict(SAMPLE, population="invalid-private-value"),
                 dict(SAMPLE, permit="invalid-private-value"),
                 dict(SAMPLE, **{"invalid-private-value":1}),
                 {k:v for k,v in SAMPLE.items() if k!="scheme_name"}]
        for route in ["predict","reliability","explain"]:
            responses = [self.post(route,b) for b in cases]
            responses.append(self.client.post(BASE+route, content='{"invalid-private-value":',
                                              headers={"Content-Type":"application/json"}))
            for response in responses:
                self.assertEqual(response.status_code,422)
                for token in ["invalid-private-value","Traceback","Users","site-packages"]:
                    self.assertNotIn(token,response.text)
        self.assertEqual(self.post("predict",SAMPLE).status_code,200)

    def test_overlapping_explanations(self):
        # Hold the first request inside the real lock, then call the original SHAP method.
        # No replacement predictions or contributions are supplied.
        tree = self.resources.explainer.tree
        original = tree.shap_values
        entered, resume = Event(), Event()

        def synchronized(*args, **kwargs):
            entered.set()
            if not resume.wait(20):
                raise TimeoutError("Second request failed to arrive")
            return original(*args, **kwargs)

        with patch.object(tree,"shap_values",side_effect=synchronized), ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.post,"explain",SAMPLE)
            try:
                self.assertTrue(entered.wait(15))
                busy = self.post("explain",CHANGED)
                self.assertEqual(busy.status_code,503)
                self.assertEqual(busy.headers["retry-after"],"2")
                self.assertEqual(self.post("predict",CHANGED).status_code,200)
            finally:
                resume.set()
            first_response = first.result(timeout=30)
        for body, response in [(SAMPLE, first_response),(CHANGED,self.post("explain",CHANGED))]:
            self.assertEqual(response.status_code,200)
            result = Explanation.model_validate(response.json())
            decision = self.post("predict",body).json()
            self.assertEqual(result.model_dump(include=set(Prediction.model_fields)),decision)
            self.assertLessEqual(result.max_reconstruction_error,5e-5)
            self.assertAlmostEqual(result.empirical_base+result.contribution_sum,result.raw_margin,delta=5e-5)
            self.assertTrue(all((x.value>0)==(x.direction=="raises") for x in result.contributions))
