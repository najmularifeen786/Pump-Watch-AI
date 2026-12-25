"""Real lifespan, frozen model, synthetic requests and controlled service failures."""
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.api.routes import examples
from backend.app.schemas.requests import EXAMPLE
from backend.app.schemas.responses import Health, Info, Prediction, Reliability, Explanation
from pumpwatch import inference, reliability, explain

API = "/api/v1/"
CHANGED = dict(EXAMPLE, construction_year=0, region="Shinyanga", extraction_type="gravity")


class Backend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spy = patch.object(explain,"load_bundle",wraps=explain.load_bundle)
        cls.loads = spy.start()
        cls.addClassCleanup(spy.stop)
        cls.client = cls.enterClassContext(TestClient(app))
        cls.resources = app.state.resources

    def post(self, endpoint, payload=EXAMPLE):
        response = self.client.post(API+endpoint,json=payload)
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_health(self):
        r = self.client.get(API+"health")
        self.assertEqual(r.status_code,200)
        self.assertEqual(Health.model_validate(r.json()).model_dump(),examples["health"])

    def test_info(self):
        info = Info.model_validate(self.client.get(API+"model-info").json())
        self.assertEqual(info.classes,inference.LABELS)
        self.assertEqual((info.algorithm,info.estimators,info.transformed_features),("XGBoost",260,382))
        self.assertEqual((info.repair_threshold,info.temperature),(.60,1.0))

    def test_single_load(self):
        self.post("predict")
        self.post("reliability")
        self.assertEqual(self.loads.call_count,1)

    def test_prediction(self):
        for payload in [EXAMPLE,CHANGED,dict.fromkeys(EXAMPLE)]:
            result = Prediction.model_validate(self.post("predict",payload))
            expected = inference.predict_raw(payload,self.resources.bundle).iloc[0]
            self.assertEqual(result.prediction,expected.prediction)
            self.assertEqual(list(result.probabilities),inference.LABELS)
            self.assertEqual(result.probabilities,expected[inference.LABELS].to_dict())
            self.assertAlmostEqual(sum(result.probabilities.values()),1,places=6)
            self.assertEqual(result.decision_probability,expected[result.prediction])

    def test_gate(self):
        r = self.post("predict",CHANGED)
        self.assertTrue(r["override"])
        self.assertFalse(r["repair_pass"])
        self.assertEqual(r["argmax_label"],"functional needs repair")
        self.assertEqual(r["prediction"],"functional")

    def test_reference(self):
        payload = dict(EXAMPLE,ward="Novel ward",longitude=0,latitude=0,construction_year=2018)
        r = Reliability.model_validate(self.post("reliability",payload))
        original = reliability.assess(self.resources.bundle, inference.prepare_raw(payload),
                                      self.resources.reference).iloc[0]
        for key in ["prediction","confidence","entropy","margin","repair_pass","override",
                    "decision_probability","abstain","ood_score","ood_flag","review","confidence_cutoff"]:
            self.assertEqual(getattr(r,key),original[key])
        self.assertEqual(r.ood_features,original.ood_features.split("|"))
        self.assertEqual(r.ood_reasons,original.ood_reasons.split(" | "))
        self.assertIn("ward",r.ood_features)
        self.assertIn("pump_age",r.missing_fields)
        self.assertFalse(r.input_indicators["coordinates_valid"])
        self.assertIsNone(r.operational_cutoff)

    def test_shap(self):
        r = Explanation.model_validate(self.post("explain",CHANGED))
        self.assertEqual(r.prediction,"functional")
        self.assertEqual(r.background_size,200)
        self.assertLess(r.max_reconstruction_error,5e-5)
        self.assertAlmostEqual(r.raw_margin,r.empirical_base+r.contribution_sum,delta=5e-5)
        x = inference.transform(self.resources.bundle,inference.prepare_raw(CHANGED))
        raw = self.resources.bundle[2].predict(x,output_margin=True)
        self.assertEqual(r.raw_margin,raw[0,0])
        self.assertEqual({item.direction for item in r.contributions},{"raises","lowers"})
        for item in r.contributions:
            self.assertEqual(item.value>0,item.direction=="raises")

    def test_busy(self):
        with self.resources.explainer.lock:
            r = self.client.post(API+"explain",json=EXAMPLE)
            self.assertEqual(r.status_code,503)
            self.assertIn("retry-after",r.headers)

    def test_invalid_fields(self):
        for key,value in [("population","200"),("population",-1),("gps_height",True),
                          ("longitude",200),("region",5),("permit","perhaps"),
                          ("date_recorded","2/30/13"),("threshold",.1),("temperature",2),
                          ("labels",{}),("features",[1]*382)]:
            with self.subTest(key=key):
                r = self.client.post(API+"predict",json={**EXAMPLE,key:value})
                self.assertEqual(r.status_code,422,r.text)

    def test_required(self):
        payload = EXAMPLE.copy()
        del payload["scheme_name"]
        for name in ["predict","explain","reliability"]:
            r = self.client.post(API+name,json=payload)
            self.assertEqual(r.status_code,422)
            self.assertIn("scheme_name",r.text)

    def test_malformed(self):
        for body in ['{"secret":', '[]', '{"population":NaN}']:
            r = self.client.post(API+"predict",content=body,headers={"Content-Type":"application/json"})
            self.assertEqual(r.status_code,422)
            self.assertNotIn("secret",r.text)
        self.assertEqual(self.client.get(API+"health").status_code,200)

    def test_server_failure(self):
        with patch.object(reliability,"assess",side_effect=RuntimeError("private/path")):
            r = self.client.post(API+"predict",json=EXAMPLE)
        self.assertEqual(r.status_code,500)
        self.assertNotIn("private",r.text)

    def test_docs(self):
        for url in ["/docs","/redoc","/openapi.json"]:
            self.assertEqual(self.client.get(url).status_code,200)
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(len(schema["paths"]),5)
        self.assertEqual(examples["request"],EXAMPLE)
        for path,operations in schema["paths"].items():
            op, = operations.values()
            example = op["responses"]["200"]["content"]["application/json"]["example"]
            self.assertEqual(example,examples[path.split("/")[-1]])
            if "post" in operations:
                body = op["requestBody"]["content"]["application/json"]["example"]
                self.assertEqual(body,EXAMPLE)
                self.assertEqual(self.post(path.split("/")[-1],body), example)


class Failure(unittest.TestCase):
    def test_startup(self):
        with patch.object(explain,"load_bundle",side_effect=ValueError("private/path")), TestClient(app) as c:
            r = c.get(API+"health")
            self.assertEqual(r.status_code,503)
            self.assertFalse(r.json()["model_loaded"])
            self.assertFalse(r.json()["preprocessor_loaded"])
            self.assertNotIn("private",r.text)
            self.assertEqual(c.get(API+"model-info").status_code,503)
            self.assertEqual(c.post(API+"predict",json=EXAMPLE).status_code,503)
