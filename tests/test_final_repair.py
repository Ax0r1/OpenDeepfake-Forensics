import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from opendeepfake.evaluation import eer, eer_with_threshold, metrics
from opendeepfake.fusion import FEATURE_SCHEMA, validate_checkpoint, train_fusion, fuse, learned_model
from opendeepfake.hardware import discover, select_device, suggest_batch
from opendeepfake.providers import provider_status, advise
from opendeepfake.adapters import ArchitectureAdapter
from opendeepfake.registry import list_models
from opendeepfake.common import VERSION

class FinalRepair(unittest.TestCase):
    def test_version_kept(self): self.assertEqual(VERSION, "1.1.0")
    def test_eer_perfect_and_random(self):
        self.assertEqual(eer([0.9,0.8,0.2,0.1],[1,1,0,0]), 0.0)
        self.assertAlmostEqual(eer([0.5,0.5],[1,0]), 0.5, places=6)
        r=eer_with_threshold([0.9,0.1],[1,0]); self.assertEqual(r["eer"],0.0)
        self.assertIn("far", metrics([0.9,0.1],[1,0]))
    def test_fusion_schema_shared(self):
        ok,_=validate_checkpoint(learned_model()); self.assertTrue(ok)
        rows=[{"image":{"available":True,"score":0.9,"confidence":0.8}}]*5+[{"image":{"available":True,"score":0.1,"confidence":0.8}}]*5
        m=train_fusion(rows,[1]*5+[0]*5,epochs=50)
        self.assertEqual(m["feature_schema"],FEATURE_SCHEMA)
        self.assertFalse(validate_checkpoint({"weights":[1,2]})[0])
        f=fuse({"image":{"available":True,"score":0.9,"confidence":0.8}})
        self.assertIn("calibration_status",f)
    def test_hardware_agnostic(self):
        d=discover(); self.assertIsNone(d["fixed_hardware_ceiling"])
        self.assertIn(select_device("auto"), [x["id"] for x in d["devices"]])
        self.assertGreaterEqual(suggest_batch()["batch_size"],1)
        with self.assertRaises(ValueError): select_device("cuda:99")
    def test_providers_optional_no_key(self):
        for k in list(os.environ):
            if "API_KEY" in k or k.startswith("ODF_LLM"): del os.environ[k]
        st=provider_status(); self.assertTrue(st["core_works_without_any_provider"])
        self.assertFalse(any(v["configured"] for v in st.values() if isinstance(v,dict)))
        rep={"overall_assessment":"INCONCLUSIVE","fusion":{"score":0.5},"modules":{}}
        self.assertFalse(advise(rep)["available"])
    def test_model_states(self):
        self.assertEqual(ArchitectureAdapter("xception").status,"CHECKPOINT_MISSING")
        with self.assertRaises(RuntimeError): ArchitectureAdapter("xception").predict_array([0])
        states={m["status"] for m in list_models()}
        self.assertIn("CHECKPOINT_MISSING",states)
        self.assertNotIn("READY",states)  # no weights bundled, honest
    def test_dashboard_pages(self):
        src=open(os.path.join(os.path.dirname(__file__),"..","src","opendeepfake","dashboard.py")).read()
        for page in ["Image Analysis","Batch Analysis","Hardware and Resource Monitoring","System Health"]:
            self.assertIn(page,src)
if __name__=="__main__": unittest.main()
