import csv, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from opendeepfake.fusion import FEATURE_SCHEMA, validate_checkpoint, save_calibration, load_calibration, calibrate
from opendeepfake.training import train_fusion, train_torch_classifier
from opendeepfake.datasets import DatasetAdapter, stream_sha256
from opendeepfake.evaluation import eer, metrics
from opendeepfake.common import VERSION

class FinalRepair2(unittest.TestCase):
    def test_version(self): self.assertEqual(VERSION, "1.1.0")
    def test_training_fusion_canonical_12(self):
        rows=[{"image":0.9,"audio":0.8}]*20+[{"image":0.1}]*20
        with tempfile.TemporaryDirectory() as td:
            r=train_fusion(rows,[1]*20+[0]*20,td)
            self.assertEqual(len(r["model"]["weights"]),12)
            self.assertEqual(r["feature_schema"],FEATURE_SCHEMA)
            self.assertTrue(validate_checkpoint(r["model"])[0])
            self.assertEqual(r["splits"]["train"]+r["splits"]["calibration"]+r["splits"]["test"],40)
            self.assertIn("reliability_diagram",r["model"]["calibration_report"])
    def test_strict_schema_rejects_missing(self):
        self.assertFalse(validate_checkpoint({"weights":[0]*12})[0])
    def test_calibration_persistence(self):
        cal=calibrate([0.9,0.1,0.8,0.2],[1,0,1,0])
        with tempfile.TemporaryDirectory() as td:
            p=os.path.join(td,"cal.json"); save_calibration(cal,p)
            self.assertEqual(load_calibration(p)["method"],"platt")
    def test_dataset_leakage_and_hash(self):
        with tempfile.TemporaryDirectory() as td:
            f=os.path.join(td,"a.bin"); open(f,"wb").write(b"x"*100000)
            self.assertEqual(len(stream_sha256(f)),64)
            man=os.path.join(td,"m.csv")
            with open(man,"w",newline="") as fh:
                w=csv.writer(fh); w.writerow(["path","label","group","identity"])
                for i in range(30): w.writerow([f,i%2,f"src{i//3}",f"id{i//5}"])
            a=DatasetAdapter("dfdc",man); a.load(verify_files=True)
            tr,va,te=a.split()
            for key in ("group","identity"):
                sets=[{r[key] for r in part} for part in (tr,va,te)]
                self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            self.assertTrue(a.duplicate_content())
            with self.assertRaises(ValueError): a.split(ratios=(0.5,0.5,0.5))
    def test_unknown_group_fails(self):
        with tempfile.TemporaryDirectory() as td:
            man=os.path.join(td,"m.csv")
            with open(man,"w",newline="") as fh:
                w=csv.writer(fh); w.writerow(["path","label","group","identity"])
                w.writerow(["x.jpg",1,"",""])
            a=DatasetAdapter("dfdc",man); a.load()
            with self.assertRaises(ValueError): a.split()
    def test_eer_known(self):
        self.assertAlmostEqual(eer([0.9,0.7,0.3,0.1],[1,1,0,0]),0.0)
        self.assertAlmostEqual(eer([0.1,0.3,0.7,0.9],[1,1,0,0]),1.0)
        m=metrics([0.9,0.1],[1,0]); self.assertEqual(m["mcc"],1.0)
    def test_torch_training_honest_without_torch(self):
        try:
            import torch  # noqa
            self.skipTest("torch installed; deep training needs operator data")
        except ImportError:
            with self.assertRaises(RuntimeError):
                train_torch_classifier(None,[])
if __name__=="__main__": unittest.main()
