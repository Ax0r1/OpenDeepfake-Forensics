import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image
from opendeepfake.ensemble import ensemble_mean, ensemble_report, logit_average, tta_combine
from opendeepfake.augmentation import tta_views, random_image_augment, audio_add_noise, ROBUSTNESS_CONDITIONS
from opendeepfake.compare import compare_systems

def test_ensemble_missing_and_weights():
    assert abs(ensemble_mean([0.8,None,0.4])-0.6)<1e-9
    assert abs(ensemble_mean([1.0,0.0],weights=[3,1])-0.75)<1e-9
    r=ensemble_report({"a":0.9,"b":None,"c":0.7})
    assert r["members_missing"]==["b"] and abs(r["score"]-0.8)<1e-9
    try:
        ensemble_mean([None]); assert False
    except ValueError: pass

def test_tta_and_logit():
    assert logit_average([0.5,0.5])==0.5
    out=tta_combine([0.9,0.85,0.1,0.88,0.86])
    assert out["views"]==5 and 0.8<out["score"]<0.92  # trimmed drops outlier

def test_augmentation_deterministic():
    img=Image.new("RGB",(64,64),(120,80,40))
    views=tta_views(img); assert set(views)=={"identity","flip","jpeg70","resize05","crop85"}
    a,rec1=random_image_augment(img,seed=7); b,rec2=random_image_augment(img,seed=7)
    assert rec1==rec2 and a.size==img.size
    wav=np.zeros(1600); noisy=audio_add_noise(wav+0.1,snr_db=20,seed=1)
    assert len(noisy)==1600 and np.max(np.abs(noisy))<=1.0
    assert "jpeg_q50" in ROBUSTNESS_CONDITIONS

def test_compare_fairness_and_coverage():
    labels={str(i):i%2 for i in range(40)}
    good={k:(0.9 if v else 0.1) for k,v in labels.items()}
    weak={k:0.5 for k in labels}
    partial={k:good[k] for k in list(labels)[:10]}
    r=compare_systems({"ours":good,"rival":weak,"partial":partial},labels,rounds=100)
    assert r["systems"]["ours"]["metrics"]["roc_auc"]==1.0
    assert r["systems"]["partial"]["complete"] is False
    assert r["systems"]["partial"]["coverage"]==0.25
    pair=r["pairwise"]["ours vs rival"]
    assert pair["auc_diff_ci95"][0]>0  # real difference on this fixture only

def test_download_helper_gates():
    script=Path(__file__).parents[1]/"scripts"/"download_data.py"
    out=subprocess.run([sys.executable,str(script),"list"],capture_output=True,text=True)
    assert out.returncode==0 and "asvspoof2019" in out.stdout
    gated=subprocess.run([sys.executable,str(script),"fetch","faceforensics","--yes"],
                         capture_output=True,text=True)
    assert gated.returncode==3 and "NOT FETCHED" in gated.stdout

def test_configs_valid_and_version():
    root=Path(__file__).parents[1]
    for name in ("train_image_gpu.json","train_audio_gpu.json","competition_benchmark.json"):
        cfg=json.loads((root/"configs"/name).read_text())
        assert cfg["version"]=="1.1.0"
