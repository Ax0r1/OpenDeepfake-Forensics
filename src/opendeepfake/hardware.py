"""Hardware-agnostic device discovery. No fixed VRAM/RAM ceiling."""
from __future__ import annotations
import os, platform

def discover():
    devices=[{"id":"cpu","kind":"cpu","name":platform.processor() or platform.machine(),
              "available":True,"memory_bytes":None}]
    torch_info={"installed":False,"cuda_available":False,"mps_available":False,"device_count":0}
    try:
        import torch
        torch_info["installed"]=True; torch_info["version"]=torch.__version__
        if torch.cuda.is_available():
            torch_info["cuda_available"]=True; torch_info["device_count"]=torch.cuda.device_count()
            for i in range(torch.cuda.device_count()):
                p=torch.cuda.get_device_properties(i)
                devices.append({"id":f"cuda:{i}","kind":"cuda","name":p.name,
                                "available":True,"memory_bytes":int(p.total_memory),
                                "capability":[p.major,p.minor]})
        if getattr(torch.backends,"mps",None) and torch.backends.mps.is_available():
            torch_info["mps_available"]=True
            devices.append({"id":"mps","kind":"mps","name":"Apple MPS","available":True,"memory_bytes":None})
    except Exception as e:
        torch_info["error"]=type(e).__name__
    ram=None
    try:
        ram=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")
    except Exception: pass
    return {"devices":devices,"torch":torch_info,"ram_bytes":ram,
            "cpu_count":os.cpu_count(),"os":platform.system(),"arch":platform.machine(),
            "fixed_hardware_ceiling":None,
            "note":"Any CPU/CUDA/MPS device supported by installed PyTorch; GPU not tested unless listed from live discovery."}

def select_device(requested="auto"):
    requested=(requested or "auto").lower()
    info=discover(); ids=[d["id"] for d in info["devices"]]
    if requested!="auto":
        if requested=="cuda" and "cuda:0" in ids: return "cuda:0"
        if requested in ids: return requested
        raise ValueError(f"requested device {requested} unavailable; available {ids}")
    for pref in ids:
        if pref.startswith("cuda:"): return pref
    return "mps" if "mps" in ids else "cpu"

def suggest_batch(device="auto", model_memory_bytes=None, budget_fraction=0.7):
    dev=select_device(device)
    if dev=="cpu": return {"device":dev,"batch_size":int(os.environ.get("ODF_BATCH_SIZE",4)),
                            "precision":"fp32","reason":"cpu default, user-overridable"}
    info=discover(); mem=next((d["memory_bytes"] for d in info["devices"] if d["id"]==dev),None)
    if mem and model_memory_bytes:
        bs=max(1,int(mem*budget_fraction//max(model_memory_bytes,1)))
    else: bs=int(os.environ.get("ODF_BATCH_SIZE",8))
    return {"device":dev,"batch_size":bs,"precision":"fp16" if dev.startswith("cuda") else "fp32",
            "memory_bytes":mem,"reason":"memory-aware suggestion, user-overridable, no resolution change"}
