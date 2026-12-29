#!/usr/bin/env python3
"""GPU verification for Muhammed's laptop. Run: python scripts/gpu_test.py
Prints a paste-ready report. No GPU here = honest NOT RUN."""
import json, sys, time
def main():
    r = {"torch": None, "cuda_available": False, "status": "NOT_RUN"}
    try:
        import torch
    except ImportError:
        r["reason"] = "PyTorch not installed: pip install -e .[ml] (CUDA build)"
        print(json.dumps(r, indent=2)); return 0
    r["torch"] = torch.__version__; r["cuda_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        r["reason"] = "no CUDA device visible"; print(json.dumps(r, indent=2)); return 0
    dev = torch.cuda.get_device_properties(0)
    r.update(gpu=dev.name, vram_gb=round(dev.total_memory/1e9, 1),
             capability=f"{dev.major}.{dev.minor}", status="RUNNING")
    x = torch.randn(64, 3, 224, 224, device="cuda")
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.ReLU(),
                              torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                              torch.nn.Linear(32, 2)).cuda().eval()
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad(), torch.autocast("cuda"):
        for _ in range(20): net(x)
    torch.cuda.synchronize()
    r.update(status="PASS", batch64_20iters_s=round(time.time()-t, 2),
             peak_vram_mb=round(torch.cuda.max_memory_allocated()/1e6))
    print(json.dumps(r, indent=2)); return 0
if __name__ == "__main__":
    sys.exit(main())
