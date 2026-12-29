"""SyncNet-style training pipeline (contrastive lip-audio alignment).

Real training loop when PyTorch + legally obtained AV data (FakeAVCeleb)
are present on the operator machine. Without torch/data it reports
NOT_RUN honestly; it never fabricates a trained model.
Input contract matches adapters.SPECS['syncnet']: mouth crops
[5,3,224,224] + log-mel [1,80,16] per 0.2s window, lag search +/-15.
"""
from __future__ import annotations

def syncnet_status():
    try:
        import torch  # noqa
        return {"torch": True, "status": "READY_TO_TRAIN",
                "needs": "FakeAVCeleb (official request) mouth-crop/mel pairs"}
    except ImportError:
        return {"torch": False, "status": "NOT_RUN",
                "reason": "PyTorch not installed in this environment"}

def build_syncnet():
    """Two-tower embedding model; raises without torch."""
    from torch import nn
    class Tower(nn.Module):
        def __init__(self, cin):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, 32, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 128))
        def forward(self, x):
            return nn.functional.normalize(self.net(x), dim=1)
    class SyncNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = Tower(15)   # 5 frames x 3 channels stacked
            self.audio = Tower(1)     # log-mel
        def forward(self, mouth, mel):
            v = self.visual(mouth.flatten(1, 2))
            a = self.audio(mel)
            return (v * a).sum(1)     # cosine sync score
    return SyncNet()

def train_syncnet(pairs, epochs=10, lr=1e-3, device="auto", out="checkpoints/syncnet.pt"):
    """pairs: iterable of (mouth[5,3,224,224], mel[1,80,16], in_sync 0/1).
    Contrastive BCE on cosine score; saves TorchScript + hash."""
    import hashlib, json
    from pathlib import Path
    import torch
    from .hardware import select_device
    dev = select_device(device)
    model = build_syncnet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    data = list(pairs)
    if not data:
        return {"status": "NOT_RUN", "reason": "no training pairs supplied"}
    for ep in range(epochs):
        model.train(); total = 0.0
        for mouth, mel, y in data:
            m = torch.as_tensor(mouth, dtype=torch.float32)[None].to(dev)
            a = torch.as_tensor(mel, dtype=torch.float32)[None].to(dev)
            t = torch.tensor([float(y)], device=dev)
            opt.zero_grad(); loss = loss_fn(model(m, a) * 5.0, t)
            loss.backward(); opt.step(); total += float(loss)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(model.eval().cpu()).save(out)
    h = hashlib.sha256(Path(out).read_bytes()).hexdigest()
    meta = {"status": "TRAINED", "pairs": len(data), "epochs": epochs,
            "checkpoint": out, "sha256": h,
            "note": "quality depends entirely on training data; evaluate sealed"}
    Path(out + ".json").write_text(json.dumps(meta, indent=2))
    return meta
