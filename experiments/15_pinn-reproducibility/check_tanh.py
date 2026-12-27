"""CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 python experiments/15_pinn-reproducibility/check_tanh.py

Сравнение tanh на одних и тех же входах без модели и обучения.
"""

import numpy as np
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required")

x = torch.randn(33536, 64, generator=torch.Generator().manual_seed(42), device="cpu")
ref = x.double().tanh().float().numpy()
print("torch", torch.__version__, "CUDA", torch.version.cuda)
for device in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(device)
    print(device, props.name, getattr(props, "uuid", ""))
    t = x.to(f"cuda:{device}")
    for name, op in [
        ("tanh32", torch.tanh),
        ("tanh64", lambda a: a.double().tanh().float()),
        ("sigmoid", lambda a: 2 * torch.sigmoid(2 * a) - 1),
    ]:
        total = repeats = differing = 0
        worst = 0.0
        for i in range(32):
            y = op(t).cpu().numpy()
            if i == 0:
                first = y.copy()
            differing += np.count_nonzero(first != y)
            error = np.abs(y - ref)
            count = np.count_nonzero((error > 1e-5) | ~np.isfinite(y))
            total += count
            worst = max(worst, float(error.max()))
            repeats += int(count > 0)
        assert torch.equal(t.cpu(), x)
        print(
            name,
            "errors",
            total,
            "max_abs",
            worst,
            "affected_batches",
            repeats,
            "differences_vs_first",
            differing,
        )
