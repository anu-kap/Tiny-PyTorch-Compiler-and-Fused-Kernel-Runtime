"""End-to-end: PyTorch model -> IR -> passes -> C -> benchmark.

Run from the repo root:  python3 benchmark.py
"""

import time

import numpy as np
import torch

from frontend.trace import MLP
from frontend.IR import fx_to_ir
from middle_end.passes import fuse_linear_relu, plan_memory
from backend.runtime import build

BATCH = 64


def bench(fn, iters=500):
    """Median ms per call, so a stray scheduler hiccup doesn't skew the number."""
    for _ in range(20):
        fn()  # warm up: first call pays for page faults and weight loading
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return np.median(times) * 1e3


torch.manual_seed(0)
model = MLP().eval()
x = torch.randn(BATCH, 128)
x_np = x.numpy()

# --- compile two variants: everything the same except the fusion pass ---
unfused_ir = plan_memory(fx_to_ir(model, x))
fused_ir = plan_memory(fuse_linear_relu(fx_to_ir(model, x)))

print("ops, no fusion:", [n.op for n in unfused_ir.nodes])
print("ops, fused    :", [n.op for n in fused_ir.nodes])
print(f"arena: {unfused_ir.arena_size} bytes -> {fused_ir.arena_size} bytes")

run_unfused = build(unfused_ir, "unfused")
run_fused = build(fused_ir, "fused")

# --- correctness first: a fast wrong answer is worth nothing ---
with torch.no_grad():
    reference = model(x).numpy()

for label, out in [("unfused", run_unfused(x_np)), ("fused", run_fused(x_np))]:
    print(f"{label} matches pytorch:", np.allclose(reference, out, atol=1e-4))

# --- timing ---
print()
with torch.no_grad():
    print(f"pytorch eager  : {bench(lambda: model(x)):.4f} ms")
print(f"compiled       : {bench(lambda: run_unfused(x_np)):.4f} ms")
print(f"compiled+fused : {bench(lambda: run_fused(x_np)):.4f} ms")
