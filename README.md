# Tiny PyTorch Compiler and Fused Kernel Runtime

Takes a PyTorch MLP, traces it, optimizes the graph, generates C, compiles it, and
runs it from Python with PyTorch completely out of the loop at inference time.

```bash
python3 benchmark.py
```

The NumPy sanity check on the IR alone (run from the repo root, as a module):

```bash
python3 -m frontend.verify_ir
```

## Pipeline

```
PyTorch model
  frontend/    fx.symbolic_trace + ShapeProp  ->  IR (nodes with op, inputs, shape, weights)
  middle_end/  fuse_linear_relu, plan_memory  ->  optimized IR
  backend/     codegen -> build/*.c -> cc -O3 -march=native -> ctypes
```

| Stage | File | What it does |
| --- | --- | --- |
| Frontend | [frontend/IR.py](frontend/IR.py) | FX graph → own IR. Strips autograd/dispatch metadata, keeps op, inputs, output shape, weights. |
| Frontend | [frontend/verify_ir.py](frontend/verify_ir.py) | NumPy interpreter over the IR, checked against PyTorch. Proves the IR is right before any C exists. |
| Middle end | [middle_end/passes.py](middle_end/passes.py) | `fuse_linear_relu` (only when the linear has exactly one reader) and `plan_memory` (one arena, buffers reused once their last reader has run). |
| Backend | [backend/codegen.py](backend/codegen.py) | Walks the IR and emits C. Weights go to a flat `.bin` the generated code reads at startup. |
| Backend | [backend/runtime.py](backend/runtime.py) | `cc -O3 -march=native -shared -fPIC`, then `ctypes.CDLL`. |

Shapes are static: the batch size is baked into the generated C, because it comes
from the sample input used during tracing.

Fusion at the code level is [one line](backend/codegen.py) — `y[...] = v > 0 ? v : 0`
instead of `y[...] = v`. Everything upstream exists to prove that line is safe to write.

## Results (M-series Mac, batch 64, 128 → 256 → 64)

Both compiled variants match PyTorch to `atol=1e-4`.

| | |
| --- | --- |
| arena, no fusion | 163840 bytes |
| arena, fused | 98304 bytes (the intermediate tensor is gone) |
| PyTorch eager | ~0.02 ms |
| compiled | ~0.72 ms |
| compiled + fused | ~0.72 ms |

Two things worth being honest about:

**PyTorch is ~35x faster.** Its Linear goes to Apple's Accelerate BLAS, which uses
hand-tuned AMX kernels running at roughly 300 GFLOP/s. The generated kernel does
about 9 GFLOP/s. Clang does vectorize the inner loop to NEON (`fmla .4s`), but every
FMA depends on the previous one through `acc`, so it retires one 4-wide FMA per
~4-cycle latency instead of saturating the pipeline. Beating a tuned BLAS was never
on the table; the point of the project is the pipeline.

**Fusion shows up in memory, not in wall clock, at these shapes.** It removes a full
read+write pass over a 64×256 tensor, which is real — 40% off the arena. But that
saving is `8MN/bandwidth` against a matmul costing `2MNK/flops`, so at K=128 it's
under 1% of runtime. Fusion pays when the matmul is already fast or K is small. That
ratio is the useful thing to know, and you only see it by measuring.

## Not done

- Tiled matmul. Prototyped it: ~4% here, because with weights stored `(out, in)` the
  inner loop already walks both `W` and `x` contiguously, so there is no
  column-striding problem to fix. Multiple accumulators to break the FMA dependency
  chain would help far more than tiling.
- Roofline plot, `perf` counters (Linux only), ops beyond Linear/ReLU.
