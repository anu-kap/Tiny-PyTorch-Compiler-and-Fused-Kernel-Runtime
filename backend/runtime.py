"""Backend part 2: compile the generated C and call it from Python.

Once this returns, PyTorch is completely out of the picture at inference time.
No dispatcher, no autograd, no per-op tensor allocation.
"""

import ctypes
import os
import subprocess

import numpy as np

from backend.codegen import generate_c, serialize_weights

CFLAGS = ["-O3", "-march=native", "-shared", "-fPIC"]


def build(ir, name, out_dir="build"):
    """Codegen -> cc -> ctypes. Returns a callable that runs the model."""
    os.makedirs(out_dir, exist_ok=True)
    c_path = os.path.abspath(os.path.join(out_dir, name + ".c"))
    so_path = os.path.abspath(os.path.join(out_dir, name + ".so"))
    w_path = os.path.abspath(os.path.join(out_dir, name + ".bin"))

    serialize_weights(ir, w_path)
    with open(c_path, "w") as f:
        f.write(generate_c(ir, w_path))

    subprocess.run(["cc", *CFLAGS, "-o", so_path, c_path], check=True)

    lib = ctypes.CDLL(so_path)
    float_p = ctypes.POINTER(ctypes.c_float)
    lib.run_inference.argtypes = [float_p, float_p]
    lib.run_inference.restype = None

    out_shape = ir.get(ir.output_name).output_shape

    def run(x_np):
        x = np.ascontiguousarray(x_np, dtype=np.float32)
        out = np.empty(out_shape, dtype=np.float32)
        lib.run_inference(
            x.ctypes.data_as(float_p),
            out.ctypes.data_as(float_p),
        )
        return out

    return run
