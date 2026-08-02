"""Backend part 1: turn the optimized IR into C source.

This is a Python program that writes a C program. Every node becomes a block
of loops that reads and writes offsets inside the arena.
"""

import numpy as np
from math import prod


def serialize_weights(ir, path):
    """Dump every weight/bias to one flat float32 file and record its offset.

    The generated C reads this file at startup, so the .c file stays readable
    instead of containing megabytes of float literals.
    """
    blobs = []
    offset = 0  # in bytes
    for n in ir.nodes:
        if "weight" not in n.params:
            continue
        for key in ("weight", "bias"):
            arr = np.ascontiguousarray(n.params[key], dtype=np.float32)
            n.params[key + "_offset"] = offset
            offset += arr.nbytes
            blobs.append(arr)

    with open(path, "wb") as f:
        for arr in blobs:
            arr.tofile(f)
    return ir


def _emit_linear(lines, ir, n, fuse_relu):
    """One matmul + bias. `fuse_relu` adds the clamp before the store."""
    x = ir.get(n.inputs[0])
    M = n.output_shape[0]                # batch
    K = n.params["in_features"]
    N = n.params["out_features"]

    store = "v > 0.0f ? v : 0.0f" if fuse_relu else "v"

    lines += [
        f"    // {n.op}: ({M},{K}) -> ({M},{N})",
        f"    {{",
        f"        const float *x = arena + {x.offset // 4};",
        f"        float *y = arena + {n.offset // 4};",
        f"        const float *W = weights + {n.params['weight_offset'] // 4};",
        f"        const float *b = weights + {n.params['bias_offset'] // 4};",
        f"        for (int i = 0; i < {M}; i++) {{",
        f"            for (int j = 0; j < {N}; j++) {{",
        f"                float acc = 0.0f;",
        f"                for (int k = 0; k < {K}; k++) {{",
        f"                    acc += W[j * {K} + k] * x[i * {K} + k];",
        f"                }}",
        f"                float v = acc + b[j];",
        # This one line is the whole of "fusion" at the code level. Everything
        # in the IR and the passes exists to prove it is safe to write it here.
        f"                y[i * {N} + j] = {store};",
        f"            }}",
        f"        }}",
        f"    }}",
    ]


def _emit_relu(lines, ir, n):
    """Standalone relu: a full extra read+write pass over the tensor."""
    x = ir.get(n.inputs[0])
    count = prod(n.output_shape)

    lines += [
        f"    // relu: {count} elements",
        f"    {{",
        f"        const float *x = arena + {x.offset // 4};",
        f"        float *y = arena + {n.offset // 4};",
        f"        for (int i = 0; i < {count}; i++) {{",
        f"            y[i] = x[i] > 0.0f ? x[i] : 0.0f;",
        f"        }}",
        f"    }}",
    ]


def generate_c(ir, weights_path):
    """Return the full C source for this IR as a string."""
    lines = [
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "",
        f"static float arena[{ir.arena_size // 4}];",
        "static float *weights = NULL;",
        "",
        "static void load_weights(void) {",
        f'    FILE *f = fopen("{weights_path}", "rb");',
        "    fseek(f, 0, SEEK_END);",
        "    long n = ftell(f);",
        "    rewind(f);",
        "    weights = malloc(n);",
        "    fread(weights, 1, n, f);",
        "    fclose(f);",
        "}",
        "",
        "void run_inference(const float *input, float *output) {",
        "    if (!weights) load_weights();",
        "",
    ]

    for n in ir.nodes:
        if n.op == "input":
            lines.append(
                f"    memcpy(arena + {n.offset // 4}, input, "
                f"{prod(n.output_shape)} * sizeof(float));"
            )
        elif n.op == "linear":
            _emit_linear(lines, ir, n, fuse_relu=False)
        elif n.op == "linear_relu":
            _emit_linear(lines, ir, n, fuse_relu=True)
        elif n.op == "relu":
            _emit_relu(lines, ir, n)
        else:
            raise NotImplementedError(f"no codegen for op '{n.op}'")
        lines.append("")

    out = ir.get(ir.output_name)
    lines += [
        f"    memcpy(output, arena + {out.offset // 4}, "
        f"{prod(out.output_shape)} * sizeof(float));",
        "}",
        "",
    ]
    return "\n".join(lines)
