import numpy as np
import torch
from frontend.trace import MLP
from frontend.IR import fx_to_ir

def interpret_ir(ir, x_np):
    buffers = {ir.input_name: x_np}
    
    for node in ir.nodes:
        # print(buffers)
        print(f"Processing node: {node.name}, op: {node.op}, inputs: {node.inputs}, output_shape: {node.output_shape}")
        
        if node.op == "input":
            continue
        
        elif node.op == "linear":

            x = buffers[node.inputs[0]]

            W = node.params["weight"]
            b = node.params["bias"]

            out = x @ W.T + b

            buffers[node.name] = out
        
        elif node.op == "relu":

            x = buffers[node.inputs[0]]

            buffers[node.name] = np.maximum(x, 0)
    
    return buffers[ir.output_name]


x = torch.randn(1, 128)

x_np = x.numpy()

model = MLP()
ir = fx_to_ir(model, x)

pytorch_out = model(x).detach().numpy()
ir_out = interpret_ir(ir, x_np)

print(np.allclose(pytorch_out, ir_out, atol=1e-5))  