import torch
import torch.nn as nn
import torch.fx as fx

from torch.fx.passes.shape_prop import ShapeProp


class node:
    def __init__(self, name, op, inputs, output_shape, params=None):
        self.name = name
        self.op = op
        self.inputs = inputs
        self.output_shape = output_shape
        self.params = params or {}

        self.offset = None  # byte offset into the arena, filled in by plan_memory

class IR:
    def __init__(self):
        self.nodes = []
        self.input_name = None
        self.output_name = None
        self.arena_size = 0  # bytes, filled in by plan_memory

    def add_node(self, name, op, inputs, output_shape, params=None):
        new_node = node(name, op, inputs, output_shape, params)
        self.nodes.append(new_node)

    def get(self, name):
        return next(n for n in self.nodes if n.name == name)



def fx_to_ir(model, sample_in):
    traced = fx.symbolic_trace(model)
    ShapeProp(traced).propagate(sample_in)  

    modules = dict(traced.named_modules())


    ir = IR()
    # ir.input_name = traced.graph.nodes[0].name  

    for node in traced.graph.nodes:

        if node.op == "placeholder":
            shape = tuple(node.meta['tensor_meta'].shape)
            ir.add_node(
                name=node.name,
                op="input",
                inputs=[],
                output_shape=shape
            )
            ir.input_name = node.name  

        elif node.op == 'call_module':

            if isinstance(modules[node.target], nn.Linear):
                shape = tuple(node.meta['tensor_meta'].shape) if 'tensor_meta' in node.meta else None
                module = modules[node.target]
                ir.add_node(
                    name=node.name,
                    op="linear",
                    inputs=[arg.name for arg in node.args],
                    output_shape=shape,
                    params={
                        "weight": module.weight.detach().numpy(),
                        "bias": module.bias.detach().numpy() if module.bias is not None else None,

                        "in_features": module.in_features,
                        "out_features": module.out_features
                    }
                )
            elif isinstance(modules[node.target], nn.ReLU):
                shape = tuple(node.meta['tensor_meta'].shape) if 'tensor_meta' in node.meta else None
                ir.add_node(
                    name=node.name,
                    op="relu",
                    inputs=[arg.name for arg in node.args],
                    output_shape=shape
                )
        elif node.op == "output":
            ir.output_name = node.args[0].name

            
        
    
    return ir
    