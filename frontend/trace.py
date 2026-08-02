import torch
import torch.nn as nn
import torch.fx as fx

from torch.fx.passes.shape_prop import ShapeProp



class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 64)
        self.relu = nn.ReLU()
        

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out
    

# Everything below is the scratch demo from when I was figuring out FX.
# It's guarded so `from frontend.trace import MLP` stays silent.
if __name__ == "__main__":
    model = MLP()
    traced = fx.symbolic_trace(model)

    sample_input = torch.randn(1, 128)
    ShapeProp(traced).propagate(sample_input)

    print(traced.graph)

# for node in traced.graph.nodes:
#     print(node)
#     if node.op == 'call_module':
#         module = dict(traced.named_modules())[node.target]
#         print(type(module))
#         if isinstance(module, nn.Linear):
#             print(f"Linear layer with in_features={module.in_features} and out_features={module.out_features}")


    for node in traced.graph.nodes:
        print(node.name, node.op, node.target, node.args)
        # if hasattr(node, 'meta') and 'tensor_meta' in node.meta:
        #     shape = node.meta['tensor_meta'].shape
        #     print(f"{node.name}: output shape {shape}")