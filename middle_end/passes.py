"""Middle end: passes that rewrite the IR before codegen.

Each pass takes an IR, mutates it in place, and returns it so you can chain them.
"""

from math import prod


def fuse_linear_relu(ir):
    """Rewrite `linear -> relu` into a single `linear_relu` node.

    This is only legal when nothing except the relu reads the linear's output.
    If anything else reads it, that intermediate tensor still has to exist in
    memory, so there is nothing to fuse away.
    """
    readers = {}
    for n in ir.nodes:
        for name in n.inputs:
            readers[name] = readers.get(name, 0) + 1

    absorbed = set()  # linear nodes that got swallowed by a relu

    for n in ir.nodes:
        if n.op != "relu":
            continue
        producer = ir.get(n.inputs[0])
        if producer.op != "linear":
            continue
        if readers[producer.name] != 1 or producer.name == ir.output_name:
            continue

        # The relu node takes over the linear's job. Keeping the relu's name
        # means anything downstream that already refers to it still works.
        n.op = "linear_relu"
        n.inputs = producer.inputs
        n.params = producer.params
        absorbed.add(producer.name)

    ir.nodes = [n for n in ir.nodes if n.name not in absorbed]
    return ir


def plan_memory(ir):
    """Give every tensor a byte offset inside one contiguous arena.

    Eager PyTorch mallocs a fresh tensor per op. We know the whole graph up
    front, so once a tensor's last reader has run we hand its bytes to the
    next tensor that needs them.
    """
    # last_use[name] = index of the last node that reads `name`
    last_use = {}
    for i, n in enumerate(ir.nodes):
        for name in n.inputs:
            last_use[name] = i
    last_use[ir.output_name] = len(ir.nodes)  # the final output outlives the graph

    ir.arena_size = 0
    free = []  # (offset, nbytes) blocks that can be handed out again

    for i, n in enumerate(ir.nodes):
        nbytes = 4 * prod(n.output_shape)  # float32

        # Allocate this node's output *before* freeing its inputs, otherwise
        # we could hand the output the same bytes it is still reading from.
        for j, (offset, size) in enumerate(free):
            if size >= nbytes:
                n.offset = offset
                free.pop(j)
                break
        else:
            n.offset = ir.arena_size
            ir.arena_size += nbytes

        for name in n.inputs:
            if last_use[name] == i:
                dead = ir.get(name)
                free.append((dead.offset, 4 * prod(dead.output_shape)))

    return ir
