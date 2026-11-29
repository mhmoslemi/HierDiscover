"""Reserve activation memory on each H100 replica by streaming frozen experts."""

from copy import copy
from types import MethodType

import torch

from runtime.host_memory import GIB


_PROJECTIONS = ("gate_up_proj", "down_proj")
# Budget for the decoded and transposed expert matrices, a staged packed layer,
# two adapter gradient sets, and activations for a checkpointed long rollout.
_TRAINING_WORKSPACE_BYTES = 24 * GIB


def _move_packed(weight, device, *, pin=False):
    if weight.device == device:
        return weight
    blocks = weight.as_subclass(torch.Tensor)
    scales = weight.mxfp4_scales
    if pin:
        blocks = torch.empty_like(blocks, device="cpu", pin_memory=True).copy_(blocks)
        scales = torch.empty_like(scales, device="cpu", pin_memory=True).copy_(scales)
    else:
        blocks = blocks.to(device, non_blocking=device.type == "cuda")
        scales = scales.to(device, non_blocking=device.type == "cuda")
    packed = torch.Tensor._make_subclass(type(weight), blocks, False)
    vars(packed).update(vars(weight))
    packed.mxfp4_scales = scales
    return packed


def _streamed_forward(forward):
    @torch.compiler.disable(recursive=False)
    def run(experts, hidden_states, router_indices=None, routing_weights=None):
        # Bind the staged weights to the layer's checkpoint closures. Later
        # backward recomputation can still access them after this call returns.
        staged = copy(experts)
        staged._parameters = dict(experts._parameters)
        for name in _PROJECTIONS:
            staged._parameters[name] = _move_packed(
                experts._parameters[name], hidden_states.device)
        return forward(staged, hidden_states, router_indices, routing_weights)

    return run


class H100ExpertStreaming:
    """Keep trainable tensors resident and stage only frozen MXFP4 projections."""

    def __init__(self, model, device, memory_fraction):
        from accelerate.hooks import remove_hook_from_submodules

        self.model = model
        self.device = device
        self.experts = [(name, module) for name, module in model.named_modules()
                        if name.endswith(".experts")]
        forwards = [module.forward for _, module in self.experts]
        remove_hook_from_submodules(model)
        for (_, module), forward in zip(self.experts, forwards, strict=True):
            module.forward = forward

        total = torch.cuda.get_device_properties(device).total_memory
        resident_limit = int(total * memory_fraction) - _TRAINING_WORKSPACE_BYTES
        resident_bytes = torch.cuda.memory_allocated(device)
        host_modules = set()
        host_weights = set()
        streamed_bytes = 0
        for name, module in reversed(self.experts):
            if resident_bytes <= resident_limit:
                break
            for projection in _PROJECTIONS:
                weight = module._parameters[projection]
                scales = weight.mxfp4_scales
                size = weight.numel() * weight.element_size() + scales.numel() * scales.element_size()
                module._parameters[projection] = _move_packed(
                    weight, torch.device("cpu"), pin=True)
                host_weights.add(f"{name}.{projection}")
                streamed_bytes += size
                resident_bytes -= size
            host_modules.add(module)
            module.forward = MethodType(_streamed_forward(module.forward.__func__), module)
        self.host_modules = host_modules
        model._ttt_h100_host_weight_names = frozenset(host_weights)
        print(f"[memory] {device}: {len(host_modules)} expert layers stream "
              f"{streamed_bytes / GIB:.1f} GiB of packed weights, "
              f"{resident_bytes / GIB:.1f} GiB stays resident before training",
              flush=True)

    def move_model(self, device):
        """Move the replica while retaining the streamed projections in RAM."""
        detached = []
        swap_parameters = torch.__future__.get_swap_module_params_on_conversion()
        try:
            for _, module in self.experts:
                target = torch.device("cpu") if module in self.host_modules else device
                for name in _PROJECTIONS:
                    weight = _move_packed(module._parameters[name], target)
                    module._parameters[name] = None
                    detached.append((module, name, weight))
            # Preserve Parameter identity for the rank-zero optimizer.
            torch.__future__.set_swap_module_params_on_conversion(True)
            self.model.to(device)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(swap_parameters)
            for module, name, weight in detached:
                module._parameters[name] = weight
