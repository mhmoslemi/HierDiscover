"""Reserve activation memory on each H100 replica by streaming frozen experts."""

from copy import copy
import gc
from types import MethodType

import torch

from diagnostics.console import setting_log_only
from runtime.host_memory import GIB


_PROJECTIONS = ("gate_up_proj", "down_proj")
# Budget for the decoded and transposed expert matrices, a staged packed layer,
# two adapter gradient sets, and activations for a checkpointed long rollout.
_TRAINING_WORKSPACE_BYTES = 24 * GIB
# A packed expert tile can also need decoded weights and their transpose.
_OOM_RELEASE_BYTES = 8 * GIB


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
        self.host_modules = set()
        self.host_weights = set()
        self._resident_experts = [
            (name, module, forward.__func__)
            for (name, module), forward in zip(self.experts, forwards, strict=True)
        ]
        self.host_gradient_sums = False
        model._ttt_h100_host_weight_names = self.host_weights
        streamed_bytes = self._stream_weights(resident_bytes - resident_limit)
        print(f"[memory] {device}: {len(self.host_modules)} expert layers stream "
              f"{streamed_bytes / GIB:.1f} GiB of packed weights, "
              f"{(resident_bytes - streamed_bytes) / GIB:.1f} GiB stays resident before training",
              flush=True)

    def _stream_weights(self, minimum_bytes):
        streamed_bytes = 0
        while self._resident_experts and streamed_bytes < minimum_bytes:
            name, module, forward = self._resident_experts[-1]
            parked = {}
            layer_bytes = 0
            for projection in _PROJECTIONS:
                weight = module._parameters[projection]
                scales = weight.mxfp4_scales
                layer_bytes += weight.numel() * weight.element_size()
                layer_bytes += scales.numel() * scales.element_size()
                parked[projection] = _move_packed(weight, torch.device("cpu"), pin=True)
            streamed_forward = MethodType(_streamed_forward(forward), module)
            module._parameters.update(parked)
            module.forward = streamed_forward
            self.host_modules.add(module)
            self.host_weights.update(f"{name}.{projection}" for projection in _PROJECTIONS)
            self._resident_experts.pop()
            streamed_bytes += layer_bytes
        return streamed_bytes

    def release_after_oom(self):
        streamed_bytes = self._stream_weights(_OOM_RELEASE_BYTES)
        if not streamed_bytes:
            return False
        print(f"[train-oom] {self.device}: released {streamed_bytes / GIB:.1f} GiB "
              "by streaming more frozen experts; retrying the full rollout", flush=True)
        return True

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

    def park_for_generation(self):
        self.move_model(torch.device("cpu"))
        with torch.cuda.device(self.device):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            retained = torch.cuda.memory_reserved()
            if retained > GIB:
                # Compiled training graphs can retain CUDA storage beyond the
                # lifetime of the registered model parameters.
                torch.compiler.reset()
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                remaining = torch.cuda.memory_reserved()
                setting_log_only(
                    f"[memory] {self.device}: cleared idle training graphs at handoff; "
                    f"CUDA allocator residency {retained / GIB:.1f} -> {remaining / GIB:.1f} GiB",
                    flush=True)
