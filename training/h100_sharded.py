"""Single-process, two-H100 GPT-OSS training for the TTT policy loss."""

import torch

from models.gpt_oss_training import release_checkpoint_workspaces
from models.model_backend import _is_packed_mxfp4
from runtime.host_memory import reclaim_unused_host_memory
from training.fast_distributed import (
    _move_optimizer_state, _restore_optimizer_state_to_parameters,
    initial_training_token_budget, set_total_memory_ceiling,
)
from training.trainers import ProcessDistributedTrainer


def _route_experts(forward):
    # Keep the decoder, attention masks and Unsloth's outer checkpoint on GPU 0.
    # Autograd follows both copies, including the gradient of the router scores.
    def routed(hidden_states, router_indices=None, routing_weights=None):
        device = torch.device("cuda", 1)
        with torch.cuda.device(device):
            result = forward(
                hidden_states.to(device),
                None if router_indices is None else router_indices.to(device),
                None if routing_weights is None else routing_weights.to(device))
        return result.to(hidden_states.device)

    return routed


class H100ExpertShardedTrainer(ProcessDistributedTrainer):
    """One queue consumer and optimizer own the model spanning the two cards."""

    policy_model_sharded = True

    def __init__(self, cfg, exp_dir, dependency_log_path=None):
        super().__init__(cfg, exp_dir, dependency_log_path)
        self._world_size = 1
        self._process_label = "train-h100-sharded"
        self._released_gpus = set()

    def finish_startup(self, backend, model, tokenizer, optimizer):
        from accelerate.hooks import remove_hook_from_submodules

        self.backend, self.model = backend, model
        self.optimizer, self.tokenizer = optimizer, tokenizer
        experts = [module for name, module in model.named_modules() if name.endswith(".experts")]
        if len(experts) != model.config.num_hidden_layers or not _is_packed_mxfp4(model):
            raise RuntimeError("two-H100 training requires a packed expert module in every GPT-OSS layer")
        # The loader used a whole-model device map. Remove any routing to its
        # original device while preserving the installed per-instance LoRA forward.
        forwards = [module.forward for module in experts]
        remove_hook_from_submodules(model)
        self._experts = experts
        self._remote_experts = set(experts[len(experts) // 2:])
        for module, forward in zip(experts, forwards):
            module.forward = _route_experts(forward) if module in self._remote_experts else forward

        self._place_model(park=False)
        model._ttt_h100_expert_device = 1
        self._token_budgets = [initial_training_token_budget(model, self.cfg)]
        for device in (0, 1):
            set_total_memory_ceiling(device, self._memory_fraction)
        print(f"[{self._process_label}] one trainer, {len(experts) - len(self._remote_experts)} "
              f"expert layers on cuda:0 and {len(self._remote_experts)} on cuda:1", flush=True)

    def _place_model(self, *, park):
        primary = torch.device("cpu" if park else "cuda:0")
        secondary = torch.device("cpu" if park else "cuda:1")
        remote = self._remote_experts
        previous = {name: p for name, p in self.model.named_parameters() if p.requires_grad}

        # Move each subtree straight to its owner on restore. Calling model.to(0)
        # first would temporarily put both halves back on the same card.
        def move(module, ancestors):
            if module in remote:
                module.to(secondary)
            elif module in ancestors:
                torch.nn.Module._apply(module, lambda tensor: tensor.to(primary), recurse=False)
                for child in module.children():
                    move(child, ancestors)
            else:
                module.to(primary)

        modules = dict(self.model.named_modules())
        ancestors = set()
        for name, module in modules.items():
            if module in remote:
                while name:
                    name = name.rpartition(".")[0]
                    ancestors.add(modules[name])
        # Scales are attributes of frozen Parameter subclasses. Module.to can
        # reuse a Parameter and replace only its tensor data during a CUDA move.
        scales = [(module, name, getattr(module, name).mxfp4_scales)
                  for module in self._experts for name in ("gate_up_proj", "down_proj")]
        try:
            move(self.model, ancestors)
            for module, name, source in scales:
                weight = getattr(module, name)
                moved_scales = getattr(weight, "mxfp4_scales", None)
                if moved_scales is None or moved_scales.device != weight.device:
                    weight.mxfp4_scales = source.to(weight.device)
        finally:
            # Module.to may replace Parameters. Keep Adam's references and its
            # per-parameter moments aligned even after a partial host transfer.
            current = dict(self.model.named_parameters())
            replacements = {old: current[name] for name, old in previous.items()
                            if current[name] is not old}
            for group in self.optimizer.param_groups:
                group["params"] = [replacements.get(p, p) for p in group["params"]]
            for old, new in replacements.items():
                if old in self.optimizer.state:
                    self.optimizer.state[new] = self.optimizer.state.pop(old)

        remote_ids = {id(p) for module in remote for p in module.parameters()}
        if (any(p.device != (secondary if id(p) in remote_ids else primary)
                for p in self.model.parameters()) or not _is_packed_mxfp4(self.model)):
            raise RuntimeError("H100 transfer misplaced a parameter or its packed MXFP4 scales")

    def reclaim_host_memory(self):
        if not self._workers_idle:
            raise RuntimeError("cannot reclaim H100 memory during backward")
        return [reclaim_unused_host_memory(torch, cuda_devices=(0, 1), force=True)]

    def offload_for_generation(self, *, purge_host_cache=True, disk_directory=None,
                               host_admission=None, deadline=None):
        if self._offloaded:
            return
        if disk_directory:
            raise ValueError("packed GPT-OSS parameters require host parking on H100")
        release_checkpoint_workspaces()
        self._offloaded = True
        self._released_gpus.clear()
        _move_optimizer_state(self.optimizer, "cpu", hardware_profile="H100")
        self._place_model(park=True)
        for device in (0, 1):
            with torch.cuda.device(device):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        if purge_host_cache:
            self.reclaim_host_memory()

    def restore_on_gpus(self, physical_gpu_ids):
        if not self._offloaded:
            return
        self._released_gpus.update(physical_gpu_ids)
        if not self._released_gpus.issuperset(self._physical_ids):
            return
        for device in (0, 1):
            set_total_memory_ceiling(device, self._memory_fraction)
        self._place_model(park=False)
        self.backend.set_training_mode()
        _restore_optimizer_state_to_parameters(self.optimizer)
        self._offloaded = False
        self.reclaim_host_memory()
