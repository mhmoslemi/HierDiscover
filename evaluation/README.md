# CPU evaluation resources

AC1, AC2, and Erdős each have this block in their YAML:

```yaml
evaluation:
  local: true
  nibi: []
  vulcan: []
```

Put existing, running Slurm allocation IDs in either list, as integers or strings.
For example, `nibi: [123456, 123457]` selects two Nibi allocations. Empty lists
disable that cluster. The checked-in defaults use local evaluation only.

| Local | Remote lists | Scheduling |
| --- | --- | --- |
| `true` | Both empty | Existing local evaluation pool only |
| `true` | At least one nonempty | Fill free local slots first, send overflow to remote queues |
| `false` | At least one nonempty | Remote evaluation only; no local pool |
| `false` | Both empty | Configuration error before model loading |

Local slots follow the existing CPU allocation and memory admission settings.
With remote overflow enabled, OS-scheduled evaluation is also capped by the
available CPU budget. A newly submitted candidate uses a local slot when one
is free. Otherwise, the router balances outstanding work relative to each
cluster's capacity; each cluster then balances its own allocations. Already
assigned remote work stays remote, including when a local slot later becomes free.

Both clusters run the same problem evaluator, reward transformation, and prompt
feedback code for AC1, AC2, and Erdős. The routing dictionary does not change the
advantage calculation or training objective. Circle packing remains supported.

Launch the usual problem script after editing its YAML. The AC1 B300 launcher
also follows the YAML. An explicit `--evaluation-backend local|nibi|vulcan`
overrides the dictionary and selects the existing single-backend behavior.
`--nibi-host/python/root` and `--vulcan-host/python/root` can configure separate
cluster connections. Both default to the existing cluster SSH aliases and
`/home/mmoslem3/scratch/unsloth_env/bin/python`.

No Slurm allocation is submitted or cancelled. Each selected allocation must
belong to you, be running, and have enough CPU, memory, and remaining time.
See [Nibi](NIBI.md) and [Vulcan](VULCAN.md) for allocation and transport details.

## Resume

Keep the run's `evaluation_routes`, `nibi_eval`, and `vulcan_eval` directories,
as applicable, along with the remote scratch spools. Assignments are saved before
dispatch, and local results are saved before delivery to training. Resume reuses
completed local results, reruns unfinished local evaluations, and reconnects to
the original remote tasks. A disconnected or failed remote task is never
silently resubmitted locally or to the other cluster.

The resource dictionary, evaluator code/settings, and cluster endpoints are
pinned for a routed run. Keep them unchanged on resume; changing the allocation
lists or switching backends requires a new run. Older single-cluster runs retain
their saved backend and immutable deployment contract. Single-cluster resumes
verify and reuse the original remote code bundle when local source has changed;
the saved endpoint and evaluation settings must still match. Routed runs with
local evaluation continue to require their original evaluator source revision.
