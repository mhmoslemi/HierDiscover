# Erdős run recovery

The original rollout responses in step00 through step11 were restored from commit `26dcb9b7898cb09c8f10d79899022f87f48e1dc8`, under `runs/erdos-hinge-1207-0711-triout100/`. The 6,144 responses were verified against their Git blob IDs. All 6,196 files already present in the run matched that historical tree. The historical task template is preserved as [prompts/task/erdos.py](prompts/task/erdos.py).

The [step12](step12/) files come from the restarted copy `runs/erdos-hinge-1207-0711-triout1002/step12/` in the same commit. Its parent selections match the original run. The archive has 512 responses and the corresponding metadata, with 272 evaluated and 240 pending. There was no completed step summary in that copy. The original run's step12 folder was left as it was.

## Reconstructed prompts

Every `*.prompt.txt` alongside those responses is reconstructed. Git did not contain the original prompt files. Each of 104 parent groups produced one prompt shared by its 64 rollouts. The files use the historical task, parent code, scores, output and construction length. No candidate was executed.

The seed prompts use the formatter from `33dc48f0fa03c173e19a751e094a96b1c18441dd`. It wrote “higher is better” for the current seed score, even though Erdős minimizes the bound. This wording appears in the archived responses. The subsequent before/after prompts render identically with the formatters at both commits. The six unique winning programs match their saved best snapshots.

The GPT-OSS chat wrapper was inferred from a locally saved prompt for the same model and high reasoning effort. The host dates were inferred from the run's settings and vLLM timestamps. Steps 00–07 use 2026-12-07 and steps 08–12 use 2026-12-08. Exact byte identity of the reconstructed prompts cannot be verified.
