# Experiment-kind configuration

An experiment kind describes how to set up an instance, independently of the
solver or formulation. Example:
[`synthetic-llama.yaml`](../configs/experiment-kinds/synthetic-llama.yaml).

| Field | Meaning |
|---|---|
| `name` | Short label used in the saved kind directory. |
| `memory_profile` | Memory equation profile; currently `llama`. |
| `profile_source` | Required. Selects one profile input method: `ranges` or `matrices`. These are alternatives; configure only the selected method. |
| `workload.stage_count` | Maximum number of pipeline stages; stages are candidate slots and may be unused depending on the layer partition. |
| `workload.layer_count` | Number of model layers. |
| `workload.batch_size` | Total batch size. |
| `workload.microbatch_tiers` | Candidate microbatch sizes; each must divide the batch size. |
| `workload.sequence_length` | Input sequence length. |
| `workload.model_dimension` | Transformer hidden/model width. |
| `workload.attention_heads` | Number of attention heads. |
| `workload.key_value_heads` | Number of key/value heads. |
| `workload.feed_forward_dimension` | Feed-forward layer width. |
| `workload.vocabulary_size` | Vocabulary size used by the memory equations. |
| `workload.sharded_parameters_per_block` | Parameters per block treated as sharded. |
| `workload.replicated_parameters_per_block` | Parameters per block treated as replicated. |
| `workload.max_iteration_time_s` | Maximum allowed iteration time, in seconds. |
| `infrastructure.data_centers` | Candidate data-center names; each name identifies a center and is used to associate its resources and profile data. |
| `infrastructure.tp_degrees` | Candidate tensor-parallel degrees. |
| `infrastructure.gpus_per_tp` | GPU count required for each TP degree. |
| `infrastructure.gpu_types` | GPU type names, defined within each data center; the name identifies the type. |
| `available_gpus` | GPU count for each data-center name and GPU-type name pair. |
| `memory_per_gpu` | Memory capacity per GPU, in bytes. |
| `busy_power_w`, `wait_power_w` | GPU power while busy and waiting, in watts. |
| `optimizer_update_s_range` | Required when `profile_source: ranges`; synthetic optimizer duration range, in seconds. Omit for matrix input. |
| `tp_speedup` | Used by the synthetic range source to scale timing per TP degree. Omit for matrix input unless the generator contract requires it. |
| `timing.forward`, `timing.backward` | Required for `ranges`; directional compute timing ranges. Omit for matrix input. |
| `intercept_s_range` | Required for `ranges`; range for fixed overhead, in seconds. |
| `per_sample_layer_s_range` | Required for `ranges`; per-sample layer compute-time range, in seconds. |
| `per_sample_input_boundary_s_range` | Required for `ranges`; per-sample input-boundary compute-time range, in seconds. |
| `per_sample_output_boundary_s_range` | Required for `ranges`; per-sample output-boundary compute-time range, in seconds. |
| `communication.same_center_delay_s_range` | Required for `ranges`; within-center communication-delay range, in seconds. Omit for matrix input. |
| `communication.cross_center_delay_s_range` | Required for `ranges`; cross-center communication-delay range, in seconds. Omit for matrix input. |

All `*_range` values are `[minimum, maximum]`. Choose one profile source:

- `profile_source: ranges`: provide the synthetic timing, optimizer, and
  communication ranges. Matrix file references are not needed.
- `profile_source: matrices`: provide CSV or JSON matrix references for the
  profile data. The corresponding synthetic ranges are not needed.

The instance generator reads the selected source and converts it into the same
validated instance data consumed by the formulation. Matrix schemas, axes, and
path-reference syntax still need to be specified before implementing the
reader. Synthetic profiles are not calibrated hardware measurements.
Additional memory profiles require implementing their equations before
selecting them here.
