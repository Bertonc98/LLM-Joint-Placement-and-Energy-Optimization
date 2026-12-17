"""Memory-profile formulas used by the MILP."""

from __future__ import annotations

from .instances import Instance


def block_state_per_gpu(instance: Instance, tp_degree: int) -> float:
    """LLaMA parameter/optimizer state memory from Equation (1)."""
    return 18.0 * (
        instance.sharded_parameters_per_block / tp_degree
        + instance.replicated_parameters_per_block
    )


def block_activation_per_gpu(
    instance: Instance, microbatch_size: float, tp_degree: int
) -> float:
    """LLaMA per-block activation profile from Equation (7)."""
    dimension_factor = (
        12
        + 4 * instance.key_value_heads / instance.attention_heads
        + 8 * instance.feed_forward_dimension / instance.model_dimension
    )
    return (
        instance.sequence_length
        * microbatch_size
        * instance.model_dimension
        / tp_degree
        * dimension_factor
    )


def memory_upper_bound(instance: Instance) -> float:
    """Safe finite upper bound for the memory relaxation in Equation (66)."""
    maximum = 0.0
    for data_center, gpu_type, tp_degree in instance.configurations:
        del data_center, gpu_type
        for tier in instance.microbatch_tiers:
            microbatch_size = instance.batch_size / tier
            retained_bound = min(tier, instance.stage_count)
            upper = (
                instance.layer_count * block_state_per_gpu(instance, tp_degree)
                + instance.layer_count
                * retained_bound
                * block_activation_per_gpu(instance, microbatch_size, tp_degree)
                + 54 * instance.model_dimension * instance.vocabulary_size / tp_degree
                + 9 * retained_bound * microbatch_size * instance.sequence_length
                + microbatch_size
                * instance.sequence_length
                * (
                    (4 * instance.model_dimension + 6 * instance.vocabulary_size + 4)
                    / tp_degree
                    + 9
                )
            )
            maximum = max(maximum, upper)
    return maximum
