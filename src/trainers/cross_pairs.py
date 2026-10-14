"""Sampling an unbiased estimate of the original sum over cross-task pairs."""
import random


def sample_cross_targets(dataset_ids, source_id, targets_per_source=None):
    targets = [task_id for task_id in dataset_ids if task_id != source_id]
    if not targets:
        return [], 1.0
    if targets_per_source is None:
        return targets, 1.0
    if isinstance(targets_per_source, bool) or not isinstance(targets_per_source, int):
        raise ValueError("targets_per_source must be a positive integer")
    if targets_per_source < 1:
        raise ValueError("targets_per_source must be a positive integer")
    count = min(targets_per_source, len(targets))
    return random.sample(targets, count), len(targets) / count
