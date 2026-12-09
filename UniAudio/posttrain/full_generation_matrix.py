"""Shared data budget and loss weighting for the full-generation matrix."""

BATCH_SIZE = 8
EXPOSURES = 2048
TASKS = ("reca", "t2a")
RESTORATION = ("restore_reconstruction", "restore_both")
AUXILIARY_ARM = "t2a_restore_aux"
RESTORATION_WEIGHT = 0.1


def task_for(arm, position):
    return TASKS[position % 2] if arm == "mix" else arm


def window_tasks(arm, positions):
    if arm == AUXILIARY_ARM:
        return [(task, pos) for task in ("t2a", "restore_both") for pos in positions]
    return [(task_for(arm, pos), pos) for pos in positions]


def rank_positions(rank, world, updates):
    if world not in (1, 4, 8) or not 0 <= rank < world:
        raise ValueError("Expected one, four, or eight local FSDP ranks")
    return [range(start + rank, start + BATCH_SIZE, world)
            for start in range(0, updates * BATCH_SIZE, BATCH_SIZE)]


def gradient_factor(local_count, task_total, world, task_count):
    return local_count * world / (task_count * task_total)


def objective_weights(arm, task, local_count, global_stage_counts, world, active_tasks):
    if task in RESTORATION:
        coefficient = RESTORATION_WEIGHT if arm == AUXILIARY_ARM else 1.0
        return 1.0, coefficient * world / global_stage_counts.clamp_min(1)
    tasks = 1 if arm == AUXILIARY_ARM else active_tasks
    return gradient_factor(local_count, global_stage_counts.sum(), world, tasks), None
