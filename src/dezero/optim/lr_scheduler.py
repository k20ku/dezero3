def d2z_lr(it: int, max_lr: float, warmup_iters: int, max_iters: int) -> float:
    # warmup: 0 -> max_lr
    if it < warmup_iters:
        return max_lr * (it / warmup_iters)
    # annealing: max_lr -> 0
    if it < max_iters:
        progress = (it - warmup_iters) / (max_iters - warmup_iters)
        return max_lr * (1.0 - progress)

    return 0.0
