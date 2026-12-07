import csv
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from collectives import (allgather_recursive_doubling, allgather_ring, allgather_swing,
                         broadcast_binary_tree, broadcast_binomial_tree)

ALLGATHERS = {"Ring": allgather_ring,
              "Recursive doubling": allgather_recursive_doubling,
              "Swing": allgather_swing}
BROADCASTS = {"Binary tree": broadcast_binary_tree,
              "Binomial tree": broadcast_binomial_tree}

SIZES = [2 ** k for k in range(10, 27, 2)]  # 1 KB .. 64 MB
SIZE_SWEEP_RANKS = 8
RANKS = [2, 4, 8, 16]
RANK_SWEEP_SIZE = 2 ** 20  # 1 MB
WARMUP, ITERS = 5, 20
RESULTS = "results.csv"


def time_op(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(ITERS):
        dist.barrier()
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    # Completion time = slowest rank per iteration.
    times = torch.tensor(times)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return times.median().item()


def worker(rank, p, sizes, sweep, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=p)
    rows = []
    for size in sizes:
        # AllGather: size is the total output, each rank contributes size / p bytes.
        inp = torch.full((size // p,), rank, dtype=torch.uint8)
        expected = torch.arange(p, dtype=torch.uint8).repeat_interleave(size // p)
        for name, fn in ALLGATHERS.items():
            out = torch.zeros(size, dtype=torch.uint8)
            seconds = time_op(lambda: fn(inp, out))
            assert torch.equal(out, expected), f"{name} wrong on rank {rank}"
            rows.append([sweep, "AllGather", name, p, size, seconds])

        torch.manual_seed(0)
        expected = torch.randint(0, 256, (size,), dtype=torch.uint8)
        for name, fn in BROADCASTS.items():
            buf = expected.clone() if rank == 0 else torch.zeros(size, dtype=torch.uint8)
            seconds = time_op(lambda: fn(buf))
            assert torch.equal(buf, expected), f"{name} wrong on rank {rank}"
            rows.append([sweep, "Broadcast", name, p, size, seconds])

    if rank == 0:
        with open(RESULTS, "a", newline="") as f:
            csv.writer(f).writerows(rows)
        print(f"done: {sweep} sweep, {p} ranks")
    dist.destroy_process_group()


if __name__ == "__main__":
    with open(RESULTS, "w", newline="") as f:
        csv.writer(f).writerow(["sweep", "collective", "algorithm", "ranks", "bytes", "seconds"])
    runs = [("size", SIZE_SWEEP_RANKS, SIZES)] + [("ranks", p, [RANK_SWEEP_SIZE]) for p in RANKS]
    for port, (sweep, p, sizes) in enumerate(runs, start=29500):
        mp.spawn(worker, args=(p, sizes, sweep, port), nprocs=p)
