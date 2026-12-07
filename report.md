---
title: "CS 422 Assignment 5: Collective Communication"
author: "Kushagr Khanna, Joseph Getachew, Isaac Hallman"
geometry: margin=1in
---

**Repository:** https://github.com/krash3125/cs422-assignment-5

# Implementation

All algorithms use the PyTorch `gloo` backend with `dist.isend`, `dist.irecv` and `wait()`.

| Algorithm | Code |
|---|---|
| Send/recv helper | [collectives.py L5-8](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L5-L8) |
| AllGather: Ring | [collectives.py L14-20](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L14-L20) |
| AllGather: Recursive doubling | [collectives.py L23-33](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L23-L33) |
| AllGather: Swing | [collectives.py L36-52](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L36-L52) |
| Broadcast: Binary tree | [collectives.py L57-63](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L57-L63) |
| Broadcast: Binomial tree | [collectives.py L66-83](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L66-L83) |
| Timing | [bench.py L25-37](https://github.com/krash3125/cs422-assignment-5/blob/main/bench.py#L25-L37) |

- **Ring:** $p-1$ steps. At each step a rank sends one block to its right neighbour and receives one from its left.
- **Recursive doubling:** $\log_2 p$ steps. At step $k$ a rank swaps everything it has with rank $\oplus 2^k$, so the data sent doubles each step.
- **Swing:** $\log_2 p$ steps. At step $s$ the peer is $r \pm \rho(s)$ (plus for even ranks, minus for odd), where $\rho(s) = \sum_{i=0}^{s} (-2)^i = 1, -1, 3, -5, \dots$. Steps run in reverse order, so the largest exchanges happen between neighbours. The blocks a rank holds are not contiguous, so it tracks which blocks every rank holds and packs them into one buffer per step.
- **Binary tree:** rank $i$ receives from $\lfloor (i-1)/2 \rfloor$, then sends to $2i+1$ and $2i+2$.
- **Binomial tree:** rank $r$ receives from $r$ with its lowest set bit cleared, then sends to $r + 2^k$ for every $2^k$ below that bit. Takes $\lceil \log_2 p \rceil$ rounds.

# Setup

- One machine (Apple Silicon Mac, 8 cores, 16 GB). Each rank is a separate process and traffic goes over TCP loopback.
- Message size is the total buffer: the AllGather output (each rank contributes size/$p$) or the broadcast buffer. Root is rank 0.
- Each point: 5 warmup runs, then 20 timed runs. A barrier runs before each run. Completion time is the slowest rank's time, and the plotted value is the median over the 20 runs.
- Each output is checked against the expected result after the timed runs.
- Message-size sweep: 1 KB to 64 MB with 8 ranks. Rank sweep: 2, 4, 8, 16 ranks with a 1 MB message. 16 ranks oversubscribes the 8 cores. Recursive doubling and Swing need a power-of-two rank count, so only powers of two are used.

Reproduce with `python bench.py && python plot.py`.

# Results

![](plots/allgather_vs_size.png){width=49%} ![](plots/broadcast_vs_size.png){width=49%}

![](plots/allgather_vs_ranks.png){width=49%} ![](plots/broadcast_vs_ranks.png){width=49%}

**AllGather.** Up to about 256 KB, latency dominates. Ring takes about 3.7 ms because it needs 7 sequential steps. Recursive doubling and Swing need only 3, so they take about 1.6 ms. At 4 MB all three are about equal. At 16 to 64 MB Ring is fastest (364 ms vs 428 ms for recursive doubling at 64 MB). Each Ring step moves only $1/p$ of the data, and all ranks send at the same time. In the last step of the log-step algorithms, each rank sends half of the buffer in a single message. Swing is a bit slower than recursive doubling. On loopback every pair of ranks is equally close, so Swing's shorter paths give no benefit, and packing non-contiguous blocks adds copies. With a 1 MB message and more ranks, Ring grows fastest (24 ms at 16 ranks vs 14 to 15 ms), because its step count grows linearly with $p$.

**Broadcast.** Both trees perform almost the same at every size. With 8 ranks, both trees take 3 sequential rounds (binary tree depth 3, binomial tree $\log_2 8 = 3$). The root of each tree sends the whole buffer two or three times, and that dominates for large messages. Time grows roughly with $\log p$ as ranks increase. The jump from 8 to 16 ranks is larger because of CPU oversubscription.
