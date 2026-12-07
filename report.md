---
title: 'CS 422 Assignment 5: Collective Communication'
author: 'Kush Khanna, Joseph Getachew, Isaac Hallman'
geometry: margin=1in
---

**Repository:** https://github.com/krash3125/cs422-assignment-5

# Code

| Algorithm                     | Code                                                                                                      |
| ----------------------------- | --------------------------------------------------------------------------------------------------------- |
| AllGather: Ring               | [collectives.py L14-20](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L14-L20) |
| AllGather: Recursive doubling | [collectives.py L23-33](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L23-L33) |
| AllGather: Swing              | [collectives.py L36-52](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L36-L52) |
| Broadcast: Binary tree        | [collectives.py L57-63](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L57-L63) |
| Broadcast: Binomial tree      | [collectives.py L66-83](https://github.com/krash3125/cs422-assignment-5/blob/main/collectives.py#L66-L83) |

# How we tested

We ran everything on one 8-core Mac, with each rank as its own process. For AllGather, the message size is the total output, so each rank sends size/$p$. We timed each run as the time of the slowest rank and plotted the median of 20 runs. We also checked every output to make sure it was correct.

For the size plots we used 8 ranks and went from 1 KB to 64 MB. For the rank plots we used a 1 MB message with 2, 4, 8 and 16 ranks. We only used powers of two because recursive doubling and Swing need them. 16 ranks is more than the 8 cores, so that point is a bit slower than it would be on more hardware.

# Results

![](plots/allgather_vs_size.png){width=49%} ![](plots/broadcast_vs_size.png){width=49%}

![](plots/allgather_vs_ranks.png){width=49%} ![](plots/broadcast_vs_ranks.png){width=49%}

**AllGather.** For small messages, Ring is the slowest (about 3.7 ms vs 1.6 ms) because it needs 7 steps with 8 ranks while the other two only need 3. Once messages get big (16 MB and up), Ring becomes the fastest, since every rank sends a small piece at the same time instead of sending half the buffer in the last step. Swing was a little slower than recursive doubling. Its advantage is shorter paths on a real network, which doesn't matter when everything is on one machine. It also has to copy scattered blocks together before sending. As we added ranks, Ring slowed down the most because its number of steps grows with the number of ranks.

**Broadcast.** The binary and binomial trees performed almost the same. With 8 ranks both take 3 rounds, and for large messages most of the time goes to the root sending the whole buffer to its children.

# Rerunning

Install the dependencies in `requirements.txt` with `pip install -r requirements.txt`, then run `python bench.py && python plot.py` from the repository folder. This writes `results.csv` and the plots in `plots/`.
