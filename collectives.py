import torch
import torch.distributed as dist


def exchange(send_buf, recv_buf, send_to, recv_from):
    reqs = [dist.isend(send_buf, send_to), dist.irecv(recv_buf, recv_from)]
    for req in reqs:
        req.wait()


# ---------- AllGather ----------
# out holds p equal blocks; block i ends up with rank i's input.

def allgather_ring(inp, out):
    rank, p = dist.get_rank(), dist.get_world_size()
    blocks = out.view(p, -1)
    blocks[rank] = inp
    right, left = (rank + 1) % p, (rank - 1) % p
    for step in range(p - 1):
        exchange(blocks[(rank - step) % p], blocks[(rank - step - 1) % p], right, left)


def allgather_recursive_doubling(inp, out):
    rank, p = dist.get_rank(), dist.get_world_size()
    blocks = out.view(p, -1)
    blocks[rank] = inp
    distance = 1
    while distance < p:
        peer = rank ^ distance
        mine = rank // distance * distance
        theirs = peer // distance * distance
        exchange(blocks[mine:mine + distance], blocks[theirs:theirs + distance], peer, peer)
        distance *= 2


def swing_peer(rank, step, p):
    rho = (1 - (-2) ** (step + 1)) // 3  # 1, -1, 3, -5, 11, ...
    return (rank + rho) % p if rank % 2 == 0 else (rank - rho) % p


def allgather_swing(inp, out):
    rank, p = dist.get_rank(), dist.get_world_size()
    blocks = out.view(p, -1)
    blocks[rank] = inp
    held = [[r] for r in range(p)]  # blocks each rank has so far
    for step in reversed(range(p.bit_length() - 1)):
        peers = [swing_peer(r, step, p) for r in range(p)]
        peer = peers[rank]
        recv_buf = torch.empty(len(held[peer]), blocks.shape[1], dtype=out.dtype)
        exchange(blocks[held[rank]], recv_buf, peer, peer)
        blocks[held[peer]] = recv_buf
        held = [held[r] + held[peers[r]] for r in range(p)]


# ---------- Broadcast (root = rank 0) ----------

def broadcast_binary_tree(buf):
    rank, p = dist.get_rank(), dist.get_world_size()
    if rank > 0:
        dist.irecv(buf, (rank - 1) // 2).wait()
    reqs = [dist.isend(buf, child) for child in (2 * rank + 1, 2 * rank + 2) if child < p]
    for req in reqs:
        req.wait()


def broadcast_binomial_tree(buf):
    rank, p = dist.get_rank(), dist.get_world_size()
    # Receive from the rank that differs in our lowest set bit.
    mask = 1
    while mask < p:
        if rank & mask:
            dist.irecv(buf, rank - mask).wait()
            break
        mask *= 2
    # Then send to rank + every lower power of two.
    reqs = []
    mask //= 2
    while mask > 0:
        if rank + mask < p:
            reqs.append(dist.isend(buf, rank + mask))
        mask //= 2
    for req in reqs:
        req.wait()
