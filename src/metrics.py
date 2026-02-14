import torch


def count_common(x, y):
    """Count the number of elements in x that are also in y."""
    return sum(1 for elem in x if elem in y)


def get_overlap(s_batch, s_ref):
    """
    Returns fraction of elements in s_ref that are also in s_batch.

    - s_batch: (k,) or (B, k)
    - s_ref: (k,)
    """
    if s_batch.dim() == 1:
        return torch.isin(s_ref, s_batch).sum().float() / s_ref.numel()

    elif s_batch.dim() == 2:
        ref_set = set(s_ref.tolist())
        overlaps = []
        for row in s_batch:
            overlap = len(set(row.tolist()) & ref_set) / len(ref_set)
            overlaps.append(overlap)
        return torch.tensor(overlaps, device=s_batch.device)

    else:
        raise ValueError("s_batch must be 1D or 2D tensor")
