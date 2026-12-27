import torch


def retrieval(query, gallery, yq, yg, k=10):
    """Return (precision at k, mean average precision) for each query."""
    order = (query @ gallery.T).argsort(1, descending=True)
    hit = (yg[order] == yq[:, None]).float()
    p_at_k = hit[:, :k].mean(1)
    ranks = torch.arange(1, hit.shape[1] + 1)
    ap = (hit.cumsum(1) / ranks * hit).sum(1) / hit.sum(1).clamp(min=1)
    return p_at_k, ap
