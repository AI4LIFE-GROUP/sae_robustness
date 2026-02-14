import torch


def jump_relu(x, theta):
    """JumpReLU activation: zero out values below threshold."""
    return x * (x > theta).float()


def extract_sae_features(h, sae, model_type, k=None):
    """
    Extract SAE features from hidden state(s).

    Args:
        h: Hidden state tensor, shape (d,) or (B, d).
        sae: SAE model (Sae object for llama, dict for gemma).
        model_type: Model identifier string.
        k: Number of top features to return. If None, return all active features
           (only supported for non-batched gemma inputs).

    Returns:
        z: Full activation vector(s).
        s: Indices of the top-k (or active) features.
        s_acts: Activation values of those features.
    """
    is_batch = len(h.shape) == 2

    if model_type == "llama3-8b":
        z = sae.pre_acts(h)
        s = sae.encode(h).top_indices
        s_acts = sae.encode(h).top_acts

    elif model_type in ["gemma2-9b-131k", "gemma2-9b-16k", "gemma2-2b-65k", "gemma2-2b-16k"]:
        z = jump_relu(h @ sae['W_enc'] + sae['b_enc'], sae['threshold'])
        sorted_acts, indices = torch.sort(z, dim=-1, descending=True)
        if is_batch:
            s = indices[:, :k]
            s_acts = sorted_acts[:, :k]
        else:
            if k is None:
                mask = sorted_acts > 0
                s = indices[mask]
                s_acts = sorted_acts[mask]
            else:
                s = indices[:k]
                s_acts = sorted_acts[:k]

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    return z, s, s_acts


def compute_signed_preacts(h, sae, model_type):
    """
    Compute raw (signed) encoder pre-activations before ReLU/JumpReLU.

    These can go negative, which is needed to identify neurons that are
    currently inactive but could be activated by the attack.

    Args:
        h: Hidden state tensor.
        sae: SAE model (Sae object for llama, dict for gemma).
        model_type: Model identifier string.

    Returns:
        Signed pre-activation tensor.
    """
    if "llama3-8b" in model_type:
        return sae.encoder(h)
    elif "gemma2-9b" in model_type:
        return h @ sae['W_enc'] + sae['b_enc']
    else:
        raise ValueError(f"Unsupported model type for signed pre-activations: {model_type}")
