import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM

from sae import Sae
from src.config import BASE_DIR, CACHE_DIR, DEVICE


def load_model_and_sae(model_type, layer_num, device=DEVICE):
    """Load the LLM, tokenizer, and SAE for the given model type and layer."""
    if model_type == "llama3-8b":
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", cache_dir=CACHE_DIR)
        model = LlamaForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B", cache_dir=CACHE_DIR).to(device)
        sae = Sae.load_from_disk(BASE_DIR + f"layers.{layer_num}").to(DEVICE)

    elif model_type == "gemma2-9b-131k":
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b", cache_dir=CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained("google/gemma-2-9b", cache_dir=CACHE_DIR).to(DEVICE)
        assert layer_num == 30
        path_to_params = hf_hub_download(
            repo_id="google/gemma-scope-9b-pt-res",
            filename="layer_30/width_131k/average_l0_170/params.npz",
            force_download=False,
            cache_dir="/n/netscratch/hlakkaraju_lab/Lab/aaronli/gemma2-9b-sae",
        )
        params = np.load(path_to_params)
        sae = {k: torch.from_numpy(v).cuda() for k, v in params.items()}

    elif model_type == "gemma2-9b-16k":
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b", cache_dir=CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained("google/gemma-2-9b", cache_dir=CACHE_DIR).to(DEVICE)
        assert layer_num == 30
        path_to_params = hf_hub_download(
            repo_id="google/gemma-scope-9b-pt-res",
            filename="layer_30/width_16k/average_l0_66/params.npz",
            force_download=False,
            cache_dir="/n/netscratch/hlakkaraju_lab/Lab/aaronli/gemma2-9b-sae",
        )
        params = np.load(path_to_params)
        sae = {k: torch.from_numpy(v).cuda() for k, v in params.items()}

    elif model_type == "gemma2-2b-65k":
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b", cache_dir=CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", cache_dir=CACHE_DIR).to(DEVICE)
        assert layer_num == 16
        path_to_params = hf_hub_download(
            repo_id="google/gemma-scope-2b-pt-res",
            filename="layer_16/width_65k/average_l0_128/params.npz",
            force_download=False,
            cache_dir="/n/netscratch/hlakkaraju_lab/Lab/aaronli/gemma2-2b-sae",
        )
        params = np.load(path_to_params)
        sae = {k: torch.from_numpy(v).cuda() for k, v in params.items()}

    elif model_type == "gemma2-2b-16k":
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b", cache_dir=CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained("google/gemma-2-2b", cache_dir=CACHE_DIR).to(DEVICE)
        assert layer_num == 16
        path_to_params = hf_hub_download(
            repo_id="google/gemma-scope-2b-pt-res",
            filename="layer_16/width_16k/average_l0_78/params.npz",
            force_download=False,
            cache_dir="/n/netscratch/hlakkaraju_lab/Lab/aaronli/gemma2-2b-sae",
        )
        params = np.load(path_to_params)
        sae = {k: torch.from_numpy(v).cuda() for k, v in params.items()}

    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model.config.pad_token_id = model.config.eos_token_id
    model.eval()
    return model, tokenizer, sae
