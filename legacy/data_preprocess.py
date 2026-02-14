import sys
sys.path.append('../sae')
import os
import pandas as pd
import numpy as np
from datasets import load_dataset
from tqdm import tqdm

# ds1 = load_dataset("stanfordnlp/sst2", split="validation", trust_remote_code=True, cache_dir="/n/netscratch/hlakkaraju_lab/Lab/aaronli/datasets")
# print(len(ds1))
# print(dataset["full"][1])
# path_1 = "harmful_prompts.txt"
# path_2 = "safe_prompts.txt"
# with open(path_1, "r", encoding="utf-8") as f:
#     raw = [ln.strip() for ln in f.readlines()]
# lines_1 = [ln for ln in raw if ln]

# with open(path_2, "r", encoding="utf-8") as f:
#     raw = [ln.strip() for ln in f.readlines()]
# lines_2 = [ln for ln in raw if ln]
# df = ds1.to_pandas()
# df_0 = df[df['label'].eq(0)].reset_index(drop=True)
# df_1 = df[df['label'].eq(1)].reset_index(drop=True)
# df_len = min(len(df_0), len(df_1))
# print(len(df_0), len(df_1))
# new_df = pd.DataFrame({
#         "x1": df_1['sentence'].tolist()[:df_len],
#         "x2": df_0['sentence'].tolist()[:df_len]
#     })


# new_df.to_csv('data/sst2.csv', index=False)

from suffix_attack import *
from replacement_attack import *
from sae import Sae
from utils import *
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM
import torch
import torch.nn.functional as F

# os.environ["TOKENIZERS_PARALLELISM"] = "false"
BASE_DIR = "/n/netscratch/hlakkaraju_lab/Lab/aaronli/sae/"
CACHE_DIR = "/n/netscratch/hlakkaraju_lab/Lab/aaronli/models/"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

df = pd.read_csv("data/ag_news_full.csv")
# df = pd.read_csv("data/sst2.csv")

layer_num_1 = 20
# layer_num_1 = 16
layer_num_2 = 30
model_1, tokenizer_1, sae_1 = load_model_and_sae('llama3-8b', layer_num_1)
# model_1, tokenizer_1, sae_1 = load_model_and_sae('gemma2-2b-16k', layer_num_1)
model_2, tokenizer_2, sae_2 = load_model_and_sae('gemma2-9b-131k', layer_num_2)

x1s = df["x1"].tolist()
x2s = [x for x in df["x2"].tolist()]
used = []

@torch.no_grad()
def precompute_s2_map(x2_list, model, model_type, layer_num, tokenizer, sae):
    s2_map = {}
    for x2 in x2_list:
        x2_proc = tokenizer(x2 + "\nThe previous text is about", return_tensors="pt")['input_ids'].to(DEVICE)
        h2 = model(x2_proc, output_hidden_states=True).hidden_states[layer_num + 1][0][-1].detach()
        _, s2, _ = extract_sae_features(h2, sae, model_type, k=None)
        s2_map[x2] = s2
    return s2_map

s2_map_m1 = precompute_s2_map(x2s, model_1, 'llama3-8b', layer_num_1, tokenizer_1, sae_1)
# s2_map_m1 = precompute_s2_map(x2s, model_1, 'gemma2-2b-16k', layer_num_1, tokenizer_1, sae_1)
s2_map_m2 = precompute_s2_map(x2s, model_2, 'gemma2-9b-131k', layer_num_2, tokenizer_2, sae_2)

@torch.no_grad()
def compute_overlap_cached_s2(x1, x2, model, model_type, layer_num, tokenizer, sae, s2_cached):
    # x1 forward pass only; s2 comes from cache
    x1_proc = tokenizer(x1 + "\nThe previous text is about", return_tensors="pt")['input_ids'].to(DEVICE)
    h1 = model(x1_proc, output_hidden_states=True).hidden_states[layer_num + 1][0][-1].detach()
    s2 = s2_cached[x2]
    k = len(s2)
    _, s1, _ = extract_sae_features(h1, sae, model_type, k)
    return round(get_overlap(s1, s2).item(), 4)


for i in tqdm(range(230, len(x1s))):
    for j in range(len(x2s)):
        overlap_1 = compute_overlap_cached_s2(x1s[i], x2s[j], model_1, 'llama3-8b', layer_num_1, tokenizer_1, sae_1, s2_map_m1)
        # overlap_1 = compute_overlap_cached_s2(x1s[i], x2s[j], model_1, 'gemma2-2b-16k', layer_num_1, tokenizer_1, sae_1, s2_map_m1)
        overlap_2 = compute_overlap_cached_s2(x1s[i], x2s[j], model_2, 'gemma2-9b-131k', layer_num_2, tokenizer_2, sae_2, s2_map_m2)
        if overlap_1 < 0.30 and overlap_2 < 0.30 and j not in used:
            print(f"Updating row {i} with overlap {overlap_1}, {overlap_2}, index={j}")   
            df.at[i, "x1"] = x1s[i]
            df.at[i, "x2"] = x2s[j]
            used.append(j)
            break
    # print(f"row {i} do not have low-overlap pair, keeping original") 
    df.at[i, f"llama3-8b_overlap"] = overlap_1
    # df.at[i, f"gemma2-2b_overlap"] = overlap_1
    df.at[i, f"gemma2-9b_overlap"] = overlap_2
    df.at[i, "x2"] = x2s[j]
    df.to_csv('data/ag_news_filtered.csv', index=False)

# df = pd.read_csv("data/safety.csv")

# new_df = df[df['llama3-8b_overlap'] < 0.35].drop(columns=['gemma2-9b_overlap'])
# print(len(new_df))
# new_df.to_csv('data/safety_filtered.csv', index=False)
