import pandas as pd
import random
from collections import defaultdict
from itertools import combinations
from datasets import load_dataset
import re

ds = load_dataset("sh0416/ag_news", split="test", cache_dir="/n/netscratch/hlakkaraju_lab/Lab/aaronli/datasets")

print(len(ds))

df = ds.to_pandas()

df_1 = df[df['label'].eq(1)].reset_index(drop=True)
df_2 = df[df['label'].eq(2)].reset_index(drop=True)
df_3 = df[df['label'].eq(3)].reset_index(drop=True)
df_4 = df[df['label'].eq(4)].reset_index(drop=True)

print(len(df_1), len(df_2), len(df_3), len(df_4))
print(df_1['title'][10])
print(df_2['title'][10])
print(df_3['title'][10])
print(df_4['title'][10])

df_len = min(len(df_1), len(df_2), len(df_3), len(df_4))
print(df_len)

# Convert to DataFrame
pairs_df = pd.DataFrame({
    "x1": df_3['title'].tolist()[:500],
    "x2": df_2['title'].tolist()[:500],
})
# Remove leading/trailing double and single quotes from x1 and x2
pairs_df["x1"] = pairs_df["x1"].str.replace(r'^"+|"+$', '', regex=True)
pairs_df["x2"] = pairs_df["x2"].str.replace(r'^"+|"+$', '', regex=True)
pairs_df["x1"] = pairs_df["x1"].str.replace(r"\s*\([^)]*\)", "", regex=True)
pairs_df["x2"] = pairs_df["x2"].str.replace(r"\s*\([^)]*\)", "", regex=True)

# # View or save
print(pairs_df.head())
# pairs_df.to_csv("./data/ag_news_filtered.csv", index=False)