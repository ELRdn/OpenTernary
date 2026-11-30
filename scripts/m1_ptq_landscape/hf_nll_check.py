"""Sanity check: HF transformers NLL of dev doc 0 (EN) vs the llama.cpp reference save, for a given HF checkpoint."""

import json
import sys
from pathlib import Path

import torch
import transformers

IDS = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p1-dev\ids_en.txt")

src, save_json = sys.argv[1], sys.argv[2]
ids = [int(x) for x in IDS.read_text().splitlines()[0].split()]
m = transformers.Gemma4ForConditionalGeneration.from_pretrained(src, dtype=torch.bfloat16).eval()
with torch.no_grad():
    logits = m(input_ids=torch.tensor([ids])).logits[0].float()
lp = torch.log_softmax(logits[:-1], -1)
nll = -lp.gather(1, torch.tensor(ids[1:])[:, None]).squeeze(1)
doc = json.loads(Path(save_json).read_text())["documents"][0]
n = doc["scored_tokens"]
print(
    json.dumps(
        {"tokens": len(ids), "hf_nll_sum_last_n": float(nll[-n:].sum()), "llama_nll_sum": doc["nll_sum"], "n": n}
    )
)
