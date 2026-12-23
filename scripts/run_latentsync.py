"""Run LatentSync inference with memory-bounded attention.

Usage (from the LatentSync source dir, inside .venv-latentsync):
    python /path/to/run_latentsync.py <scripts.inference arguments>

On MPS, scaled_dot_product_attention materialises the full attention matrix
(about 17 GB per call at 512 px with 16 frames and CFG). Splitting the call
along the batch*heads dimension gives identical results with bounded memory.
"""

import os
import runpy
import sys

import torch
import torch.nn.functional as F

MAX_ATTENTION_BYTES = 1 << 30
_sdpa = F.scaled_dot_product_attention


def chunked_sdpa(query, key, value, attn_mask=None, *args, **kwargs):
    rows = query.shape[0]
    per_row = query[0].numel() // query.shape[-1] * key.shape[-2] * query.element_size()
    step = max(1, MAX_ATTENTION_BYTES // max(per_row, 1))
    if rows <= step or (attn_mask is not None and attn_mask.shape[0] not in (1, rows)):
        return _sdpa(query, key, value, attn_mask, *args, **kwargs)
    outputs = []
    for start in range(0, rows, step):
        end = start + step
        mask = attn_mask
        if mask is not None and mask.shape[0] == rows:
            mask = mask[start:end]
        outputs.append(_sdpa(query[start:end], key[start:end], value[start:end], mask, *args, **kwargs))
    return torch.cat(outputs)


F.scaled_dot_product_attention = chunked_sdpa
sys.path.insert(0, os.getcwd())
sys.argv = ["scripts.inference", *sys.argv[1:]]
runpy.run_module("scripts.inference", run_name="__main__", alter_sys=True)
