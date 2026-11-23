"""ASAP-3R for VGGT-Omega."""
import torch

from .attention import Planner, count_budget_keys, count_selected_keys, sparse_attention

NUM_EARLY_LAYERS = 6  # the first global layers skip selection and attend to evenly spaced coverage keys only
EARLY_PERCENT = 3  # the fixed small budget of those layers, in percent of the tokens, whatever the key budget b
COVERAGE_ONLY_LAYER = 13  # this later global layer also skips selection, at the full key budget
IS_FIRST_VIEW_EXACT = False  # only the camera and register tokens keep their own weight


def split_budget(layer: int, num_tokens: int, percent: int) -> tuple:
    """Coverage keys and selected keys per cluster of one global layer."""
    if layer < NUM_EARLY_LAYERS:
        return count_budget_keys(EARLY_PERCENT, num_tokens), 0
    num_budget_keys = count_budget_keys(percent, num_tokens)
    if layer == COVERAGE_ONLY_LAYER:
        return num_budget_keys, 0
    num_selected_keys = count_selected_keys(num_budget_keys)
    return num_budget_keys - num_selected_keys, num_selected_keys


def _make_sparse_compute_attention(attention, layer: int, planner: Planner):
    """SelfAttention.compute_attention of VGGT-Omega with ASAP-3R in place of the dense attention call."""
    def compute_attention(qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        qkv = qkv.reshape(B, N, 3, attention.num_heads, attention.qkv.in_features // attention.num_heads)
        q, k, v = (tensor.transpose(1, 2) for tensor in torch.unbind(qkv, 2))
        if attention.use_qk_norm:
            q, k = attention.q_norm(q).to(v.dtype), attention.k_norm(k).to(v.dtype)
        if rope is not None:
            q, k = attention.apply_rope(q, k, rope)
        return sparse_attention(q, k, v, planner.plan(layer, N), attention.scale, v.dtype)

    return compute_attention


def install(model, budget: float):
    """Replace the global attention of a VGGTOmega model with ASAP-3R at key budget b."""
    aggregator = model.aggregator
    planner = Planner(patch_embed=aggregator.patch_embed, patch_size=int(aggregator.patch_size),
                      num_special_tokens=int(aggregator.patch_token_start), budget=budget, split_budget=split_budget,
                      is_first_view_exact=IS_FIRST_VIEW_EXACT)
    global_blocks = [block for block, kind in zip(aggregator.inter_frame_blocks, aggregator.inter_frame_attention_types)
                     if kind == "global"]
    for layer, block in enumerate(global_blocks):
        block.attn.compute_attention = _make_sparse_compute_attention(block.attn, layer, planner)
    return model
