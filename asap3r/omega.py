"""ASAP-3R and improved ASAP-3R for VGGT-Omega."""
import torch

from . import improved_attention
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


def _make_improved_compute_attention(attention, layer: int, layout: improved_attention.TokenLayout, budget: float):
    """SelfAttention.compute_attention of VGGT-Omega with improved ASAP-3R in place of the dense attention call."""
    def compute_attention(qkv, attn_bias=None, rope=None):
        B, N, _ = qkv.shape
        qkv = qkv.reshape(B, N, 3, attention.num_heads, attention.qkv.in_features // attention.num_heads)
        q, k, v = (tensor.transpose(1, 2) for tensor in torch.unbind(qkv, 2))
        if attention.use_qk_norm:
            q, k = attention.q_norm(q).to(v.dtype), attention.k_norm(k).to(v.dtype)
        if rope is not None:
            q, k = attention.apply_rope(q, k, rope)
        return improved_attention.sparse_attention(q, k, v, layer, layout.tokens_per_view, budget)

    return compute_attention


def find_global_blocks(aggregator) -> list:
    """The global attention blocks of a VGGTOmega aggregator, in layer order."""
    return [block for block, kind in zip(aggregator.inter_frame_blocks, aggregator.inter_frame_attention_types)
            if kind == "global"]


def install_improved(model, budget: float):
    """Replace the global attention of a VGGTOmega model with improved ASAP-3R at key budget b."""
    aggregator = model.aggregator
    layout = improved_attention.TokenLayout(aggregator.patch_embed, int(aggregator.patch_size),
                                            int(aggregator.patch_token_start))
    for layer, block in enumerate(find_global_blocks(aggregator)):
        improved_attention.check_scale(block.attn)
        block.attn.compute_attention = _make_improved_compute_attention(block.attn, layer, layout, budget)
    return model


def install(model, budget: float | None = None, method: str = "improved"):
    """Replace the global attention of a VGGTOmega model with improved (default) or original ASAP-3R."""
    if improved_attention.choose_method(method) == "improved":
        return install_improved(model, improved_attention.check_budget(budget))
    if budget is None:
        raise ValueError("original ASAP-3R needs a key budget, e.g. 0.10")
    aggregator = model.aggregator
    planner = Planner(patch_embed=aggregator.patch_embed, patch_size=int(aggregator.patch_size),
                      num_special_tokens=int(aggregator.patch_token_start), budget=budget, split_budget=split_budget,
                      is_first_view_exact=IS_FIRST_VIEW_EXACT)
    for layer, block in enumerate(find_global_blocks(aggregator)):
        block.attn.compute_attention = _make_sparse_compute_attention(block.attn, layer, planner)
    return model
