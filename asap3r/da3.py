"""ASAP-3R for Depth Anything 3 (DA3-GIANT)."""
from .attention import Planner, count_budget_keys, count_selected_keys, sparse_attention

GLOBAL_BLOCKS = range(13, 40, 2)  # the global attention blocks of DA3-GIANT, which alternate with frame blocks
IS_FIRST_VIEW_EXACT = True  # the whole first (reference) view joins the coverage keys with its own weight


def split_budget(_layer: int, num_tokens: int, percent: int) -> tuple:
    """Coverage keys and selected keys per cluster: two equal halves of the budget, dropping an odd last key."""
    num_selected_keys = count_selected_keys(count_budget_keys(percent, num_tokens))
    return num_selected_keys, num_selected_keys


def _make_sparse_forward(attention, layer: int, planner: Planner):
    """Attention.forward of DA3 with ASAP-3R in place of the dense attention call."""
    def forward(x, pos=None, attn_mask=None):
        B, N, C = x.shape
        D = C // attention.num_heads
        q, k, v = attention.qkv(x).reshape(B, N, 3, attention.num_heads, D).permute(2, 0, 3, 1, 4)
        q, k = attention.q_norm(q).to(v.dtype), attention.k_norm(k).to(v.dtype)
        if attention.rope is not None and pos is not None:
            q, k = attention.rope(q, pos), attention.rope(k, pos)
        output = sparse_attention(q, k, v, planner.plan(layer, N), attention.scale, x.dtype)
        return attention.proj_drop(attention.proj(output))

    return forward


def install(model, budget: float):
    """Replace the global attention of a DepthAnything3 model with ASAP-3R at key budget b."""
    backbone = model.model.backbone.pretrained
    planner = Planner(patch_embed=backbone.patch_embed, patch_size=int(backbone.patch_size),
                      num_special_tokens=int(backbone.patch_start_idx), budget=budget, split_budget=split_budget,
                      is_first_view_exact=IS_FIRST_VIEW_EXACT)
    for layer, block in enumerate(GLOBAL_BLOCKS):
        attention = backbone.blocks[block].attn
        attention.forward = _make_sparse_forward(attention, layer, planner)
    return model
