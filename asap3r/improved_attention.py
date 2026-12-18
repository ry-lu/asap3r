"""Improved ASAP-3R sparse global attention: per-head query clusters attend to a water-filled sample of the keys."""
import math
from functools import lru_cache

import torch

from . import improved_kernels

DEFAULT_BUDGET = 0.01  # b, the expected sampled keys per query as a fraction of the tokens
MIN_KEYS = 1000  # fewest sampled keys per query, so short inputs keep enough keys
SEED = 31  # global layer l samples with seed SEED + l, so runs are reproducible
NUM_EXACT_PER_VIEW = 1  # the camera token, first in each view, is attended exactly and the other tokens are sampled
KEY_ORDER_CACHE_SIZE = 16  # key orders kept in memory, one per input size
METHODS = ("improved", "original")  # the sparse attention methods that install() offers


def choose_method(method: str) -> str:
    """The install method, one of METHODS."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return method


def check_budget(budget: float) -> float:
    """The key budget b of improved ASAP-3R, a fraction of the tokens in (0, 1], DEFAULT_BUDGET if not given."""
    budget = DEFAULT_BUDGET if budget is None else budget
    if not 0 < budget <= 1:
        raise ValueError(f"budget must be in (0, 1], got {budget}")
    return float(budget)


def check_scale(attention) -> None:
    """The kernels scale scores by D^-1/2, so the attention module must use that scale."""
    head_dim = attention.qkv.in_features // attention.num_heads
    if not math.isclose(attention.scale, head_dim ** -0.5, rel_tol=1e-6):
        raise ValueError(f"improved ASAP-3R needs the attention scale {head_dim ** -0.5}, got {attention.scale}")


@lru_cache(maxsize=KEY_ORDER_CACHE_SIZE)
def order_keys(num_tokens: int, tokens_per_view: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Token ids ordered as the kernels read keys, candidates first and camera tokens last, and the candidate count."""
    token_ids = torch.arange(num_tokens, device=device)
    is_exact = (token_ids % tokens_per_view) < NUM_EXACT_PER_VIEW
    return torch.cat([token_ids[~is_exact], token_ids[is_exact]]), int((~is_exact).sum())


def count_budget_percent(budget: float, num_tokens: int, num_candidates: int) -> float:
    """K = b N sampled keys, at least MIN_KEYS and at most all candidates, in percent of the candidates."""
    num_keys = max(budget * num_tokens, MIN_KEYS)
    return improved_kernels.PERCENT * min(1.0, num_keys / num_candidates)


def sparse_attention(q, k, v, layer: int, tokens_per_view: int, budget: float) -> torch.Tensor:
    """Improved ASAP-3R attention of q, k, v [1, H, N, D] with scale D^-1/2, as [1, N, H D] in the dtype of v."""
    B, H, N, D = q.shape
    if B != 1:
        raise ValueError(f"ASAP-3R runs one scene at a time, got a batch of {B}")
    if tokens_per_view is None or N % tokens_per_view != 0:
        raise ValueError(f"{N} tokens are not whole views of {tokens_per_view} tokens")
    output_dtype = v.dtype
    key_order, num_candidates = order_keys(N, tokens_per_view, q.device)
    # The kernels run in bfloat16.
    q, k, v = (tensor[0].to(torch.bfloat16).contiguous() for tensor in (q, k, v))
    k, v = k.index_select(1, key_order), v.index_select(1, key_order)
    generator = torch.Generator(device=q.device).manual_seed(SEED + layer)
    budget_percent = count_budget_percent(budget, N, num_candidates)
    plan = improved_kernels.make_plan(q, k, v, budget_percent, num_candidates, generator)
    output = improved_kernels.attend(q, k, v, plan, num_candidates, N)
    return output.reshape(1, N, H * D).to(output_dtype)


class TokenLayout:
    """Tokens per view of the running input. A hook on the patch embedding records it."""

    def __init__(self, patch_embed: torch.nn.Module, patch_size: int, num_special_tokens: int):
        self.patch_size, self.num_special_tokens = patch_size, num_special_tokens
        self.tokens_per_view = None
        patch_embed.register_forward_pre_hook(self.record)

    def record(self, _module, hook_inputs):
        """Forward pre-hook: the tokens per view of the images about to be embedded."""
        images = hook_inputs[0]
        num_patches = (images.shape[-2] // self.patch_size) * (images.shape[-1] // self.patch_size)
        self.tokens_per_view = self.num_special_tokens + num_patches
