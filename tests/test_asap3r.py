"""Tests of ASAP-3R against dense PyTorch attention. They need a CUDA GPU."""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from asap3r import attention, da3, omega
from asap3r.attention import LayerPlan, Layout, convert_to_percent, group_by_cluster, sparse_attention
from asap3r.kernels import attend_coverage_keys, attend_selected_keys

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels need a CUDA GPU")
HEADS, HEAD_DIM = 2, 64
LAYOUT = Layout(tokens_per_view=1 + 16 * 16, num_special_tokens=1, rows=16, columns=16)  # DA3-like, one special token
VIEWS = 17  # enough views for every coverage and selection path of the kernels
NUM_GLOBAL_LAYERS = {da3: len(da3.GLOBAL_BLOCKS), omega: 24}  # VGGT-Omega alternates 24 frame and 24 global blocks
IMAGE_SIZE = 128  # 16 by 16 patches of 8 pixels, the grid of LAYOUT
TEST_LAYER = 3  # any layer index, it only offsets the coverage patches
KERNEL_TOLERANCE = 2e-3  # float16 inputs against float32 dense attention
MODEL_TOLERANCE = 2e-2  # float16 errors grow through the residual stream of a whole model
QUERY_NOISE = 0.5  # queries are their own keys plus this much noise, so each attends mostly to itself and a few others


def make_random_qkv(num_tokens, seed=0):
    """Random q, k, v [1, H, N, D] in float16."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(1, HEADS, num_tokens, HEAD_DIM, device="cuda", generator=generator).half() for _ in range(3)]


def make_peaked_qkv(num_tokens, seed=0):
    """q, k, v [1, H, N, D] in float16 where each query attends mostly to a few similar tokens, as in real heads."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    features = torch.randn(1, HEADS, num_tokens, HEAD_DIM, device="cuda", generator=generator)
    noise = torch.randn(1, HEADS, num_tokens, HEAD_DIM, device="cuda", generator=generator)
    v = torch.randn(1, HEADS, num_tokens, HEAD_DIM, device="cuda", generator=generator)
    return [(features + QUERY_NOISE * noise).half(), features.half(), v.half()]


def attend_densely(q, k, v):
    """Dense attention [1, N, H D] in float32."""
    output = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    return output.transpose(1, 2).reshape(1, q.shape[2], -1)


def compute_relative_error(output, reference):
    """Relative L2 error of output against reference."""
    return float((output.float() - reference).norm() / reference.norm())


@pytest.mark.parametrize("is_first_view_exact", [False, True])
def test_full_budget_equals_dense(is_first_view_exact):
    """With every key outside the coverage set selected, beta is 1 and ASAP-3R is dense attention."""
    num_tokens = VIEWS * LAYOUT.tokens_per_view
    q, k, v = make_random_qkv(num_tokens)
    plan = LayerPlan(TEST_LAYER, num_tokens // 2, num_tokens, LAYOUT, is_first_view_exact)
    output = sparse_attention(q, k, v, plan, HEAD_DIM ** -0.5, torch.float32)
    torch.testing.assert_close(output, attend_densely(q, k, v), atol=KERNEL_TOLERANCE, rtol=KERNEL_TOLERANCE)


def measure_selection_error(model, views, budget):
    """Whether every global layer is finite, and the mean relative error vs dense over the layers that select keys."""
    num_tokens = views * LAYOUT.tokens_per_view
    q, k, v = make_peaked_qkv(num_tokens, seed=views)
    reference = attend_densely(q, k, v)
    is_finite, errors = True, []
    for layer in range(NUM_GLOBAL_LAYERS[model]):
        num_coverage_keys, num_selected_keys = model.split_budget(layer, num_tokens, convert_to_percent(budget))
        plan = LayerPlan(layer, num_coverage_keys, num_selected_keys, LAYOUT, model.IS_FIRST_VIEW_EXACT)
        output = sparse_attention(q, k, v, plan, HEAD_DIM ** -0.5, torch.float32)
        is_finite = is_finite and bool(torch.isfinite(output).all())
        if num_selected_keys > 0:
            errors.append(compute_relative_error(output, reference))
    return is_finite, sum(errors) / len(errors)


@pytest.mark.parametrize("model", [da3, omega], ids=["da3", "omega"])
@pytest.mark.parametrize("views", [1, 2, 3])
@pytest.mark.parametrize("budget", [0.05, 0.10])
def test_small_inputs(model, views, budget):
    """On one to three views, every layer is finite and selection is no further from dense than on VIEWS views."""
    is_finite, small_error = measure_selection_error(model, views, budget)
    _, long_error = measure_selection_error(model, VIEWS, budget)
    assert is_finite
    message = f"mean relative error {small_error:.3f} on {views} views, {long_error:.3f} on {VIEWS} views"
    assert small_error <= long_error, message


def test_log_sum_exp_merge():
    """The two calls equal one softmax over T_g and S with log beta added to weighted keys at or below tau."""
    num_tokens, num_selected_keys, num_exact_keys, num_weighted_keys, beta = 1024, 200, 100, 300, 3.0
    q, k, v = (tensor[0].contiguous() for tensor in make_random_qkv(num_tokens, seed=1))
    scale = HEAD_DIM ** -0.5
    torch.manual_seed(2)
    shuffled = torch.randperm(num_tokens, device="cuda")
    coverage, rest = shuffled[:num_exact_keys + num_weighted_keys], shuffled[num_exact_keys + num_weighted_keys:]
    cluster_ids = torch.arange(num_tokens, device="cuda") % attention.NUM_CLUSTERS
    selected_keys = torch.stack([rest[torch.randperm(rest.numel(), device="cuda")[:num_selected_keys]]
                                 for _ in range(attention.NUM_CLUSTERS)])
    selected_keys = selected_keys.expand(HEADS, -1, -1).to(torch.int32).contiguous()
    block_cluster_ids, query_ids = group_by_cluster(cluster_ids)
    selected_output, log_sum_exp = attend_selected_keys(q, k, v, selected_keys, block_cluster_ids, query_ids, scale)
    # A tiny full sample size gives every query the full beta.
    output = attend_coverage_keys(q, selected_output, log_sum_exp, k[:, coverage].contiguous(),
                                  v[:, coverage].contiguous(), num_exact_keys, num_selected_keys, beta, scale,
                                  torch.float32, full_sample_size=1e-9, sample_stride=1)

    reference = torch.empty(num_tokens, HEADS, HEAD_DIM, device="cuda")
    for query_id in range(num_tokens):
        kept = torch.cat([selected_keys[0, cluster_ids[query_id]].long(), coverage])
        logits = (q[:, query_id:query_id + 1].float() @ k[:, kept].float().transpose(1, 2))[:, 0] * scale
        tau = torch.logsumexp(logits[:, :num_selected_keys], -1, keepdim=True) - math.log(num_selected_keys)
        is_coverage_weighted = torch.arange(kept.numel(), device="cuda") >= num_selected_keys + num_exact_keys
        is_weighted = is_coverage_weighted & (logits <= tau)
        weights = torch.softmax(logits + is_weighted * math.log(beta), -1)
        reference[query_id] = (weights[:, None, :] @ v[:, kept].float())[:, 0]
    torch.testing.assert_close(output.float(), reference, atol=KERNEL_TOLERANCE, rtol=KERNEL_TOLERANCE)


class DummyAttention(nn.Module):
    """Attention module with the interface of DA3's Attention and VGGT-Omega's SelfAttention."""

    def __init__(self, dimension=HEADS * HEAD_DIM):
        super().__init__()
        self.num_heads, self.scale, self.use_qk_norm = HEADS, HEAD_DIM ** -0.5, False
        self.qkv, self.proj = nn.Linear(dimension, 3 * dimension), nn.Linear(dimension, dimension)
        self.q_norm = self.k_norm = self.proj_drop = nn.Identity()
        self.rope = None

    def compute_attention(self, qkv, attn_bias=None, rope=None):
        """Dense attention from packed qkv [B, N, 3 C]."""
        B, N, _ = qkv.shape
        q, k, v = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, -1)

    def forward(self, tokens, pos=None, attn_mask=None):
        """Dense attention block output."""
        return self.proj(self.compute_attention(self.qkv(tokens)))


class DummyModel(nn.Module):
    """Patch embedding plus one special token per view, then residual attention over all views."""

    def __init__(self, num_blocks, patch_size=8, dimension=HEADS * HEAD_DIM):
        super().__init__()
        self.patch_size, self.patch_start_idx = patch_size, LAYOUT.num_special_tokens
        self.patch_embed = nn.Conv2d(3, dimension, patch_size, stride=patch_size)
        self.special = nn.Parameter(torch.randn(1, 1, dimension))
        self.blocks = nn.ModuleList(nn.Module() for _ in range(num_blocks))
        for block in self.blocks:
            block.attn = DummyAttention()

    def forward(self, images):
        """Tokens [1, N, C] of all views after the last block."""
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.special.expand(len(images), -1, -1), patches], 1).reshape(1, -1, patches.shape[-1])
        for block in self.blocks:
            tokens = tokens + block.attn(tokens)
        return tokens


def record_layers(monkeypatch, module):
    """List that collects the layer of every sparse_attention call made by module."""
    layers, original_sparse_attention = [], module.sparse_attention

    def record_and_attend(q, k, v, plan, *rest):
        """Record the layer of the call, then run the original sparse attention."""
        layers.append(plan.layer)
        return original_sparse_attention(q, k, v, plan, *rest)

    monkeypatch.setattr(module, "sparse_attention", record_and_attend)
    return layers


def test_install_da3(monkeypatch):
    """With every non-coverage key selected, the installed DA3 model matches the dense one in every global layer."""
    torch.manual_seed(0)
    model = DummyModel(max(da3.GLOBAL_BLOCKS) + 1).cuda().half()
    model.model = nn.Module()
    model.model.backbone = nn.Module()
    model.model.backbone.pretrained = model
    images = torch.randn(VIEWS, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda").half()
    monkeypatch.setattr(da3, "split_budget", lambda layer, num_tokens, percent: (num_tokens // 2, num_tokens))
    layers = record_layers(monkeypatch, da3)
    with torch.no_grad():
        reference = model(images).float()
        da3.install(model, 1.0, method="original")
        output = model(images).float()
    assert layers == list(range(len(da3.GLOBAL_BLOCKS)))
    torch.testing.assert_close(output, reference, atol=MODEL_TOLERANCE, rtol=MODEL_TOLERANCE)


def test_install_omega(monkeypatch):
    """The installed VGGT-Omega model runs ASAP-3R in every global layer and gives finite outputs."""
    torch.manual_seed(0)
    model = DummyModel(2 * NUM_GLOBAL_LAYERS[omega]).cuda().half()
    model.aggregator, model.patch_token_start = model, LAYOUT.num_special_tokens
    model.inter_frame_blocks = model.blocks
    model.inter_frame_attention_types = ["frame", "global"] * NUM_GLOBAL_LAYERS[omega]
    images = torch.randn(VIEWS, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda").half()
    layers = record_layers(monkeypatch, omega)
    omega.install(model, 0.10, method="original")
    with torch.no_grad():
        output = model(images)
    assert layers == list(range(NUM_GLOBAL_LAYERS[omega]))
    assert output.shape == (1, VIEWS * LAYOUT.tokens_per_view, HEADS * HEAD_DIM) and torch.isfinite(output).all()
