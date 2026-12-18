"""Tests of the improved ASAP-3R integration: key order, budget, token layout and the installed models."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from asap3r import da3, improved_attention, omega

HEADS, HEAD_DIM = 2, 64
NUM_SPECIAL_TOKENS = {da3: 1, omega: 17}  # DA3: the camera token. VGGT-Omega: the camera token and 16 registers
NUM_GLOBAL_LAYERS = {da3: len(da3.GLOBAL_BLOCKS), omega: 24}  # VGGT-Omega alternates 24 frame and 24 global blocks
PATCH_SIZE, IMAGE_SIZE = 8, 128  # 16 by 16 patches per view
VIEWS = 17  # enough tokens for several clusters per head
MODEL_TOLERANCE = 1e-2  # relative L2 error: bfloat16 rounding differences grow through the residual stream of a model
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the Triton kernels need a CUDA GPU")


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
        """Dense attention block output through compute_attention, as both models compute it."""
        return self.proj(self.compute_attention(self.qkv(tokens)))


class DummyModel(nn.Module):
    """Patch embedding after special tokens per view, then residual attention blocks over all views."""

    def __init__(self, model, dimension=HEADS * HEAD_DIM):
        super().__init__()
        num_special_tokens = NUM_SPECIAL_TOKENS[model]
        self.patch_size = PATCH_SIZE
        self.patch_embed = nn.Conv2d(3, dimension, PATCH_SIZE, stride=PATCH_SIZE)
        self.special = nn.Parameter(torch.randn(1, num_special_tokens, dimension))
        num_blocks = max(da3.GLOBAL_BLOCKS) + 1 if model is da3 else 2 * NUM_GLOBAL_LAYERS[omega]
        self.blocks = nn.ModuleList(nn.Module() for _ in range(num_blocks))
        for block in self.blocks:
            block.attn = DummyAttention()
        if model is da3:
            self.patch_start_idx = num_special_tokens
        else:
            self.patch_token_start = num_special_tokens
            self.inter_frame_blocks = self.blocks
            self.inter_frame_attention_types = ["frame", "global"] * NUM_GLOBAL_LAYERS[omega]

    def forward(self, images):
        """Tokens [1, N, C] of all views after the last block."""
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.special.expand(len(images), -1, -1), patches], 1).reshape(1, -1, patches.shape[-1])
        for block in self.blocks:
            tokens = tokens + block.attn(tokens)
        return tokens


def record_layers(monkeypatch):
    """List that collects the layer of every improved sparse_attention call."""
    layers, original_sparse_attention = [], improved_attention.sparse_attention

    def record_and_attend(q, k, v, layer, *rest):
        """Record the layer of the call, then run the improved sparse attention."""
        layers.append(layer)
        return original_sparse_attention(q, k, v, layer, *rest)

    monkeypatch.setattr(improved_attention, "sparse_attention", record_and_attend)
    return layers


def wrap(model_module, backbone):
    """The backbone inside the attribute path that install() of model_module expects."""
    wrapper = nn.Module()
    if model_module is da3:
        wrapper.model = nn.Module()
        wrapper.model.backbone = nn.Module()
        wrapper.model.backbone.pretrained = backbone
    else:
        wrapper.aggregator = backbone
    return wrapper


def run_dense_and_installed(model_module, budget, device, dtype):
    """Outputs of a dummy model before and after install at budget, on random views."""
    torch.manual_seed(0)
    model = DummyModel(model_module).to(device, dtype)
    images = torch.randn(VIEWS, 3, IMAGE_SIZE, IMAGE_SIZE, device=device, dtype=dtype)
    with torch.no_grad():
        dense = model(images).float()
        model_module.install(wrap(model_module, model), budget)
        installed = model(images).float()
    return dense, installed


def test_order_keys():
    """Keys are ordered candidates first, then the camera token of every view, each group in token order."""
    key_order, num_candidates = improved_attention.order_keys(10, 5, torch.device("cpu"))
    assert key_order.tolist() == [1, 2, 3, 4, 6, 7, 8, 9, 0, 5] and num_candidates == 8


def test_count_budget_percent():
    """K is b N, at least MIN_KEYS, and at most every candidate."""
    assert improved_attention.count_budget_percent(0.01, 200_000, 100_000) == pytest.approx(2.0)
    assert improved_attention.count_budget_percent(0.01, 60_000, 50_000) == pytest.approx(2.0)
    assert improved_attention.count_budget_percent(0.01, 600, 500) == 100.0


@pytest.mark.parametrize("model", [da3, omega], ids=["da3", "omega"])
def test_token_layout(model):
    """The patch embedding hook records the special tokens plus the patches of one view."""
    backbone = DummyModel(model)
    layout = improved_attention.TokenLayout(backbone.patch_embed, PATCH_SIZE, NUM_SPECIAL_TOKENS[model])
    backbone(torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert layout.tokens_per_view == NUM_SPECIAL_TOKENS[model] + (IMAGE_SIZE // PATCH_SIZE) ** 2


@pytest.mark.parametrize("model", [da3, omega], ids=["da3", "omega"])
def test_install_rejects_bad_arguments(model):
    """install() rejects an unknown method, and the original method without a budget."""
    with pytest.raises(ValueError):
        model.install(wrap(model, DummyModel(model)), method="sparse")
    with pytest.raises(ValueError):
        model.install(wrap(model, DummyModel(model)), method="original")


@pytest.mark.parametrize("model", [da3, omega], ids=["da3", "omega"])
@pytest.mark.parametrize("budget", [0.0, 1.5])
def test_budget_out_of_range(model, budget):
    """A budget outside (0, 1] is rejected at install."""
    with pytest.raises(ValueError):
        model.install(wrap(model, DummyModel(model)), budget)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("model", [da3, omega], ids=["da3", "omega"])
def test_full_budget_equals_dense(monkeypatch, model):
    """At a budget of every key, the installed model runs sparse attention in every global layer and matches dense."""
    layers = record_layers(monkeypatch)
    dense, installed = run_dense_and_installed(model, 1.0, "cuda", torch.bfloat16)
    assert layers == list(range(NUM_GLOBAL_LAYERS[model]))
    assert float((installed - dense).norm() / dense.norm()) < MODEL_TOLERANCE


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("model", [da3, omega], ids=["da3", "omega"])
def test_default_budget_is_finite(model):
    """At the default budget the installed model gives finite outputs of the dense shape."""
    dense, installed = run_dense_and_installed(model, improved_attention.DEFAULT_BUDGET, "cuda", torch.bfloat16)
    assert installed.shape == dense.shape and torch.isfinite(installed).all()
