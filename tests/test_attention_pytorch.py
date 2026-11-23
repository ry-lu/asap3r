"""Tests of the PyTorch ASAP-3R against the Triton path. They need a CUDA GPU."""
import pytest
import torch
import torch.nn.functional as F

from asap3r import attention, da3, omega
from asap3r.attention import LayerPlan, Layout, convert_to_percent, sparse_attention
from asap3r.attention_pytorch import AttentionPlan, attend, make_attention_plan, sparse_attention_reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fast path needs a CUDA GPU")
HEADS, HEAD_DIM = 2, 64
LAYOUT = Layout(tokens_per_view=1 + 16 * 16, num_special_tokens=1, rows=16, columns=16)  # DA3-like, one special token
VIEWS = 13  # 3341 tokens, a few thousand
BUDGET = 0.10  # the key budget b of both tests
QUERY_NOISE = 0.5  # queries are their own keys plus this much noise, so each attends mostly to a few tokens
SCALE = HEAD_DIM ** -0.5  # the usual softmax scale of attention
OMEGA_SELECTING_LAYER = 8  # a VGGT-Omega layer that selects keys
OMEGA_COVERAGE_ONLY_LAYER = 2  # a VGGT-Omega layer that attends to coverage keys only
SHARED_PLAN_TOLERANCE = 2e-2  # elementwise, bfloat16 inputs, and the fast path rounds its selected output to bfloat16
SHARED_PLAN_RELATIVE_TOLERANCE = 5e-3  # relative L2 error of the whole output under a shared plan
DENSE_ERROR_RATIO_TOLERANCE = 0.05  # the two errors against dense attention agree within this relative margin


def make_peaked_qkv(num_tokens, seed=0):
    """q, k, v [1, H, N, D] in bfloat16 where each query attends mostly to a few similar tokens, as in real heads."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    features, noise, v = (torch.randn(1, HEADS, num_tokens, HEAD_DIM, device="cuda", generator=generator)
                          for _ in range(3))
    return [(features + QUERY_NOISE * noise).bfloat16(), features.bfloat16(), v.bfloat16()]


def make_plan(model, layer, num_tokens):
    """LayerPlan of one layer of model at BUDGET."""
    num_coverage_keys, num_selected_keys = model.split_budget(layer, num_tokens, convert_to_percent(BUDGET))
    return LayerPlan(layer, num_coverage_keys, num_selected_keys, LAYOUT, model.IS_FIRST_VIEW_EXACT)


def make_fast_plan(q, k, plan):
    """The coverage keys, clusters and selected keys that asap3r.attention.sparse_attention computes."""
    num_heads, num_tokens, head_dim = q.shape
    layout = plan.layout
    patches_per_view = max(1, min(layout.patches_per_view, plan.num_coverage_keys // layout.count_views(num_tokens)))
    coverage = attention.build_coverage_set(plan.layer, num_tokens, patches_per_view, layout, plan.is_first_view_exact,
                                            q.device)
    num_selected_keys = min(plan.num_selected_keys, num_tokens - coverage.token_ids.numel())
    cluster_ids = attention.cluster_queries(q.permute(1, 0, 2).reshape(1, num_tokens, num_heads * head_dim),
                                            plan.layer)[0]
    selected_keys = attention.select_top_keys(q, k, cluster_ids[None], coverage.token_ids, num_selected_keys)
    is_exact = attention.mark_exact_tokens(coverage.token_ids, layout.count_views(num_tokens), layout,
                                           plan.is_first_view_exact)
    return AttentionPlan(cluster_ids, selected_keys, coverage.token_ids, is_exact)


def mark_selected_keys(selected_keys, num_tokens):
    """Mask [H, G, N] of the keys each cluster selects in each head."""
    mask = torch.zeros(*selected_keys.shape[:2], num_tokens, dtype=torch.bool, device=selected_keys.device)
    return mask.scatter_(-1, selected_keys.long(), True)


def compute_relative_error(output, reference):
    """Relative L2 error of output against reference."""
    return float((output.float() - reference.float()).norm() / reference.float().norm())


@pytest.mark.parametrize("model, layer", [(da3, 0), (omega, OMEGA_SELECTING_LAYER)], ids=["da3", "omega"])
def test_same_plan(model, layer):
    """On float32 inputs both paths draw the same k-means samples and plan the same keys for every query."""
    num_tokens = VIEWS * LAYOUT.tokens_per_view
    q, k, _ = (tensor[0].float().contiguous() for tensor in make_peaked_qkv(num_tokens))
    plan = make_plan(model, layer, num_tokens)
    fast_plan, reference_plan = make_fast_plan(q, k, plan), make_attention_plan(q, k, plan)
    assert torch.equal(reference_plan.coverage_ids, fast_plan.coverage_ids)
    assert torch.equal(reference_plan.is_exact, fast_plan.is_exact)
    assert torch.equal(reference_plan.cluster_ids, fast_plan.cluster_ids)
    assert torch.equal(mark_selected_keys(reference_plan.selected_keys, num_tokens),
                       mark_selected_keys(fast_plan.selected_keys, num_tokens))


@pytest.mark.parametrize("model, layer", [(da3, 0), (omega, OMEGA_SELECTING_LAYER)], ids=["da3", "omega"])
def test_shared_plan_output(model, layer):
    """On bfloat16 inputs, the reference attention step on the fast path's plan gives the fast path's output."""
    num_tokens = VIEWS * LAYOUT.tokens_per_view
    q, k, v = make_peaked_qkv(num_tokens)
    plan = make_plan(model, layer, num_tokens)
    fast_plan = make_fast_plan(q[0].contiguous(), k[0].contiguous(), plan)
    fast_output = sparse_attention(q, k, v, plan, SCALE, torch.float32)
    reference_output = attend(q[0], k[0], v[0], fast_plan, SCALE).reshape(1, num_tokens, -1)
    relative_error = compute_relative_error(reference_output, fast_output)
    max_difference = float((reference_output - fast_output).abs().max())
    print(f"\n{model.__name__} layer {layer}: shared plan relative error {relative_error:.2e}, "
          f"max difference {max_difference:.2e}")
    assert relative_error <= SHARED_PLAN_RELATIVE_TOLERANCE
    torch.testing.assert_close(reference_output, fast_output, atol=SHARED_PLAN_TOLERANCE, rtol=SHARED_PLAN_TOLERANCE)


@pytest.mark.parametrize("model, layer", [(da3, 0), (omega, OMEGA_SELECTING_LAYER), (omega, OMEGA_COVERAGE_ONLY_LAYER)],
                         ids=["da3", "omega", "omega-coverage-only"])
def test_dense_agreement(model, layer):
    """The reference is about as far from dense attention as the fast path, each with its own plan."""
    num_tokens = VIEWS * LAYOUT.tokens_per_view
    q, k, v = make_peaked_qkv(num_tokens)
    plan = make_plan(model, layer, num_tokens)
    dense = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).transpose(1, 2).reshape(1, num_tokens, -1)
    fast_error = compute_relative_error(sparse_attention(q, k, v, plan, SCALE, torch.float32), dense)
    reference_error = compute_relative_error(sparse_attention_reference(q, k, v, plan, SCALE, torch.float32), dense)
    print(f"\n{model.__name__} layer {layer}: error vs dense, fast {fast_error:.4f}, reference {reference_error:.4f}")
    assert abs(reference_error - fast_error) <= DENSE_ERROR_RATIO_TOLERANCE * fast_error
