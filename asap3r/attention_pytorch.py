"""A readable PyTorch version of ASAP-3R sparse global attention,
Dense global attention lets every query look at every key. ASAP-3R keeps a small key budget per query instead:

1. Coverage keys S: special tokens plus the same evenly spread patches in every view, shared by all queries.
2. Query clusters: k-means on each token's queries concatenated across heads, so all heads share the clusters.
3. Selected keys T_g: per head, each cluster centroid scores the keys and keeps its top keys outside S.
4. One softmax per query over its cluster's selected keys plus the coverage keys. A coverage key that scores at or
   below tau, the log of the mean selected weight, stands for the many unselected keys like it, so its weight is
   multiplied by beta. Each query shrinks beta towards one when few such keys carry its weight.

Everything here is float32 torch with loops over clusters. asap3r/attention.py is the Triton version.
"""
import math
from typing import NamedTuple

import torch

from .attention import (KMEANS_ITERATIONS, KMEANS_SAMPLES, KMEANS_SEED, NUM_CLUSTERS, R2_LAYER_OFFSET, R2_STEP,
                        LayerPlan)
from .kernels import FULL_SAMPLE_SIZE, SAMPLE_SIZE_FLOOR, SAMPLE_STRIDE


class AttentionPlan(NamedTuple):
    """Which keys each query sees: its cluster, each cluster's selected keys per head, and the coverage keys."""
    cluster_ids: torch.Tensor  # [N], the cluster of every query
    selected_keys: torch.Tensor  # [H, G, num_selected_keys], the top keys of every cluster in every head
    coverage_ids: torch.Tensor  # [C], sorted token ids of the coverage keys
    is_exact: torch.Tensor  # [C], True for coverage keys that keep their own weight, False for those beta may weight


def place_coverage_patches(layer: int, num_patches: int, rows: int, columns: int, device) -> torch.Tensor:
    """Patch ids of num_patches points of the R2 low-discrepancy sequence on a rows by columns grid."""
    point_ids = torch.arange(num_patches, device=device, dtype=torch.float64) + R2_LAYER_OFFSET * layer
    row_ids = ((point_ids * R2_STEP[0]) % 1.0 * rows).floor().long().clamp(0, rows - 1)
    column_ids = ((point_ids * R2_STEP[1]) % 1.0 * columns).floor().long().clamp(0, columns - 1)
    return (row_ids * columns + column_ids).unique()


def build_coverage_keys(plan: LayerPlan, num_tokens: int, device):
    """Coverage token ids S and which of them are exact: special tokens, leftover tokens and optionally view one."""
    layout = plan.layout
    num_views = layout.count_views(num_tokens)
    patches_per_view = max(1, min(layout.patches_per_view, plan.num_coverage_keys // num_views))
    patch_ids = place_coverage_patches(plan.layer, patches_per_view, layout.rows, layout.columns, device)
    ids_in_view = torch.cat([torch.arange(layout.num_special_tokens, device=device),
                             patch_ids + layout.num_special_tokens])
    view_starts = torch.arange(num_views, device=device) * layout.tokens_per_view
    is_leftover = torch.arange(num_tokens, device=device) >= num_views * layout.tokens_per_view
    is_first_view = torch.arange(num_tokens, device=device) < layout.tokens_per_view
    is_coverage = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    in_view_ids = (view_starts[:, None] + ids_in_view[None, :]).reshape(-1)
    is_coverage[in_view_ids[in_view_ids < num_tokens]] = True
    is_coverage |= is_leftover | (is_first_view & plan.is_first_view_exact)
    coverage_ids = torch.nonzero(is_coverage).squeeze(-1)
    is_special = (coverage_ids % layout.tokens_per_view) < layout.num_special_tokens
    is_exact = is_special | is_leftover[coverage_ids] | (is_first_view[coverage_ids] & plan.is_first_view_exact)
    return coverage_ids, is_exact


def cluster_queries(queries: torch.Tensor, layer: int) -> torch.Tensor:
    """Cluster id [N] of every query [N, H D] after a few k-means iterations started from random queries."""
    generator = torch.Generator(device=queries.device).manual_seed(KMEANS_SEED + layer)
    num_tokens = queries.shape[0]
    num_samples = min(KMEANS_SAMPLES, num_tokens)
    # Centroids are fitted on a random subset of the queries and start at random members of it.
    samples = queries[torch.randperm(num_tokens, generator=generator, device=queries.device)[:num_samples]]
    centroids = samples[torch.randperm(num_samples, generator=generator, device=queries.device)[:NUM_CLUSTERS]]
    for _ in range(KMEANS_ITERATIONS):
        nearest = torch.cdist(samples, centroids).argmin(-1)
        for cluster in range(centroids.shape[0]):
            members = samples[nearest == cluster]
            if len(members) > 0:
                centroids[cluster] = members.mean(0)
    return torch.cdist(queries, centroids).argmin(-1)


def select_keys(q: torch.Tensor, k: torch.Tensor, cluster_ids: torch.Tensor, coverage_ids: torch.Tensor,
                num_selected_keys: int) -> torch.Tensor:
    """Selected keys [H, G, num_selected_keys]: per head, the keys outside S that score highest on each centroid."""
    num_heads, num_tokens, _ = q.shape
    selected_keys = torch.zeros(num_heads, NUM_CLUSTERS, num_selected_keys, dtype=torch.long, device=q.device)
    for cluster in range(NUM_CLUSTERS):
        is_member = cluster_ids == cluster
        # A cluster's centroid in head h is the mean of its members' queries in head h, zero if it has none.
        centroid = q[:, is_member].sum(1) / max(1, int(is_member.sum()))
        scores = (k @ centroid[:, :, None])[..., 0]
        scores[:, coverage_ids] = float("-inf")
        selected_keys[:, cluster] = scores.topk(num_selected_keys, -1).indices
    return selected_keys


def compute_global_beta(num_tokens: int, num_selected_keys: int, is_exact: torch.Tensor) -> float:
    """beta: how many unselected keys each weighted coverage key stands for, at least one."""
    num_exact_keys = int(is_exact.sum())
    num_weighted_keys = is_exact.numel() - num_exact_keys
    return max(1.0, (num_tokens - num_selected_keys - num_exact_keys) / max(1, num_weighted_keys))


def compute_query_beta(coverage_logits: torch.Tensor, is_low: torch.Tensor, is_exact: torch.Tensor,
                       beta: float) -> torch.Tensor:
    """Per query beta [n, 1], shrunk towards one while the low weighted coverage keys have a small sample size."""
    # The effective sample size is estimated on every SAMPLE_STRIDE-th weighted coverage key.
    sample_columns = torch.nonzero(~is_exact).squeeze(-1)[::SAMPLE_STRIDE]
    logits = torch.where(is_low[:, sample_columns], coverage_logits[:, sample_columns], float("-inf"))
    row_max = logits.amax(-1, keepdim=True)
    weights = torch.exp(logits - torch.where(torch.isfinite(row_max), row_max, 0.0))
    # Kish effective sample size of the weights, zero when no key is low.
    squared_weight_sum = (weights ** 2).sum(-1, keepdim=True).clamp_min(SAMPLE_SIZE_FLOOR.value)
    sample_size = weights.sum(-1, keepdim=True) ** 2 / squared_weight_sum
    confidence = (sample_size * SAMPLE_STRIDE / FULL_SAMPLE_SIZE).clamp(max=1.0)
    return 1.0 + (beta - 1.0) * confidence


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_plan: AttentionPlan,
           scale: float) -> torch.Tensor:
    """Output [N, H, D]: per query, one softmax over its cluster's selected keys and the beta weighted coverage keys."""
    q, k, v = q.float(), k.float(), v.float()
    num_heads, num_tokens, head_dim = q.shape
    cluster_ids, selected_keys, coverage_ids, is_exact = attention_plan
    num_selected_keys = selected_keys.shape[-1]
    beta = compute_global_beta(num_tokens, num_selected_keys, is_exact)
    output = torch.zeros(num_tokens, num_heads, head_dim, device=q.device)
    for cluster in range(NUM_CLUSTERS):
        query_ids = torch.nonzero(cluster_ids == cluster).squeeze(-1)
        if query_ids.numel() == 0:
            continue
        for head in range(num_heads):
            queries = q[head, query_ids]
            selected_ids = selected_keys[head, cluster].long()
            selected_logits = queries @ k[head, selected_ids].T * scale
            coverage_logits = queries @ k[head, coverage_ids].T * scale
            # tau: log of the mean selected weight. Coverage keys above it are missed top keys and keep their weight.
            tau = torch.logsumexp(selected_logits, -1, keepdim=True) - math.log(num_selected_keys)
            is_low = ~is_exact[None, :] & (coverage_logits <= tau)
            query_beta = compute_query_beta(coverage_logits, is_low, is_exact, beta)
            coverage_logits = coverage_logits + is_low * torch.log(query_beta)
            weights = torch.softmax(torch.cat([selected_logits, coverage_logits], -1), -1)
            output[query_ids, head] = weights @ v[head, torch.cat([selected_ids, coverage_ids])]
    return output


def attend_coverage_only(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, coverage_ids: torch.Tensor,
                         scale: float) -> torch.Tensor:
    """Output [N, H, D] of a layer without selected keys: a plain softmax over the coverage keys, without beta."""
    logits = q.float() @ k[:, coverage_ids].float().transpose(1, 2) * scale
    return (torch.softmax(logits, -1) @ v[:, coverage_ids].float()).transpose(0, 1)


def make_attention_plan(q: torch.Tensor, k: torch.Tensor, plan: LayerPlan) -> AttentionPlan:
    """Coverage keys, query clusters and selected keys of one layer for q, k [H, N, D]."""
    num_heads, num_tokens, head_dim = q.shape
    coverage_ids, is_exact = build_coverage_keys(plan, num_tokens, q.device)
    num_selected_keys = min(plan.num_selected_keys, num_tokens - coverage_ids.numel())
    if num_selected_keys <= 0:
        return AttentionPlan(None, None, coverage_ids, is_exact)
    q, k = q.float(), k.float()
    cluster_ids = cluster_queries(q.transpose(0, 1).reshape(num_tokens, num_heads * head_dim), plan.layer)
    selected_keys = select_keys(q, k, cluster_ids, coverage_ids, num_selected_keys)
    return AttentionPlan(cluster_ids, selected_keys, coverage_ids, is_exact)


def sparse_attention_reference(q, k, v, plan: LayerPlan, scale: float, output_dtype: torch.dtype) -> torch.Tensor:
    """ASAP-3R attention of q, k, v [1, H, N, D] as [1, N, H D], like asap3r.attention.sparse_attention."""
    _, num_heads, num_tokens, head_dim = q.shape
    q, k, v = q[0], k[0], v[0]
    attention_plan = make_attention_plan(q, k, plan)
    if attention_plan.cluster_ids is None:
        output = attend_coverage_only(q, k, v, attention_plan.coverage_ids, scale)
    else:
        output = attend(q, k, v, attention_plan, scale)
    return output.reshape(1, num_tokens, num_heads * head_dim).to(output_dtype)
