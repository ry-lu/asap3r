"""ASAP-3R sparse global attention: query clustering, coverage keys, top key selection and the two attention calls."""
from functools import lru_cache
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F

from .kernels import BLOCK_M, attend_coverage_keys, attend_selected_keys

NUM_CLUSTERS = 128  # G, query clusters per layer. More clusters gain little (paper, cluster ablation)
KMEANS_ITERATIONS = 2  # m, k-means iterations. Few iterations keep clustering cheap next to attention
KMEANS_SAMPLES = 8192  # centroids are fitted on at most this many random queries, to keep k-means cheap
KMEANS_SEED = 31  # any fixed value works: a fixed seed (plus the layer index l) makes runs reproducible
R2_STEP = (0.7548776662466927, 0.5698402909980532)  # 1/g, 1/g^2 for the plastic number g: R2 low-discrepancy steps
R2_LAYER_OFFSET = 977  # a prime start offset per layer, so different layers cover different patches
COVERAGE_CACHE_SIZE = 256  # coverage sets kept in memory, enough for every layer of several input sizes
SELECTED_PERCENT = 50  # f, the share of the key budget spent on selected keys, in percent


class Layout(NamedTuple):
    """Token layout of one view: special tokens first, then a rows by columns grid of patches."""
    tokens_per_view: int
    num_special_tokens: int
    rows: int
    columns: int

    @property
    def patches_per_view(self) -> int:
        """Number of patches in the grid of one view."""
        return self.rows * self.columns

    def count_views(self, num_tokens: int) -> int:
        """Number of whole views in an input of num_tokens tokens, at least one."""
        return max(1, num_tokens // self.tokens_per_view)


class LayerPlan(NamedTuple):
    """What one global layer attends to: its index, key counts, input token layout and whether view one is exact."""
    layer: int
    num_coverage_keys: int
    num_selected_keys: int
    layout: Layout
    is_first_view_exact: bool


class CoverageSet(NamedTuple):
    """Coverage set S: sorted token ids, the same ids with exact ones first, and the number of exact ones."""
    token_ids: torch.Tensor
    exact_first_token_ids: torch.Tensor
    num_exact_keys: int

    @property
    def num_weighted_keys(self) -> int:
        """Number of coverage keys weighted by beta."""
        return self.token_ids.numel() - self.num_exact_keys


def convert_to_percent(budget: float) -> int:
    """Key budget b as a whole percent of the tokens."""
    percent = int(round(float(budget) * 100))
    if not 0 < percent <= 100:
        raise ValueError(f"budget must be in (0, 1], got {budget}")
    return percent


def count_budget_keys(percent: int, num_tokens: int) -> int:
    """Number of keys in a budget of percent of num_tokens tokens, at least one."""
    return max(1, percent * num_tokens // 100)


def count_selected_keys(num_budget_keys: int) -> int:
    """Number of selected keys per cluster: SELECTED_PERCENT of the budget, rounded down."""
    return num_budget_keys * SELECTED_PERCENT // 100


def place_coverage_patches(layer: int, num_patches: int, layout: Layout, device) -> torch.Tensor:
    """Patch ids of the r-th points of the R2 sequence on the patch grid of a view, offset per layer."""
    start = R2_LAYER_OFFSET * layer
    r = torch.arange(start, start + num_patches, device=device, dtype=torch.float64)
    row_ids = ((r * R2_STEP[0]) % 1.0 * layout.rows).floor().long().clamp_(0, layout.rows - 1)
    column_ids = ((r * R2_STEP[1]) % 1.0 * layout.columns).floor().long().clamp_(0, layout.columns - 1)
    return (row_ids * layout.columns + column_ids).unique()


def mark_exact_tokens(token_ids: torch.Tensor, num_views: int, layout: Layout,
                      is_first_view_exact: bool) -> torch.Tensor:
    """Mask of the coverage tokens that keep their own weight: special tokens, leftover tokens, optionally view one."""
    tokens_per_view = layout.tokens_per_view
    is_exact = ((token_ids % tokens_per_view) < layout.num_special_tokens) | (token_ids >= num_views * tokens_per_view)
    if is_first_view_exact:
        is_exact = is_exact | (token_ids < tokens_per_view)
    return is_exact


@lru_cache(maxsize=COVERAGE_CACHE_SIZE)
def build_coverage_set(layer: int, num_tokens: int, coverage_patches_per_view: int, layout: Layout,
                       is_first_view_exact: bool, device) -> CoverageSet:
    """Coverage set S of one layer: the special tokens and the same coverage patches in every view."""
    tokens_per_view = layout.tokens_per_view
    num_views = layout.count_views(num_tokens)
    view_token_ids = torch.cat([torch.arange(layout.num_special_tokens, device=device),
                                place_coverage_patches(layer, coverage_patches_per_view, layout, device)
                                + layout.num_special_tokens])
    parts = [(torch.arange(num_views, device=device)[:, None] * tokens_per_view + view_token_ids[None, :]).reshape(-1)]
    if is_first_view_exact:
        parts.append(torch.arange(tokens_per_view, device=device))
    parts.append(torch.arange(num_views * tokens_per_view, num_tokens, device=device))
    token_ids = torch.cat(parts)
    token_ids = token_ids[token_ids < num_tokens].unique()
    is_exact = mark_exact_tokens(token_ids, num_views, layout, is_first_view_exact)
    exact_first = torch.cat([torch.nonzero(is_exact).squeeze(-1), torch.nonzero(~is_exact).squeeze(-1)])
    return CoverageSet(token_ids, token_ids[exact_first], int(is_exact.sum()))


def compute_centroids(points: torch.Tensor, cluster_ids: torch.Tensor):
    """Mean of the points [B, n, C] in each cluster of cluster_ids [1, n], and the size of each cluster."""
    membership = torch.zeros(1, NUM_CLUSTERS, points.shape[1], device=points.device, dtype=points.dtype)
    membership.scatter_(1, cluster_ids.unsqueeze(1), 1.0)
    cluster_sizes = membership.sum(-1, keepdim=True)
    return (membership @ points) / cluster_sizes.clamp_min(1.0), cluster_sizes


def cluster_queries(queries: torch.Tensor, layer: int) -> torch.Tensor:
    """Cluster id of every query [1, N, C] after KMEANS_ITERATIONS k-means iterations from random queries."""
    generator = torch.Generator(device=queries.device).manual_seed(KMEANS_SEED + layer)
    num_tokens = queries.shape[1]
    num_samples = min(KMEANS_SAMPLES, num_tokens)
    samples = queries[:, torch.randperm(num_tokens, generator=generator, device=queries.device)[:num_samples]]
    centroids = samples[:, torch.randperm(num_samples, generator=generator, device=queries.device)[:NUM_CLUSTERS]]
    for _ in range(KMEANS_ITERATIONS):
        means, cluster_sizes = compute_centroids(samples, torch.cdist(samples, centroids).argmin(-1))
        centroids = torch.where(cluster_sizes > 0, means, centroids)
    return torch.cdist(queries, centroids).argmin(-1)


def select_top_keys(q: torch.Tensor, k: torch.Tensor, cluster_ids: torch.Tensor, coverage_ids: torch.Tensor,
                    num_selected_keys: int) -> torch.Tensor:
    """Selected keys T_g [H, G, num_selected_keys]: per head, the top keys of each centroid c_g outside S."""
    centroids, _ = compute_centroids(q, cluster_ids)
    scores = torch.bmm(centroids, k.transpose(1, 2))
    scores[:, :, coverage_ids] = float("-inf")
    return scores.topk(num_selected_keys, -1, sorted=False).indices.to(torch.int32).contiguous()


def group_by_cluster(cluster_ids: torch.Tensor):
    """Cluster of each query block, and query ids sorted by cluster with each cluster padded to whole blocks."""
    cluster_sizes = torch.bincount(cluster_ids, minlength=NUM_CLUSTERS)
    query_order = torch.argsort(cluster_ids)
    zero = torch.zeros(1, dtype=torch.long, device=cluster_ids.device)
    cluster_starts = torch.cat([zero, cluster_sizes.cumsum(0)])
    padded_cluster_starts = torch.cat([zero, (((cluster_sizes + BLOCK_M - 1) // BLOCK_M) * BLOCK_M).cumsum(0)])
    slots = torch.arange(int(padded_cluster_starts[-1]), device=cluster_ids.device)
    slot_clusters = torch.searchsorted(padded_cluster_starts[1:], slots, right=True)
    # Padding slots repeat the last query of their cluster.
    slot_ranks = torch.minimum(slots - padded_cluster_starts[slot_clusters],
                               (cluster_sizes[slot_clusters] - 1).clamp_min(0))
    query_ids = query_order[cluster_starts[slot_clusters] + slot_ranks]
    block_cluster_ids = slot_clusters[::BLOCK_M].to(torch.int32).contiguous()
    return block_cluster_ids, query_ids.to(torch.int32).contiguous()


def compute_beta(num_tokens: int, num_selected_keys: int, coverage: CoverageSet) -> float:
    """beta: number of unselected keys that each weighted coverage key stands for, at least one."""
    return max(1.0, (num_tokens - num_selected_keys - coverage.num_exact_keys) / max(1, coverage.num_weighted_keys))


def attend_coverage_only(q, k, v, coverage_ids: torch.Tensor, scale: float) -> torch.Tensor:
    """Coverage only layer: plain softmax over the coverage keys, without beta, as [1, N, H D]."""
    B, H, N, D = q.shape
    output = F.scaled_dot_product_attention(q, k.index_select(2, coverage_ids).contiguous(),
                                            v.index_select(2, coverage_ids).contiguous(), scale=scale)
    return output.transpose(1, 2).reshape(B, N, H * D)


def sparse_attention(q, k, v, plan: LayerPlan, scale: float, output_dtype: torch.dtype) -> torch.Tensor:
    """ASAP-3R attention of q, k, v [1, H, N, D] as [1, N, H D]."""
    B, H, N, D = q.shape
    if B != 1:
        raise ValueError(f"ASAP-3R runs one scene at a time, got a batch of {B}")
    layout = plan.layout
    coverage_keys_per_view = plan.num_coverage_keys // layout.count_views(N)
    coverage_patches_per_view = max(1, min(layout.patches_per_view, coverage_keys_per_view))
    coverage = build_coverage_set(plan.layer, N, coverage_patches_per_view, layout, plan.is_first_view_exact,
                                  q.device)
    num_selected_keys = min(plan.num_selected_keys, N - coverage.token_ids.numel())
    if num_selected_keys <= 0:
        return attend_coverage_only(q, k, v, coverage.token_ids, scale)

    q, k, v = (tensor.reshape(H, N, D).contiguous() for tensor in (q, k, v))
    # All heads share one clustering of the queries concatenated over heads.
    cluster_ids = cluster_queries(q.permute(1, 0, 2).reshape(B, N, H * D), plan.layer)
    selected_keys = select_top_keys(q, k, cluster_ids, coverage.token_ids, num_selected_keys)
    block_cluster_ids, query_ids = group_by_cluster(cluster_ids[0])
    selected_output, selected_log_sum_exp = attend_selected_keys(q, k, v, selected_keys, block_cluster_ids, query_ids,
                                                                 scale)
    ordered_ids = coverage.exact_first_token_ids
    output = attend_coverage_keys(q, selected_output, selected_log_sum_exp, k.index_select(1, ordered_ids),
                                  v.index_select(1, ordered_ids), coverage.num_exact_keys, num_selected_keys,
                                  compute_beta(N, num_selected_keys, coverage), scale, output_dtype)
    return output.view(1, N, H * D)


class Planner:
    """Plans every global layer for the running input. A hook on the patch embedding records its layout."""

    def __init__(self, patch_embed: torch.nn.Module, patch_size: int, num_special_tokens: int, budget: float,
                 split_budget: Callable[[int, int, int], tuple], is_first_view_exact: bool):
        self.patch_size, self.num_special_tokens = patch_size, num_special_tokens
        self.percent = convert_to_percent(budget)
        self.split_budget = split_budget
        self.is_first_view_exact = is_first_view_exact
        self.layout = None
        patch_embed.register_forward_pre_hook(self.record_layout)

    def record_layout(self, _module, hook_inputs):
        """Forward pre-hook: the layout of the images about to be embedded."""
        images = hook_inputs[0]
        rows, columns = images.shape[-2] // self.patch_size, images.shape[-1] // self.patch_size
        self.layout = Layout(self.num_special_tokens + rows * columns, self.num_special_tokens, rows, columns)

    def plan(self, layer: int, num_tokens: int) -> LayerPlan:
        """Key counts and layout of global layer `layer` for an input of num_tokens tokens."""
        num_coverage_keys, num_selected_keys = self.split_budget(layer, num_tokens, self.percent)
        return LayerPlan(layer, num_coverage_keys, num_selected_keys, self.layout, self.is_first_view_exact)
