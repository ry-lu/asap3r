"""Triton kernels for the two attention calls of ASAP-3R: each cluster's selected keys, then the coverage keys."""
import math

import torch
import triton
import triton.language as tl

LOG2_E = tl.constexpr(1.4426950408889634)  # the kernels keep logits in base 2 to use exp2
LN_2 = tl.constexpr(0.6931471805599453)  # the selected call returns its log-sum-exp in natural log
LAZY_RESCALE_GROWTH = tl.constexpr(8.0)  # lazy steps skip rescales below this log2 growth, safe in float32 range
SAMPLE_SIZE_FLOOR = tl.constexpr(1e-30)  # keeps the effective sample size at zero, not NaN, when no key is below tau
BLOCK_EXACT = tl.constexpr(0)  # a block of coverage keys with their own weight
BLOCK_WEIGHTED = tl.constexpr(1)  # a block of weighted coverage keys
BLOCK_MASKED = tl.constexpr(2)  # a masked block that may hold both kinds
BLOCK_M = 128  # queries per program, also the unit each query cluster is padded to
BLOCK_N = 128  # keys per softmax step, a tile size the tensor cores handle at full speed
LAUNCH_SETTINGS = dict(BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=3)  # fast on H100 and H200
FULL_SAMPLE_SIZE = 512.0  # below this effective sample size the tail estimate is noisy, so beta is shrunk towards one
SAMPLE_STRIDE = 8  # the effective sample size is estimated on a strided subset of the weighted keys, to keep it cheap


@triton.jit
def _rescale(row_max, row_sum, value_sum, new_max):
    """Move the running softmax sums from row_max to new_max."""
    rescale_factor = tl.exp2(row_max - new_max)
    return new_max, row_sum * rescale_factor, value_sum * rescale_factor[:, None]


@triton.jit
def _raise_row_max(row_max, row_sum, value_sum, block_max, IS_LAZY: tl.constexpr):
    """Raise the row max to the block max, always or only when it grows by more than LAZY_RESCALE_GROWTH."""
    new_max = tl.maximum(row_max, block_max)
    if IS_LAZY:
        if tl.max(new_max - row_max, 0) > LAZY_RESCALE_GROWTH:
            row_max, row_sum, value_sum = _rescale(row_max, row_sum, value_sum, new_max)
    else:
        row_max, row_sum, value_sum = _rescale(row_max, row_sum, value_sum, new_max)
    return row_max, row_sum, value_sum


@triton.jit
def _accumulate(weights, v, row_sum, value_sum):
    """Add the block weights and their weighted values to the running sums."""
    return row_sum + tl.sum(weights, 1), tl.dot(weights.to(v.dtype), v, value_sum)


@triton.jit
def _attend_logit_block(logits, v, row_max, row_sum, value_sum, IS_LAZY: tl.constexpr):
    """Softmax step over a block of base 2 logits, with masked keys at -inf."""
    row_max, row_sum, value_sum = _raise_row_max(row_max, row_sum, value_sum, tl.max(logits, 1), IS_LAZY)
    row_sum, value_sum = _accumulate(tl.exp2(logits - row_max[:, None]), v, row_sum, value_sum)
    return row_max, row_sum, value_sum


@triton.jit
def _attend_score_block(scores, scale_log2, v, row_max, row_sum, value_sum, IS_LAZY: tl.constexpr):
    """Softmax step over a full block of raw scores q k^T."""
    row_max, row_sum, value_sum = _raise_row_max(row_max, row_sum, value_sum, tl.max(scores, 1) * scale_log2, IS_LAZY)
    row_sum, value_sum = _accumulate(tl.exp2(scores * scale_log2 - row_max[:, None]), v, row_sum, value_sum)
    return row_max, row_sum, value_sum


@triton.jit
def _attend_weighted_block(scores, scale_log2, v, row_max, row_sum, value_sum, tau, log2_beta):
    """Softmax step over a full block of weighted coverage keys: keys at or below tau get log2_beta added."""
    block_max = tl.max(scores, 1) * scale_log2 + log2_beta
    row_max, row_sum, value_sum = _raise_row_max(row_max, row_sum, value_sum, block_max, True)
    logits = scores * scale_log2 - row_max[:, None]
    logits = tl.where(logits <= (tau - row_max)[:, None], logits + log2_beta[:, None], logits)
    row_sum, value_sum = _accumulate(tl.exp2(logits), v, row_sum, value_sum)
    return row_max, row_sum, value_sum


@triton.jit
def _attend_selected_kernel(Q, K, V, OUTPUT, LOG_SUM_EXP, SELECTED_KEYS, BLOCK_CLUSTER_IDS, QUERY_IDS, N, G, num_slots,
                            num_selected_keys, scale_log2, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                            D: tl.constexpr):
    """One program attends BLOCK_M queries of one cluster in one head over the cluster's selected keys."""
    head = tl.program_id(1).to(tl.int64)
    slots = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dimensions = tl.arange(0, D)
    is_valid = slots < num_slots
    query_ids = tl.load(QUERY_IDS + slots, mask=is_valid, other=0).to(tl.int64)
    head_offset = head * N * D
    q = tl.load(Q + head_offset + query_ids[:, None] * D + dimensions[None, :], mask=is_valid[:, None], other=0.0)
    cluster = tl.load(BLOCK_CLUSTER_IDS + tl.program_id(0)).to(tl.int64)
    selected_offset = (head * G + cluster) * num_selected_keys
    row_max = tl.full([BLOCK_M], float("-inf"), tl.float32)
    row_sum = tl.zeros([BLOCK_M], tl.float32)
    value_sum = tl.zeros([BLOCK_M, D], tl.float32)
    full_blocks_end = (num_selected_keys // BLOCK_N) * BLOCK_N
    for start in range(0, full_blocks_end, BLOCK_N):
        key_ids = tl.load(SELECTED_KEYS + selected_offset + start + tl.arange(0, BLOCK_N)).to(tl.int64)
        k = tl.load(K + head_offset + key_ids[:, None] * D + dimensions[None, :])
        scores = tl.dot(q, tl.trans(k))
        v = tl.load(V + head_offset + key_ids[:, None] * D + dimensions[None, :])
        row_max, row_sum, value_sum = _attend_score_block(scores, scale_log2, v, row_max, row_sum, value_sum, False)
    if full_blocks_end < num_selected_keys:
        offsets = full_blocks_end + tl.arange(0, BLOCK_N)
        is_key = offsets < num_selected_keys
        key_ids = tl.load(SELECTED_KEYS + selected_offset + offsets, mask=is_key, other=0).to(tl.int64)
        k = tl.load(K + head_offset + key_ids[:, None] * D + dimensions[None, :], mask=is_key[:, None], other=0.0)
        logits = tl.where(is_key[None, :], tl.dot(q, tl.trans(k)) * scale_log2, float("-inf"))
        v = tl.load(V + head_offset + key_ids[:, None] * D + dimensions[None, :], mask=is_key[:, None], other=0.0)
        row_max, row_sum, value_sum = _attend_logit_block(logits, v, row_max, row_sum, value_sum, False)
    output = (value_sum / row_sum[:, None]).to(OUTPUT.dtype.element_ty)
    tl.store(OUTPUT + head_offset + query_ids[:, None] * D + dimensions[None, :], output, mask=is_valid[:, None])
    tl.store(LOG_SUM_EXP + head * N + query_ids, (row_max + tl.log2(row_sum)) * LN_2, mask=is_valid)


def attend_selected_keys(q, k, v, selected_keys, block_cluster_ids, query_ids, scale):
    """Attention of every query over its cluster's selected keys, with its log-sum-exp."""
    H, N, D = q.shape
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and selected_keys.is_contiguous()
    num_slots = query_ids.numel()
    # Every query is in query_ids, so the kernel writes every row of both outputs.
    output = torch.empty_like(q)
    log_sum_exp = torch.empty(H, N, device=q.device, dtype=torch.float32)
    _attend_selected_kernel[(num_slots // BLOCK_M, H)](
        q, k, v, output, log_sum_exp, selected_keys, block_cluster_ids, query_ids, N, selected_keys.shape[1],
        num_slots, selected_keys.shape[2], float(scale) * LOG2_E.value, D=D, **LAUNCH_SETTINGS)
    return output, log_sum_exp


@triton.jit
def _accumulate_sample_size(q, K, key_offset, num_exact_keys, sample_stride, sample_ids, num_samples, dimensions,
                            scale_log2, tau, row_max, weight_sum, squared_weight_sum, IS_MASKED: tl.constexpr,
                            D: tl.constexpr):
    """Add every sample_stride-th weighted coverage key at or below tau to the sums of weights and squared weights."""
    key_ids = (num_exact_keys + sample_ids * sample_stride).to(tl.int64)
    if IS_MASKED:
        is_key = sample_ids < num_samples
        k = tl.load(K + key_offset + key_ids[:, None] * D + dimensions[None, :], mask=is_key[:, None], other=0.0)
        logits = tl.dot(q, tl.trans(k)) * scale_log2
        logits = tl.where(is_key[None, :] & (logits <= tau[:, None]), logits, float("-inf"))
    else:
        k = tl.load(K + key_offset + key_ids[:, None] * D + dimensions[None, :])
        logits = tl.dot(q, tl.trans(k)) * scale_log2
        logits = tl.where(logits <= tau[:, None], logits, float("-inf"))
    new_max = tl.maximum(row_max, tl.max(logits, 1))
    is_empty = new_max == float("-inf")
    safe_max = tl.where(is_empty, 0.0, new_max)
    rescale_factor = tl.where(is_empty, 1.0, tl.exp2(row_max - safe_max))
    weights = tl.exp2(logits - safe_max[:, None])
    return (new_max, weight_sum * rescale_factor + tl.sum(weights, 1),
            squared_weight_sum * rescale_factor * rescale_factor + tl.sum(weights * weights, 1))


@triton.jit
def _compute_log2_beta(q, K, key_offset, num_exact_keys, num_weighted_keys, sample_stride, dimensions, scale_log2, tau,
                       beta_minus_one, inverse_full_sample_size, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       D: tl.constexpr):
    """Per query log2 of beta, shrunk while the effective sample size of the weighted keys at or below tau is small."""
    num_samples = (num_weighted_keys + sample_stride - 1) // sample_stride
    full_blocks_end = (num_samples // BLOCK_N) * BLOCK_N
    row_max = tl.full([BLOCK_M], float("-inf"), tl.float32)
    weight_sum = tl.zeros([BLOCK_M], tl.float32)
    squared_weight_sum = tl.zeros([BLOCK_M], tl.float32)
    for start in range(0, full_blocks_end, BLOCK_N):
        row_max, weight_sum, squared_weight_sum = _accumulate_sample_size(
            q, K, key_offset, num_exact_keys, sample_stride, start + tl.arange(0, BLOCK_N), num_samples, dimensions,
            scale_log2, tau, row_max, weight_sum, squared_weight_sum, False, D)
    if full_blocks_end < num_samples:
        row_max, weight_sum, squared_weight_sum = _accumulate_sample_size(
            q, K, key_offset, num_exact_keys, sample_stride, full_blocks_end + tl.arange(0, BLOCK_N), num_samples,
            dimensions, scale_log2, tau, row_max, weight_sum, squared_weight_sum, True, D)
    # Kish effective sample size, zero when no key is at or below tau.
    sample_size = weight_sum * weight_sum / tl.maximum(squared_weight_sum, SAMPLE_SIZE_FLOOR)
    return tl.log2(1.0 + beta_minus_one * tl.minimum(sample_size * sample_stride * inverse_full_sample_size, 1.0))


@triton.jit
def _attend_coverage_block(q, K, V, key_offset, start, num_coverage_keys, num_exact_keys, dimensions, scale_log2, tau,
                           log2_beta, row_max, row_sum, value_sum, BLOCK_N: tl.constexpr, D: tl.constexpr,
                           KIND: tl.constexpr):
    """Softmax step over one block of coverage keys of the given kind."""
    offsets = start + tl.arange(0, BLOCK_N)
    k_pointers = K + key_offset + offsets[:, None].to(tl.int64) * D + dimensions[None, :]
    v_pointers = V + key_offset + offsets[:, None].to(tl.int64) * D + dimensions[None, :]
    if KIND == BLOCK_MASKED:
        is_key = offsets < num_coverage_keys
        k = tl.load(k_pointers, mask=is_key[:, None], other=0.0)
    else:
        k = tl.load(k_pointers)
    scores = tl.dot(q, tl.trans(k))
    if KIND == BLOCK_EXACT:
        v = tl.load(v_pointers)
        row_max, row_sum, value_sum = _attend_score_block(scores, scale_log2, v, row_max, row_sum, value_sum, True)
    elif KIND == BLOCK_WEIGHTED:
        v = tl.load(v_pointers)
        row_max, row_sum, value_sum = _attend_weighted_block(scores, scale_log2, v, row_max, row_sum, value_sum, tau,
                                                             log2_beta)
    else:
        logits = scores * scale_log2
        is_weighted = (offsets[None, :] >= num_exact_keys) & (logits <= tau[:, None])
        logits = tl.where(is_weighted, logits + log2_beta[:, None], logits)
        logits = tl.where(is_key[None, :], logits, float("-inf"))
        v = tl.load(v_pointers, mask=is_key[:, None], other=0.0)
        row_max, row_sum, value_sum = _attend_logit_block(logits, v, row_max, row_sum, value_sum, True)
    return row_max, row_sum, value_sum


@triton.jit
def _attend_coverage_kernel(Q, SELECTED_OUTPUT, SELECTED_LOG_SUM_EXP, K, V, OUTPUT, N, H, num_coverage_keys,
                            num_exact_keys, num_weighted_keys, sample_stride, beta_minus_one, inverse_full_sample_size,
                            scale_log2, log_num_selected_keys, exact_end, mixed_start, weighted_start, weighted_end,
                            tail_start, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    """Continue the softmax of the selected call over the coverage keys, which merges the two calls exactly."""
    head = tl.program_id(1).to(tl.int64)
    query_ids = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dimensions = tl.arange(0, D)
    is_valid = query_ids < N
    query_ids = query_ids.to(tl.int64)
    query_offsets = head * N * D + query_ids[:, None] * D + dimensions[None, :]
    q = tl.load(Q + query_offsets, mask=is_valid[:, None], other=0.0)
    log_sum_exp = tl.load(SELECTED_LOG_SUM_EXP + head * N + query_ids, mask=is_valid, other=0.0)
    selected_output = tl.load(SELECTED_OUTPUT + query_offsets, mask=is_valid[:, None], other=0.0)
    # tau: log2 of the mean selected weight. Coverage keys above it are missed top keys and keep their own weight.
    tau = (log_sum_exp - log_num_selected_keys) * LOG2_E
    row_max = log_sum_exp * LOG2_E
    row_sum = tl.full([BLOCK_M], 1.0, tl.float32)
    value_sum = selected_output.to(tl.float32)
    key_offset = head * num_coverage_keys * D
    log2_beta = _compute_log2_beta(q, K, key_offset, num_exact_keys, num_weighted_keys, sample_stride, dimensions,
                                   scale_log2, tau, beta_minus_one, inverse_full_sample_size, BLOCK_M, BLOCK_N, D)
    for start in range(0, exact_end, BLOCK_N):
        row_max, row_sum, value_sum = _attend_coverage_block(
            q, K, V, key_offset, start, num_coverage_keys, num_exact_keys, dimensions, scale_log2, tau, log2_beta,
            row_max, row_sum, value_sum, BLOCK_N, D, BLOCK_EXACT)
    if mixed_start >= 0:
        row_max, row_sum, value_sum = _attend_coverage_block(
            q, K, V, key_offset, mixed_start, num_coverage_keys, num_exact_keys, dimensions, scale_log2, tau, log2_beta,
            row_max, row_sum, value_sum, BLOCK_N, D, BLOCK_MASKED)
    for start in range(weighted_start, weighted_end, BLOCK_N):
        row_max, row_sum, value_sum = _attend_coverage_block(
            q, K, V, key_offset, start, num_coverage_keys, num_exact_keys, dimensions, scale_log2, tau, log2_beta,
            row_max, row_sum, value_sum, BLOCK_N, D, BLOCK_WEIGHTED)
    if tail_start >= 0:
        row_max, row_sum, value_sum = _attend_coverage_block(
            q, K, V, key_offset, tail_start, num_coverage_keys, num_exact_keys, dimensions, scale_log2, tau, log2_beta,
            row_max, row_sum, value_sum, BLOCK_N, D, BLOCK_MASKED)
    output = (value_sum / row_sum[:, None]).to(OUTPUT.dtype.element_ty)
    tl.store(OUTPUT + query_ids[:, None] * H * D + head * D + dimensions[None, :], output,
             mask=is_valid[:, None])


def compute_block_bounds(num_exact_keys, num_coverage_keys):
    """End of full exact blocks, start of mixed block, range of full weighted blocks, start of tail block (-1: none)."""
    exact_end = (num_exact_keys // BLOCK_N) * BLOCK_N
    has_mixed_block = num_exact_keys % BLOCK_N != 0
    mixed_start = exact_end if has_mixed_block else -1
    weighted_start = exact_end + (BLOCK_N if has_mixed_block else 0)
    weighted_end = max(weighted_start, (num_coverage_keys // BLOCK_N) * BLOCK_N)
    tail_start = weighted_end if weighted_end < num_coverage_keys else -1
    return exact_end, mixed_start, weighted_start, weighted_end, tail_start


def attend_coverage_keys(q, selected_output, selected_log_sum_exp, k, v, num_exact_keys, num_selected_keys, beta, scale,
                         output_dtype, full_sample_size=FULL_SAMPLE_SIZE, sample_stride=SAMPLE_STRIDE):
    """Merge the coverage keys k, v (exact ones first, then weighted) into the selected call, as [N, H, D]."""
    # full_sample_size and sample_stride are parameters only so that tests can override them.
    H, N, D = q.shape
    assert q.is_contiguous() and selected_output.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    num_coverage_keys = k.shape[1]
    output = torch.empty(N, H, D, device=q.device, dtype=output_dtype)
    _attend_coverage_kernel[(triton.cdiv(N, BLOCK_M), H)](
        q, selected_output, selected_log_sum_exp, k, v, output, N, H, num_coverage_keys, num_exact_keys,
        num_coverage_keys - num_exact_keys, sample_stride, float(beta - 1.0), float(1.0 / full_sample_size),
        float(scale) * LOG2_E.value, float(math.log(num_selected_keys)),
        *compute_block_bounds(num_exact_keys, num_coverage_keys), D=D, **LAUNCH_SETTINGS)
    return output
