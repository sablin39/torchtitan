# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtitan.experiments.kda_moe.local_moe import OrderedLocalTokenDispatcher


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Ordered dispatch uses Triton"
)
def test_padded_dispatch_and_gradients_follow_expert_order():
    _check_padded_dispatch(torch.device("cuda"))


def _check_padded_dispatch(device):
    experts, top_k, width, alignment = 8, 4, 19, 128
    dispatcher = OrderedLocalTokenDispatcher.Config(
        num_experts=experts, top_k=top_k, pad_multiple=alignment
    ).build()
    for assignments in (
        [],
        [(7, 0, 1, 4)] * 128 + [(5, 7, 1, 0)],
        [tuple((i + slot) % experts for slot in (3, 1, 2, 0)) for i in range(129)],
    ):
        tokens = len(assignments)
        ids = torch.tensor(assignments, dtype=torch.long, device=device).reshape(
            tokens, top_k
        )
        routing = torch.zeros(tokens, experts, device=device, dtype=torch.bool)
        routing.scatter_(1, ids, True)
        features = torch.arange(width * tokens, device=device).reshape(width, tokens).T
        slots = torch.arange(tokens * top_k, device=device).reshape(tokens, top_k)
        x = (features % 11 - 5).bfloat16().requires_grad_()
        scores = ((slots % 7 + 1).float() / 8).requires_grad_()

        routed, counts, metadata = dispatcher.dispatch(x, scores, ids, routing)
        expected_counts, rows = [], []
        for expert in range(experts):
            positions = [
                (token, slot, expert)
                for token, selected in enumerate(assignments)
                for slot, destination in enumerate(selected)
                if destination == expert
            ]
            size = len(positions)
            padded_size = size + (-size % alignment)
            expected_counts.append(padded_size)
            rows.extend(positions)
            rows.extend([(-1, -1, expert)] * (padded_size - size))
        assert counts.tolist() == expected_counts
        rows.extend([(-1, -1, -1)] * (routed.shape[0] - len(rows)))
        token, slot, expert = (
            torch.tensor(rows, dtype=torch.long, device=device).reshape(-1, 3).T
        )
        padding = token < 0
        assert torch.equal(metadata.token_indices_experts_sorted_N, token)
        assert torch.equal(routed[~padding], x[token[~padding]])
        assert torch.count_nonzero(routed[padding]) == 0
        padded_scores = metadata.topk_scores_experts_sorted_N
        assert torch.equal(
            padded_scores[~padding], scores[token[~padding], slot[~padding]]
        )
        assert torch.count_nonzero(padded_scores[padding]) == 0

        # Undefined grouped GEMM output in unused capacity must never reach a token.
        expert_output = (routed * (1 + expert[:, None])).masked_fill(
            padding[:, None], float("nan")
        )
        actual = dispatcher.combine(expert_output, metadata, x)
        upstream = (features % 5 - 2).bfloat16()
        if tokens:
            assert not upstream.is_contiguous()
        dx, ds, dr, dp = torch.autograd.grad(
            actual, (x, scores, expert_output, padded_scores), upstream
        )
        assert torch.count_nonzero(dr[padding]) == torch.count_nonzero(dp[padding]) == 0

        ref_x = x.detach()
        ref_scores = scores.detach().requires_grad_()
        expected = torch.zeros_like(ref_x)
        ref_dx = torch.zeros_like(ref_x)
        # Apply each expert directly to each token. Cast each contribution before
        # the ordered BF16 sum, matching the dispatcher's public arithmetic.
        for expert_id in range(experts):
            weight = torch.where(ids == expert_id, ref_scores, 0.0).sum(dim=1)
            value = ref_x * (1 + expert_id)
            expected = expected + (value.float() * weight[:, None]).bfloat16()
            dvalue = (upstream.float() * weight.detach()[:, None]).bfloat16()
            ref_dx += dvalue * (1 + expert_id)
        (ref_ds,) = torch.autograd.grad(expected, ref_scores, upstream)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
        torch.testing.assert_close(ds, ref_ds, rtol=0, atol=0)
