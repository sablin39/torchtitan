# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)


def _reference_dispatch_and_combine(
    x_TD: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    expert_weights_EDD: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP64 loop-over-tokens reference for dispatch -> per-expert linear -> combine."""
    x_f64 = x_TD.detach().to(torch.float64).requires_grad_(True)
    scores_f64 = (
        topk_scores_TK.detach()
        .to(torch.float64)
        .requires_grad_(topk_scores_TK.requires_grad)
    )
    weights_f64 = expert_weights_EDD.detach().to(torch.float64).requires_grad_(True)

    num_tokens, top_k = topk_expert_ids_TK.shape
    if num_tokens == 0:
        return (
            x_f64.new_zeros((0, x_f64.shape[1])),
            torch.zeros_like(x_f64),
            torch.zeros_like(weights_f64),
            torch.zeros_like(scores_f64),
        )
    out_rows = []
    for t in range(num_tokens):
        acc_D = torch.zeros(x_f64.shape[1], device=x_f64.device, dtype=torch.float64)
        for k in range(top_k):
            expert_id = int(topk_expert_ids_TK[t, k].item())
            expert_out_D = x_f64[t] @ weights_f64[expert_id].t()
            acc_D = acc_D + expert_out_D * scores_f64[t, k]
        out_rows.append(acc_D)
    out_f64 = torch.stack(out_rows, dim=0)
    scale_f64 = torch.linspace(
        -1.0, 1.0, out_f64.numel(), device=x_f64.device, dtype=torch.float64
    ).view_as(out_f64)
    loss_f64 = (out_f64 * scale_f64).sum()
    loss_f64.backward()
    grad_scores = (
        scores_f64.grad if scores_f64.grad is not None else torch.zeros_like(scores_f64)
    )
    assert x_f64.grad is not None and weights_f64.grad is not None
    return out_f64, x_f64.grad, weights_f64.grad, grad_scores


class TestArgsortExpertIds(unittest.TestCase):
    def test_narrow_key_argsort_matches_int64_argsort(self):
        # Each side of the uint8 and int16 thresholds, with the largest id present:
        # an off-by-one in a threshold would wrap that id and change the order.
        torch.manual_seed(0)
        for num_experts in (256, 257, 2**15, 2**15 + 1):
            dispatcher = LocalTokenDispatcher.Config(
                num_experts=num_experts, top_k=1
            ).build()
            ids_TK = torch.randint(0, num_experts, (4096, 1))
            ids_TK[0] = num_experts - 1
            _, token_indices_experts_sorted_N, _ = dispatcher._local_reorder(
                torch.randn(4096, 2), ids_TK
            )
            self.assertTrue(
                torch.equal(
                    token_indices_experts_sorted_N,
                    torch.argsort(ids_TK.view(-1), stable=True) // dispatcher.top_k,
                )
            )


class TestBijectionDispatchAndCombine(unittest.TestCase):
    def _check_dispatcher(
        self,
        *,
        device: str,
        dtype: torch.dtype,
        num_tokens: int,
        top_k: int,
        scores_requires_grad: bool,
        dispatcher_cls: type[LocalTokenDispatcher],
    ) -> None:
        torch.manual_seed(42 + top_k + num_tokens)
        num_experts = 8
        dim = 32
        dispatcher = dispatcher_cls.Config(num_experts=num_experts, top_k=top_k).build()

        x_TD = torch.randn(
            num_tokens, dim, device=device, dtype=dtype, requires_grad=True
        )
        raw_scores_TK = torch.softmax(
            torch.randn(num_tokens, top_k, device=device, dtype=torch.float32),
            dim=-1,
        ).to(dtype)
        topk_scores_TK = raw_scores_TK.detach().requires_grad_(scores_requires_grad)
        if num_tokens > 0:
            topk_expert_ids_TK = torch.stack(
                [
                    torch.randperm(num_experts, device=device)[:top_k]
                    for _ in range(num_tokens)
                ]
            )
        else:
            topk_expert_ids_TK = torch.empty(
                (0, top_k), device=device, dtype=torch.int64
            )
        routing_map_TE = torch.zeros(
            num_tokens, num_experts, device=device, dtype=torch.bool
        ).scatter_(1, topk_expert_ids_TK, True)
        expert_weights_EDD = torch.randn(
            num_experts, dim, dim, device=device, dtype=dtype, requires_grad=True
        )

        routed_input_RD, counts_E, metadata = dispatcher.dispatch(
            x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
        )
        offsets_E = counts_E.cumsum(dim=0)
        routed_chunks = []
        start = 0
        for e in range(num_experts):
            end = int(offsets_E[e].item())
            routed_chunks.append(routed_input_RD[start:end] @ expert_weights_EDD[e].t())
            start = end
        routed_output_RD = torch.cat(routed_chunks, dim=0)
        out_TD = dispatcher.combine(routed_output_RD, metadata, x_TD)

        scale_TD = torch.linspace(
            -1.0, 1.0, out_TD.numel(), device=device, dtype=torch.float32
        ).view_as(out_TD)
        loss = (out_TD.to(torch.float32) * scale_TD).sum()
        loss.backward()

        ref_out, ref_gx, ref_gw, ref_gs = _reference_dispatch_and_combine(
            x_TD, topk_scores_TK, topk_expert_ids_TK, expert_weights_EDD
        )
        max_rel_l2 = 1e-2 if dtype == torch.bfloat16 else 5e-6

        def assert_rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> None:
            self.assertEqual(actual.shape, expected.shape)
            if expected.numel() == 0:
                return
            err = torch.linalg.vector_norm(actual.to(torch.float64) - expected).item()
            denom = torch.linalg.vector_norm(expected).item()
            self.assertLessEqual(err, max_rel_l2 * max(denom, 1e-12))

        assert_rel_l2(out_TD, ref_out)
        assert x_TD.grad is not None and expert_weights_EDD.grad is not None
        assert_rel_l2(x_TD.grad, ref_gx)
        assert_rel_l2(expert_weights_EDD.grad, ref_gw)
        if scores_requires_grad:
            assert topk_scores_TK.grad is not None
            assert_rel_l2(topk_scores_TK.grad, ref_gs)
        else:
            self.assertIsNone(topk_scores_TK.grad)

    def test_cpu_forward_and_backward_match_fp64_reference(self):
        for dispatcher_cls in (LocalTokenDispatcher, AllToAllTokenDispatcher):
            for dtype in (torch.float32, torch.bfloat16):
                for num_tokens, top_k, scores_grad in (
                    (0, 4, True),
                    (17, 1, True),
                    (23, 4, True),
                    (19, 8, False),
                ):
                    with self.subTest(
                        cls=dispatcher_cls.__name__,
                        dtype=dtype,
                        T=num_tokens,
                        K=top_k,
                        scores_grad=scores_grad,
                    ):
                        self._check_dispatcher(
                            device="cpu",
                            dtype=dtype,
                            num_tokens=num_tokens,
                            top_k=top_k,
                            scores_requires_grad=scores_grad,
                            dispatcher_cls=dispatcher_cls,
                        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_compiled_forward_and_backward_match_fp64_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            for num_tokens, top_k, scores_grad in (
                (0, 4, True),
                (64, 1, True),
                (128, 4, True),
                (96, 8, False),
            ):
                with self.subTest(
                    dtype=dtype, T=num_tokens, K=top_k, scores_grad=scores_grad
                ):
                    self._check_dispatcher(
                        device="cuda",
                        dtype=dtype,
                        num_tokens=num_tokens,
                        top_k=top_k,
                        scores_requires_grad=scores_grad,
                        dispatcher_cls=LocalTokenDispatcher,
                    )


if __name__ == "__main__":
    unittest.main()
