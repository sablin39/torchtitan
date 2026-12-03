# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10
    or importlib.util.find_spec("torchao") is None,
    reason="requires Blackwell and TorchAO MXFP8 grouped training",
)
def test_empty_expert_gets_zero_mxfp8_weight_gradient():
    from torchtitan.experiments.kda_moe.local_moe import OrderedLocalTokenDispatcher
    from torchtitan.experiments.kda_moe.mxfp8_mlp import MXFP8SiTURoutedExperts
    from torchtitan.models.common.activation import SiTUGLU
    from torchtitan.models.common.linear import GroupedLinear

    num_experts, dim, width, tokens = 3, 128, 256, 131
    model = (
        MXFP8SiTURoutedExperts.Config(
            w13=GroupedLinear.Config(
                group_size=num_experts,
                in_features=dim,
                out_features=width,
                num_linears=2,
            ),
            w2=GroupedLinear.Config(
                group_size=num_experts, in_features=width, out_features=dim
            ),
            activation_fn=SiTUGLU.Config(beta=4.0, linear_beta=25.0),
            token_dispatcher=OrderedLocalTokenDispatcher.Config(
                num_experts=num_experts, top_k=1, pad_multiple=128
            ),
        )
        .build()
        .to(device="cuda", dtype=torch.bfloat16)
    )
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.1)
    x_TD = torch.randn(
        tokens, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    scores_TK = torch.ones(tokens, 1, device="cuda")
    row_T = torch.arange(tokens, device="cuda")
    for ids_TK in ((row_T % 2 * 2)[:, None], torch.ones_like(row_T[:, None])):
        routing_TE = torch.nn.functional.one_hot(ids_TK[:, 0], num_experts).bool()
        y_TD = model(x_TD, scores_TK, ids_TK, routing_TE)
        dx_TD, dw13, dw2 = torch.autograd.grad(
            y_TD, (x_TD, model.w13.weight, model.w2.weight), torch.ones_like(y_TD)
        )
        assert torch.isfinite(y_TD).all() and torch.isfinite(dx_TD).all()
        active_E = routing_TE.any(0)
        for dw in (dw13, dw2):
            assert torch.isfinite(dw).all()
            assert torch.all(dw[~active_E] == 0)
            assert (dw[active_E].flatten(1) != 0).any(1).all()
