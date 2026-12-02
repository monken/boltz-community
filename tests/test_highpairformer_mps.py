"""MPS inference parity against Boltz's own PyTorch layers."""

import math

import pytest
import torch

pytestmark = pytest.mark.mps


@pytest.fixture
def metal():
    if not torch.backends.mps.is_available():
        pytest.skip("requires PyTorch MPS")
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("highpairformer.mlx")
    if not mx.metal.is_available():
        pytest.skip("requires MLX Metal")
    return mx


@pytest.mark.parametrize(("batch", "copies"), [(1, 1), (1, 2), (2, 2)])
def test_token_stack_matches_boltz(metal, monkeypatch, batch, copies):
    from boltz.model.layers import mlx_diffusion
    from boltz.model.modules.diffusionv2 import AtomDiffusion

    torch.manual_seed(916)
    depth, width, heads, n = 5, 32, 2, 13
    sampler = (
        AtomDiffusion(
            score_model_args={
                "atom_s": 16,
                "token_s": width // 2,
                "atom_encoder_depth": 1,
                "atom_decoder_depth": 1,
                "token_transformer_depth": depth,
                "token_transformer_heads": heads,
            },
        )
        .to("mps")
        .eval()
    )
    transformer = sampler.score_model.token_transformer
    with torch.inference_mode():
        for name, param in transformer.named_parameters():
            if param.ndim == 2:
                param.normal_(std=1 / math.sqrt(param.shape[-1]))
            elif name.endswith("weight"):
                param.uniform_(0.8, 1.2)
            else:
                param.normal_(std=0.1)
        a = torch.randn(batch * copies, n, width, device="mps")
        s = torch.randn_like(a)
        bias = torch.randn(batch, n, n, depth * heads, device="mps")
        mask = (torch.rand(batch, n, device="mps") > 0.25).float()
        mask[:, 0] = 1
        kwargs = {
            "diffusion_conditioning": {"token_trans_bias": bias},
            "feats": {"token_pad_mask": mask},
        }
        monkeypatch.delenv("BOLTZ_HIGHPAIRFORMER_DIFFUSION", raising=False)
        assert mlx_diffusion.prepare(sampler, mask, kwargs) is None
        monkeypatch.setenv("BOLTZ_HIGHPAIRFORMER_DIFFUSION", "1")
        with metal.stream(metal.cpu):
            fast = mlx_diffusion.prepare(sampler, mask, kwargs)
            assert fast is not None
            for conditioning in (s, -s):
                expected = transformer(
                    a,
                    conditioning,
                    bias=bias,
                    mask=mask.repeat_interleave(copies, 0),
                    multiplicity=copies,
                )
                actual = fast(a, conditioning)
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=4e-5)


@pytest.mark.parametrize("fp16", [False, True])
def test_triangle_layers_match_boltz(metal, monkeypatch, fp16):
    from boltz.model.layers import highpairformer_mlx
    from boltz.model.layers.triangular_attention.attention import (
        TriangleAttentionEndingNode,
        TriangleAttentionStartingNode,
    )
    from boltz.model.layers.triangular_mult import (
        TriangleMultiplicationIncoming,
        TriangleMultiplicationOutgoing,
    )

    torch.manual_seed(42)
    device = torch.device("mps")
    monkeypatch.setenv("BOLTZ_HIGHPAIRFORMER_MLX", "1")
    with (
        torch.inference_mode(),
        metal.stream(metal.cpu),
        torch.autocast("mps", dtype=torch.float16, enabled=fp16),
    ):
        assert highpairformer_mlx.enable_for_prediction(device)
        x = torch.randn(1, 33, 33, 64, device=device)
        mask = (torch.rand(1, 33, 33, device=device) > 0.2).float()
        for layer in (
            TriangleAttentionStartingNode(64, 32, 2),
            TriangleAttentionEndingNode(64, 32, 2),
            TriangleMultiplicationOutgoing(64),
            TriangleMultiplicationIncoming(64),
        ):
            layer = layer.eval().to(device)
            # A zero-initialized output projection would hide kernel errors.
            projection = layer.p_out if hasattr(layer, "p_out") else layer.mha.linear_o
            projection.weight.normal_(std=0.05)
            expected = layer(x, mask, use_kernels=False)
            actual = layer(x, mask, use_kernels=True)
            tol = 2e-2 if fp16 else 2e-4
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    with torch.enable_grad():
        assert not highpairformer_mlx.is_enabled(device)
    monkeypatch.delenv("BOLTZ_HIGHPAIRFORMER_MLX")
    with torch.no_grad():
        assert not highpairformer_mlx.is_enabled(device)


@pytest.mark.parametrize("direction", ["incoming", "outgoing"])
def test_fp16_contraction_reaches_normalization_in_fp32(direction):
    from boltz.model.layers.triangular_mult import (
        TriangleMultiplicationIncoming,
        TriangleMultiplicationOutgoing,
    )

    if not torch.backends.mps.is_available():
        pytest.skip("requires PyTorch MPS")
    layer_type = (
        TriangleMultiplicationOutgoing
        if direction == "outgoing"
        else TriangleMultiplicationIncoming
    )
    layer = layer_type(64).eval().to("mps")
    contraction = []

    def record(module, args):
        contraction.append(args[0])

    with torch.inference_mode(), layer.norm_out.register_forward_pre_hook(record):
        layer.norm_in.weight.zero_()
        layer.norm_in.bias.fill_(256)
        layer.p_in.weight.fill_(1 / 64)
        layer.g_in.weight.zero_()
        x = torch.ones(1, 5, 5, 64, device="mps")
        mask = torch.ones_like(x[..., 0])
        with torch.autocast("mps", dtype=torch.float16):
            result = layer(x, mask)
        assert torch.isfinite(result).all()
        assert contraction[0].dtype == torch.float32
        torch.testing.assert_close(
            contraction[0], torch.full_like(contraction[0], 5 * 128**2)
        )
