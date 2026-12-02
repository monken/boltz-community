"""Optional FP32 highpairformer token denoiser on Apple Silicon."""

import os

import torch


def prepare(module, atom_mask, kwargs):
    """Keep weights and target bias alive for exactly one sampling invocation."""
    if (
        os.getenv("BOLTZ_HIGHPAIRFORMER_DIFFUSION") != "1"
        or atom_mask.device.type != "mps"
        or module.training
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return None

    from boltz.model.modules.diffusionv2 import DiffusionModule

    if type(module.score_model) is not DiffusionModule:
        return None
    import mlx.core as mx

    from boltz.model.layers.mlx_token_transformer import Boltz2TokenTransformer

    transformer = module.score_model.token_transformer
    first = transformer.layers[0]
    eps, heads = first.adaln.a_norm.eps, first.pair_bias_attn.num_heads
    for layer in transformer.layers:
        norms = (layer.adaln, layer.transition.adaln)
        if (
            not isinstance(layer.post_lnorm, torch.nn.Identity)
            or layer.pair_bias_attn.num_heads != heads
            or layer.pair_bias_attn.inf != first.pair_bias_attn.inf
            or any(norm.a_norm.eps != eps or norm.s_norm.eps != eps for norm in norms)
        ):
            return None

    def share(tensor):
        return mx.from_dlpack(tensor.detach(), copy=False)

    torch.mps.synchronize()
    with mx.stream(mx.gpu):
        layers = [
            {k: share(w) for k, w in layer.state_dict().items()}
            for layer in transformer.layers
        ]
        stack = Boltz2TokenTransformer(layers, heads=heads, eps=eps)
        bias = stack.prepare_bias(
            share(kwargs["diffusion_conditioning"]["token_trans_bias"]),
            share(kwargs["feats"]["token_pad_mask"]),
            inf=first.pair_bias_attn.inf,
        )
        mx.eval(bias)

    def forward(a, s):
        torch.mps.synchronize()
        with mx.stream(mx.gpu):
            out = stack(share(a), share(s), bias)
            mx.eval(out)
            return torch.from_dlpack(out)

    return forward
