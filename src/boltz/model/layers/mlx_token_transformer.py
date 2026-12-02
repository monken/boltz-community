"""FP32 inference for the Boltz-2 diffusion token transformer."""

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import NamedTuple

import highpairformer.mlx as hp
import mlx.core as mx


def _affine_norm(
    x: mx.array, scale: mx.array, shift: mx.array, *, eps: float
) -> mx.array:
    return mx.fast.layer_norm(x, None, None, eps) * scale + shift


# The initial highpairformer release exposes biased attention. Newer checkouts
# also provide the same adaptive normalization as a shared primitive.
adaptive_layer_norm = getattr(hp, "adaptive_layer_norm", _affine_norm)


class _BlockWeights(NamedTuple):
    qkvg: mx.array
    qkvg_bias: mx.array
    attention_out: mx.array
    transition_up: mx.array
    transition_down: mx.array


class _Group(NamedTuple):
    modulation: mx.array
    modulation_bias: mx.array
    gates: mx.array
    gates_bias: mx.array
    blocks: tuple[_BlockWeights, ...]


def _pack_group(layers: Sequence[Mapping[str, mx.array]]) -> _Group:
    modulation, modulation_bias, gates, gates_bias, blocks = [], [], [], [], []
    for weights in layers:
        if "post_lnorm.weight" in weights:
            raise ValueError(
                "expected the Boltz-2 token denoiser with identity post_lnorm"
            )
        for prefix in ("adaln", "transition.adaln"):
            gamma = weights[f"{prefix}.s_norm.weight"]
            scale_bias = weights[f"{prefix}.s_scale.bias"]
            # Both AdaLNs normalize the same timestep conditioning. Fold each
            # learned channel scale into its two projection matrices.
            modulation.extend(
                weights[f"{prefix}.{name}.weight"] * gamma
                for name in ("s_scale", "s_bias")
            )
            modulation_bias.extend((scale_bias, mx.zeros_like(scale_bias)))
        for prefix in ("output_projection.0", "transition.output_projection.0"):
            gates.append(weights[f"{prefix}.weight"])
            gates_bias.append(weights[f"{prefix}.bias"])

        q_bias = weights["pair_bias_attn.proj_q.bias"]
        zero = mx.zeros_like(q_bias)
        blocks.append(
            _BlockWeights(
                mx.concatenate(
                    [
                        weights[f"pair_bias_attn.proj_{p}.weight"]
                        for p in ("q", "k", "v", "g")
                    ]
                ),
                mx.concatenate([q_bias, zero, zero, zero]),
                weights["pair_bias_attn.proj_o.weight"],
                mx.concatenate(
                    [
                        weights["transition.swish_gate.0.weight"],
                        weights["transition.a_to_b.weight"],
                    ]
                ),
                weights["transition.b_to_a.weight"],
            )
        )
    group = _Group(
        mx.concatenate(modulation),
        mx.concatenate(modulation_bias),
        mx.concatenate(gates),
        mx.concatenate(gates_bias),
        tuple(blocks),
    )
    # Materialize once. Each group is reused on every denoising step.
    mx.eval(group)
    return group


@mx.compile
def _condition(
    s: mx.array,
    normalized_s: mx.array,
    modulation: mx.array,
    modulation_bias: mx.array,
    gates: mx.array,
    gates_bias: mx.array,
) -> tuple[mx.array, mx.array]:
    return mx.addmm(modulation_bias, normalized_s, modulation.T), mx.sigmoid(
        mx.addmm(gates_bias, s, gates.T)
    )


@cache
def _token_block(heads: int, eps: float) -> Callable:
    @mx.compile
    def block(
        a: mx.array,
        modulation: mx.array,
        gates: mx.array,
        bias: mx.array,
        qkvg: mx.array,
        qkvg_bias: mx.array,
        attention_out: mx.array,
        transition_up: mx.array,
        transition_down: mx.array,
    ) -> mx.array:
        scale_attn, shift_attn, scale_ffn, shift_ffn = mx.split(modulation, 4, axis=-1)
        gate_attn, gate_ffn = mx.split(gates, 2, axis=-1)

        u = adaptive_layer_norm(a, mx.sigmoid(scale_attn), shift_attn, eps=eps)
        q, k, v, g = mx.split(mx.addmm(qkvg_bias, u, qkvg.T), 4, axis=-1)
        head_shape = (*a.shape[:-1], heads, a.shape[-1] // heads)
        attn = hp.biased_attention(
            q.reshape(head_shape), k.reshape(head_shape), v.reshape(head_shape), bias
        )
        a = a + gate_attn * ((attn.reshape(a.shape) * mx.sigmoid(g)) @ attention_out.T)

        u = adaptive_layer_norm(a, mx.sigmoid(scale_ffn), shift_ffn, eps=eps)
        signal, swish, linear = mx.split(u @ transition_up.T, 3, axis=-1)
        inner = ((swish * mx.sigmoid(swish)) * signal) * linear
        return a + gate_ffn * (inner @ transition_down.T)

    return block


class Boltz2TokenTransformer:
    """Run the stock Boltz-2 denoiser's token stack on MLX in FP32.

    Pass one mapping of MLX arrays per layer, using Boltz's PyTorch state_dict
    names and [out, in] weights. Construct once for a fixed checkpoint. Call
    prepare_bias once per sampling invocation, then pass the current token
    activations and timestep conditioning to each forward call.
    """

    def __init__(
        self, layers: Sequence[Mapping[str, mx.array]], heads: int, *, eps: float = 1e-5
    ) -> None:
        if not layers or heads <= 0:
            raise ValueError(
                "expected at least one token layer and a positive head count"
            )
        self.width = int(layers[0]["adaln.s_norm.weight"].size)
        if not self.width or self.width % heads or self.width // heads > 128:
            raise ValueError(
                f"unsupported token width {self.width} with {heads} attention heads"
            )
        self.depth = len(layers)
        self.heads = heads
        self.eps = eps
        for layer in layers:
            if layer["adaln.s_norm.weight"].shape != (self.width,) or any(
                w.dtype != mx.float32 for w in layer.values()
            ):
                raise ValueError(
                    "expected FP32 Boltz-2 token layers with a common width"
                )
        self._block = _token_block(heads, eps)
        self._groups = [_pack_group(layers[i : i + 4]) for i in range(0, self.depth, 4)]

    def prepare_bias(
        self, pair_bias: mx.array, token_mask: mx.array, *, inf: float = 1e6
    ) -> mx.array:
        """Pack per-target pair biases and Boltz's additive padding mask as [L, B, H, N, N]."""
        if token_mask.ndim != 2:
            raise ValueError("token_mask must have shape [B, N]")
        batch, tokens = token_mask.shape
        if pair_bias.shape != (batch, tokens, tokens, self.depth * self.heads):
            raise ValueError("pair_bias must have shape [B, N, N, layers * heads]")
        bias = pair_bias.astype(mx.float32).reshape(
            batch, tokens, tokens, self.depth, self.heads
        )
        padding = (1.0 - token_mask.astype(mx.float32)) * -inf
        return mx.contiguous(
            bias.transpose(3, 0, 4, 1, 2) + padding[None, :, None, None, :]
        )

    def __call__(self, a: mx.array, s: mx.array, bias: mx.array) -> mx.array:
        """Evaluate [B * samples, N, width] activations with bias from prepare_bias."""
        if (
            a.ndim != 3
            or a.shape != s.shape
            or a.shape[-1] != self.width
            or a.dtype != mx.float32
            or s.dtype != mx.float32
        ):
            raise ValueError(
                "a and s must be matching FP32 arrays of shape [B * samples, N, width]"
            )
        flat_batch, tokens, width = a.shape
        if (
            bias.ndim != 5
            or bias.shape[0] != self.depth
            or bias.shape[2:] != (self.heads, tokens, tokens)
        ):
            raise ValueError(
                "expected prepared pair bias of shape [layers, B, heads, N, N]"
            )
        batch = bias.shape[1]
        if not batch or not flat_batch or flat_batch % batch:
            raise ValueError(
                "activation batch must be a positive multiple of the target batch"
            )
        if batch > 1 and flat_batch != batch:
            # Boltz stores samples in record-major order.
            a, s = (
                x.reshape(batch, flat_batch // batch, tokens, width) for x in (a, s)
            )
            bias = bias[:, :, None]

        normalized_s = mx.fast.layer_norm(s, None, None, self.eps)
        index = 0
        for group in self._groups:
            mod, gates = _condition(
                s,
                normalized_s,
                group.modulation,
                group.modulation_bias,
                group.gates,
                group.gates_bias,
            )
            count = len(group.blocks)
            for m, g, weights in zip(
                mx.split(mod, count, axis=-1),
                mx.split(gates, count, axis=-1),
                group.blocks,
                strict=True,
            ):
                a = self._block(a, m, g, bias[index], *weights)
                index += 1
        return a.reshape(flat_batch, tokens, width)
