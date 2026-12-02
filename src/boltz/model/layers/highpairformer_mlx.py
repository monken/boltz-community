"""Inference-only Metal DLPack bridge for Boltz-2's triangle operations."""

import atexit
import os
from collections import Counter

import torch

_calls = Counter()
_enabled = False


def requested() -> bool:
    return os.getenv("BOLTZ_HIGHPAIRFORMER_MLX") == "1"


def is_enabled(device: torch.device) -> bool:
    return (
        _enabled
        and device.type == "mps"
        and not torch.is_grad_enabled()
        and requested()
    )


def enable_for_prediction(device: torch.device) -> bool:
    global _enabled

    if device.type != "mps" or not requested():
        return False
    if _enabled:
        return True

    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("BOLTZ_HIGHPAIRFORMER_MLX requires a Metal device")
    _enabled = True
    print("Using highpairformer.mlx for Boltz-2 triangle operations (Metal DLPack).")
    atexit.register(lambda: print(f"highpairformer.mlx calls: {dict(_calls)}"))
    return True


@torch.compiler.disable
def triangle_attention(q, k, v, tri_bias, mask, scale):
    import mlx.core as mx
    from highpairformer.mlx import triangle_attention as mlx_attention

    # Both frameworks share the same Metal storage but use separate command queues.
    torch.mps.synchronize()
    with mx.stream(mx.gpu):
        q, k, v = (
            mx.from_dlpack(t.detach().transpose(-2, -3), copy=False) for t in (q, k, v)
        )
        out, _, _ = mlx_attention(
            q,
            k,
            v,
            mx.from_dlpack(tri_bias.detach(), copy=False),
            mask=mx.from_dlpack(mask.detach(), copy=False),
            scale=scale,
            layout="BNSHD",
            fallback=False,
        )
        mx.eval(out)
        result = torch.from_dlpack(out)
    _calls["attention"] += 1
    return result.transpose(-2, -3)


@torch.compiler.disable
def triangle_multiplication(x, direction, eps, **tensors):
    import mlx.core as mx
    from highpairformer.mlx import triangle_multiplicative_update

    torch.mps.synchronize()
    with mx.stream(mx.gpu):
        weights_and_mask = {
            name: mx.from_dlpack(tensor.detach(), copy=False)
            for name, tensor in tensors.items()
        }
        pair = mx.from_dlpack(x.detach(), copy=False)
        if (
            torch.is_autocast_enabled("mps")
            and torch.get_autocast_dtype("mps") == torch.float16
        ):
            pair = pair.astype(mx.float16)
        out = triangle_multiplicative_update(
            pair,
            direction=direction,
            eps=eps,
            fallback=False,
            **weights_and_mask,
        )
        mx.eval(out)
        result = torch.from_dlpack(out)
    _calls[direction] += 1
    return result
