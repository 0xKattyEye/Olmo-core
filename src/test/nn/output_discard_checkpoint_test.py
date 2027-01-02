import copy
import errno
import functools
import gc
import importlib.util
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import types
import weakref
from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple, overload

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint_mod
from torch.utils.checkpoint import (
    _VersionWrapper,
    checkpoint,
    create_selective_checkpoint_contexts,
    set_checkpoint_early_stop,
)

from olmo_core.nn import OutputDiscardCheckpoint
from olmo_core.nn import output_discard_checkpoint as odc_module
from olmo_core.nn.attention import (
    Attention,
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    FusedAttentionV2,
)
from olmo_core.nn.feed_forward import FeedForward
from olmo_core.nn.transformer import (
    TransformerActivationCheckpointingMode,
    TransformerBlockConfig,
    TransformerConfig,
)
from olmo_core.nn.utils import selective_checkpointing_context_fn


def test_output_discard_checkpoint_discards_and_restores_storage():
    torch.manual_seed(11)
    ckpt = OutputDiscardCheckpoint()

    submodule = torch.nn.Linear(512, 512)
    x = torch.randn(8, 512, requires_grad=True)

    y = ckpt.checkpoint(submodule, x)
    assert isinstance(y, torch.Tensor)

    # Make a grad-producing tensor that does not require reading y in backward.
    # This exercises hook-triggered recompute + storage restoration without
    # relying on full graph stitching.
    add_bias = torch.nn.Parameter(torch.randn_like(y))
    z = y + add_bias

    ckpt.discard_output_and_register_recompute(z)
    assert ckpt.outputs is not None
    out_nbytes = ckpt.outputs[0].untyped_storage().nbytes()
    assert out_nbytes == 0

    loss = z.square().sum()
    loss.backward()

    y_nbytes = y.untyped_storage().nbytes()
    assert y_nbytes > 0
    assert ckpt.outputs is None
    assert ckpt._ctx is None
    assert add_bias.grad is not None


@pytest.mark.parametrize("case", ["linear-chain", "3d-view", "python-fallback"])
def test_output_discard_checkpoint_linear_backward(case, monkeypatch):
    """Discarded outputs retain gradient parity, including saved views and Python restoration."""
    if case == "3d-view":
        # Linear saves a 2D view of its 3D input. Restoration must mutate the existing
        # StorageImpl in place so that the saved view sees the restored bytes.
        torch.manual_seed(3)
        submodule_ref = torch.nn.Sequential(
            torch.nn.Linear(64, 256, bias=False),
            torch.nn.SiLU(),
        )
        next_layer_ref = torch.nn.Linear(256, 64, bias=False)
        x_ref = torch.randn(2, 8, 64, requires_grad=True)
    else:
        if case == "python-fallback":
            # Exercise the fallback even when a working C++ toolchain is available.
            monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
            torch.manual_seed(13)
            batch_size, width = 4, 256
        else:
            torch.manual_seed(7)
            batch_size, width = 8, 512
        submodule_ref = torch.nn.Sequential(
            torch.nn.Linear(width, 2 * width),
            torch.nn.GELU(),
            torch.nn.Linear(2 * width, width),
        )
        next_layer_ref = torch.nn.Linear(width, width // 2)
        x_ref = torch.randn(batch_size, width, requires_grad=True)

    submodule_ckpt = copy.deepcopy(submodule_ref)
    next_layer_ckpt = copy.deepcopy(next_layer_ref)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    z_ref = next_layer_ref(submodule_ref(x_ref))
    z_ref.square().mean().backward()

    ckpt = OutputDiscardCheckpoint()
    y_ckpt = ckpt.checkpoint(submodule_ckpt, x_ckpt)
    z_ckpt = next_layer_ckpt(y_ckpt)
    torch.testing.assert_close(z_ckpt, z_ref)
    ckpt.discard_output_and_register_recompute(z_ckpt)
    y_discarded_nbytes = y_ckpt.untyped_storage().nbytes()
    assert y_discarded_nbytes == 0
    z_ckpt.square().mean().backward()

    y_restored_nbytes = y_ckpt.untyped_storage().nbytes()
    assert y_restored_nbytes > 0
    assert x_ref.grad is not None
    assert x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for module_ref, module_ckpt in (
        (submodule_ref, submodule_ckpt),
        (next_layer_ref, next_layer_ckpt),
    ):
        for p_ref, p_ckpt in zip(module_ref.parameters(), module_ckpt.parameters()):
            assert p_ref.grad is not None
            assert p_ckpt.grad is not None
            torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-6, rtol=1e-6)


def test_share_storage_cpp_extension_rebinds_in_place():
    """
    Build the C++ ``share_storage`` extension and verify it rebinds ``dst``'s
    bytes to ``src``'s storage by mutating ``dst``'s existing ``StorageImpl`` in
    place: a view taken before the call sees the new data, and ``dst`` ends up
    sharing ``src``'s underlying buffer (distinct from the copy-based fallback).

    Skipped on machines without a working C++ toolchain (the build returns
    ``None``); the fallback path is covered separately.
    """
    loader = odc_module._SharedStorageLoader()
    share_storage = loader._load()
    if share_storage is None:
        pytest.skip(f"C++ share_storage extension unavailable: {loader._build_error!r}")
    assert share_storage is not None  # narrow for mypy past pytest.skip

    dst = torch.arange(8, dtype=torch.float32)
    dst_view = dst.view(2, 4)  # shares dst's StorageImpl
    src = torch.full((8,), 5.0, dtype=torch.float32)

    # Simulate the discard: free dst's bytes (the view shares the same storage).
    dst.untyped_storage().resize_(0)
    dst_view_nbytes = dst_view.untyped_storage().nbytes()
    assert dst_view_nbytes == 0

    share_storage(dst, src)

    torch.testing.assert_close(dst, src)
    # The view, taken before the rebind, sees the new data through the shared
    # StorageImpl -- the property the Python fallback was fixed to match.
    torch.testing.assert_close(dst_view, src.view(2, 4))
    # C++ path shares src's buffer rather than copying into a fresh one.
    assert dst.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()


class _ODCFeedForward(FeedForward):
    """
    SwiGLU :class:`FeedForward` with the fat ``activation(w1(x)) * w3(x)``
    intermediate -- the one ``w2`` saves for backward -- wrapped by
    :class:`OutputDiscardCheckpoint`. Drop-in replacement for the baseline.
    """

    def _gated(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation_fn(self.w1(x)) * self.w3(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            ckpt = OutputDiscardCheckpoint()
            h = ckpt.checkpoint(self._gated, x)
            y = self.w2(h)
            ckpt.discard_output_and_register_recompute(y)
            return y
        return self.w2(self._gated(x))


@pytest.mark.parametrize("n_layers", [1, 4])
def test_output_discard_checkpoint_ffn_integration(n_layers):
    """
    Wire :class:`OutputDiscardCheckpoint` into the real OLMo SwiGLU
    :class:`FeedForward` and assert output + gradient parity vs an unmodified
    stack. ``n_layers > 1`` exercises per-block ODC instances and verifies the
    recompute hooks fire in the correct order during a chained backward.
    """
    ffn_kwargs: dict[str, Any] = {
        "d_model": 64,
        "hidden_size": 128,
        "bias": False,
        "init_device": "cpu",
    }

    torch.manual_seed(0)
    baseline = torch.nn.Sequential(*[FeedForward(**ffn_kwargs) for _ in range(n_layers)])
    odc = torch.nn.Sequential(*[_ODCFeedForward(**ffn_kwargs) for _ in range(n_layers)])
    odc.load_state_dict(copy.deepcopy(baseline.state_dict()))

    torch.manual_seed(1)
    x_base = torch.randn(2, 8, 64, requires_grad=True)
    x_odc = x_base.detach().clone().requires_grad_(True)

    baseline(x_base).square().mean().backward()
    y_odc = odc(x_odc)
    # Storage of every block's fat intermediate is freed before backward.
    y_odc.square().mean().backward()

    assert x_base.grad is not None and x_odc.grad is not None
    torch.testing.assert_close(x_odc.grad, x_base.grad, atol=1e-5, rtol=1e-5)
    for p_base, p_odc in zip(baseline.parameters(), odc.parameters()):
        assert p_base.grad is not None and p_odc.grad is not None
        torch.testing.assert_close(p_odc.grad, p_base.grad, atol=1e-5, rtol=1e-5)


@overload
def _record_discard_nbytes(
    monkeypatch: pytest.MonkeyPatch, *, allow_non_strided: Literal[False] = False
) -> List[List[int]]:
    ...


@overload
def _record_discard_nbytes(
    monkeypatch: pytest.MonkeyPatch, *, allow_non_strided: Literal[True]
) -> List[List[Optional[int]]]:
    ...


def _record_discard_nbytes(
    monkeypatch: pytest.MonkeyPatch, *, allow_non_strided: bool = False
) -> Any:
    """Spy on ``discard_output_and_register_recompute`` and record post-discard storage sizes."""
    recorded: List[List[int]] = []
    recorded_opt: List[List[Optional[int]]] = []
    orig_discard = OutputDiscardCheckpoint.discard_output_and_register_recompute

    def spy_discard(self: OutputDiscardCheckpoint, hook_tensor: torch.Tensor):
        orig_discard(self, hook_tensor)
        if self.outputs is not None:
            if allow_non_strided:
                recorded_opt.append(
                    [
                        out.untyped_storage().nbytes() if out.layout == torch.strided else None
                        for out in self.outputs
                    ]
                )
            else:
                recorded.append([out.untyped_storage().nbytes() for out in self.outputs])

    monkeypatch.setattr(
        OutputDiscardCheckpoint, "discard_output_and_register_recompute", spy_discard
    )
    return recorded_opt if allow_non_strided else recorded


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_inside_activation_checkpoint_sdpa_view(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    A downstream op saving a view of an ``OutputDiscardCheckpoint`` output (such as
    SDPA saving ``q.transpose(1, 2)``) must discard storage during outer forward
    while preserving storage during non-reentrant activation checkpoint recomputation.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(0)
    w_q_ref = torch.nn.Linear(32, 32, bias=False)
    w_k_ref = torch.nn.Linear(32, 16, bias=False)
    w_v_ref = torch.nn.Linear(32, 16, bias=False)
    w_out_ref = torch.nn.Linear(32, 32, bias=False)

    w_q = copy.deepcopy(w_q_ref)
    w_k = copy.deepcopy(w_k_ref)
    w_v = copy.deepcopy(w_v_ref)
    w_out = copy.deepcopy(w_out_ref)

    x_ref = torch.randn(2, 8, 32, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def run_layer(x: torch.Tensor, q_proj, k_proj, v_proj, out_proj, use_odc: bool) -> torch.Tensor:
        def prep(inp: torch.Tensor):
            bsz, seq_len, _ = inp.shape
            return (
                q_proj(inp).view(bsz, seq_len, 4, 8),
                k_proj(inp).view(bsz, seq_len, 2, 8),
                v_proj(inp).view(bsz, seq_len, 2, 8),
            )

        ckpt = OutputDiscardCheckpoint() if use_odc else None
        if ckpt is not None:
            q, k, v = ckpt.checkpoint(prep, x)
        else:
            q, k, v = prep(x)
        k = k.repeat_interleave(2, dim=2)
        v = v.repeat_interleave(2, dim=2)
        att = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        att = att.transpose(1, 2).contiguous()
        if ckpt is not None:
            ckpt.discard_output_and_register_recompute(att)
        return out_proj(att.view_as(x))

    y_ref = run_layer(x_ref, w_q_ref, w_k_ref, w_v_ref, w_out_ref, use_odc=False)
    y_ref.square().mean().backward()

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            lambda inp: run_layer(inp, w_q, w_k, w_v, w_out, use_odc=True),
            x_ckpt,
            use_reentrant=False,
        )
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in (
        (w_q_ref, w_q),
        (w_k_ref, w_k),
        (w_v_ref, w_v),
        (w_out_ref, w_out),
    ):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

    assert len(recorded) >= 2
    assert all(nbytes == 0 for nbytes in recorded[0]), f"forward must discard: {recorded}"
    assert all(
        all(nbytes > 0 for nbytes in entry) for entry in recorded[1:]
    ), f"recompute must preserve storage: {recorded}"


@pytest.mark.parametrize(
    "attn_type",
    [
        pytest.param(AttentionType.default, id="attention"),
        pytest.param(AttentionType.fused_v2, id="fused_v2"),
    ],
)
def test_output_discard_checkpoint_transformer_activation_checkpointing(
    attn_type: AttentionType, monkeypatch: pytest.MonkeyPatch
):
    """
    End-to-end ``Transformer`` with ``use_recompute_qkv_prep=True`` and
    ``apply_activation_checkpointing("full")`` must match the ODC-disabled
    reference model on logits and every parameter gradient while still discarding
    output storages during outer forward and preserving them during recomputation.
    """
    recorded = _record_discard_nbytes(monkeypatch)

    def build_cfg(use_recompute_qkv_prep: bool) -> TransformerConfig:
        cfg = TransformerConfig.llama_like(
            d_model=64,
            vocab_size=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
        )
        assert isinstance(cfg.block, TransformerBlockConfig)
        cfg.block.sequence_mixer = AttentionConfig(
            name=attn_type,
            n_heads=4,
            n_kv_heads=2,
            bias=False,
            backend=AttentionBackendName.torch,
            use_recompute_qkv_prep=use_recompute_qkv_prep,
        )
        return cfg

    torch.manual_seed(7)
    model_ref = build_cfg(use_recompute_qkv_prep=False).build(init_device="cpu")
    model_ref.init_weights()

    model_ckpt = build_cfg(use_recompute_qkv_prep=True).build(init_device="cpu")
    model_ckpt.load_state_dict(copy.deepcopy(model_ref.state_dict()))
    model_ckpt.apply_activation_checkpointing(TransformerActivationCheckpointingMode.full)

    x_ref = torch.randint(0, 128, (2, 8))
    x_ckpt = x_ref.clone()

    logits_ref = model_ref(x_ref)
    logits_ref.square().mean().backward()

    logits_ckpt = model_ckpt(x_ckpt)
    logits_ckpt.square().mean().backward()

    torch.testing.assert_close(logits_ckpt, logits_ref, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        model_ref.named_parameters(), model_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    assert len(recorded) == 4
    assert all(all(nbytes == 0 for nbytes in entry) for entry in recorded[:2])
    assert all(all(nbytes > 0 for nbytes in entry) for entry in recorded[2:])


@pytest.mark.parametrize(
    "attn_type",
    [
        pytest.param(AttentionType.default, id="attention"),
        pytest.param(AttentionType.fused_v2, id="fused_v2"),
    ],
)
@pytest.mark.parametrize("compile_backend", ["eager", "aot_eager"])
def test_output_discard_checkpoint_transformer_ac_then_compile(
    attn_type: AttentionType, compile_backend: str, monkeypatch: pytest.MonkeyPatch
):
    """
    Following the project's ``apply_activation_checkpointing("full")`` then
    ``apply_compile()`` order must match the ODC-disabled reference model under
    both ``eager`` and ``aot_eager`` backends.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    orig_module_compile = torch.nn.Module.compile
    monkeypatch.setattr(
        torch.nn.Module,
        "compile",
        lambda self, *args, **kwargs: orig_module_compile(
            self, *args, backend=compile_backend, **kwargs
        ),
    )

    def build_cfg(use_recompute_qkv_prep: bool) -> TransformerConfig:
        cfg = TransformerConfig.llama_like(
            d_model=64,
            vocab_size=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
        )
        assert isinstance(cfg.block, TransformerBlockConfig)
        cfg.block.sequence_mixer = AttentionConfig(
            name=attn_type,
            n_heads=4,
            n_kv_heads=2,
            bias=False,
            backend=AttentionBackendName.torch,
            use_recompute_qkv_prep=use_recompute_qkv_prep,
        )
        return cfg

    torch.manual_seed(17)
    model_ref = build_cfg(use_recompute_qkv_prep=False).build(init_device="cpu")
    model_ref.init_weights()

    model_ckpt = build_cfg(use_recompute_qkv_prep=True).build(init_device="cpu")
    model_ckpt.load_state_dict(copy.deepcopy(model_ref.state_dict()))
    model_ckpt.apply_activation_checkpointing(TransformerActivationCheckpointingMode.full)
    model_ckpt.apply_compile()

    x_ref = torch.randint(0, 128, (2, 8))
    x_ckpt = x_ref.clone()

    torch._dynamo.reset()
    try:
        logits_ref = model_ref(x_ref)
        logits_ref.square().mean().backward()

        logits_ckpt = model_ckpt(x_ckpt)
        logits_ckpt.square().mean().backward()
    finally:
        torch._dynamo.reset()

    torch.testing.assert_close(logits_ckpt, logits_ref, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        model_ref.named_parameters(), model_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    assert len(recorded) == 4
    assert all(all(nbytes == 0 for nbytes in entry) for entry in recorded[:2])
    assert all(all(nbytes > 0 for nbytes in entry) for entry in recorded[2:])


@pytest.mark.parametrize("compile_backend", ["eager", "aot_eager", "inductor"])
def test_output_discard_checkpoint_inside_checkpoint_of_compiled_attention(
    compile_backend: str, monkeypatch: pytest.MonkeyPatch
):
    """
    ``checkpoint(torch.compile(attn), x, use_reentrant=False)`` must preserve
    recomputed storages during backward (including under default Inductor) while
    still discarding storages during outer checkpoint forward.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    torch.manual_seed(19)
    attn_ref = Attention(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
        use_recompute_qkv_prep=False,
    )
    attn_ckpt = Attention(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
        use_recompute_qkv_prep=True,
    )
    attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

    x_ref = torch.randn(2, 8, 32, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y_ref = attn_ref(x_ref)
    y_ref.square().mean().backward()

    torch._dynamo.reset()
    try:
        compiled_attn = torch.compile(attn_ckpt, backend=compile_backend)
        y_ckpt = checkpoint(compiled_attn, x_ckpt, use_reentrant=False)
        y_ckpt.square().mean().backward()
    finally:
        torch._dynamo.reset()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-5, rtol=1e-5)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        attn_ref.named_parameters(), attn_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    assert len(recorded) == 2
    assert all(nbytes == 0 for nbytes in recorded[0]), f"forward must discard: {recorded}"
    assert all(nbytes > 0 for nbytes in recorded[1]), f"recompute must preserve: {recorded}"


@pytest.mark.parametrize(
    "attn_cls",
    [pytest.param(Attention, id="attention"), pytest.param(FusedAttentionV2, id="fused_v2")],
)
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_under_sac_selected_ops(
    attn_cls: type[torch.nn.Module],
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Under selective activation checkpointing (``selected_ops``), projections cached
    by outer SAC share storage with ``OutputDiscardCheckpoint`` outputs. Those
    aliased storages must be preserved during forward so SAC recomputation can
    read them, while non-aliased outputs can still be discarded.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(23)
    common: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
    )
    attn_ref = attn_cls(**common, use_recompute_qkv_prep=False)
    attn_ckpt = attn_cls(**common, use_recompute_qkv_prep=True)
    attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

    x_ref = torch.randn(2, 8, 64, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y_ref = attn_ref(x_ref)
    y_ref.square().mean().backward()

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            attn_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=selective_checkpointing_context_fn,
        )
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-5, rtol=1e-5)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        attn_ref.named_parameters(), attn_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    # During SAC forward: in Attention (without RoPE), w_q and w_v are cached by SAC
    # (odd mm count) while w_k (even mm count) is recomputed and can still be discarded;
    # in FusedAttentionV2, w_qkv shares storage across (q, k, v) so all three are preserved.
    assert len(recorded) >= 2
    if attn_cls is Attention:
        assert recorded[0][0] > 0 and recorded[0][1] == 0 and recorded[0][2] > 0, recorded
    else:
        assert all(nbytes > 0 for nbytes in recorded[0]), recorded
    assert all(
        all(nbytes > 0 for nbytes in entry) for entry in recorded[1:]
    ), f"SAC recompute must preserve all storages: {recorded}"


@pytest.mark.parametrize("early_stop", [True, False])
def test_output_discard_checkpoint_outer_creates_inner_consumes(
    early_stop: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    When an outer checkpoint creates the ``OutputDiscardCheckpoint`` output and an
    inner ``checkpoint`` consumes and discards it, outer recomputation must still
    preserve the storage even though the inner ``_checkpoint_hook`` sits on top of
    the outer ``_recomputation_hook``.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    torch.manual_seed(29)
    w1_ref = torch.nn.Linear(8, 8, bias=False)
    w2_ref = torch.nn.Linear(8, 8, bias=False)
    w3_ref = torch.nn.Linear(8, 8, bias=False)
    w1, w2, w3 = copy.deepcopy(w1_ref), copy.deepcopy(w2_ref), copy.deepcopy(w3_ref)

    x_ref = torch.randn(8, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def inner(t: torch.Tensor, w: torch.Tensor, ckpt: OutputDiscardCheckpoint | None):
        # View sharing t's 256-byte storage, saved by F.linear for backward.
        u = t.unsqueeze(1)
        z = F.linear(u, w)
        if ckpt is not None:
            ckpt.discard_output_and_register_recompute(z)
        return z

    def run_fn(inp: torch.Tensor, p1, p2, p3, use_odc: bool) -> torch.Tensor:
        ckpt = OutputDiscardCheckpoint() if use_odc else None
        h = ckpt.checkpoint(p1, inp) if ckpt is not None else p1(inp)
        z = (
            checkpoint(inner, h, p2.weight, ckpt, use_reentrant=False)
            if ckpt is not None
            else inner(h, p2.weight, None)
        )
        return p3(z)

    y_ref = run_fn(x_ref, w1_ref, w2_ref, w3_ref, use_odc=False)
    y_ref.square().mean().backward()

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            lambda inp: run_fn(inp, w1, w2, w3, use_odc=True),
            x_ckpt,
            use_reentrant=False,
        )
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((w1_ref, w1), (w2_ref, w2), (w3_ref, w3)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

    assert len(recorded) >= 2
    assert recorded[0] == [0], f"outer forward must discard 256B storage: {recorded}"
    assert all(
        all(nbytes == 256 for nbytes in entry) for entry in recorded[1:]
    ), f"recompute must preserve 256B storage: {recorded}"


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("wrapper_kind", ["closure", "callable", "partial", "wraps"])
def test_output_discard_checkpoint_custom_delegating_saved_tensors_hooks(
    early_stop: bool, wrapper_kind: str, monkeypatch: pytest.MonkeyPatch
):
    """
    A custom ``saved_tensors_hooks`` context wrapping ``OutputDiscardCheckpoint``
    stacked above outer checkpoint hooks must still preserve storage during
    outer checkpoint recomputation while discarding during forward.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    torch.manual_seed(31)
    w1_ref = torch.nn.Linear(8, 8, bias=False)
    w2_ref = torch.nn.Linear(8, 8, bias=False)
    w3_ref = torch.nn.Linear(8, 8, bias=False)
    w1, w2, w3 = copy.deepcopy(w1_ref), copy.deepcopy(w2_ref), copy.deepcopy(w3_ref)

    x_ref = torch.randn(8, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def run_fn(inp: torch.Tensor, p1, p2, p3, use_odc: bool) -> torch.Tensor:
        ckpt = OutputDiscardCheckpoint() if use_odc else None
        h = ckpt.checkpoint(p1, inp) if ckpt is not None else p1(inp)
        u = h.unsqueeze(1)
        z = F.linear(u, p2.weight)
        if ckpt is not None:
            ckpt.discard_output_and_register_recompute(z)
        return p3(z)

    y_ref = run_fn(x_ref, w1_ref, w2_ref, w3_ref, use_odc=False)
    y_ref.square().mean().backward()

    def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
        prev_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert prev_hooks is not None
        prev_pack, prev_unpack = prev_hooks
        if wrapper_kind == "closure":

            def custom_pack(t: torch.Tensor):
                return prev_pack(t)

            def custom_unpack(handle: Any):
                return prev_unpack(handle)

        elif wrapper_kind == "callable":

            class _PackProxy:
                def __init__(self, inner_fn: Any):
                    self._inner_fn = inner_fn

                def __call__(self, t: torch.Tensor):
                    return self._inner_fn(t)

            class _UnpackProxy:
                def __init__(self, inner_fn: Any):
                    self._inner_fn = inner_fn

                def __call__(self, handle: Any):
                    return self._inner_fn(handle)

            custom_pack = _PackProxy(prev_pack)
            custom_unpack = _UnpackProxy(prev_unpack)
        elif wrapper_kind == "wraps":

            @functools.wraps(prev_pack)
            def custom_pack(t: torch.Tensor):
                return prev_pack(t)

            @functools.wraps(prev_unpack)
            def custom_unpack(handle: Any):
                return prev_unpack(handle)

        else:

            def _delegate_pack(fn: Any, t: torch.Tensor):
                return fn(t)

            def _delegate_unpack(fn: Any, handle: Any):
                return fn(handle)

            custom_pack = functools.partial(_delegate_pack, prev_pack)
            custom_unpack = functools.partial(_delegate_unpack, prev_unpack)

        with torch.autograd.graph.saved_tensors_hooks(custom_pack, custom_unpack):
            return run_fn(inp, w1, w2, w3, use_odc=True)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(wrapped_body, x_ckpt, use_reentrant=False)
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((w1_ref, w1), (w2_ref, w2), (w3_ref, w3)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

    assert len(recorded) == 2
    assert recorded[0] == [0], f"forward must discard 256B storage: {recorded}"
    assert recorded[1] == [256], f"recompute must preserve 256B storage: {recorded}"


@pytest.mark.parametrize(
    "attn_type",
    [
        pytest.param(AttentionType.default, id="attention"),
        pytest.param(AttentionType.fused_v2, id="fused_v2"),
    ],
)
@pytest.mark.parametrize("compile_backend", ["eager", "aot_eager"])
def test_output_discard_checkpoint_transformer_sac_selected_ops_compile(
    attn_type: AttentionType, compile_backend: str, monkeypatch: pytest.MonkeyPatch
):
    """
    End-to-end ``Transformer`` with ``use_recompute_qkv_prep=True``,
    ``apply_activation_checkpointing("selected_ops")``, and ``apply_compile()``
    must match the ODC-disabled reference model on logits and every parameter gradient.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    orig_module_compile = torch.nn.Module.compile
    monkeypatch.setattr(
        torch.nn.Module,
        "compile",
        lambda self, *args, **kwargs: orig_module_compile(
            self, *args, backend=compile_backend, **kwargs
        ),
    )

    def build_cfg(use_recompute_qkv_prep: bool) -> TransformerConfig:
        cfg = TransformerConfig.llama_like(
            d_model=64,
            vocab_size=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
        )
        assert isinstance(cfg.block, TransformerBlockConfig)
        cfg.block.sequence_mixer = AttentionConfig(
            name=attn_type,
            n_heads=4,
            n_kv_heads=2,
            bias=False,
            backend=AttentionBackendName.torch,
            use_recompute_qkv_prep=use_recompute_qkv_prep,
        )
        return cfg

    torch.manual_seed(37)
    model_ref = build_cfg(use_recompute_qkv_prep=False).build(init_device="cpu")
    model_ref.init_weights()

    model_ckpt = build_cfg(use_recompute_qkv_prep=True).build(init_device="cpu")
    model_ckpt.load_state_dict(copy.deepcopy(model_ref.state_dict()))
    model_ckpt.apply_activation_checkpointing(TransformerActivationCheckpointingMode.selected_ops)
    model_ckpt.apply_compile()

    x_ref = torch.randint(0, 128, (2, 8))
    x_ckpt = x_ref.clone()

    torch._dynamo.reset()
    try:
        logits_ref = model_ref(x_ref)
        logits_ref.square().mean().backward()

        logits_ckpt = model_ckpt(x_ckpt)
        logits_ckpt.square().mean().backward()
    finally:
        torch._dynamo.reset()

    torch.testing.assert_close(logits_ckpt, logits_ref, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        model_ref.named_parameters(), model_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    assert len(recorded) == 4
    if attn_type == AttentionType.default:
        # SAC alternates saving odd/even aten.mm calls across blocks, so in each
        # block's forward pass SAC-cached projections are preserved while non-cached
        # projections are still discarded; during recomputation all outputs stay intact.
        assert all(
            any(nbytes == 0 for nbytes in entry) and any(nbytes > 0 for nbytes in entry)
            for entry in recorded[:2]
        ), recorded
    else:
        # In FusedAttentionV2, w_qkv is the first mm in each block (odd count -> cached),
        # so q/k/v share the cached storage and are preserved during forward.
        assert all(all(nbytes > 0 for nbytes in entry) for entry in recorded[:2]), recorded
    assert all(all(nbytes > 0 for nbytes in entry) for entry in recorded[2:]), recorded


def test_output_discard_checkpoint_discard_without_checkpoint_raises():
    ckpt = OutputDiscardCheckpoint()
    x = torch.randn(4, 4, requires_grad=True)
    with pytest.raises(RuntimeError, match="No checkpoint outputs found"):
        ckpt.discard_output_and_register_recompute(x)


@pytest.mark.parametrize(
    "attn_cls",
    [
        pytest.param(Attention, id="attention"),
        pytest.param(FusedAttentionV2, id="fused_v2"),
    ],
)
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_inside_reentrant_checkpoint_attention(
    attn_cls: type[torch.nn.Module],
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    ``checkpoint(attn, x, use_reentrant=True)`` runs backward recomputation with
    grad enabled while no non-reentrant ``_recomputation_hook`` is active.
    ``OutputDiscardCheckpoint`` must still register its backward hook so both
    ``Attention`` and ``FusedAttentionV2`` with ``use_recompute_qkv_prep=True``
    produce exact gradients.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)

    torch.manual_seed(41)
    common: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
    )
    attn_ref = attn_cls(**common, use_recompute_qkv_prep=False)
    attn_ckpt = attn_cls(**common, use_recompute_qkv_prep=True)
    attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

    x_ref = torch.randn(2, 8, 64, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y_ref = attn_ref(x_ref)
    y_ref.square().mean().backward()

    y_ckpt = checkpoint(attn_ckpt, x_ckpt, use_reentrant=True)
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-5, rtol=1e-5)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        attn_ref.named_parameters(), attn_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "attn_cls",
    [
        pytest.param(Attention, id="attention"),
        pytest.param(FusedAttentionV2, id="fused_v2"),
    ],
)
@pytest.mark.parametrize("outer_hook", ["direct", "downstream"])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_wrapped_by_independent_outer_odc_attention(
    attn_cls: type[torch.nn.Module],
    outer_hook: str,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    When an independent outer ``OutputDiscardCheckpoint`` wraps ``attn`` (whose
    internal ``use_recompute_qkv_prep=True`` uses a separate inner
    ``OutputDiscardCheckpoint``), outer recomputation builds a new autograd graph
    that will be backpropagated, so the inner instance must still register its
    backward hook and produce exact gradients.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)

    torch.manual_seed(43)
    common: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
    )
    attn_ref = attn_cls(**common, use_recompute_qkv_prep=False)
    attn_ckpt = attn_cls(**common, use_recompute_qkv_prep=True)
    attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))
    proj_ref = torch.nn.Linear(64, 64, bias=False)
    proj_ckpt = copy.deepcopy(proj_ref)

    x_ref = torch.randn(2, 8, 64, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y_ref = attn_ref(x_ref)
    outer_ckpt = OutputDiscardCheckpoint()
    y_ckpt = outer_ckpt.checkpoint(attn_ckpt, x_ckpt)
    if outer_hook == "direct":
        loss_ref = y_ref.square().mean()
        loss_ref.backward()
        loss_ckpt = y_ckpt.square().mean()
        outer_ckpt.discard_output_and_register_recompute(loss_ckpt)
        loss_ckpt.backward()
        torch.testing.assert_close(y_ckpt, y_ref, atol=1e-5, rtol=1e-5)
    else:
        z_ref = proj_ref(y_ref)
        z_ref.square().mean().backward()
        z_ckpt = proj_ckpt(y_ckpt)
        outer_ckpt.discard_output_and_register_recompute(z_ckpt)
        z_ckpt.square().mean().backward()
        torch.testing.assert_close(z_ckpt, z_ref, atol=1e-5, rtol=1e-5)
        assert proj_ref.weight.grad is not None and proj_ckpt.weight.grad is not None
        torch.testing.assert_close(
            proj_ckpt.weight.grad, proj_ref.weight.grad, atol=1e-5, rtol=1e-5
        )

    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        attn_ref.named_parameters(), attn_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "attn_cls",
    [
        pytest.param(Attention, id="attention"),
        pytest.param(FusedAttentionV2, id="fused_v2"),
    ],
)
@pytest.mark.parametrize("nesting_order", ["ac_inside_odc", "odc_inside_ac"])
def test_output_discard_checkpoint_nested_odc_and_non_reentrant_ac_attention(
    attn_cls: type[torch.nn.Module],
    nesting_order: str,
):
    """
    Three-level nesting of non-reentrant activation checkpointing and an
    independent outer ``OutputDiscardCheckpoint`` around ``Attention`` /
    ``FusedAttentionV2`` with ``use_recompute_qkv_prep=True`` must produce exact
    forward and backward results in both nesting orders.
    """
    torch.manual_seed(47)
    common: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
    )
    attn_ref = attn_cls(**common, use_recompute_qkv_prep=False)
    attn_ckpt = attn_cls(**common, use_recompute_qkv_prep=True)
    attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))
    proj_ref = torch.nn.Linear(64, 64, bias=False)
    proj_ckpt = copy.deepcopy(proj_ref)

    x_ref = torch.randn(2, 8, 64, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y_ref = attn_ref(x_ref)
    z_ref = proj_ref(y_ref)
    z_ref.square().mean().backward()

    if nesting_order == "ac_inside_odc":
        outer_ckpt = OutputDiscardCheckpoint()
        y_ckpt = outer_ckpt.checkpoint(
            lambda inp: checkpoint(attn_ckpt, inp, use_reentrant=False),
            x_ckpt,
        )
        z_ckpt = proj_ckpt(y_ckpt)
        outer_ckpt.discard_output_and_register_recompute(z_ckpt)
    else:
        outer_holder: List[OutputDiscardCheckpoint] = []

        def run_inner(inp: torch.Tensor) -> torch.Tensor:
            ckpt = OutputDiscardCheckpoint()
            outer_holder.append(ckpt)
            y = ckpt.checkpoint(attn_ckpt, inp)
            z = proj_ckpt(y)
            ckpt.discard_output_and_register_recompute(z)
            return z

        z_ckpt = checkpoint(run_inner, x_ckpt, use_reentrant=False)
    z_ckpt.square().mean().backward()

    torch.testing.assert_close(z_ckpt, z_ref, atol=1e-5, rtol=1e-5)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert proj_ref.weight.grad is not None and proj_ckpt.weight.grad is not None
    torch.testing.assert_close(proj_ckpt.weight.grad, proj_ref.weight.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        attn_ref.named_parameters(), attn_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_split_with_sizes_fused_v2(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    When SAC caches a multi-output op such as ``aten.split_with_sizes.default``
    on ``FusedAttentionV2``, the cached entry is a container (e.g. ``list``) of
    ``_VersionWrapper`` views sharing the fused QKV storage.
    ``OutputDiscardCheckpoint`` must recursively inspect nested SAC cache trees
    so the shared QKV storage is preserved during forward.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(53)
    common: dict[str, Any] = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
    )
    attn_ref = FusedAttentionV2(**common, use_recompute_qkv_prep=False)
    attn_ckpt = FusedAttentionV2(**common, use_recompute_qkv_prep=True)
    attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

    x_ref = torch.randn(2, 8, 64, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    y_ref = attn_ref(x_ref)
    y_ref.square().mean().backward()

    sac_ctx_fn = functools.partial(
        create_selective_checkpoint_contexts,
        [torch.ops.aten.split_with_sizes.default],
    )
    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            attn_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=sac_ctx_fn,
        )
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-5, rtol=1e-5)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(
        attn_ref.named_parameters(), attn_ckpt.named_parameters()
    ):
        assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p_ckpt.grad, p_ref.grad, atol=1e-5, rtol=1e-5)

    assert len(recorded) >= 2
    assert all(
        nbytes > 0 for nbytes in recorded[0]
    ), f"SAC-cached multi-output split views must preserve QKV storage: {recorded}"
    assert all(all(nbytes > 0 for nbytes in entry) for entry in recorded[1:]), recorded


@pytest.mark.parametrize("storage_layout", ["list_2_10_to_2_12", "dict_2_13"])
def test_is_storage_cached_by_sac_across_pytorch_layouts_and_nested_trees(
    storage_layout: str, monkeypatch: pytest.MonkeyPatch
):
    """
    ``_is_storage_cached_by_sac`` must support both PyTorch 2.10–2.12 (``list``
    per-op entries) and PyTorch 2.13 (``dict`` per-op entries) as well as nested
    containers (``list``/``tuple``/``dict``/``_VersionWrapper``) holding views
    aliasing an output's storage.
    """
    assert odc_module._CachingTorchDispatchMode is not None

    class _FakeSACMode(odc_module._CachingTorchDispatchMode):
        def __init__(self, storage: Any):
            self.storage = storage

    torch.manual_seed(59)
    qkv = torch.randn(2, 8, 64)
    q, k, v = qkv.split([32, 16, 16], dim=-1)
    unrelated = torch.randn(2, 8, 32)
    recompute_sentinel = object()

    nested_views = {
        "chunks": [
            _VersionWrapper(q.detach()),
            (_VersionWrapper(k.detach()),),
        ],
        "extra": _VersionWrapper({"v_view": v.detach()}),
    }

    if storage_layout == "list_2_10_to_2_12":
        fake_storage: Any = {
            torch.ops.aten.mm.default: [_VersionWrapper(unrelated.detach()), recompute_sentinel],
            torch.ops.aten.split_with_sizes.default: [
                [
                    _VersionWrapper(q.detach()),
                    _VersionWrapper(k.detach()),
                    _VersionWrapper(v.detach()),
                ]
            ],
            torch.ops.aten.stack.default: [nested_views],
        }
    else:
        fake_storage = {
            ("mm", 0): {0: _VersionWrapper(unrelated.detach()), 1: recompute_sentinel},
            ("split", 1): {
                0: [
                    _VersionWrapper(q.detach()),
                    _VersionWrapper(k.detach()),
                    _VersionWrapper(v.detach()),
                ]
            },
            ("nested", 2): {0: nested_views},
        }

    fake_mode = _FakeSACMode(fake_storage)
    monkeypatch.setattr(odc_module, "_get_current_dispatch_mode_stack", lambda: [fake_mode])

    assert odc_module._is_storage_cached_by_sac(q) is True
    assert odc_module._is_storage_cached_by_sac(k) is True
    assert odc_module._is_storage_cached_by_sac(v) is True
    assert odc_module._is_storage_cached_by_sac(unrelated) is True
    fresh = torch.randn(2, 8, 16)
    assert odc_module._is_storage_cached_by_sac(fresh) is False


@pytest.mark.parametrize("early_stop", [True, False])
def test_output_discard_checkpoint_custom_hook_with_func_and_args_tensor_attributes(
    early_stop: bool,
):
    """
    A custom callable ``pack_hook`` that happens to define ``.func`` and
    ``.args`` attributes holding a tensor (e.g. ``self.args = torch.ones(2)``)
    must not be mistaken for ``functools.partial`` and must not raise tensor
    boolean ambiguity errors during forward or backward.
    """
    torch.manual_seed(61)
    w1_ref = torch.nn.Linear(8, 8, bias=False)
    w2_ref = torch.nn.Linear(8, 8, bias=False)
    w1, w2 = copy.deepcopy(w1_ref), copy.deepcopy(w2_ref)

    x_ref = torch.randn(4, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def run_fn(inp: torch.Tensor, p1: torch.nn.Linear, p2: torch.nn.Linear) -> torch.Tensor:
        ckpt = OutputDiscardCheckpoint()
        h = ckpt.checkpoint(p1, inp)
        z = p2(h)
        ckpt.discard_output_and_register_recompute(z)
        return z

    y_ref = run_fn(x_ref, w1_ref, w2_ref)
    y_ref.square().mean().backward()

    class _CallablePackWithTensorAttrs:
        def __init__(self, delegate: Any):
            self.func = torch.detach
            self.args = torch.ones(2)
            self.keywords = torch.ones(2)
            self._delegate = delegate

        def __call__(self, t: torch.Tensor):
            return self._delegate(t)

    def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
        prev_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert prev_hooks is not None
        prev_pack, prev_unpack = prev_hooks
        custom_pack = _CallablePackWithTensorAttrs(prev_pack)
        with torch.autograd.graph.saved_tensors_hooks(custom_pack, prev_unpack):
            return run_fn(inp, w1, w2)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(wrapped_body, x_ckpt, use_reentrant=False)
    y_ckpt.square().mean().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((w1_ref, w1), (w2_ref, w2)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)


def test_output_discard_checkpoint_self_reentry_preserves_storage_and_hook():
    """
    Re-entering the same ``OutputDiscardCheckpoint`` instance inside its own
    ``_recompute`` callback must preserve output storage and leave the instance's
    original hook untouched.
    """
    torch.manual_seed(67)
    p1 = torch.nn.Linear(8, 8, bias=False)
    ckpt = OutputDiscardCheckpoint()
    x = torch.randn(4, 8, requires_grad=True)

    reentry_recorded: List[Tuple[int, bool]] = []
    in_recompute = False

    def fn(inp: torch.Tensor) -> torch.Tensor:
        out = p1(inp)
        if in_recompute:
            handle_before = ckpt._hook_handle
            ckpt.discard_output_and_register_recompute(out)
            reentry_recorded.append(
                (
                    out.untyped_storage().nbytes(),
                    ckpt._hook_handle is handle_before,
                )
            )
        return out

    y = ckpt.checkpoint(fn, x)
    z = y * 2.0
    ckpt.discard_output_and_register_recompute(z)

    orig_recompute = ckpt._recompute

    def wrapped_recompute(grad: torch.Tensor) -> torch.Tensor:
        nonlocal in_recompute
        in_recompute = True
        try:
            return orig_recompute(grad)
        finally:
            in_recompute = False

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(ckpt, "_recompute", wrapped_recompute)
        assert ckpt._hook_handle is not None
        ckpt._hook_handle.remove()
        ckpt._hook_handle = z.register_hook(wrapped_recompute)
        z.sum().backward()
    finally:
        monkeypatch.undo()

    assert len(reentry_recorded) == 1
    assert reentry_recorded[0][0] == 128
    assert reentry_recorded[0][1] is True
    assert x.grad is not None and p1.weight.grad is not None


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_non_reentrant_recompute_autograd_grad(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    PyTorch checkpoint Rule 6: a fresh ``OutputDiscardCheckpoint`` created inside
    an outer non-reentrant ``checkpoint(..., use_reentrant=False)`` whose output
    is differentiated immediately via ``torch.autograd.grad`` must preserve
    storage during recomputation while still registering its backward hook.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(71)
    x_ref = torch.randn(4, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        h = torch.sin(inp)
        z = 2 * h
        return inp * torch.autograd.grad(z.sum(), inp)[0]

    def f_odc(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = 2 * h
        d.discard_output_and_register_recompute(z)
        return inp * torch.autograd.grad(z.sum(), inp)[0]

    with set_checkpoint_early_stop(early_stop):
        y_ref = checkpoint(f_ref, x_ref, use_reentrant=False)
        y_ref.sum().backward()

        y_ckpt = checkpoint(f_odc, x_ckpt, use_reentrant=False)
        y_ckpt.sum().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    # Analytic derivative of f_ref(x) = x * g where g = 2 * cos(x) is detached.
    expected_grad = 2.0 * torch.cos(x_ref.detach())
    torch.testing.assert_close(x_ckpt.grad, expected_grad, atol=1e-5, rtol=1e-5)

    assert len(recorded) >= 2
    assert recorded[0] == [0], f"outer forward must discard 128B storage: {recorded}"
    assert all(
        entry == [128] for entry in recorded[1:]
    ), f"recomputation must preserve 128B storage: {recorded}"


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_non_reentrant_recompute_returned_graph(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    PyTorch checkpoint Rule 6: when a non-reentrant ``checkpoint(..., use_reentrant=False)``
    returns a newly built autograd graph (e.g. ``z.cos()``) whose backward runs in the
    outer backward pass, recomputation must preserve saved-view storages and remain
    compatible with outer backward (which invokes the original forward instance's hook).
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(73)
    p1_ref = torch.nn.Linear(8, 8, bias=False)
    p2_ref = torch.nn.Linear(8, 8, bias=False)
    p1, p2 = copy.deepcopy(p1_ref), copy.deepcopy(p2_ref)

    x_ref = torch.randn(4, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        h = p1_ref(inp)
        u = h.unsqueeze(1)
        z = F.linear(u, p2_ref.weight)
        return z.cos()

    def f_odc(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(p1, inp)
        u = h.unsqueeze(1)
        z = F.linear(u, p2.weight)
        d.discard_output_and_register_recompute(z)
        return z.cos()

    y_ref = f_ref(x_ref)
    y_ref.sum().backward()

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(f_odc, x_ckpt, use_reentrant=False)
        y_ckpt.sum().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((p1_ref, p1), (p2_ref, p2)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

    assert len(recorded) >= 2
    assert recorded[0] == [0], f"outer forward must discard 128B storage: {recorded}"
    assert all(
        entry == [128] for entry in recorded[1:]
    ), f"outer recomputation must preserve 128B storage: {recorded}"


@pytest.mark.parametrize(
    "wrapper_kind", ["plain", "closure", "callable", "partial", "wraps", "stale_direct_attr"]
)
@pytest.mark.parametrize("early_stop", [True, False])
def test_output_discard_checkpoint_history_of_past_hooks_does_not_trigger_recompute(
    wrapper_kind: str, early_stop: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    Recording past ``saved_tensors_hooks`` callbacks (including completed
    ``_recomputation_hook`` functions from earlier backward passes) in a
    ``history`` list captured by a closure/callable/partial delegating hook,
    wrapping a past ``_recomputation_hook`` with ``@functools.wraps`` (even
    while its completed checkpoint frame is still alive), or attaching a stale
    hook directly as a callable attribute must not cause subsequent normal
    forward passes to be misclassified as recomputation.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    torch.manual_seed(79)
    p1_ref = torch.nn.Linear(8, 8, bias=False)
    p2_ref = torch.nn.Linear(8, 8, bias=False)
    p1, p2 = copy.deepcopy(p1_ref), copy.deepcopy(p2_ref)

    history: List[Any] = []
    captured_recomp: List[Any] = []
    captured_wraps_hooks: List[Any] = []
    retained_frames: List[Any] = []

    class _PackProxyWithHistory:
        def __init__(self, inner_fn: Any, hist: List[Any]):
            self._inner_fn = inner_fn
            self.history = hist

        def __call__(self, t: torch.Tensor):
            self.history.append(self._inner_fn)
            return self._inner_fn(t)

    class _PackProxyWithStaleAttr:
        def __init__(self, inner_fn: Any, stale_hook: Any):
            self._inner_fn = inner_fn
            self.stale_hook = stale_hook

        def __call__(self, t: torch.Tensor):
            return self._inner_fn(t)

    def _delegate_pack_with_history(fn: Any, hist: List[Any], t: torch.Tensor):
        hist.append(fn)
        return fn(t)

    def _capture_if_recomp(fn: Any) -> None:
        if getattr(
            fn, "__module__", None
        ) == "torch.utils.checkpoint" and "_recomputation_hook" in getattr(fn, "__qualname__", ""):
            captured_recomp.append(fn)
            code = getattr(fn, "__code__", None)
            closure = getattr(fn, "__closure__", None)
            if code is not None and closure:
                freevars = dict(zip(code.co_freevars, closure))
                if "fn" in freevars:
                    fn = freevars["fn"].cell_contents
                    code = getattr(fn, "__code__", None)
                    closure = getattr(fn, "__closure__", None)
                if code is not None and closure:
                    freevars = dict(zip(code.co_freevars, closure))
                    if "target_frame_ref" in freevars:
                        frame = freevars["target_frame_ref"].cell_contents()
                        if frame is not None:
                            retained_frames.append(frame)

    def run_checkpoint_round(round_idx: int) -> None:
        recorded.clear()
        x_ref = torch.randn(4, 8, requires_grad=True)
        x_ckpt = x_ref.detach().clone().requires_grad_(True)

        def f_ref(inp: torch.Tensor) -> torch.Tensor:
            h = p1_ref(inp)
            u = h.unsqueeze(1)
            z = F.linear(u, p2_ref.weight)
            return z.cos()

        def f_body(inp: torch.Tensor) -> torch.Tensor:
            d = OutputDiscardCheckpoint()
            h = d.checkpoint(p1, inp)
            u = h.unsqueeze(1)
            z = F.linear(u, p2.weight)
            d.discard_output_and_register_recompute(z)
            return z.cos()

        def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
            top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
                False
            )
            assert top_hooks is not None
            prev_pack, prev_unpack = top_hooks
            history.append(prev_pack)
            _capture_if_recomp(prev_pack)

            if wrapper_kind == "plain":
                return f_body(inp)

            if wrapper_kind == "closure":

                def custom_pack(t: torch.Tensor):
                    history.append(prev_pack)
                    return prev_pack(t)

                custom_unpack = prev_unpack
            elif wrapper_kind == "callable":
                custom_pack = _PackProxyWithHistory(prev_pack, history)
                custom_unpack = prev_unpack
            elif wrapper_kind == "partial":
                custom_pack = functools.partial(_delegate_pack_with_history, prev_pack, history)
                custom_unpack = prev_unpack
            elif wrapper_kind == "wraps":

                @functools.wraps(prev_pack)
                def custom_pack(t: torch.Tensor):
                    return prev_pack(t)

                if getattr(
                    prev_pack, "__module__", None
                ) == "torch.utils.checkpoint" and "_recomputation_hook" in getattr(
                    prev_pack, "__qualname__", ""
                ):
                    captured_wraps_hooks.append(custom_pack)

                custom_unpack = prev_unpack
            else:
                assert wrapper_kind == "stale_direct_attr"
                stale = captured_recomp[-1] if captured_recomp else None
                custom_pack = _PackProxyWithStaleAttr(prev_pack, stale)
                custom_unpack = prev_unpack

            with torch.autograd.graph.saved_tensors_hooks(custom_pack, custom_unpack):
                return f_body(inp)

        y_ref = f_ref(x_ref)
        y_ref.sum().backward()

        with set_checkpoint_early_stop(early_stop):
            y_ckpt = checkpoint(wrapped_body, x_ckpt, use_reentrant=False)
            y_ckpt.sum().backward()

        torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
        assert x_ref.grad is not None and x_ckpt.grad is not None
        torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
        for m_ref, m_ckpt in ((p1_ref, p1), (p2_ref, p2)):
            assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
            torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

        assert recorded == [
            [0],
            [128],
        ], f"checkpoint round {round_idx} ({wrapper_kind}, early_stop={early_stop}): {recorded}"

    # Round 1: outer non-reentrant checkpoint captures past _recomputation_hook.
    run_checkpoint_round(1)
    assert len(captured_recomp) >= 1
    assert len(retained_frames) >= 1

    # Round 2: normal forward (no outer checkpoint) with a custom hook holding
    # the past _recomputation_hook in history / stale attribute / @functools.wraps.
    recorded.clear()
    x_ref_2 = torch.randn(4, 8, requires_grad=True)
    x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)

    def f_ref_2(inp: torch.Tensor) -> torch.Tensor:
        h = p1_ref(inp)
        u = h.unsqueeze(1)
        z = F.linear(u, p2_ref.weight)
        return z.cos()

    def f_body_2(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(p1, inp)
        u = h.unsqueeze(1)
        z = F.linear(u, p2.weight)
        d.discard_output_and_register_recompute(z)
        return z.cos()

    y_ref_2 = f_ref_2(x_ref_2)
    y_ref_2.sum().backward()

    past_recomp = captured_recomp[-1]
    if wrapper_kind == "plain":
        y_ckpt_2 = f_body_2(x_ckpt_2)
    elif wrapper_kind == "closure":

        def normal_pack_closure(t: torch.Tensor):
            history.append(past_recomp)
            return t

        with torch.autograd.graph.saved_tensors_hooks(normal_pack_closure, lambda t: t):
            y_ckpt_2 = f_body_2(x_ckpt_2)
    elif wrapper_kind == "callable":
        normal_pack_callable = _PackProxyWithHistory(lambda t: t, history)
        with torch.autograd.graph.saved_tensors_hooks(normal_pack_callable, lambda t: t):
            y_ckpt_2 = f_body_2(x_ckpt_2)
    elif wrapper_kind == "partial":
        normal_pack_partial = functools.partial(_delegate_pack_with_history, lambda t: t, history)
        with torch.autograd.graph.saved_tensors_hooks(normal_pack_partial, lambda t: t):
            y_ckpt_2 = f_body_2(x_ckpt_2)
    elif wrapper_kind == "wraps":

        @functools.wraps(past_recomp)
        def wrapped_past_recomp(t: torch.Tensor):
            return t

        assert len(captured_wraps_hooks) >= 1
        with torch.autograd.graph.saved_tensors_hooks(wrapped_past_recomp, lambda t: t):

            def f_body_2_with_wrapped_discard(inp: torch.Tensor) -> torch.Tensor:
                d = OutputDiscardCheckpoint()
                h = d.checkpoint(p1, inp)
                u = h.unsqueeze(1)
                z = F.linear(u, p2.weight)
                with torch.autograd.graph.saved_tensors_hooks(
                    captured_wraps_hooks[-1], lambda t: t
                ):
                    d.discard_output_and_register_recompute(z)
                return z.cos()

            y_ckpt_2 = f_body_2_with_wrapped_discard(x_ckpt_2)

        assert getattr(wrapped_past_recomp, "__module__", None) == "torch.utils.checkpoint"
        assert "_recomputation_hook" in getattr(wrapped_past_recomp, "__qualname__", "")
        assert odc_module._is_recomputation_pack_hook(wrapped_past_recomp) is False
        assert odc_module._extract_recompute_frame_and_gid(wrapped_past_recomp) is None
        assert odc_module._is_active_recomputation_pack_hook(wrapped_past_recomp) is False
        assert getattr(captured_wraps_hooks[-1], "__module__", None) == "torch.utils.checkpoint"
        assert "_recomputation_hook" in getattr(captured_wraps_hooks[-1], "__qualname__", "")
        assert odc_module._is_recomputation_pack_hook(captured_wraps_hooks[-1]) is False
        assert odc_module._is_active_recomputation_pack_hook(captured_wraps_hooks[-1]) is False
    else:
        assert wrapper_kind == "stale_direct_attr"
        normal_pack_stale = _PackProxyWithStaleAttr(lambda t: t, past_recomp)
        with torch.autograd.graph.saved_tensors_hooks(normal_pack_stale, lambda t: t):
            y_ckpt_2 = f_body_2(x_ckpt_2)

    y_ckpt_2.sum().backward()
    torch.testing.assert_close(y_ckpt_2, y_ref_2, atol=1e-6, rtol=1e-6)
    assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
    torch.testing.assert_close(x_ckpt_2.grad, x_ref_2.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [
        [0]
    ], f"normal round 2 ({wrapper_kind}, early_stop={early_stop}): {recorded}"

    # Round 3: subsequent outer checkpoint round with accumulated history.
    run_checkpoint_round(3)
    assert any(odc_module._extract_recompute_frame_and_gid(h) is not None for h in history)


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_with_unrelated_sparse_tensor(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    When ``selective_checkpointing_context_fn`` caches an unrelated sparse
    tensor (via ``aten.abs.default`` on ``x.detach().to_sparse().abs()``),
    ``OutputDiscardCheckpoint`` on a non-cached dense output must not crash
    with ``NotImplementedError: Cannot access storage of SparseTensorImpl`` and
    must still discard the dense output to 0 bytes during forward.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(83)
    p0_ref = torch.nn.Linear(8, 8, bias=False)
    p1_ref = torch.nn.Linear(8, 8, bias=False)
    p2_ref = torch.nn.Linear(8, 8, bias=False)
    p0, p1, p2 = (
        copy.deepcopy(p0_ref),
        copy.deepcopy(p1_ref),
        copy.deepcopy(p2_ref),
    )

    x_ref = torch.randn(4, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        mask = inp.detach().to_sparse().abs()
        c0 = p0_ref(inp)  # 1st aten.mm (cached by selective_checkpointing_context_fn)
        h = p1_ref(inp)  # 2nd aten.mm (recomputed by SAC -> eligible for ODC discard)
        u = h.unsqueeze(1)
        z = F.linear(u, p2_ref.weight)
        return z.cos().square().sum() + 0.01 * (c0.square().sum() + mask.to_dense().square().sum())

    def f_ckpt(inp: torch.Tensor) -> torch.Tensor:
        mask = inp.detach().to_sparse().abs()
        c0 = p0(inp)
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(p1, inp)
        u = h.unsqueeze(1)
        z = F.linear(u, p2.weight)
        d.discard_output_and_register_recompute(z)
        return z.cos().square().sum() + 0.01 * (c0.square().sum() + mask.to_dense().square().sum())

    y_ref = f_ref(x_ref)
    y_ref.backward()

    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            f_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=selective_checkpointing_context_fn,
        )
        y_ckpt.backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((p0_ref, p0), (p1_ref, p1), (p2_ref, p2)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

    assert len(recorded) >= 2
    assert recorded[0] == [0], f"forward must discard non-aliased dense output to 0B: {recorded}"
    assert all(
        entry == [128] for entry in recorded[1:]
    ), f"recomputation must preserve 128B storage: {recorded}"


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_sparse_shares_values_storage(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    When SAC caches a sparse tensor whose ``values`` tensor shares storage with
    an ``OutputDiscardCheckpoint`` dense output, ``_is_storage_cached_by_sac``
    must detect the storage alias and preserve the dense output storage during
    forward (``should_discard == False``).
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(89)
    p1_ref = torch.nn.Linear(8, 8, bias=False)
    p2_ref = torch.nn.Linear(8, 8, bias=False)
    p1, p2 = copy.deepcopy(p1_ref), copy.deepcopy(p2_ref)

    x_ref = torch.randn(4, 8, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)
    indices = torch.tensor([[0, 1], [0, 1]])

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        h = p1_ref(inp)
        s = torch.sparse_coo_tensor(indices, h.detach().reshape(-1)[:2], (4, 8))
        z = p2_ref(h)
        return z.cos().square().sum() + 0.01 * s.to_dense().square().sum()

    def f_ckpt(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(p1, inp)
        s = torch.sparse_coo_tensor(indices, h.detach().reshape(-1)[:2], (4, 8))
        z = p2(h)
        d.discard_output_and_register_recompute(z)
        return z.cos().square().sum() + 0.01 * s.to_dense().square().sum()

    y_ref = f_ref(x_ref)
    y_ref.backward()

    sac_sparse_ctor = functools.partial(
        create_selective_checkpoint_contexts,
        [torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors.default],
    )
    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            f_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=sac_sparse_ctor,
        )
        y_ckpt.backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((p1_ref, p1), (p2_ref, p2)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)

    assert len(recorded) >= 2
    assert all(
        entry == [128] for entry in recorded
    ), f"SAC-cached sparse tensor sharing values storage must preserve 128B dense storage: {recorded}"


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_jagged_shares_values_storage(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    When SAC caches a jagged nested tensor (``aten._nested_view_from_jagged``)
    whose underlying ``values()`` shares storage with an
    ``OutputDiscardCheckpoint`` dense output, ``_is_storage_cached_by_sac`` must
    detect the storage alias through the jagged buffer and preserve the 48B
    storage so SAC recomputation succeeds with exact gradient parity.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(93)
    x_ref = torch.randn(4, 3, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)
    offsets = torch.tensor([0, 2, 4])

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        h = torch.sin(inp)
        j = torch.nested.nested_tensor_from_jagged(h.detach(), offsets=offsets)
        v = j.values()
        z = h * v
        return z.cos()

    def f_ckpt(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        j = torch.nested.nested_tensor_from_jagged(h.detach(), offsets=offsets)
        v = j.values()
        v_nbytes = v.untyped_storage().nbytes()
        assert v_nbytes == 48
        z = h * v
        d.discard_output_and_register_recompute(z)
        return z.cos()

    y_ref = f_ref(x_ref)
    y_ref.sum().backward()

    sac_jagged_ctor = functools.partial(
        create_selective_checkpoint_contexts,
        [torch.ops.aten._nested_view_from_jagged.default],
    )
    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            f_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=sac_jagged_ctor,
        )
        y_ckpt.sum().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    assert len(recorded) >= 2
    assert all(
        entry == [48] for entry in recorded
    ), f"SAC-cached jagged tensor sharing values storage must preserve 48B dense storage: {recorded}"


def test_is_storage_cached_by_sac_handles_sparse_and_non_strided_tensors(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    ``_is_storage_cached_by_sac`` and ``OutputDiscardCheckpoint`` must handle
    sparse and jagged/nested cached tensors (both unrelated and sharing
    ``values`` storage with dense outputs, including ``_VersionWrapper`` and
    nested containers), 0-element dense outputs/views, and sparse outputs
    without raising ``NotImplementedError`` or mutating active SAC dispatch
    state.
    """
    assert odc_module._CachingTorchDispatchMode is not None

    class _FakeSACMode(odc_module._CachingTorchDispatchMode):
        def __init__(self, storage: Any):
            self.storage = storage

    torch.manual_seed(97)
    dense = torch.randn(4, 8)
    fresh_dense = torch.randn(4, 8)
    empty_dense = torch.empty(0, dtype=torch.float32)
    empty_view_of_dense = dense[:0]

    unrelated_sparse_coo = fresh_dense.detach().to_sparse().abs()
    unrelated_sparse_csr = fresh_dense.detach().to_sparse_csr()
    unrelated_jagged = torch.nested.nested_tensor(
        [torch.randn(2, 3), torch.randn(4, 3)], layout=torch.jagged
    )
    fresh_jagged = torch.nested.nested_tensor(
        [torch.randn(2, 3), torch.randn(3, 3)], layout=torch.jagged
    )
    shared_jagged = torch.nested.nested_tensor_from_jagged(
        dense.detach(), offsets=torch.tensor([0, 3, 4])
    )

    indices = torch.tensor([[0, 1], [0, 1]])
    shared_sparse_coo = torch.sparse_coo_tensor(indices, dense.reshape(-1)[:2], (4, 8))
    csr_template = dense.to_sparse_csr()
    shared_sparse_csr = torch.sparse_csr_tensor(
        csr_template.crow_indices(),
        csr_template.col_indices(),
        dense.reshape(-1),
        size=(4, 8),
    )

    # Verify jagged aliasing independently (both direct and _VersionWrapper) first.
    for jagged_entry in (
        {torch.ops.aten._nested_view_from_jagged.default: [shared_jagged]},
        {torch.ops.aten._nested_view_from_jagged.default: [_VersionWrapper(shared_jagged)]},
        {("jagged", 0): {0: [shared_jagged]}},
        {("jagged_wrapped", 1): {0: {"j": (_VersionWrapper(shared_jagged),)}}},
    ):
        fake_mode = _FakeSACMode(jagged_entry)
        with monkeypatch.context() as mp:
            mp.setattr(odc_module, "_get_current_dispatch_mode_stack", lambda m=fake_mode: [m])
            assert odc_module._is_storage_cached_by_sac(dense) is True
            assert odc_module._is_storage_cached_by_sac(fresh_dense) is False

    nested_cache = {
        "sparse_coo": [_VersionWrapper(shared_sparse_coo)],
        "sparse_csr": (_VersionWrapper(shared_sparse_csr),),
        "jagged": _VersionWrapper(shared_jagged),
        "unrelated_sparse": _VersionWrapper(unrelated_sparse_coo),
        "unrelated_jagged": _VersionWrapper(unrelated_jagged),
    }

    for fake_storage in (
        {
            torch.ops.aten.abs.default: [_VersionWrapper(unrelated_sparse_coo)],
            torch.ops.aten.values.default: [_VersionWrapper(unrelated_sparse_csr)],
            torch.ops.aten._nested_view_from_jagged.default: [_VersionWrapper(unrelated_jagged)],
            torch.ops.aten.stack.default: [nested_cache],
        },
        {
            ("abs", 0): {0: _VersionWrapper(unrelated_sparse_coo)},
            ("values", 1): {0: _VersionWrapper(unrelated_sparse_csr)},
            ("jagged", 2): {0: _VersionWrapper(unrelated_jagged)},
            ("nested", 3): {0: nested_cache},
        },
    ):
        fake_mode = _FakeSACMode(fake_storage)
        with monkeypatch.context() as mp:
            mp.setattr(odc_module, "_get_current_dispatch_mode_stack", lambda m=fake_mode: [m])

            # Unrelated dense output is not aliased despite sparse/jagged cached tensors.
            assert odc_module._is_storage_cached_by_sac(fresh_dense) is False
            # Dense output sharing values storage with cached sparse COO/CSR or jagged is detected.
            assert odc_module._is_storage_cached_by_sac(dense) is True
            # 0-element dense output does not alias unrelated cached tensors,
            # while a 0-element view of dense does.
            assert odc_module._is_storage_cached_by_sac(empty_dense) is False
            assert odc_module._is_storage_cached_by_sac(empty_view_of_dense) is True
            # Non-strided outputs themselves do not raise NotImplementedError in _is_storage_cached_by_sac.
            assert odc_module._is_storage_cached_by_sac(fresh_jagged) is False
            assert odc_module._is_storage_cached_by_sac(unrelated_jagged) is True
            assert odc_module._is_storage_cached_by_sac(shared_sparse_coo) is True

    # End-to-end OutputDiscardCheckpoint with sparse COO output and 0-element view output.
    x_sp = torch.randn(4, 8, requires_grad=True)
    d_sp = OutputDiscardCheckpoint()
    y_sp = d_sp.checkpoint(
        lambda inp: torch.sparse_coo_tensor(indices, inp.reshape(-1)[:2], (4, 8)),
        x_sp,
    )
    z_sp = y_sp.to_dense().square().sum() + x_sp.sum() * 0.0
    d_sp.discard_output_and_register_recompute(z_sp)
    z_sp.backward()
    assert x_sp.grad is not None

    base_ref = torch.randn(4, 8, requires_grad=True)
    base = base_ref.detach().clone().requires_grad_(True)
    y_empty_ref = (base_ref * 2.0)[:0]
    z_empty_ref = torch.cat([y_empty_ref, base_ref[:1]]).sum() + y_empty_ref.sum()
    z_empty_ref.backward()

    d_empty = OutputDiscardCheckpoint()
    y_empty = d_empty.checkpoint(lambda inp: (inp * 2.0)[:0], base)
    y_empty_nbytes_before = y_empty.untyped_storage().nbytes()
    assert y_empty_nbytes_before == 128
    z_empty = torch.cat([y_empty, base[:1]]).sum() + y_empty.sum()
    d_empty.discard_output_and_register_recompute(z_empty)
    y_empty_nbytes_after = y_empty.untyped_storage().nbytes()
    assert y_empty_nbytes_after == 128
    base_nbytes_after = base.untyped_storage().nbytes()
    assert base_nbytes_after == 128
    z_empty.backward()
    assert base_ref.grad is not None and base.grad is not None
    torch.testing.assert_close(base.grad, base_ref.grad, atol=1e-6, rtol=1e-6)

    # Under real active _CachingTorchDispatchMode instances holding sparse or jagged tensors,
    # scanning SAC storage must not mutate mode.storage or mode.func_counter.
    assert odc_module._get_current_dispatch_mode_stack is not None
    x_sac = torch.randn(4, 8, requires_grad=True)
    sac_state_checks: List[bool] = []

    def _check_real_sac_state(inp: torch.Tensor) -> torch.Tensor:
        mask = inp.detach().to_sparse().abs()
        h = inp * 2.0
        modes_before = [
            (len(m.storage), dict(m.func_counter) if hasattr(m, "func_counter") else None)
            for m in odc_module._get_current_dispatch_mode_stack()
            if isinstance(m, odc_module._CachingTorchDispatchMode)
        ]
        assert odc_module._is_storage_cached_by_sac(h) is False
        modes_after = [
            (len(m.storage), dict(m.func_counter) if hasattr(m, "func_counter") else None)
            for m in odc_module._get_current_dispatch_mode_stack()
            if isinstance(m, odc_module._CachingTorchDispatchMode)
        ]
        sac_state_checks.append(bool(modes_before) and modes_after == modes_before)
        return h.sum() + mask.to_dense().sum()

    y_sac = checkpoint(
        _check_real_sac_state,
        x_sac,
        use_reentrant=False,
        context_fn=selective_checkpointing_context_fn,
    )
    y_sac.backward()
    assert sac_state_checks and all(sac_state_checks)

    x_sac_j = torch.randn(4, 3, requires_grad=True)
    sac_jagged_state_checks: List[bool] = []

    def _check_real_sac_jagged_state(inp: torch.Tensor) -> torch.Tensor:
        j = torch.nested.nested_tensor_from_jagged(inp.detach(), offsets=torch.tensor([0, 2, 4]))
        modes_before = [
            (len(m.storage), dict(m.func_counter) if hasattr(m, "func_counter") else None)
            for m in odc_module._get_current_dispatch_mode_stack()
            if isinstance(m, odc_module._CachingTorchDispatchMode)
        ]
        assert odc_module._is_storage_cached_by_sac(inp) is True
        modes_after = [
            (len(m.storage), dict(m.func_counter) if hasattr(m, "func_counter") else None)
            for m in odc_module._get_current_dispatch_mode_stack()
            if isinstance(m, odc_module._CachingTorchDispatchMode)
        ]
        sac_jagged_state_checks.append(bool(modes_before) and modes_after == modes_before)
        return inp.sum() + j.values().sum() * 0.0

    y_sac_j = checkpoint(
        _check_real_sac_jagged_state,
        x_sac_j,
        use_reentrant=False,
        context_fn=functools.partial(
            create_selective_checkpoint_contexts,
            [torch.ops.aten._nested_view_from_jagged.default],
        ),
    )
    y_sac_j.backward()
    assert sac_jagged_state_checks and all(sac_jagged_state_checks)


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_custom_hook_with_dead_weakref_proxy_attr(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    A custom callable ``pack_hook`` carrying a dead ``weakref.proxy`` attribute
    (e.g. ``p.old = weakref.proxy(lambda t: t)``) must not trigger
    ``ReferenceError`` during ``discard_output_and_register_recompute`` either
    standalone or under outer non-reentrant checkpoint recomputation.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(101)
    p1_ref = torch.nn.Linear(8, 8, bias=False)
    p2_ref = torch.nn.Linear(8, 8, bias=False)
    p1, p2 = copy.deepcopy(p1_ref), copy.deepcopy(p2_ref)

    def _make_dead_proxy() -> Any:
        def _ephemeral(t: torch.Tensor) -> torch.Tensor:
            return t

        return weakref.proxy(_ephemeral)

    class _PackWithDeadProxy:
        def __init__(self, inner_fn: Any, dead_proxy: Any):
            self._inner_fn = inner_fn
            self.old = dead_proxy

        def __call__(self, t: torch.Tensor) -> torch.Tensor:
            return self._inner_fn(t)

    def run_fn(inp: torch.Tensor, w1: torch.nn.Linear, w2: torch.nn.Linear) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(w1, inp)
        u = h.unsqueeze(1)
        z = F.linear(u, w2.weight)
        d.discard_output_and_register_recompute(z)
        return z.cos()

    # Case 1: standalone saved_tensors_hooks without outer checkpoint.
    x_ref_1 = torch.randn(4, 8, requires_grad=True)
    x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)
    y_ref_1 = run_fn(x_ref_1, p1_ref, p2_ref)
    y_ref_1.sum().backward()

    recorded.clear()
    dead_proxy_1 = _make_dead_proxy()
    gc.collect()
    pack_hook_1 = _PackWithDeadProxy(lambda t: t, dead_proxy_1)
    with torch.autograd.graph.saved_tensors_hooks(pack_hook_1, lambda t: t):
        y_ckpt_1 = run_fn(x_ckpt_1, p1, p2)
    y_ckpt_1.sum().backward()

    torch.testing.assert_close(y_ckpt_1, y_ref_1, atol=1e-6, rtol=1e-6)
    assert x_ref_1.grad is not None and x_ckpt_1.grad is not None
    torch.testing.assert_close(x_ckpt_1.grad, x_ref_1.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((p1_ref, p1), (p2_ref, p2)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [[0]], f"standalone forward must discard 128B storage: {recorded}"

    # Case 2: inside outer non-reentrant checkpoint with early_stop=True/False.
    x_ref_2 = torch.randn(4, 8, requires_grad=True)
    x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
    y_ref_2 = run_fn(x_ref_2, p1_ref, p2_ref)
    y_ref_2.sum().backward()
    recorded.clear()

    def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert top_hooks is not None
        prev_pack, prev_unpack = top_hooks
        pack_hook_2 = _PackWithDeadProxy(prev_pack, _make_dead_proxy())
        gc.collect()
        with torch.autograd.graph.saved_tensors_hooks(pack_hook_2, prev_unpack):
            return run_fn(inp, p1, p2)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt_2 = checkpoint(wrapped_body, x_ckpt_2, use_reentrant=False)
        y_ckpt_2.sum().backward()

    torch.testing.assert_close(y_ckpt_2, y_ref_2, atol=1e-6, rtol=1e-6)
    assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
    torch.testing.assert_close(x_ckpt_2.grad, x_ref_2.grad, atol=1e-6, rtol=1e-6)
    for m_ref, m_ckpt in ((p1_ref, p1), (p2_ref, p2)):
        assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
        torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [
        [0],
        [128],
    ], f"outer checkpoint forward/recompute storage mismatch: {recorded}"


def test_output_discard_checkpoint_cross_thread_active_recompute_hook_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    An active ``_recomputation_hook`` running on another thread and attached as
    an unused attribute on the current thread's custom ``pack_hook`` must not
    misclassify the current thread's normal forward as recomputation, and
    ``_is_active_recomputation_pack_hook`` must fail closed on
    ``@functools.wraps`` wrappers and completed recomputation hooks.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    torch.manual_seed(103)
    p1_ref = torch.nn.Linear(8, 8, bias=False)
    p2_ref = torch.nn.Linear(8, 8, bias=False)
    p1, p2 = copy.deepcopy(p1_ref), copy.deepcopy(p2_ref)

    recomp_entered = threading.Event()
    allow_recomp_finish = threading.Event()
    bg_hook_holder: List[Any] = []
    bg_errors: List[BaseException] = []

    def bg_worker(x_bg: torch.Tensor) -> None:
        try:

            def bg_fn(inp: torch.Tensor) -> torch.Tensor:
                top_hooks: Tuple[
                    Any, Any
                ] | None = torch._C._autograd._top_saved_tensors_default_hooks(False)
                if (
                    top_hooks is not None
                    and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
                    and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
                ):
                    bg_hook_holder.append(top_hooks[0])
                    recomp_entered.set()
                    assert allow_recomp_finish.wait(timeout=30.0)
                return (inp * 2.0).cos()

            y_bg = checkpoint(bg_fn, x_bg, use_reentrant=False)
            y_bg.sum().backward()
        except BaseException as exc:  # pragma: no cover - propagated below
            bg_errors.append(exc)
            recomp_entered.set()

    x_bg = torch.randn(4, 8, requires_grad=True)
    worker = threading.Thread(target=bg_worker, args=(x_bg,), daemon=True)
    worker.start()
    try:
        assert recomp_entered.wait(timeout=30.0)
        assert len(bg_hook_holder) == 1
        live_bg_hook = bg_hook_holder[0]

        # Main thread normal forward with live_bg_hook attached as an unused attribute
        # must still discard storage to 0 bytes.
        class _PackWithOtherThreadHook:
            def __init__(self, other_hook: Any):
                self.other_thread_hook = other_hook

            def __call__(self, t: torch.Tensor) -> torch.Tensor:
                return t

        x_ref = torch.randn(4, 8, requires_grad=True)
        x_ckpt = x_ref.detach().clone().requires_grad_(True)

        def run_fn(inp: torch.Tensor, w1: torch.nn.Linear, w2: torch.nn.Linear) -> torch.Tensor:
            d = OutputDiscardCheckpoint()
            h = d.checkpoint(w1, inp)
            u = h.unsqueeze(1)
            z = F.linear(u, w2.weight)
            d.discard_output_and_register_recompute(z)
            return z.cos()

        y_ref = run_fn(x_ref, p1_ref, p2_ref)
        y_ref.sum().backward()

        recorded.clear()
        with torch.autograd.graph.saved_tensors_hooks(
            _PackWithOtherThreadHook(live_bg_hook), lambda t: t
        ):
            y_ckpt = run_fn(x_ckpt, p1, p2)
        y_ckpt.sum().backward()

        torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
        assert x_ref.grad is not None and x_ckpt.grad is not None
        torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
        for m_ref, m_ckpt in ((p1_ref, p1), (p2_ref, p2)):
            assert m_ref.weight.grad is not None and m_ckpt.weight.grad is not None
            torch.testing.assert_close(m_ckpt.weight.grad, m_ref.weight.grad, atol=1e-6, rtol=1e-6)
        assert recorded == [[0]], f"main thread forward must still discard 128B storage: {recorded}"

        # Confirm the background thread's hook genuinely belongs to an in-flight recomputation.
        assert odc_module._is_active_recomputation_pack_hook(live_bg_hook) is True

        # Fail-closed check: a @functools.wraps wrapper around a live _recomputation_hook
        # copies __module__ and __qualname__ but is defined outside torch.utils.checkpoint -> False.
        @functools.wraps(live_bg_hook)
        def wrapped_live_hook(t: torch.Tensor) -> torch.Tensor:
            return t

        assert getattr(wrapped_live_hook, "__module__", None) == "torch.utils.checkpoint"
        assert "_recomputation_hook" in getattr(wrapped_live_hook, "__qualname__", "")
        assert odc_module._is_recomputation_pack_hook(wrapped_live_hook) is False
        assert odc_module._extract_recompute_frame_and_gid(wrapped_live_hook) is None
        assert odc_module._is_active_recomputation_pack_hook(wrapped_live_hook) is False
    finally:
        allow_recomp_finish.set()
        worker.join(timeout=30.0)

    assert not worker.is_alive()
    assert not bg_errors, f"background worker failed: {bg_errors}"
    # After the background thread completes recomputation, its hook is no longer active.
    assert odc_module._is_active_recomputation_pack_hook(bg_hook_holder[0]) is False


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_wraps_dead_weakref_proxy_recomp_hook(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    A custom ``pack_hook`` created with ``fn = weakref.proxy(prev_recomp)`` and
    ``@functools.wraps(fn)`` whose target ``_recomputation_hook`` has already
    been garbage-collected (confirmed via ``weakref.ref``) must not raise
    ``ReferenceError`` during ``discard_output_and_register_recompute``
    (standalone or stacked above an active outer non-reentrant checkpoint
    recomputation). Also verify a distinct live-proxy wrapper case.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    captured_recomp: List[Any] = []
    x_seed = torch.randn(4, 3, requires_grad=True)

    def _capture_recomp(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        if (
            top_hooks is not None
            and type(getattr(top_hooks[0], "__module__", None)) is str
            and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
            and type(getattr(top_hooks[0], "__qualname__", None)) is str
            and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
        ):
            captured_recomp.append(top_hooks[0])
        return (inp * 2.0).cos()

    for _ in range(4):
        checkpoint(_capture_recomp, x_seed, use_reentrant=False).sum().backward()
    assert len(captured_recomp) >= 4

    def _make_wrapped_proxy_hook(
        target_hook: Any, fallback: Any = None
    ) -> Tuple[Any, weakref.ReferenceType[Any]]:
        target_ref: weakref.ReferenceType[Any] = weakref.ref(target_hook)
        fn = weakref.proxy(target_hook)

        @functools.wraps(fn)
        def spoofed_pack(t: torch.Tensor) -> torch.Tensor:
            try:
                return fn(t)
            except ReferenceError:
                return fallback(t) if fallback is not None else t

        return spoofed_pack, target_ref

    def run_fn(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    # Case 1: standalone forward with a confirmed GC'd historical hook
    # (48B output storage must be discarded to 0B without ReferenceError).
    torch.manual_seed(107)
    x_ref_1 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)
    y_ref_1 = run_fn(x_ref_1)
    y_ref_1.sum().backward()

    recorded.clear()
    target_1 = captured_recomp.pop()
    spoofed_1, target_ref_1 = _make_wrapped_proxy_hook(target_1)
    del target_1
    gc.collect()
    assert target_ref_1() is None
    with pytest.raises(ReferenceError):
        _ = bool(spoofed_1.__wrapped__)
    assert type(getattr(spoofed_1, "__module__", None)) is str
    assert getattr(spoofed_1, "__module__", None) == "torch.utils.checkpoint"
    assert type(getattr(spoofed_1, "__qualname__", None)) is str
    assert "_recomputation_hook" in getattr(spoofed_1, "__qualname__", "")
    assert odc_module._is_recomputation_pack_hook(spoofed_1) is False
    assert odc_module._extract_recompute_frame_and_gid(spoofed_1) is None
    assert odc_module._is_active_recomputation_pack_hook(spoofed_1) is False

    with torch.autograd.graph.saved_tensors_hooks(spoofed_1, lambda t: t):
        y_ckpt_1 = run_fn(x_ckpt_1)
    y_ckpt_1.sum().backward()

    torch.testing.assert_close(y_ckpt_1, y_ref_1, atol=1e-6, rtol=1e-6)
    assert x_ref_1.grad is not None and x_ckpt_1.grad is not None
    torch.testing.assert_close(x_ckpt_1.grad, x_ref_1.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [[0]], f"standalone forward must discard 48B storage: {recorded}"

    # Case 2: confirmed GC'd dead-proxy @functools.wraps hook stacked above a
    # real outer non-reentrant checkpoint's active hook stack (48B discarded on
    # forward, 48B preserved on recomputation, no ReferenceError).
    x_ref_2 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
    y_ref_2 = run_fn(x_ref_2)
    y_ref_2.sum().backward()
    recorded.clear()

    target_2 = captured_recomp.pop()
    outer_pack_holder: List[Any] = []

    def _delegate_to_outer(t: torch.Tensor) -> torch.Tensor:
        return outer_pack_holder[0](t)

    spoofed_dead_over_outer, target_ref_2 = _make_wrapped_proxy_hook(
        target_2, fallback=_delegate_to_outer
    )
    del target_2
    gc.collect()
    assert target_ref_2() is None
    with pytest.raises(ReferenceError):
        _ = bool(spoofed_dead_over_outer.__wrapped__)

    def wrapped_dead_body(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert top_hooks is not None
        prev_pack, prev_unpack = top_hooks
        outer_pack_holder[:] = [prev_pack]
        assert target_ref_2() is None
        assert odc_module._is_recomputation_pack_hook(spoofed_dead_over_outer) is False
        assert odc_module._is_torch_dynamo_disable_wrapper(spoofed_dead_over_outer) is False
        assert odc_module._extract_recompute_frame_and_gid(spoofed_dead_over_outer) is None
        assert odc_module._is_active_recomputation_pack_hook(spoofed_dead_over_outer) is False
        with torch.autograd.graph.saved_tensors_hooks(spoofed_dead_over_outer, prev_unpack):
            return run_fn(inp)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt_2 = checkpoint(wrapped_dead_body, x_ckpt_2, use_reentrant=False)
        y_ckpt_2.sum().backward()

    torch.testing.assert_close(y_ckpt_2, y_ref_2, atol=1e-6, rtol=1e-6)
    assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
    torch.testing.assert_close(x_ckpt_2.grad, x_ref_2.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [
        [0],
        [48],
    ], f"outer checkpoint (dead proxy) forward/recompute 48B storage mismatch: {recorded}"

    # Case 3: distinct live weakref.proxy(prev_pack) wrapper stacked above an
    # active outer non-reentrant checkpoint hook stack.
    x_ref_3 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_3 = x_ref_3.detach().clone().requires_grad_(True)
    y_ref_3 = run_fn(x_ref_3)
    y_ref_3.sum().backward()
    recorded.clear()

    def wrapped_live_body(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert top_hooks is not None
        prev_pack, prev_unpack = top_hooks
        spoofed_live, live_ref = _make_wrapped_proxy_hook(prev_pack)
        assert live_ref() is not None
        assert odc_module._is_recomputation_pack_hook(spoofed_live) is False
        with torch.autograd.graph.saved_tensors_hooks(spoofed_live, prev_unpack):
            return run_fn(inp)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt_3 = checkpoint(wrapped_live_body, x_ckpt_3, use_reentrant=False)
        y_ckpt_3.sum().backward()

    torch.testing.assert_close(y_ckpt_3, y_ref_3, atol=1e-6, rtol=1e-6)
    assert x_ref_3.grad is not None and x_ckpt_3.grad is not None
    torch.testing.assert_close(x_ckpt_3.grad, x_ref_3.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [
        [0],
        [48],
    ], f"outer checkpoint (live proxy) forward/recompute 48B storage mismatch: {recorded}"


def test_output_discard_checkpoint_fn_closure_with_other_thread_recomp_hook(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    A custom ``pack_hook`` storing another thread's live ``_recomputation_hook``
    in a closure freevar named ``fn`` (both plain and with ``@functools.wraps``)
    must not be misclassified as active recomputation on the current thread:
    (a) standalone forward must discard 48B storage to 0B;
    (b) under a current-thread outer non-reentrant checkpoint, stack scanning
        must continue past the custom hook and detect the outer recomputation
        hook beneath it to preserve 48B storage.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    torch.manual_seed(109)

    recomp_entered = threading.Event()
    allow_recomp_finish = threading.Event()
    bg_hook_holder: List[Any] = []
    bg_errors: List[BaseException] = []

    def bg_worker(x_bg: torch.Tensor) -> None:
        try:

            def bg_fn(inp: torch.Tensor) -> torch.Tensor:
                top_hooks: Tuple[
                    Any, Any
                ] | None = torch._C._autograd._top_saved_tensors_default_hooks(False)
                if (
                    top_hooks is not None
                    and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
                    and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
                ):
                    bg_hook_holder.append(top_hooks[0])
                    recomp_entered.set()
                    assert allow_recomp_finish.wait(timeout=30.0)
                return (inp * 2.0).cos()

            y_bg = checkpoint(bg_fn, x_bg, use_reentrant=False)
            y_bg.sum().backward()
        except BaseException as exc:  # pragma: no cover - propagated below
            bg_errors.append(exc)
            recomp_entered.set()

    x_bg = torch.randn(4, 3, requires_grad=True)
    worker = threading.Thread(target=bg_worker, args=(x_bg,), daemon=True)
    worker.start()
    try:
        assert recomp_entered.wait(timeout=30.0)
        assert len(bg_hook_holder) == 1
        live_bg_hook = bg_hook_holder[0]

        def _make_plain_fn_closure(other_hook: Any, delegate: Any = None) -> Any:
            fn = other_hook

            def pack_hook(t: torch.Tensor) -> torch.Tensor:
                _ = fn
                return delegate(t) if delegate is not None else t

            return pack_hook

        def _make_wraps_fn_closure(other_hook: Any, delegate: Any = None) -> Any:
            fn = other_hook

            @functools.wraps(fn)
            def pack_hook(t: torch.Tensor) -> torch.Tensor:
                _ = fn
                return delegate(t) if delegate is not None else t

            return pack_hook

        def run_fn(inp: torch.Tensor) -> torch.Tensor:
            d = OutputDiscardCheckpoint()
            h = d.checkpoint(torch.sin, inp)
            z = h * 2.0
            d.discard_output_and_register_recompute(z)
            return z.cos()

        for factory in (_make_plain_fn_closure, _make_wraps_fn_closure):
            pack_hook = factory(live_bg_hook)
            assert odc_module._is_recomputation_pack_hook(pack_hook) is False
            assert odc_module._extract_recompute_frame_and_gid(pack_hook) is None
            assert odc_module._is_active_recomputation_pack_hook(pack_hook) is False

            # (a) Standalone forward: must not misclassify; 48B discarded to 0B.
            x_ref_1 = torch.randn(4, 3, requires_grad=True)
            x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)
            y_ref_1 = run_fn(x_ref_1)
            y_ref_1.sum().backward()

            recorded.clear()
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
                y_ckpt_1 = run_fn(x_ckpt_1)
            y_ckpt_1.sum().backward()

            torch.testing.assert_close(y_ckpt_1, y_ref_1, atol=1e-6, rtol=1e-6)
            assert x_ref_1.grad is not None and x_ckpt_1.grad is not None
            torch.testing.assert_close(x_ckpt_1.grad, x_ref_1.grad, atol=1e-6, rtol=1e-6)
            assert recorded == [[0]], f"standalone 48B forward must discard to 0B: {recorded}"

            # (b) Under current-thread outer non-reentrant checkpoint: stack scan
            # continues past pack_hook and preserves 48B during recomputation.
            for early_stop in (True, False):
                x_ref_2 = torch.randn(4, 3, requires_grad=True)
                x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
                y_ref_2 = run_fn(x_ref_2)
                y_ref_2.sum().backward()
                recorded.clear()

                def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
                    top_hooks: Tuple[
                        Any, Any
                    ] | None = torch._C._autograd._top_saved_tensors_default_hooks(False)
                    assert top_hooks is not None
                    prev_pack, prev_unpack = top_hooks
                    inner_pack = factory(live_bg_hook, prev_pack)
                    with torch.autograd.graph.saved_tensors_hooks(inner_pack, prev_unpack):
                        return run_fn(inp)

                with set_checkpoint_early_stop(early_stop):
                    y_ckpt_2 = checkpoint(wrapped_body, x_ckpt_2, use_reentrant=False)
                    y_ckpt_2.sum().backward()

                torch.testing.assert_close(y_ckpt_2, y_ref_2, atol=1e-6, rtol=1e-6)
                assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
                torch.testing.assert_close(x_ckpt_2.grad, x_ref_2.grad, atol=1e-6, rtol=1e-6)
                assert recorded == [
                    [0],
                    [48],
                ], f"outer checkpoint 48B mismatch (early_stop={early_stop}): {recorded}"

        # Direct weakref.proxy passed as pack_hook also fails closed cleanly.
        proxy_to_live = weakref.proxy(live_bg_hook)
        assert odc_module._is_recomputation_pack_hook(proxy_to_live) is False
        assert odc_module._extract_recompute_frame_and_gid(proxy_to_live) is None
        assert odc_module._is_active_recomputation_pack_hook(proxy_to_live) is False
    finally:
        allow_recomp_finish.set()
        worker.join(timeout=30.0)

    assert not worker.is_alive()
    assert not bg_errors, f"background worker failed: {bg_errors}"


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_dead_weakref_proxy_metadata(
    early_stop: bool, force_python_fallback: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    A custom ``pack_hook`` whose ``__module__`` (or ``__qualname__`` /
    ``_torchdynamo_disable``) is a dead ``weakref.proxy`` or a non-exact ``str``
    subclass must fail closed without raising ``ReferenceError`` or invoking
    custom comparison methods, allowing standalone forward discard (48B -> 0B)
    and allowing stack scanning to reach an active outer non-reentrant
    ``_recomputation_hook`` beneath it (preserving 48B on recomputation).
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    class _Tag(str):
        pass

    class _PoisonStr(str):
        def __eq__(self, other: object) -> bool:
            raise AssertionError("must not compare non-exact str with ==")

        def __ne__(self, other: object) -> bool:
            raise AssertionError("must not compare non-exact str with !=")

        def __contains__(self, item: object) -> bool:
            raise AssertionError("must not run __contains__ on non-exact str")

        __hash__ = str.__hash__

    def _attach_dead_module_proxy(fn: Any, delegate: Any = None) -> Any:
        tag = _Tag("torch.utils.checkpoint")
        fn.__module__ = weakref.proxy(tag)
        del tag
        gc.collect()
        with pytest.raises(ReferenceError):
            _ = bool(fn.__module__)
        return fn

    def _make_plain_pack(delegate: Any = None) -> Any:
        def custom_pack(t: torch.Tensor) -> torch.Tensor:
            return delegate(t) if delegate is not None else t

        return custom_pack

    # Direct fail-closed checks for dead proxies and non-exact str metadata.
    dead_mod_pack = _attach_dead_module_proxy(_make_plain_pack())
    assert odc_module._is_recomputation_pack_hook(dead_mod_pack) is False
    assert odc_module._is_torch_dynamo_disable_wrapper(dead_mod_pack) is False
    assert odc_module._extract_recompute_frame_and_gid(dead_mod_pack) is None
    assert odc_module._is_active_recomputation_pack_hook(dead_mod_pack) is False

    dead_disable_pack = _make_plain_pack()
    disable_tag = _Tag("true")
    dead_disable_pack._torchdynamo_disable = weakref.proxy(disable_tag)
    del disable_tag
    gc.collect()
    with pytest.raises(ReferenceError):
        _ = bool(dead_disable_pack._torchdynamo_disable)
    assert odc_module._is_torch_dynamo_disable_wrapper(dead_disable_pack) is False
    assert odc_module._extract_recompute_frame_and_gid(dead_disable_pack) is None

    poison_pack = _make_plain_pack()
    poison_pack.__module__ = _PoisonStr("torch.utils.checkpoint")
    assert odc_module._is_recomputation_pack_hook(poison_pack) is False
    poison_pack.__module__ = "torch.utils.checkpoint"
    poison_pack.__qualname__ = _PoisonStr("_recomputation_hook.__init__.<locals>.pack_hook")
    assert odc_module._is_recomputation_pack_hook(poison_pack) is False
    assert odc_module._extract_recompute_frame_and_gid(poison_pack) is None
    assert odc_module._is_active_recomputation_pack_hook(poison_pack) is False
    assert (
        odc_module._matches_source_file(
            _PoisonStr(checkpoint_mod.__file__), frozenset({checkpoint_mod.__file__}), ()
        )
        is False
    )

    def run_fn(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    # Case 1: standalone forward (48B output storage discarded to 0B without ReferenceError).
    torch.manual_seed(113)
    x_ref_1 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)
    y_ref_1 = run_fn(x_ref_1)
    y_ref_1.sum().backward()

    recorded.clear()
    with torch.autograd.graph.saved_tensors_hooks(dead_mod_pack, lambda t: t):
        y_ckpt_1 = run_fn(x_ckpt_1)
    y_ckpt_1.sum().backward()

    torch.testing.assert_close(y_ckpt_1, y_ref_1, atol=1e-6, rtol=1e-6)
    assert x_ref_1.grad is not None and x_ckpt_1.grad is not None
    torch.testing.assert_close(x_ckpt_1.grad, x_ref_1.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [[0]], f"standalone forward must discard 48B storage: {recorded}"

    # Case 2: stacked above an active outer non-reentrant checkpoint recomputation
    # hook (stack scan must skip dead_mod_pack without ReferenceError and preserve 48B).
    x_ref_2 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
    y_ref_2 = run_fn(x_ref_2)
    y_ref_2.sum().backward()
    recorded.clear()

    def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert top_hooks is not None
        prev_pack, prev_unpack = top_hooks
        stacked_pack = _attach_dead_module_proxy(_make_plain_pack(prev_pack))
        assert odc_module._is_recomputation_pack_hook(stacked_pack) is False
        with torch.autograd.graph.saved_tensors_hooks(stacked_pack, prev_unpack):
            return run_fn(inp)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt_2 = checkpoint(wrapped_body, x_ckpt_2, use_reentrant=False)
        y_ckpt_2.sum().backward()

    torch.testing.assert_close(y_ckpt_2, y_ref_2, atol=1e-6, rtol=1e-6)
    assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
    torch.testing.assert_close(x_ckpt_2.grad, x_ref_2.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [
        [0],
        [48],
    ], f"outer checkpoint forward/recompute 48B storage mismatch: {recorded}"


def test_recomputation_hook_source_spec_cache_invalidation_and_zero_hot_lstat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    Warmed source-path caches must execute zero ``os.path.realpath`` /
    ``os.path.isdir`` / ``os.lstat`` calls on the hot path, immediately refresh
    when ``checkpoint_mod.__file__`` is monkeypatched, and fail closed when
    ``checkpoint_mod.__file__`` is a dead ``weakref.proxy`` or non-exact ``str``.
    """
    captured_recomp: List[Any] = []
    x_seed = torch.randn(4, 3, requires_grad=True)

    def _capture_recomp(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        if (
            top_hooks is not None
            and type(getattr(top_hooks[0], "__module__", None)) is str
            and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
            and type(getattr(top_hooks[0], "__qualname__", None)) is str
            and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
        ):
            captured_recomp.append(top_hooks[0])
        return (inp * 2.0).cos()

    checkpoint(_capture_recomp, x_seed, use_reentrant=False).sum().backward()
    assert len(captured_recomp) >= 1
    recomp_hook = captured_recomp[0]
    raw_inner = getattr(recomp_hook, "__wrapped__", recomp_hook)
    assert type(raw_inner) is types.FunctionType

    # Warm caches before counting filesystem calls.
    assert odc_module._is_recomputation_pack_hook(raw_inner) is True
    assert odc_module._extract_recompute_frame_and_gid(recomp_hook) is not None
    _ = odc_module._is_in_non_reentrant_ac_recomputation()

    counts = {"realpath": 0, "isdir": 0, "lstat": 0, "stat": 0, "getcwd": 0}
    orig_realpath = os.path.realpath
    orig_isdir = os.path.isdir
    orig_lstat = os.lstat
    orig_stat = os.stat
    orig_getcwd = os.getcwd

    def _count_realpath(*args: Any, **kwargs: Any) -> Any:
        counts["realpath"] += 1
        return orig_realpath(*args, **kwargs)

    def _count_isdir(*args: Any, **kwargs: Any) -> Any:
        counts["isdir"] += 1
        return orig_isdir(*args, **kwargs)

    def _count_lstat(*args: Any, **kwargs: Any) -> Any:
        counts["lstat"] += 1
        return orig_lstat(*args, **kwargs)

    def _count_stat(*args: Any, **kwargs: Any) -> Any:
        counts["stat"] += 1
        return orig_stat(*args, **kwargs)

    def _count_getcwd() -> str:
        counts["getcwd"] += 1
        return orig_getcwd()

    with monkeypatch.context() as mp:
        mp.setattr(os.path, "realpath", _count_realpath)
        mp.setattr(os.path, "isdir", _count_isdir)
        mp.setattr(os, "lstat", _count_lstat)
        mp.setattr(os, "stat", _count_stat)
        mp.setattr(os, "getcwd", _count_getcwd)
        for _ in range(20):
            assert odc_module._is_recomputation_pack_hook(raw_inner) is True
            _ = odc_module._is_torch_dynamo_disable_wrapper(recomp_hook)
            assert odc_module._extract_recompute_frame_and_gid(recomp_hook) is not None
            _ = odc_module._is_in_non_reentrant_ac_recomputation()

    assert counts == {"realpath": 0, "isdir": 0, "lstat": 0, "stat": 0, "getcwd": 0}

    # Monkeypatching checkpoint_mod.__file__ must immediately refresh both specs.
    fake_root = tmp_path / "torch"
    fake_ckpt_dir = fake_root / "utils" / "checkpoint"
    fake_ckpt_dir.mkdir(parents=True)
    fake_ckpt_file = fake_root / "utils" / "checkpoint.py"
    fake_ckpt_file.write_text("# stub\n")
    fake_inner_file = str(fake_ckpt_dir / "sub.py")
    fake_relocated_inner = types.FunctionType(
        raw_inner.__code__.replace(co_filename=fake_inner_file),
        raw_inner.__globals__,
        raw_inner.__name__,
        None,
        raw_inner.__closure__,
    )
    fake_relocated_inner.__module__ = "torch.utils.checkpoint"
    fake_relocated_inner.__qualname__ = raw_inner.__qualname__

    orig_ckpt_file = checkpoint_mod.__file__
    assert type(orig_ckpt_file) is str
    assert odc_module._is_recomputation_pack_hook(fake_relocated_inner) is False

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_mod, "__file__", str(fake_ckpt_file))
        ckpt_files, _ = odc_module._get_checkpoint_source_spec()
        dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
        assert odc_module._abspath_source_path(str(fake_ckpt_file)) in ckpt_files
        assert odc_module._abspath_source_path(orig_ckpt_file) not in ckpt_files
        assert (
            odc_module._abspath_source_path(str(fake_root / "_dynamo" / "eval_frame.py"))
            in dynamo_files
        )

        mp.setattr(checkpoint_mod, "__file__", str(fake_ckpt_dir / "__init__.py"))
        _, ckpt_dirs = odc_module._get_checkpoint_source_spec()
        assert any(fake_inner_file.startswith(prefix) for prefix in ckpt_dirs)
        assert odc_module._is_recomputation_pack_hook(fake_relocated_inner) is True

        # Lazy import / monkeypatch of torch._dynamo submodules also refreshes cache.
        fake_eval_frame_file = tmp_path / "custom_eval_frame.py"
        fake_eval_frame_file.write_text("# stub\n")
        fake_eval_mod = types.ModuleType("torch._dynamo.eval_frame")
        fake_eval_mod.__file__ = str(fake_eval_frame_file)
        mp.setitem(odc_module.sys.modules, "torch._dynamo.eval_frame", fake_eval_mod)
        refreshed_dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
        assert odc_module._abspath_source_path(str(fake_eval_frame_file)) in refreshed_dynamo_files

    # Restored checkpoint_mod.__file__ immediately restores original spec.
    assert odc_module._is_recomputation_pack_hook(fake_relocated_inner) is False
    assert odc_module._is_recomputation_pack_hook(raw_inner) is True

    # Dead weakref.proxy or non-exact str on checkpoint_mod.__file__ fails closed safely.
    class _Tag(str):
        pass

    class _PoisonStr(str):
        def __eq__(self, other: object) -> bool:
            raise AssertionError("must not compare non-exact str")

        __hash__ = str.__hash__

    with monkeypatch.context() as mp:
        tag = _Tag(str(fake_ckpt_file))
        mp.setattr(checkpoint_mod, "__file__", weakref.proxy(tag))
        del tag
        gc.collect()
        assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
        assert odc_module._is_recomputation_pack_hook(raw_inner) is False

        mp.setattr(checkpoint_mod, "__file__", _PoisonStr(orig_ckpt_file))
        assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
        assert odc_module._is_recomputation_pack_hook(raw_inner) is False


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_relative_dynamo_paths_across_chdir(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    When ``torch._dynamo.eval_frame.__file__`` or ``torch._dynamo.disable``'s
    ``co_filename`` is a relative path while ``checkpoint_mod.__file__`` stays
    absolute, warming the source-spec cache in dir A and then calling
    ``os.chdir(B)`` (where both A and B contain ``alternate.py``) must refresh
    the dynamo source spec to B's ``alternate.py``, preserve 48B storage during
    outer non-reentrant recomputation under ``early_stop=True/False`` with
    bit-exact gradients, and capture ``os.getcwd()`` at most once per
    authentication check.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    alt_a = dir_a / "alternate.py"
    alt_b = dir_b / "alternate.py"
    alt_a.write_text("# dir_a alternate\n")
    alt_b.write_text("# dir_b alternate\n")
    alt_a_abs = os.path.abspath(str(alt_a))
    alt_b_abs = os.path.abspath(str(alt_b))

    import torch._dynamo as dynamo_mod
    import torch._dynamo.eval_frame as eval_frame_mod

    orig_cwd = os.getcwd()
    assert type(checkpoint_mod.__file__) is str and os.path.isabs(checkpoint_mod.__file__)

    def _clear_path_caches() -> None:
        for cache_name in (
            "_build_checkpoint_source_spec",
            "_build_dynamo_disable_source_spec",
            "_normalize_abs_source_path_cached",
            "_abspath_abs_source_path_cached",
        ):
            cached_fn = getattr(odc_module, cache_name, None)
            if cached_fn is not None and hasattr(cached_fn, "cache_clear"):
                cached_fn.cache_clear()

    def _make_rel_disable_fn() -> Any:
        def fake_disable(fn: Any = None, *args: Any, **kwargs: Any) -> Any:
            return fn

        fn_obj: Any = types.FunctionType(
            fake_disable.__code__.replace(co_filename="alternate.py"),
            fake_disable.__globals__,
            fake_disable.__name__,
            None,
            fake_disable.__closure__,
        )
        fn_obj._torchdynamo_disable = True
        return fn_obj

    def run_fn(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    try:
        _clear_path_caches()

        # Case 1: relative torch._dynamo.eval_frame.__file__ with real torch._dynamo.disable
        with monkeypatch.context() as mp:
            mp.setattr(eval_frame_mod, "__file__", "alternate.py")
            os.chdir(dir_a)
            _ = odc_module._get_dynamo_disable_source_spec()

            os.chdir(dir_b)
            # End-to-end outer non-reentrant checkpoint after chdir(A -> B).
            torch.manual_seed(201)
            x_ref = torch.randn(4, 3, requires_grad=True)
            x_ckpt = x_ref.detach().clone().requires_grad_(True)
            y_ref = run_fn(x_ref)
            y_ref.sum().backward()

            recorded.clear()
            with set_checkpoint_early_stop(early_stop):
                y_ckpt = checkpoint(run_fn, x_ckpt, use_reentrant=False)
                y_ckpt.sum().backward()

            assert torch.equal(y_ckpt, y_ref)
            assert x_ref.grad is not None and x_ckpt.grad is not None
            assert torch.equal(x_ckpt.grad, x_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], f"chdir(A->B) outer checkpoint 48B mismatch (early_stop={early_stop}): {recorded}"

            files_b, _ = odc_module._get_dynamo_disable_source_spec()
            assert os.path.abspath("alternate.py") in files_b
            assert alt_b_abs in files_b
            assert alt_a_abs not in files_b

            os.chdir(dir_a)
            files_a, _ = odc_module._get_dynamo_disable_source_spec()
            assert alt_a_abs in files_a
            assert alt_b_abs not in files_a

        # Case 2: relative disable.__code__.co_filename ("alternate.py") + hook with
        # relative co_filename ("alternate.py") after warming in A and chdir(A -> B),
        # verified while the checkpoint frame is live during recomputation.
        case2_results: dict[str, Any] = {}
        x_seed = torch.randn(4, 3, requires_grad=True)

        def _verify_live_recomp(inp: torch.Tensor) -> torch.Tensor:
            top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
                False
            )
            if (
                top_hooks is not None
                and type(getattr(top_hooks[0], "__module__", None)) is str
                and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
                and type(getattr(top_hooks[0], "__qualname__", None)) is str
                and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
            ):
                real_recomp_hook = top_hooks[0]
                raw_inner = getattr(real_recomp_hook, "__wrapped__", None)
                has_dynamo_wrapper = type(raw_inner) is types.FunctionType
                if has_dynamo_wrapper:
                    rel_recomp_hook: Any = types.FunctionType(
                        real_recomp_hook.__code__.replace(co_filename="alternate.py"),
                        real_recomp_hook.__globals__,
                        real_recomp_hook.__name__,
                        None,
                        real_recomp_hook.__closure__,
                    )
                    rel_recomp_hook.__module__ = real_recomp_hook.__module__
                    rel_recomp_hook.__qualname__ = real_recomp_hook.__qualname__
                    rel_recomp_hook.__wrapped__ = raw_inner
                    rel_recomp_hook._torchdynamo_disable = True
                else:
                    rel_recomp_hook = types.FunctionType(
                        real_recomp_hook.__code__.replace(co_filename="alternate.py"),
                        real_recomp_hook.__globals__,
                        real_recomp_hook.__name__,
                        None,
                        real_recomp_hook.__closure__,
                    )
                    rel_recomp_hook.__module__ = real_recomp_hook.__module__
                    rel_recomp_hook.__qualname__ = real_recomp_hook.__qualname__
                with monkeypatch.context() as mp_check:
                    if has_dynamo_wrapper:
                        mp_check.setattr(eval_frame_mod, "__file__", "alternate.py")
                        mp_check.setattr(dynamo_mod, "disable", _make_rel_disable_fn())
                    else:
                        # Reached on PyTorch 2.10/2.11 where pack_hook is unwrapped.
                        mp_check.setattr(checkpoint_mod, "__file__", "alternate.py")
                    _clear_path_caches()

                    case2_results["has_dynamo_wrapper"] = has_dynamo_wrapper
                    case2_results["is_wrapper"] = odc_module._is_torch_dynamo_disable_wrapper(
                        rel_recomp_hook
                    )
                    case2_results["is_pack"] = odc_module._is_recomputation_pack_hook(
                        rel_recomp_hook
                    )
                    case2_results["extracted"] = odc_module._extract_recompute_frame_and_gid(
                        rel_recomp_hook
                    )
                    case2_results["active"] = odc_module._is_active_recomputation_pack_hook(
                        rel_recomp_hook
                    )

                    getcwd_calls = 0
                    real_getcwd = os.getcwd

                    def _counting_getcwd() -> str:
                        nonlocal getcwd_calls
                        getcwd_calls += 1
                        return real_getcwd()

                    with monkeypatch.context() as mp_cwd:
                        mp_cwd.setattr(os, "getcwd", _counting_getcwd)
                        case2_results[
                            "extracted_once"
                        ] = odc_module._extract_recompute_frame_and_gid(rel_recomp_hook)
                    case2_results["getcwd_calls"] = getcwd_calls
                    _clear_path_caches()
            return (inp * 2.0).cos()

        os.chdir(dir_a)
        with monkeypatch.context() as mp_spec:
            mp_spec.setattr(eval_frame_mod, "__file__", "alternate.py")
            mp_spec.setattr(dynamo_mod, "disable", _make_rel_disable_fn())
            files_rel_a, _ = odc_module._get_dynamo_disable_source_spec()
        assert alt_a_abs in files_rel_a
        case2_results.clear()
        checkpoint(_verify_live_recomp, x_seed, use_reentrant=False).sum().backward()
        if case2_results["has_dynamo_wrapper"]:
            assert case2_results["is_wrapper"] is True
        else:
            assert case2_results["is_pack"] is True
        assert case2_results["extracted"] is not None
        assert case2_results["extracted"][0] is not None
        assert case2_results["active"] is True
        assert case2_results["extracted_once"] is not None
        assert case2_results["extracted_once"][0] is not None
        assert (
            case2_results["getcwd_calls"] == 1
        ), f"expected exactly 1 os.getcwd() call in dir A, got {case2_results['getcwd_calls']}"

        os.chdir(dir_b)
        with monkeypatch.context() as mp_spec:
            mp_spec.setattr(eval_frame_mod, "__file__", "alternate.py")
            mp_spec.setattr(dynamo_mod, "disable", _make_rel_disable_fn())
            files_rel_b, _ = odc_module._get_dynamo_disable_source_spec()
        assert alt_b_abs in files_rel_b
        assert alt_a_abs not in files_rel_b
        case2_results.clear()
        checkpoint(_verify_live_recomp, x_seed, use_reentrant=False).sum().backward()
        if case2_results["has_dynamo_wrapper"]:
            assert case2_results["is_wrapper"] is True
        else:
            assert case2_results["is_pack"] is True
        assert case2_results["extracted"] is not None
        assert case2_results["extracted"][0] is not None
        assert case2_results["active"] is True
        assert case2_results["extracted_once"] is not None
        assert case2_results["extracted_once"][0] is not None
        assert (
            case2_results["getcwd_calls"] == 1
        ), f"expected exactly 1 os.getcwd() call in dir B, got {case2_results['getcwd_calls']}"
    finally:
        os.chdir(orig_cwd)
        _clear_path_caches()


def test_recomputation_hook_source_spec_concurrent_chdir_no_poisoning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    Interleaved two-thread ``os.chdir`` must never poison directory A's cached
    source spec with directory B's resolved paths, and a single
    ``_extract_recompute_frame_and_gid`` call must reuse one captured ``cwd``
    snapshot across all internal checks even if the process cwd changes mid-call.
    """
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    ckpt_a = dir_a / "rel_ckpt.py"
    ckpt_b = dir_b / "rel_ckpt.py"
    alt_a = dir_a / "alternate.py"
    alt_b = dir_b / "alternate.py"
    only_a_ckpt = dir_a / "only_in_a_ckpt.py"
    for f in (ckpt_a, ckpt_b, alt_a, alt_b, only_a_ckpt):
        f.write_text("# stub\n")

    ckpt_a_abs = os.path.abspath(str(ckpt_a))
    ckpt_b_abs = os.path.abspath(str(ckpt_b))
    alt_a_abs = os.path.abspath(str(alt_a))
    alt_b_abs = os.path.abspath(str(alt_b))

    import torch._dynamo.eval_frame as eval_frame_mod

    orig_cwd = os.getcwd()
    orig_getcwd = os.getcwd
    orig_chdir = os.chdir

    def _clear_path_caches() -> None:
        for cache_name in (
            "_build_checkpoint_source_spec",
            "_build_dynamo_disable_source_spec",
            "_normalize_abs_source_path_cached",
            "_abspath_abs_source_path_cached",
        ):
            cached_fn = getattr(odc_module, cache_name, None)
            if cached_fn is not None and hasattr(cached_fn, "cache_clear"):
                cached_fn.cache_clear()

    try:
        # Part 1: Deterministic two-thread barrier races for both checkpoint and
        # dynamo source specs. Thread 1 captures cwd=A in key construction, then
        # pauses while Thread 2 chdirs to B and populates B's cache entry; Thread 1
        # then builds and caches A's entry while process cwd is B. Key A must
        # retain A's resolved paths and never be poisoned by B.
        orig_ckpt_file = checkpoint_mod.__file__
        orig_eval_file = eval_frame_mod.__file__

        def _run_barrier_race(getter: Any, file_a_abs: str, file_b_abs: str, label: str) -> None:
            t1_captured_a = threading.Event()
            t2_finished_b = threading.Event()
            t1_ident: List[int] = []
            thread_errors: List[BaseException] = []
            results: dict[str, Any] = {}

            def _racing_getcwd() -> str:
                captured = orig_getcwd()
                if t1_ident and threading.get_ident() == t1_ident[0] and not t1_captured_a.is_set():
                    t1_captured_a.set()
                    assert t2_finished_b.wait(timeout=10.0)
                return captured

            def _worker_t1() -> None:
                try:
                    t1_ident.append(threading.get_ident())
                    results["t1"] = getter()
                except BaseException as exc:  # pragma: no cover - propagated below
                    thread_errors.append(exc)
                    t1_captured_a.set()

            def _worker_t2() -> None:
                try:
                    assert t1_captured_a.wait(timeout=10.0)
                    orig_chdir(dir_b)
                    results["t2"] = getter()
                except BaseException as exc:  # pragma: no cover - propagated below
                    thread_errors.append(exc)
                finally:
                    t2_finished_b.set()

            with monkeypatch.context() as mp:
                mp.setattr(os, "getcwd", _racing_getcwd)
                worker1 = threading.Thread(target=_worker_t1, daemon=True)
                worker2 = threading.Thread(target=_worker_t2, daemon=True)
                worker1.start()
                worker2.start()
                worker1.join(timeout=15.0)
                worker2.join(timeout=15.0)
            assert not worker1.is_alive() and not worker2.is_alive()
            assert not thread_errors, f"concurrent chdir worker failed ({label}): {thread_errors}"

            # While process cwd is B, B's cached entry must contain B's file only.
            assert file_b_abs in results["t2"][0], f"{label}: t2 missing B"
            assert file_a_abs not in results["t2"][0], f"{label}: t2 poisoned by A"

            # Thread 1 captured A before chdir, so its result must contain A's file only.
            assert file_a_abs in results["t1"][0], f"{label}: t1 poisoned by B"
            assert file_b_abs not in results["t1"][0], f"{label}: t1 missing A"

            # Switching back to A must hit A's unpolluted cache entry.
            orig_chdir(dir_a)
            files_a, _ = getter()
            assert file_a_abs in files_a and file_b_abs not in files_a, f"{label}: cache A poisoned"
            orig_chdir(dir_b)
            files_b, _ = getter()
            assert file_b_abs in files_b and file_a_abs not in files_b, f"{label}: cache B poisoned"

        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", "rel_ckpt.py")
            mp.setattr(eval_frame_mod, "__file__", "alternate.py")
            _clear_path_caches()
            os.chdir(dir_a)
            _run_barrier_race(
                odc_module._get_checkpoint_source_spec,
                ckpt_a_abs,
                ckpt_b_abs,
                "checkpoint_rel_ckpt",
            )

        with monkeypatch.context() as mp:
            # Keep checkpoint_mod.__file__ absolute while eval_frame.__file__ is relative.
            mp.setattr(checkpoint_mod, "__file__", orig_ckpt_file)
            mp.setattr(eval_frame_mod, "__file__", "alternate.py")
            _clear_path_caches()
            os.chdir(dir_a)
            _run_barrier_race(
                odc_module._get_dynamo_disable_source_spec,
                alt_a_abs,
                alt_b_abs,
                "dynamo_rel_eval_frame_abs_ckpt",
            )

        with monkeypatch.context() as mp:
            # Also race with both checkpoint_mod.__file__ and eval_frame.__file__ relative.
            mp.setattr(checkpoint_mod, "__file__", "rel_ckpt.py")
            mp.setattr(eval_frame_mod, "__file__", "alternate.py")
            _clear_path_caches()
            os.chdir(dir_a)
            _run_barrier_race(
                odc_module._get_dynamo_disable_source_spec,
                alt_a_abs,
                alt_b_abs,
                "dynamo_rel_eval_frame_rel_ckpt",
            )

        # Part 2: Single-call cwd snapshot invariance inside _extract_recompute_frame_and_gid.
        # Even if os.chdir(dir_b) runs immediately after os.getcwd() returns dir_a on
        # the first call, all subsequent checks within the same call reuse dir_a (and
        # os.getcwd() is called exactly once) while the checkpoint frame is live.
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", orig_ckpt_file)
            mp.setattr(eval_frame_mod, "__file__", orig_eval_file)
            _clear_path_caches()

            part2_results: dict[str, Any] = {}
            x_seed = torch.randn(4, 3, requires_grad=True)

            def _verify_live_snapshot(inp: torch.Tensor) -> torch.Tensor:
                top_hooks: Tuple[
                    Any, Any
                ] | None = torch._C._autograd._top_saved_tensors_default_hooks(False)
                if (
                    top_hooks is not None
                    and type(getattr(top_hooks[0], "__module__", None)) is str
                    and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
                    and type(getattr(top_hooks[0], "__qualname__", None)) is str
                    and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
                ):
                    real_recomp_hook = top_hooks[0]
                    raw_inner = getattr(real_recomp_hook, "__wrapped__", None)
                    if type(raw_inner) is types.FunctionType:
                        relocated_inner: Any = types.FunctionType(
                            raw_inner.__code__.replace(co_filename=str(only_a_ckpt)),
                            raw_inner.__globals__,
                            raw_inner.__name__,
                            None,
                            raw_inner.__closure__,
                        )
                        relocated_inner.__module__ = raw_inner.__module__
                        relocated_inner.__qualname__ = raw_inner.__qualname__

                        def _rebind_cell(cell: Any) -> Any:
                            if cell.cell_contents is raw_inner:
                                return (lambda: relocated_inner).__closure__[0]  # type: ignore[index]
                            return cell

                        rebound_closure = tuple(
                            _rebind_cell(cell) for cell in (real_recomp_hook.__closure__ or ())
                        )
                        relocated_hook: Any = types.FunctionType(
                            real_recomp_hook.__code__.replace(co_filename="alternate.py"),
                            real_recomp_hook.__globals__,
                            real_recomp_hook.__name__,
                            None,
                            rebound_closure,
                        )
                        relocated_hook.__module__ = real_recomp_hook.__module__
                        relocated_hook.__qualname__ = real_recomp_hook.__qualname__
                        relocated_hook.__wrapped__ = relocated_inner
                        relocated_hook._torchdynamo_disable = True
                        mp.setattr(checkpoint_mod, "__file__", "only_in_a_ckpt.py")
                        mp.setattr(eval_frame_mod, "__file__", "alternate.py")
                    else:
                        relocated_hook = types.FunctionType(
                            real_recomp_hook.__code__.replace(co_filename=str(only_a_ckpt)),
                            real_recomp_hook.__globals__,
                            real_recomp_hook.__name__,
                            None,
                            real_recomp_hook.__closure__,
                        )
                        relocated_hook.__module__ = real_recomp_hook.__module__
                        relocated_hook.__qualname__ = real_recomp_hook.__qualname__
                        mp.setattr(checkpoint_mod, "__file__", "only_in_a_ckpt.py")
                    _clear_path_caches()
                    orig_chdir(dir_a)

                    getcwd_calls = 0

                    def _chdir_after_first_getcwd() -> str:
                        nonlocal getcwd_calls
                        getcwd_calls += 1
                        captured = orig_getcwd()
                        if getcwd_calls == 1:
                            orig_chdir(dir_b)
                        return captured

                    with monkeypatch.context() as mp_cwd:
                        mp_cwd.setattr(os, "getcwd", _chdir_after_first_getcwd)
                        extracted = odc_module._extract_recompute_frame_and_gid(relocated_hook)
                    part2_results["getcwd_calls"] = getcwd_calls
                    part2_results["extracted"] = extracted
                    orig_chdir(dir_a)
                    part2_results["active"] = odc_module._is_active_recomputation_pack_hook(
                        relocated_hook
                    )
                    _clear_path_caches()
                return (inp * 2.0).cos()

            checkpoint(_verify_live_snapshot, x_seed, use_reentrant=False).sum().backward()
            assert (
                part2_results["getcwd_calls"] == 1
            ), f"expected single cwd snapshot, got {part2_results['getcwd_calls']}"
            assert (
                part2_results["extracted"] is not None and part2_results["extracted"][0] is not None
            )
            assert part2_results["active"] is True
    finally:
        os.chdir(orig_cwd)
        _clear_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
def test_output_discard_checkpoint_embedded_nul_source_paths_fail_closed(
    early_stop: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    Exact ``str`` paths containing embedded NUL bytes (``"\\x00"``) in
    ``co_filename``, ``checkpoint_mod.__file__``, ``torch._dynamo.*.__file__``,
    or ``torch._dynamo.disable.__code__.co_filename`` must be rejected cleanly
    as non-matching / skipped without raising ``ValueError``.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    orig_ckpt_file = checkpoint_mod.__file__
    assert type(orig_ckpt_file) is str

    import torch._dynamo as dynamo_mod
    import torch._dynamo.eval_frame as eval_frame_mod

    captured_recomp: List[Any] = []
    x_seed = torch.randn(4, 3, requires_grad=True)

    def _capture_recomp(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        if (
            top_hooks is not None
            and type(getattr(top_hooks[0], "__module__", None)) is str
            and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
            and type(getattr(top_hooks[0], "__qualname__", None)) is str
            and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
        ):
            captured_recomp.append(top_hooks[0])
        return (inp * 2.0).cos()

    checkpoint(_capture_recomp, x_seed, use_reentrant=False).sum().backward()
    assert len(captured_recomp) >= 1
    real_recomp_hook = captured_recomp[0]
    raw_inner = getattr(real_recomp_hook, "__wrapped__", real_recomp_hook)
    assert type(raw_inner) is types.FunctionType

    # Direct NUL-byte rejection in _matches_source_file.
    for nul_path in ("/tmp/bad\x00file.py", "bad\x00file.py", "\x00"):
        assert odc_module._matches_source_file(nul_path, frozenset({orig_ckpt_file}), ()) is False

    # Direct NUL-byte rejection in source-spec builders and hook authenticators.
    def _make_nul_disable(nul_file: str) -> Any:
        def fake_disable(fn: Any = None, *args: Any, **kwargs: Any) -> Any:
            return fn

        fn_obj: Any = types.FunctionType(
            fake_disable.__code__.replace(co_filename=nul_file),
            fake_disable.__globals__,
            fake_disable.__name__,
            None,
            fake_disable.__closure__,
        )
        fn_obj._torchdynamo_disable = True
        return fn_obj

    for nul_path in ("/tmp/bad\x00file.py", "bad\x00file.py"):
        nul_hook: Any = types.FunctionType(
            raw_inner.__code__.replace(co_filename=nul_path),
            raw_inner.__globals__,
            raw_inner.__name__,
            None,
            raw_inner.__closure__,
        )
        nul_hook.__module__ = "torch.utils.checkpoint"
        nul_hook.__qualname__ = raw_inner.__qualname__
        nul_disable_hook: Any = types.FunctionType(
            raw_inner.__code__.replace(co_filename=nul_path),
            raw_inner.__globals__,
            "_fn",
            None,
            raw_inner.__closure__,
        )
        nul_disable_hook._torchdynamo_disable = True

        assert odc_module._is_recomputation_pack_hook(nul_hook) is False
        assert odc_module._is_torch_dynamo_disable_wrapper(nul_disable_hook) is False
        assert odc_module._extract_recompute_frame_and_gid(nul_hook) is None
        assert odc_module._is_active_recomputation_pack_hook(nul_hook) is False

        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", nul_path)
            mp.setattr(eval_frame_mod, "__file__", nul_path)
            mp.setattr(dynamo_mod, "disable", _make_nul_disable(nul_path))
            assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
            _ = odc_module._get_dynamo_disable_source_spec()
            assert odc_module._is_recomputation_pack_hook(raw_inner) is False

    # Valid checkpoint_mod.__file__ with NUL-only dynamo paths must skip dynamo
    # entries cleanly (never raising ValueError or invoking os.getcwd()).
    getcwd_calls = 0
    orig_getcwd = os.getcwd

    def _count_getcwd() -> str:
        nonlocal getcwd_calls
        getcwd_calls += 1
        return orig_getcwd()

    with monkeypatch.context() as mp:
        mp.setattr(eval_frame_mod, "__file__", "bad\x00eval_frame.py")
        mp.setattr(dynamo_mod, "disable", _make_nul_disable("bad\x00disable.py"))
        mp.setattr(os, "getcwd", _count_getcwd)
        dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
        assert odc_module._abspath_source_path(orig_ckpt_file) not in dynamo_files
        assert getcwd_calls == 0

    # End-to-end: (a) NUL checkpoint_mod.__file__ fails closed cleanly (48B -> 0B);
    # (b) custom hook with NUL co_filename stacked above outer recomputation is
    # skipped without ValueError so 48B is preserved during recomputation.
    def run_fn(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    torch.manual_seed(211)
    x_ref_1 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)
    y_ref_1 = run_fn(x_ref_1)
    y_ref_1.sum().backward()

    recorded.clear()
    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_mod, "__file__", "/tmp/bad\x00ckpt.py")
        y_ckpt_1 = run_fn(x_ckpt_1)
        y_ckpt_1.sum().backward()
    assert torch.equal(y_ckpt_1, y_ref_1)
    assert x_ref_1.grad is not None and x_ckpt_1.grad is not None
    assert torch.equal(x_ckpt_1.grad, x_ref_1.grad)
    assert recorded == [[0]]

    x_ref_2 = torch.randn(4, 3, requires_grad=True)
    x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
    y_ref_2 = run_fn(x_ref_2)
    y_ref_2.sum().backward()
    recorded.clear()

    def wrapped_body(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        assert top_hooks is not None
        prev_pack, prev_unpack = top_hooks

        def delegating_pack(t: torch.Tensor) -> torch.Tensor:
            return prev_pack(t)

        delegating_pack.__code__ = delegating_pack.__code__.replace(
            co_name="pack_hook", co_filename="bad\x00delegating.py"
        )
        delegating_pack.__module__ = "torch.utils.checkpoint"
        delegating_pack.__qualname__ = "_recomputation_hook.__init__.<locals>.pack_hook"
        assert odc_module._is_recomputation_pack_hook(delegating_pack) is False
        with torch.autograd.graph.saved_tensors_hooks(delegating_pack, prev_unpack):
            return run_fn(inp)

    with set_checkpoint_early_stop(early_stop):
        y_ckpt_2 = checkpoint(wrapped_body, x_ckpt_2, use_reentrant=False)
        y_ckpt_2.sum().backward()

    assert torch.equal(y_ckpt_2, y_ref_2)
    assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
    assert torch.equal(x_ckpt_2.grad, x_ref_2.grad)
    assert recorded == [
        [0],
        [48],
    ], f"NUL co_filename stacked hook mismatch (early_stop={early_stop}): {recorded}"


def _clear_source_path_caches() -> None:
    for cache_name in (
        "_build_checkpoint_source_spec",
        "_build_dynamo_disable_source_spec",
        "_normalize_abs_source_path_cached",
        "_abspath_abs_source_path_cached",
    ):
        cached_fn = getattr(odc_module, cache_name, None)
        if cached_fn is not None and hasattr(cached_fn, "cache_clear"):
            cached_fn.cache_clear()


def _compile_rel_disable_shim(rel_filename: str, delegate: Any) -> Any:
    """
    Build a real ``@functools.wraps(torch._dynamo.disable(lambda t: t))`` shim
    whose ``__code__.co_filename`` is ``rel_filename`` (relative), delegating
    saved-tensor packing to ``delegate``.
    """
    import torch._dynamo as dynamo_mod

    ns: dict[str, Any] = {
        "functools": functools,
        "torch": torch,
        "delegate": delegate,
    }
    source = (
        "base_pack = torch._dynamo.disable(lambda t: t)\n"
        "@functools.wraps(base_pack)\n"
        "def shim(t):\n"
        "    return delegate(t)\n"
    )
    exec(compile(source, rel_filename, "exec"), ns)
    shim_fn = ns["shim"]
    assert dynamo_mod.disable is not None
    return shim_fn


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_deleted_cwd_fail_closed(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    When the process current working directory is removed while relative-path
    hooks (``@functools.wraps(torch._dynamo.disable(...))`` with ``"<stdin>"``
    or a relative ``co_filename``, or a spoofed relative-path
    ``_recomputation_hook``) are active, ``OutputDiscardCheckpoint`` must fail
    closed without raising ``FileNotFoundError``:

    1. Standalone forward discards 48B storage to 0B and backward restores 48B
       with bit-exact gradients once a valid working directory is restored.
    2. Under an outer non-reentrant ``checkpoint(..., use_reentrant=False)``
       with two stacked hooks (outer real recomputation + top relative-path
       hook), the top relative hook is skipped cleanly and stack scanning still
       reaches the outer real recomputation hook to preserve 48B storage under
       both ``early_stop=True`` and ``early_stop=False``.
    3. The ``python -`` stdin reproducer succeeds end-to-end.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)
    orig_cwd = os.getcwd()

    def run_fn(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    # Case 1: standalone forward with relative co_filename + @functools.wraps(pack)
    # while cwd is deleted at discard time (both `z = h.square()` and `run_fn`).
    for rel_name in ("<stdin>", "rel_shim.py"):
        torch.manual_seed(221)
        x_ref = torch.randn(4, 3, requires_grad=True)
        x_ckpt = x_ref.detach().clone().requires_grad_(True)
        d_ref = OutputDiscardCheckpoint()
        z_ref = d_ref.checkpoint(torch.sin, x_ref).square()
        d_ref.discard_output_and_register_recompute(z_ref)
        z_ref.sum().backward()

        recorded.clear()
        with torch.autograd.graph.saved_tensors_hooks(
            _compile_rel_disable_shim(rel_name, lambda t: t), lambda t: t
        ):
            d = OutputDiscardCheckpoint()
            h = d.checkpoint(torch.sin, x_ckpt)
            z = h.square()
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    os.chdir(tmp_dir)
                d.discard_output_and_register_recompute(z)
                h_nbytes = h.untyped_storage().nbytes()
            finally:
                os.chdir(orig_cwd)
        assert h_nbytes == 0, f"standalone deleted-cwd ({rel_name}) expected 0B, got {h_nbytes}"
        z.sum().backward()
        restored_nbytes = h.untyped_storage().nbytes()
        assert restored_nbytes == 48
        assert torch.equal(z, z_ref)
        assert x_ref.grad is not None and x_ckpt.grad is not None
        assert torch.equal(x_ckpt.grad, x_ref.grad)
        assert recorded == [[0]]

    # Case 2: real outer non-reentrant recomputation (absolute paths) with two
    # stacked hooks: top relative-co_filename @functools.wraps(pack) shim AND
    # top relative-co_filename spoofed _recomputation_hook pack_hook, while cwd
    # is deleted during recomputation.
    for variant in ("wraps_stdin", "wraps_rel", "spoof_recomp_rel"):
        torch.manual_seed(223)
        x_ref_2 = torch.randn(4, 3, requires_grad=True)
        x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
        y_ref_2 = run_fn(x_ref_2)
        y_ref_2.sum().backward()
        recorded.clear()

        def wrapped_body(inp: torch.Tensor, variant: str = variant) -> torch.Tensor:
            top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
                False
            )
            assert top_hooks is not None
            prev_pack, prev_unpack = top_hooks

            if variant == "spoof_recomp_rel":

                def delegating_pack(t: torch.Tensor) -> torch.Tensor:
                    return prev_pack(t)

                delegating_pack.__code__ = delegating_pack.__code__.replace(
                    co_name="pack_hook", co_filename="rel_spoof_recomp.py"
                )
                delegating_pack.__module__ = "torch.utils.checkpoint"
                delegating_pack.__qualname__ = "_recomputation_hook.__init__.<locals>.pack_hook"
                top_pack = delegating_pack
            elif variant == "wraps_stdin":
                top_pack = _compile_rel_disable_shim("<stdin>", prev_pack)
            else:
                top_pack = _compile_rel_disable_shim("rel_shim.py", prev_pack)

            with torch.autograd.graph.saved_tensors_hooks(top_pack, prev_unpack):
                d = OutputDiscardCheckpoint()
                h = d.checkpoint(torch.sin, inp)
                z = h * 2.0
                try:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        os.chdir(tmp_dir)
                    d.discard_output_and_register_recompute(z)
                finally:
                    os.chdir(orig_cwd)
                return z.cos()

        with set_checkpoint_early_stop(early_stop):
            y_ckpt_2 = checkpoint(wrapped_body, x_ckpt_2, use_reentrant=False)
            y_ckpt_2.sum().backward()

        assert torch.equal(y_ckpt_2, y_ref_2)
        assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
        assert torch.equal(x_ckpt_2.grad, x_ref_2.grad)
        assert recorded == [
            [0],
            [48],
        ], f"deleted-cwd stacked outer recomputation mismatch ({variant}, early_stop={early_stop}): {recorded}"

    # Case 3: direct `python -` stdin reproducer (co_filename == "<stdin>"),
    # covering both standalone forward discard and outer non-reentrant
    # recomputation under `early_stop=True/False`.
    if not force_python_fallback:
        src_dir = str(Path(odc_module.__file__).resolve().parents[2])
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
        script = (
            "import functools, os, tempfile, torch\n"
            "from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop\n"
            "from olmo_core.nn import OutputDiscardCheckpoint\n"
            "torch.manual_seed(227)\n"
            "pack = torch._dynamo.disable(lambda t: t)\n"
            "@functools.wraps(pack)\n"
            "def shim(t):\n"
            "    return pack(t)\n"
            "orig = os.getcwd()\n"
            "# (a) standalone forward discard under deleted cwd\n"
            "x_ref_1 = torch.randn(4, 3, requires_grad=True)\n"
            "x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)\n"
            "d_ref_1 = OutputDiscardCheckpoint()\n"
            "z_ref_1 = d_ref_1.checkpoint(torch.sin, x_ref_1).square()\n"
            "d_ref_1.discard_output_and_register_recompute(z_ref_1)\n"
            "z_ref_1.sum().backward()\n"
            "with torch.autograd.graph.saved_tensors_hooks(shim, lambda t: t):\n"
            "    d_1 = OutputDiscardCheckpoint()\n"
            "    h_1 = d_1.checkpoint(torch.sin, x_ckpt_1)\n"
            "    z_1 = h_1.square()\n"
            "    try:\n"
            "        with tempfile.TemporaryDirectory() as tmp:\n"
            "            os.chdir(tmp)\n"
            "        d_1.discard_output_and_register_recompute(z_1)\n"
            "        assert h_1.untyped_storage().nbytes() == 0\n"
            "    finally:\n"
            "        os.chdir(orig)\n"
            "z_1.sum().backward()\n"
            "assert h_1.untyped_storage().nbytes() == 48\n"
            "assert torch.equal(z_1, z_ref_1)\n"
            "assert torch.equal(x_ckpt_1.grad, x_ref_1.grad)\n"
            "# (b) outer non-reentrant checkpoint recomputation with stacked shim under deleted cwd\n"
            "x_ref_2 = torch.randn(4, 3, requires_grad=True)\n"
            "x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)\n"
            "def ref_fn(inp):\n"
            "    d = OutputDiscardCheckpoint()\n"
            "    h = d.checkpoint(torch.sin, inp)\n"
            "    z = h * 2.0\n"
            "    d.discard_output_and_register_recompute(z)\n"
            "    return z.cos()\n"
            "y_ref_2 = ref_fn(x_ref_2)\n"
            "y_ref_2.sum().backward()\n"
            "nbytes_log = []\n"
            "orig_discard = OutputDiscardCheckpoint.discard_output_and_register_recompute\n"
            "def spy_discard(self, ht):\n"
            "    orig_discard(self, ht)\n"
            "    if self.outputs is not None:\n"
            "        nbytes_log.append([o.untyped_storage().nbytes() for o in self.outputs])\n"
            "OutputDiscardCheckpoint.discard_output_and_register_recompute = spy_discard\n"
            "with set_checkpoint_early_stop("
            f"{early_stop!r}"
            "):\n"
            "    def body(inp):\n"
            "        top = torch._C._autograd._top_saved_tensors_default_hooks(False)\n"
            "        prev_pack, prev_unpack = top\n"
            "        @functools.wraps(pack)\n"
            "        def delegating_shim(t):\n"
            "            return prev_pack(t)\n"
            "        with torch.autograd.graph.saved_tensors_hooks(delegating_shim, prev_unpack):\n"
            "            d = OutputDiscardCheckpoint()\n"
            "            h = d.checkpoint(torch.sin, inp)\n"
            "            z = h * 2.0\n"
            "            try:\n"
            "                with tempfile.TemporaryDirectory() as tmp:\n"
            "                    os.chdir(tmp)\n"
            "                d.discard_output_and_register_recompute(z)\n"
            "            finally:\n"
            "                os.chdir(orig)\n"
            "            return z.cos()\n"
            "    y_2 = checkpoint(body, x_ckpt_2, use_reentrant=False)\n"
            "    y_2.sum().backward()\n"
            "assert torch.equal(y_2, y_ref_2)\n"
            "assert torch.equal(x_ckpt_2.grad, x_ref_2.grad)\n"
            "assert nbytes_log == [[0], [48]], f'unexpected nbytes_log: {nbytes_log}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-"],
            input=script,
            text=True,
            capture_output=True,
            env=env,
            timeout=60,
        )
        assert proc.returncode == 0, (
            f"python - deleted-cwd reproducer failed (early_stop={early_stop}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


def test_output_discard_checkpoint_deleted_cwd_mixed_abs_and_rel_module_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    When ``os.getcwd()`` raises ``FileNotFoundError`` or ``PermissionError``:
    1. ``_CwdSnapshot.get()`` records ``None`` and calls ``os.getcwd()`` only once.
    2. Mixed absolute + relative dynamo/checkpoint module paths skip unresolvable
       relative entries while still resolving and matching all absolute entries.
    3. All-relative module paths return empty specs cleanly without raising.
    4. Restoring a valid working directory refreshes the cache entry cleanly.
    """
    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    # Part 1: _CwdSnapshot caches None on OSError (FileNotFoundError & PermissionError).
    for exc_cls in (FileNotFoundError, PermissionError):
        calls = 0

        def _failing_getcwd(exc_cls: Any = exc_cls) -> str:
            nonlocal calls
            calls += 1
            raise exc_cls("cwd unavailable")

        with monkeypatch.context() as mp:
            mp.setattr(os, "getcwd", _failing_getcwd)
            snap = odc_module._CwdSnapshot()
            assert snap.get() is None
            assert snap.get() is None
        assert calls == 1, f"expected 1 os.getcwd() call on {exc_cls.__name__}, got {calls}"

    orig_cwd = os.getcwd()
    abs_dir = tmp_path / "abs_mods"
    rel_dir = tmp_path / "rel_cwd"
    abs_dir.mkdir()
    rel_dir.mkdir()
    abs_ckpt_file = abs_dir / "torch" / "utils" / "checkpoint.py"
    abs_ckpt_file.parent.mkdir(parents=True)
    abs_ckpt_file.write_text("# stub\n")
    abs_decorators_file = abs_dir / "custom_decorators.py"
    abs_decorators_file.write_text("# stub\n")
    abs_disable_file = abs_dir / "custom_disable.py"
    abs_disable_file.write_text("# stub\n")
    (rel_dir / "rel_eval_frame.py").write_text("# stub\n")
    (rel_dir / "rel_external_utils.py").write_text("# stub\n")

    abs_decorators_norm = os.path.normcase(os.path.realpath(str(abs_decorators_file)))
    abs_disable_norm = os.path.normcase(os.path.realpath(str(abs_disable_file)))
    rel_eval_in_rel_dir = os.path.normcase(os.path.realpath(str(rel_dir / "rel_eval_frame.py")))

    def _make_abs_disable_wrapper(co_file: str) -> Any:
        def _fn(t: torch.Tensor) -> torch.Tensor:
            return t

        fn_obj: Any = types.FunctionType(
            _fn.__code__.replace(co_filename=co_file),
            _fn.__globals__,
            _fn.__name__,
            None,
            _fn.__closure__,
        )
        fn_obj._torchdynamo_disable = True
        return fn_obj

    def _make_abs_disable_fn(co_file: str) -> Any:
        def fake_disable(fn: Any = None, *args: Any, **kwargs: Any) -> Any:
            return fn

        return types.FunctionType(
            fake_disable.__code__.replace(co_filename=co_file),
            fake_disable.__globals__,
            fake_disable.__name__,
            None,
            fake_disable.__closure__,
        )

    # Part 2: Mixed absolute + relative module paths with deleted cwd.
    try:
        _clear_source_path_caches()
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(abs_ckpt_file))
            mp.setattr(eval_frame_mod, "__file__", "rel_eval_frame.py")
            mp.setattr(decorators_mod, "__file__", str(abs_decorators_file))
            mp.setattr(external_utils_mod, "__file__", "rel_external_utils.py")
            mp.setattr(dynamo_mod, "disable", _make_abs_disable_fn(str(abs_disable_file)))

            with tempfile.TemporaryDirectory() as deleted_dir:
                os.chdir(deleted_dir)
            # CWD is now deleted.
            files_deleted, _ = odc_module._get_dynamo_disable_source_spec()
            assert abs_decorators_norm in files_deleted
            assert abs_disable_norm in files_deleted
            assert rel_eval_in_rel_dir not in files_deleted
            # Absolute co_filename still authenticates against surviving absolute candidates.
            assert (
                odc_module._is_torch_dynamo_disable_wrapper(
                    _make_abs_disable_wrapper(str(abs_decorators_file))
                )
                is True
            )
            assert (
                odc_module._is_torch_dynamo_disable_wrapper(
                    _make_abs_disable_wrapper(str(abs_disable_file))
                )
                is True
            )
            # Relative co_filename fails closed cleanly without raising FileNotFoundError.
            assert (
                odc_module._is_torch_dynamo_disable_wrapper(
                    _make_abs_disable_wrapper("rel_eval_frame.py")
                )
                is False
            )

            # Part 3: All-relative module paths with deleted cwd return empty specs.
            mp.setattr(checkpoint_mod, "__file__", "rel_ckpt.py")
            mp.setattr(decorators_mod, "__file__", "rel_decorators.py")
            mp.setattr(dynamo_mod, "disable", _make_abs_disable_fn("rel_disable.py"))
            assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
            assert odc_module._get_dynamo_disable_source_spec() == (frozenset(), ())
            assert (
                odc_module._is_torch_dynamo_disable_wrapper(
                    _make_abs_disable_wrapper(str(abs_decorators_file))
                )
                is False
            )

            # Part 4: Restoring valid cwd resolves the relative paths cleanly.
            os.chdir(rel_dir)
            files_recovered, _ = odc_module._get_dynamo_disable_source_spec()
            assert rel_eval_in_rel_dir in files_recovered
            assert (
                odc_module._is_torch_dynamo_disable_wrapper(
                    _make_abs_disable_wrapper("rel_eval_frame.py")
                )
                is True
            )
    finally:
        os.chdir(orig_cwd)
        _clear_source_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
def test_output_discard_checkpoint_invalid_path_helpers_and_lone_surrogate(
    early_stop: bool, monkeypatch: pytest.MonkeyPatch
):
    """
    Path normalization, abspath, candidate splitting, and hook authentication
    must fail closed (returning ``None`` / ``False`` without raising
    ``ValueError``, ``UnicodeEncodeError``, or ``OSError``) for embedded NUL
    bytes, lone UTF-16 surrogates (``U+D800``–``U+DFFF``), non-exact ``str``,
    empty strings, relative paths without a valid ``captured_cwd``, and OS path
    errors, and must trigger zero ``os.getcwd()`` calls when a hook's
    ``co_filename`` is invalid even if module paths are relative.
    """
    recorded = _record_discard_nbytes(monkeypatch)
    orig_ckpt_file = checkpoint_mod.__file__
    assert type(orig_ckpt_file) is str

    import torch._dynamo.eval_frame as eval_frame_mod

    class _PoisonStr(str):
        def __eq__(self, other: object) -> bool:
            raise AssertionError("must not compare non-exact str")

        __hash__ = str.__hash__

    # Direct _normalize_source_path / _abspath_source_path fail-closed checks.
    invalid_inputs: Tuple[Any, ...] = (
        "bad\x00path",
        "/tmp/bad\x00path",
        "\x00",
        "bad\ud800path",
        "/tmp/bad\ud800path",
        "bad\udcffpath",
        "\udfff",
        "",
        None,
        123,
        _PoisonStr("/tmp/poison.py"),
        "relative_without_cwd.py",
    )
    for bad in invalid_inputs:
        assert odc_module._normalize_source_path(bad) is None
        assert odc_module._abspath_source_path(bad) is None

    # Relative path with invalid captured_cwd must also return None cleanly.
    for bad_cwd in (None, "", "relative_cwd", "bad\x00cwd", "bad\ud800cwd", _PoisonStr("/tmp")):
        assert odc_module._normalize_source_path("rel.py", bad_cwd) is None
        assert odc_module._abspath_source_path("rel.py", bad_cwd) is None

    # Dead weakref.proxy passed to _normalize_source_path / _abspath_source_path.
    class _Tag(str):
        pass

    tag = _Tag("/tmp/dead.py")
    dead_ref = weakref.proxy(tag)
    del tag
    gc.collect()
    assert odc_module._normalize_source_path(dead_ref) is None
    assert odc_module._abspath_source_path(dead_ref) is None

    # OSError / ValueError / UnicodeEncodeError from os.path.* helpers fail closed to None.
    for exc in (
        OSError("stat failed"),
        ValueError("bad path"),
        UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed"),
    ):

        def _raise_realpath(*args: Any, _exc: Exception = exc, **kwargs: Any) -> Any:
            raise _exc

        def _raise_abspath(*args: Any, _exc: Exception = exc, **kwargs: Any) -> Any:
            raise _exc

        with monkeypatch.context() as mp:
            mp.setattr(os.path, "realpath", _raise_realpath)
            mp.setattr(os.path, "abspath", _raise_abspath)
            _clear_source_path_caches()
            assert odc_module._normalize_source_path("/tmp/err_file.py") is None
            assert odc_module._abspath_source_path("/tmp/err_file.py") is None

    # _split_source_candidates skips None, invalid paths, and transient os.stat errors,
    # while classifying FileNotFoundError / NotADirectoryError into file_candidates
    # for current-call matching and flagging uncertain_or_transient=True so callers
    # never cache potentially incomplete specs.
    assert odc_module._split_source_candidates(
        [None, "", "bad\x00path", "bad\ud800path", "/tmp/valid_file.py"]
    ) == (frozenset({"/tmp/valid_file.py"}), ())
    for exc in (
        PermissionError(errno.EACCES, "permission denied"),
        OSError("stat failed"),
        ValueError("nul"),
        UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogate"),
    ):

        def _raise_stat(*args: Any, _exc: Exception = exc, **kwargs: Any) -> Any:
            raise _exc

        with monkeypatch.context() as mp:
            mp.setattr(os, "stat", _raise_stat)
            assert odc_module._split_source_candidates(["/tmp/skip_me.py"]) == (frozenset(), ())
            assert odc_module._split_source_candidates_with_status(["/tmp/skip_me.py"]) == (
                (frozenset(), ()),
                True,
            )
    for exc in (FileNotFoundError("missing"), NotADirectoryError("not a dir")):

        def _raise_missing_stat(*args: Any, _exc: Exception = exc, **kwargs: Any) -> Any:
            raise _exc

        with monkeypatch.context() as mp:
            mp.setattr(os, "stat", _raise_missing_stat)
            assert odc_module._split_source_candidates(["/tmp/virtual_file.py"]) == (
                frozenset({"/tmp/virtual_file.py"}),
                (),
            )
            assert odc_module._split_source_candidates_with_status(["/tmp/virtual_file.py"]) == (
                (frozenset({"/tmp/virtual_file.py"}), ()),
                True,
            )

    # Relative module path + hook co_filename with NUL or lone surrogate -> 0 os.getcwd() calls.
    getcwd_calls = 0
    orig_getcwd = os.getcwd

    def _count_getcwd() -> str:
        nonlocal getcwd_calls
        getcwd_calls += 1
        return orig_getcwd()

    def _dummy_fn(t: torch.Tensor) -> torch.Tensor:
        return t

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_mod, "__file__", "rel_ckpt.py")
        mp.setattr(eval_frame_mod, "__file__", "rel_eval_frame.py")
        mp.setattr(os, "getcwd", _count_getcwd)
        for bad_co_file in ("bad\x00hook.py", "bad\ud800hook.py", "\udcff"):
            pack_fn: Any = types.FunctionType(
                _dummy_fn.__code__.replace(co_name="pack_hook", co_filename=bad_co_file),
                _dummy_fn.__globals__,
                "pack_hook",
                None,
                None,
            )
            pack_fn.__module__ = "torch.utils.checkpoint"
            pack_fn.__qualname__ = "_recomputation_hook.__init__.<locals>.pack_hook"

            disable_fn: Any = types.FunctionType(
                _dummy_fn.__code__.replace(co_filename=bad_co_file),
                _dummy_fn.__globals__,
                "_fn",
                None,
                None,
            )
            disable_fn._torchdynamo_disable = True

            assert odc_module._is_recomputation_pack_hook(pack_fn) is False
            assert odc_module._is_torch_dynamo_disable_wrapper(disable_fn) is False
        assert (
            getcwd_calls == 0
        ), f"expected 0 os.getcwd() calls for invalid co_filename, got {getcwd_calls}"

    # End-to-end: lone-surrogate & NUL co_filename stacked above outer recomputation
    # are skipped without UnicodeEncodeError / ValueError and preserve 48B storage.
    def run_fn(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    for bad_co_file in ("bad\ud800delegating.py", "bad\x00delegating.py"):
        # (a) Standalone forward discards 48B to 0B cleanly.
        torch.manual_seed(229)
        x_ref_1 = torch.randn(4, 3, requires_grad=True)
        x_ckpt_1 = x_ref_1.detach().clone().requires_grad_(True)
        y_ref_1 = run_fn(x_ref_1)
        y_ref_1.sum().backward()

        recorded.clear()

        def standalone_bad_pack(t: torch.Tensor) -> torch.Tensor:
            return t

        standalone_bad_pack.__code__ = standalone_bad_pack.__code__.replace(
            co_name="pack_hook", co_filename=bad_co_file
        )
        standalone_bad_pack.__module__ = "torch.utils.checkpoint"
        standalone_bad_pack.__qualname__ = "_recomputation_hook.__init__.<locals>.pack_hook"
        with torch.autograd.graph.saved_tensors_hooks(standalone_bad_pack, lambda t: t):
            y_ckpt_1 = run_fn(x_ckpt_1)
        y_ckpt_1.sum().backward()
        assert torch.equal(y_ckpt_1, y_ref_1)
        assert x_ref_1.grad is not None and x_ckpt_1.grad is not None
        assert torch.equal(x_ckpt_1.grad, x_ref_1.grad)
        assert recorded == [[0]]

        # (b) Stacked above real outer non-reentrant recomputation preserves 48B.
        x_ref_2 = torch.randn(4, 3, requires_grad=True)
        x_ckpt_2 = x_ref_2.detach().clone().requires_grad_(True)
        y_ref_2 = run_fn(x_ref_2)
        y_ref_2.sum().backward()
        recorded.clear()

        def wrapped_body(inp: torch.Tensor, bad_co_file: str = bad_co_file) -> torch.Tensor:
            top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
                False
            )
            assert top_hooks is not None
            prev_pack, prev_unpack = top_hooks

            def delegating_pack(t: torch.Tensor) -> torch.Tensor:
                return prev_pack(t)

            delegating_pack.__code__ = delegating_pack.__code__.replace(
                co_name="pack_hook", co_filename=bad_co_file
            )
            delegating_pack.__module__ = "torch.utils.checkpoint"
            delegating_pack.__qualname__ = "_recomputation_hook.__init__.<locals>.pack_hook"
            assert odc_module._is_recomputation_pack_hook(delegating_pack) is False
            with torch.autograd.graph.saved_tensors_hooks(delegating_pack, prev_unpack):
                return run_fn(inp)

        with set_checkpoint_early_stop(early_stop):
            y_ckpt_2 = checkpoint(wrapped_body, x_ckpt_2, use_reentrant=False)
            y_ckpt_2.sum().backward()

        assert torch.equal(y_ckpt_2, y_ref_2)
        assert x_ref_2.grad is not None and x_ckpt_2.grad is not None
        assert torch.equal(x_ckpt_2.grad, x_ref_2.grad)
        assert recorded == [
            [0],
            [48],
        ], f"invalid co_filename ({bad_co_file!r}) stacked hook mismatch: {recorded}"


def test_standalone_hook_classifiers_share_single_cwd_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    Calling ``_is_recomputation_pack_hook`` or
    ``_is_torch_dynamo_disable_wrapper`` directly (without an explicit
    ``_cwd_snapshot``) when both the module path and hook ``co_filename`` are
    relative must capture ``os.getcwd()`` at most once and resolve both against
    the same directory snapshot (never reading A for the module spec and B for
    ``co_filename``), while keeping the all-absolute path at 0 ``os.getcwd()``
    calls.
    """
    import torch._dynamo.eval_frame as eval_frame_mod

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    only_a_ckpt = dir_a / "only_a_ckpt.py"
    only_a_alt = dir_a / "only_a_alt.py"
    only_b_ckpt = dir_b / "only_b_ckpt.py"
    for f in (only_a_ckpt, only_a_alt, only_b_ckpt):
        f.write_text("# stub\n")

    orig_cwd = os.getcwd()
    orig_getcwd = os.getcwd
    orig_chdir = os.chdir
    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)

    results: dict[str, Any] = {}
    x_seed = torch.randn(4, 3, requires_grad=True)

    def _verify_live(inp: torch.Tensor) -> torch.Tensor:
        top_hooks: Tuple[Any, Any] | None = torch._C._autograd._top_saved_tensors_default_hooks(
            False
        )
        if (
            top_hooks is not None
            and type(getattr(top_hooks[0], "__module__", None)) is str
            and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
            and type(getattr(top_hooks[0], "__qualname__", None)) is str
            and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
        ):
            real_recomp_hook = top_hooks[0]
            raw_inner = getattr(real_recomp_hook, "__wrapped__", None)
            has_dynamo_wrapper = type(raw_inner) is types.FunctionType
            rel_inner: Any
            if type(raw_inner) is types.FunctionType:
                rel_inner = types.FunctionType(
                    raw_inner.__code__.replace(co_filename="only_a_ckpt.py"),
                    raw_inner.__globals__,
                    raw_inner.__name__,
                    None,
                    raw_inner.__closure__,
                )
                rel_inner.__module__ = raw_inner.__module__
                rel_inner.__qualname__ = raw_inner.__qualname__

                def _rebind_cell(cell: Any) -> Any:
                    if cell.cell_contents is raw_inner:
                        return (lambda: rel_inner).__closure__[0]  # type: ignore[index]
                    return cell

                rebound_closure = tuple(
                    _rebind_cell(cell) for cell in (real_recomp_hook.__closure__ or ())
                )
                matching_hook: Any = types.FunctionType(
                    real_recomp_hook.__code__.replace(co_filename="only_a_alt.py"),
                    real_recomp_hook.__globals__,
                    real_recomp_hook.__name__,
                    None,
                    rebound_closure,
                )
                matching_hook.__module__ = real_recomp_hook.__module__
                matching_hook.__qualname__ = real_recomp_hook.__qualname__
                matching_hook.__wrapped__ = rel_inner
                matching_hook._torchdynamo_disable = True
            else:
                raw_inner = real_recomp_hook
                rel_inner = types.FunctionType(
                    real_recomp_hook.__code__.replace(co_filename="only_a_ckpt.py"),
                    real_recomp_hook.__globals__,
                    real_recomp_hook.__name__,
                    None,
                    real_recomp_hook.__closure__,
                )
                rel_inner.__module__ = real_recomp_hook.__module__
                rel_inner.__qualname__ = real_recomp_hook.__qualname__
                matching_hook = rel_inner

            mismatch_hook: Any = types.FunctionType(
                matching_hook.__code__.replace(co_filename="only_b_ckpt.py"),
                matching_hook.__globals__,
                matching_hook.__name__,
                None,
                matching_hook.__closure__,
            )
            mismatch_hook.__module__ = matching_hook.__module__
            mismatch_hook.__qualname__ = matching_hook.__qualname__
            if has_dynamo_wrapper:
                mismatch_hook.__wrapped__ = matching_hook.__wrapped__
                mismatch_hook._torchdynamo_disable = True

            # 1. All-absolute standalone calls make 0 os.getcwd() calls.
            abs_calls = 0

            def _count_abs_getcwd() -> str:
                nonlocal abs_calls
                abs_calls += 1
                return orig_getcwd()

            with monkeypatch.context() as mp_abs:
                mp_abs.setattr(os, "getcwd", _count_abs_getcwd)
                _clear_source_path_caches()
                if has_dynamo_wrapper:
                    results["abs_wrapper"] = odc_module._is_torch_dynamo_disable_wrapper(
                        real_recomp_hook
                    )
                results["abs_pack"] = odc_module._is_recomputation_pack_hook(raw_inner)
            results["abs_getcwd_calls"] = abs_calls

            # 2. Relative module + relative co_filename: simulate os.getcwd()
            # returning dir_a on call 1 (then immediately chdir to dir_b) and
            # returning dir_b on any 2nd call. Both standalone classifiers must
            # call os.getcwd() exactly once and match dir_a consistently.
            def _run_single_snapshot_check(
                target_hook: Any, is_wrapper_test: bool
            ) -> Tuple[bool, int]:
                with monkeypatch.context() as mp_rel:
                    if is_wrapper_test:
                        mp_rel.setattr(checkpoint_mod, "__file__", orig_ckpt_file)
                        mp_rel.setattr(eval_frame_mod, "__file__", "only_a_alt.py")
                    else:
                        mp_rel.setattr(checkpoint_mod, "__file__", "only_a_ckpt.py")
                        mp_rel.setattr(eval_frame_mod, "__file__", orig_eval_file)
                    _clear_source_path_caches()
                    orig_chdir(dir_a)
                    rel_calls = 0

                    def _getcwd_a_then_b() -> str:
                        nonlocal rel_calls
                        rel_calls += 1
                        if rel_calls == 1:
                            captured = orig_getcwd()
                            orig_chdir(dir_b)
                            return captured
                        return str(dir_b)

                    with monkeypatch.context() as mp_cwd:
                        mp_cwd.setattr(os, "getcwd", _getcwd_a_then_b)
                        if is_wrapper_test:
                            matched = odc_module._is_torch_dynamo_disable_wrapper(target_hook)
                        else:
                            matched = odc_module._is_recomputation_pack_hook(target_hook)
                    orig_chdir(dir_a)
                    _clear_source_path_caches()
                    return matched, rel_calls

            if has_dynamo_wrapper:
                (
                    results["rel_wrapper_match"],
                    results["rel_wrapper_calls"],
                ) = _run_single_snapshot_check(matching_hook, True)
            results["rel_pack_match"], results["rel_pack_calls"] = _run_single_snapshot_check(
                rel_inner, False
            )
            results["rel_mismatch"], results["rel_mismatch_calls"] = _run_single_snapshot_check(
                mismatch_hook, has_dynamo_wrapper
            )
            orig_chdir(orig_cwd)
            _clear_source_path_caches()
        return (inp * 2.0).cos()

    try:
        checkpoint(_verify_live, x_seed, use_reentrant=False).sum().backward()
        assert results["abs_getcwd_calls"] == 0
        assert results["abs_pack"] is True
        if "abs_wrapper" in results:
            assert results["abs_wrapper"] is True
            assert results["rel_wrapper_match"] is True
            assert results["rel_wrapper_calls"] == 1
        assert results["rel_pack_match"] is True
        assert results["rel_pack_calls"] == 1
        assert results["rel_mismatch"] is False
        assert results["rel_mismatch_calls"] == 1
    finally:
        os.chdir(orig_cwd)
        _clear_source_path_caches()


def test_source_path_caches_do_not_poison_on_transient_permission_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    Transient filesystem errors (``PermissionError`` / non-missing ``OSError``
    in ``os.path.realpath(..., strict=True)`` or ``os.stat``) must never be
    written into ``_normalize_abs_source_path_cached``,
    ``_abspath_abs_source_path_cached``, ``_build_checkpoint_source_spec``, or
    ``_build_dynamo_disable_source_spec``. Once access recovers, subsequent
    calls must resolve and cache the canonical targets automatically without
    calling ``cache_clear()``.
    """
    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    target_pkg = tmp_path / "target_pkg"
    target_ckpt = target_pkg / "torch" / "utils" / "checkpoint.py"
    target_eval = target_pkg / "torch" / "_dynamo" / "eval_frame.py"
    target_dec = target_pkg / "torch" / "_dynamo" / "decorators.py"
    target_ext = target_pkg / "torch" / "_dynamo" / "external_utils.py"
    target_data_dir = target_pkg / "torch" / "utils" / "data"
    target_ckpt.parent.mkdir(parents=True)
    target_eval.parent.mkdir(parents=True)
    target_data_dir.mkdir(parents=True)
    target_ckpt.write_text("# target checkpoint\n")
    target_eval.write_text("# target eval_frame\n")
    target_dec.write_text("# target decorators\n")
    target_ext.write_text("# target external_utils\n")

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    link_torch = link_parent / "torch"
    os.symlink(target_pkg / "torch", link_torch)
    link_ckpt = link_torch / "utils" / "checkpoint.py"
    link_eval = link_torch / "_dynamo" / "eval_frame.py"

    target_ckpt_norm = os.path.normcase(os.path.realpath(str(target_ckpt), strict=True))
    target_eval_norm = os.path.normcase(os.path.realpath(str(target_eval), strict=True))

    orig_realpath = os.path.realpath
    orig_stat = os.stat

    try:
        # 1. Transient PermissionError / EIO / ELOOP / RecursionError from
        # os.path.realpath(..., strict=True) must never fall back to strict=False
        # and must leave _normalize_abs_source_path_cached,
        # _build_checkpoint_source_spec, and _build_dynamo_disable_source_spec
        # completely unpopulated.
        for exc in (
            PermissionError(errno.EACCES, "permission denied"),
            OSError(errno.EIO, "transient I/O error"),
            OSError(errno.ELOOP, "too many symbolic links"),
            RecursionError("maximum recursion depth exceeded"),
        ):
            _clear_source_path_caches()
            realpath_calls = 0

            def _failing_realpath(*args: Any, _exc: BaseException = exc, **kwargs: Any) -> Any:
                nonlocal realpath_calls
                realpath_calls += 1
                raise _exc

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
                mp.setattr(eval_frame_mod, "__file__", str(link_eval))
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)

                with monkeypatch.context() as mp_err:
                    mp_err.setattr(os.path, "realpath", _failing_realpath)

                    assert odc_module._normalize_source_path(str(link_ckpt)) is None
                    assert realpath_calls == 1
                    assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0
                    assert (
                        str(link_ckpt),
                        False,
                    ) not in odc_module._normalize_abs_source_path_cached

                    assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
                    assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

                    assert odc_module._get_dynamo_disable_source_spec() == (frozenset(), ())
                    assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0
                    assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0

                # Without calling cache_clear(), recovering os.path.realpath must immediately
                # resolve and cache the canonical target paths.
                assert odc_module._normalize_source_path(str(link_ckpt)) == target_ckpt_norm
                assert (str(link_ckpt), False) in odc_module._normalize_abs_source_path_cached
                ckpt_files, _ = odc_module._get_checkpoint_source_spec()
                dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
                assert target_ckpt_norm in ckpt_files
                assert target_eval_norm in dynamo_files
                assert odc_module._normalize_abs_source_path_cached.cache_info().currsize >= 1
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1

        # 2. Simulated race: strict=True raises FileNotFoundError, strict=False returns
        # target_ckpt_norm, and os.stat(target_ckpt_norm) raises PermissionError -> must
        # hit the PermissionError branch and fail closed without caching; both strict=True
        # and strict=False raising FileNotFoundError must return None cleanly; and a real
        # missing virtual path under an accessible directory may return a non-strict
        # fallback for the current call yet must NEVER be cached.
        _clear_source_path_caches()
        eacces_stat_hits = 0

        def _fnf_on_strict(path: str, *, strict: bool = False) -> str:
            if strict:
                raise FileNotFoundError("missing under strict")
            return orig_realpath(path, strict=False)

        def _eacces_stat(path: str, *args: Any, **kwargs: Any) -> Any:
            nonlocal eacces_stat_hits
            if path == target_ckpt_norm:
                eacces_stat_hits += 1
                raise PermissionError(errno.EACCES, "race permission denied")
            return orig_stat(path, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(os.path, "realpath", _fnf_on_strict)
            mp.setattr(os, "stat", _eacces_stat)
            assert odc_module._normalize_source_path(str(link_ckpt)) is None
            assert eacces_stat_hits >= 1
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0

        # Race where os.stat(resolved) unexpectedly succeeds after strict=True ENOENT:
        # must still fail closed without caching.
        with monkeypatch.context() as mp:
            mp.setattr(os.path, "realpath", _fnf_on_strict)
            assert odc_module._normalize_source_path(str(link_ckpt)) is None
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0

        def _always_fnf(*args: Any, **kwargs: Any) -> Any:
            raise FileNotFoundError("missing")

        with monkeypatch.context() as mp:
            mp.setattr(os.path, "realpath", _always_fnf)
            assert odc_module._normalize_source_path(str(link_ckpt)) is None
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0

        # Genuine non-existent virtual path under an accessible directory: usable for
        # this call's matching, yet NOT cacheable (currsize remains 0).
        missing_virtual = tmp_path / "missing_virtual.py"
        missing_virtual_norm = os.path.normcase(str(missing_virtual))
        assert odc_module._normalize_source_path_with_status(str(missing_virtual)) == (
            missing_virtual_norm,
            False,
            False,
        )
        assert odc_module._normalize_source_path(str(missing_virtual)) == missing_virtual_norm
        assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0
        assert (str(missing_virtual), False) not in odc_module._normalize_abs_source_path_cached

        # Recovering real realpath must resolve link_ckpt without clearing caches.
        assert odc_module._normalize_source_path(str(link_ckpt)) == target_ckpt_norm

        # 3. Transient PermissionError / OSError / RecursionError from os.stat must fail
        # closed in _get_checkpoint_source_spec and _get_dynamo_disable_source_spec
        # without caching.
        for exc in (
            PermissionError(errno.EACCES, "stat permission denied"),
            OSError(errno.EIO, "stat I/O error"),
            RecursionError("stat recursion"),
        ):
            _clear_source_path_caches()

            def _failing_stat(*args: Any, _exc: BaseException = exc, **kwargs: Any) -> Any:
                raise _exc

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
                mp.setattr(eval_frame_mod, "__file__", str(link_eval))
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)

                with monkeypatch.context() as mp_err:
                    mp_err.setattr(os, "stat", _failing_stat)

                    assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

                    assert odc_module._get_dynamo_disable_source_spec() == (frozenset(), ())
                    assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0

                # Recovering os.stat without cache_clear() must populate both caches.
                ckpt_files_2, _ = odc_module._get_checkpoint_source_spec()
                dynamo_files_2, _ = odc_module._get_dynamo_disable_source_spec()
                assert target_ckpt_norm in ckpt_files_2
                assert target_eval_norm in dynamo_files_2
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1

        # 4. Transient PermissionError / RecursionError from os.path.abspath must not
        # poison _abspath_abs_source_path_cached.
        for exc in (
            PermissionError(errno.EACCES, "abspath permission denied"),
            RecursionError("abspath recursion"),
        ):
            _clear_source_path_caches()

            def _failing_abspath(*args: Any, _exc: BaseException = exc, **kwargs: Any) -> Any:
                raise _exc

            with monkeypatch.context() as mp:
                mp.setattr(os.path, "abspath", _failing_abspath)
                assert odc_module._abspath_source_path(str(link_ckpt)) is None
                assert odc_module._abspath_abs_source_path_cached.cache_info().currsize == 0

        assert odc_module._abspath_source_path(str(link_ckpt)) == os.path.normcase(
            os.path.abspath(str(link_ckpt))
        )
        assert odc_module._abspath_abs_source_path_cached.cache_info().currsize >= 1

        # 5. _matches_source_file must explicitly fail closed when normalizing
        # co_filename hits a transient error (PermissionError / EIO / ELOOP /
        # RecursionError), even if file_candidates or dir_prefixes matches the
        # literal absolute path.
        link_ckpt_parent_prefix = os.path.normcase(str(link_ckpt.parent)) + os.sep
        for exc in (
            PermissionError(errno.EACCES, "matches permission denied"),
            OSError(errno.EIO, "matches I/O error"),
            OSError(errno.ELOOP, "matches symlink loop"),
            RecursionError("matches recursion"),
        ):

            def _failing_match_realpath(
                *args: Any, _exc: BaseException = exc, **kwargs: Any
            ) -> Any:
                raise _exc

            _clear_source_path_caches()
            with monkeypatch.context() as mp:
                mp.setattr(os.path, "realpath", _failing_match_realpath)
                assert (
                    odc_module._matches_source_file(str(link_ckpt), frozenset({str(link_ckpt)}), ())
                    is False
                )
                assert (
                    odc_module._matches_source_file(
                        str(link_ckpt), frozenset(), (link_ckpt_parent_prefix,)
                    )
                    is False
                )

        for wrong_mode in (stat.S_IFDIR | 0o755, stat.S_IFIFO | 0o644, stat.S_IFSOCK | 0o644):

            class _WrongModeStat:
                st_mode = wrong_mode

            _clear_source_path_caches()
            with monkeypatch.context() as mp:
                mp.setattr(os, "stat", lambda *a, _m=_WrongModeStat, **kw: _m())
                assert (
                    odc_module._matches_source_file(str(link_ckpt), frozenset({str(link_ckpt)}), ())
                    is False
                )
                assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0

        # 6. Fixed symlink pointing to a missing virtual file (for example,
        # alias_missing -> gate/step/../../missing_virtual.py): usable for current
        # matching, yet NEVER written to _normalize_abs_source_path_cached or
        # either spec cache; fixing the target resolves and caches automatically
        # without cache_clear().
        target_nested_data = target_pkg / "torch" / "utils" / "sub" / "data"
        target_nested_data.mkdir(parents=True)
        gate_dir = link_torch / "gate"
        gate_dir.mkdir()
        os.symlink(target_nested_data, gate_dir / "step")
        alias_missing = gate_dir / "alias_missing.py"
        os.symlink(Path("step") / ".." / ".." / "missing_virtual.py", alias_missing)
        expected_missing_norm = os.path.normcase(
            str(target_pkg / "torch" / "utils" / "missing_virtual.py")
        )

        _clear_source_path_caches()
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(alias_missing))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", None)
            mp.setattr(external_utils_mod, "__file__", None)
            mp.setattr(dynamo_mod, "disable", None)

            assert odc_module._normalize_source_path_with_status(str(alias_missing)) == (
                expected_missing_norm,
                False,
                False,
            )
            assert (str(alias_missing), False) not in odc_module._normalize_abs_source_path_cached
            assert (
                expected_missing_norm,
                False,
            ) not in odc_module._normalize_abs_source_path_cached

            ckpt_missing_files, _ = odc_module._get_checkpoint_source_spec()
            assert expected_missing_norm in ckpt_missing_files
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

            dynamo_missing_files, _ = odc_module._get_dynamo_disable_source_spec()
            assert target_eval_norm in dynamo_missing_files
            assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0

            # Fix the missing target without calling cache_clear(): subsequent
            # lookups must strictly resolve and cache the real target.
            os.symlink(target_ckpt, target_pkg / "torch" / "utils" / "missing_virtual.py")
            assert odc_module._normalize_source_path(str(alias_missing)) == target_ckpt_norm
            assert (str(alias_missing), False) in odc_module._normalize_abs_source_path_cached
            ckpt_fixed_files, _ = odc_module._get_checkpoint_source_spec()
            dynamo_fixed_files, _ = odc_module._get_dynamo_disable_source_spec()
            assert target_ckpt_norm in ckpt_fixed_files
            assert target_eval_norm in dynamo_fixed_files
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
            assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
    finally:
        _clear_source_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_transient_symlink_parent_eacces_does_not_poison_cache(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    Real filesystem permission-switch regression test: when a symlink parent
    directory pointing to a target package containing ``checkpoint.py`` and
    ``eval_frame.py`` is temporarily inaccessible (``chmod 0o000``) during cold
    resolution and later restored (``chmod 0o755``), neither path caches nor
    source-spec caches may be poisoned. Without calling ``cache_clear()``,
    subsequent real ``Attention(use_recompute_qkv_prep=True)`` and 48B
    ``OutputDiscardCheckpoint`` runs under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages
    and produce bit-exact gradients across C++/Python fallback and
    ``early_stop=True/False``.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo.eval_frame as eval_frame_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    orig_realpath = os.path.realpath
    orig_stat = os.stat
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)

    target_pkg = tmp_path / "target_pkg"
    target_pkg.mkdir()
    target_ckpt = target_pkg / "checkpoint.py"
    target_eval = target_pkg / "eval_frame.py"
    target_pkg_dir = target_pkg / "checkpoint_pkg"
    target_pkg_dir.mkdir()
    (target_pkg_dir / "__init__.py").write_text("# pkg init\n")
    (target_pkg_dir / "inner.py").write_text("# pkg inner\n")

    os.symlink(orig_ckpt_file, target_ckpt)
    os.symlink(orig_eval_file, target_eval)

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    link_ckpt = link_parent / "checkpoint.py"
    link_eval = link_parent / "eval_frame.py"
    link_pkg_dir = link_parent / "checkpoint_pkg"
    os.symlink(target_ckpt, link_ckpt)
    os.symlink(target_eval, link_eval)
    os.symlink(target_pkg_dir, link_pkg_dir)

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    can_chmod = os.geteuid() != 0 if hasattr(os, "geteuid") else False

    try:
        _clear_source_path_caches()

        # Phase 1: make the symlink parent temporarily inaccessible BEFORE any cold
        # resolution, then exercise a real cold checkpoint recomputation pass.
        with monkeypatch.context() as mp_cold:
            if can_chmod:
                os.chmod(link_parent, 0o000)
            else:
                mp_cold.setattr(
                    os.path,
                    "realpath",
                    lambda p, *, strict=False: (
                        (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
                        if str(p).startswith(str(link_parent))
                        else orig_realpath(p, strict=strict)
                    ),
                )
            try:
                if can_chmod:
                    with pytest.raises(PermissionError):
                        os.path.realpath(str(link_ckpt), strict=True)

                with monkeypatch.context() as mp:
                    mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
                    mp.setattr(eval_frame_mod, "__file__", str(link_eval))
                    x_cold = torch.randn(4, 3, requires_grad=True)
                    with set_checkpoint_early_stop(early_stop):
                        checkpoint(run_48b, x_cold, use_reentrant=False).sum().backward()

                    # Verify cold transient EACCES did not poison path or spec caches.
                    if hasattr(odc_module, "_build_checkpoint_source_spec"):
                        assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0
                    if hasattr(odc_module, "_build_dynamo_disable_source_spec"):
                        assert (
                            odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0
                        )
                    if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                        norm_cache = odc_module._normalize_abs_source_path_cached
                        assert (str(link_ckpt), False) not in norm_cache
                        assert (str(link_eval), False) not in norm_cache
                        assert (os.path.normcase(str(link_ckpt)), False) not in norm_cache
                        assert (os.path.normcase(str(link_eval)), False) not in norm_cache
            finally:
                if can_chmod:
                    os.chmod(link_parent, 0o755)

        # Phase 2: permissions restored — DO NOT call cache_clear(). Both real Attention
        # and the 48B case must authenticate the live recomputation hook, preserve
        # recomputed storages, and produce bit-exact gradients.
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))

            # (a) Real Attention(use_recompute_qkv_prep=True) under outer non-reentrant AC
            torch.manual_seed(233)
            attn_ref = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=False,
            )
            attn_ckpt = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=True,
            )
            attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

            x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
            x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
            y_attn_ref = attn_ref(x_attn_ref)
            y_attn_ref.square().mean().backward()

            recorded.clear()
            with set_checkpoint_early_stop(early_stop):
                y_attn_ckpt = checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                y_attn_ckpt.square().mean().backward()

            assert torch.equal(y_attn_ckpt, y_attn_ref)
            assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
            assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
            for (name, p_ref), (_, p_ckpt) in zip(
                attn_ref.named_parameters(), attn_ckpt.named_parameters()
            ):
                assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad: {name}"
                assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
            assert len(recorded) == 2
            assert all(nbytes == 0 for nbytes in recorded[0])
            assert all(nbytes > 0 for nbytes in recorded[1])

            # (b) 48B OutputDiscardCheckpoint case under outer non-reentrant AC
            torch.manual_seed(239)
            x_48_ref = torch.randn(4, 3, requires_grad=True)
            x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
            y_48_ref = run_48b(x_48_ref)
            y_48_ref.sum().backward()

            recorded.clear()
            with set_checkpoint_early_stop(early_stop):
                y_48_ckpt = checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
                y_48_ckpt.sum().backward()

            assert torch.equal(y_48_ckpt, y_48_ref)
            assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
            assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], f"post-EACCES 48B storage mismatch (early_stop={early_stop}): {recorded}"

            # (c) Directory symlink recovery (without cache_clear): cold EACCES followed
            # by chmod 0o755 must classify target_pkg_dir into dir_prefixes and match
            # relocated inner.py.
            _clear_source_path_caches()
            captured_recomp: List[Any] = []
            x_seed = torch.randn(4, 3, requires_grad=True)

            def _capture(inp: torch.Tensor) -> torch.Tensor:
                top_hooks: Tuple[
                    Any, Any
                ] | None = torch._C._autograd._top_saved_tensors_default_hooks(False)
                if (
                    top_hooks is not None
                    and type(getattr(top_hooks[0], "__module__", None)) is str
                    and getattr(top_hooks[0], "__module__", None) == "torch.utils.checkpoint"
                    and type(getattr(top_hooks[0], "__qualname__", None)) is str
                    and "_recomputation_hook" in getattr(top_hooks[0], "__qualname__", "")
                ):
                    captured_recomp.append(top_hooks[0])
                return (inp * 2.0).cos()

            checkpoint(_capture, x_seed, use_reentrant=False).sum().backward()
            assert len(captured_recomp) >= 1
            raw_inner = getattr(captured_recomp[0], "__wrapped__", captured_recomp[0])
            assert type(raw_inner) is types.FunctionType
            relocated_pkg_inner = types.FunctionType(
                raw_inner.__code__.replace(co_filename=str(target_pkg_dir / "inner.py")),
                raw_inner.__globals__,
                raw_inner.__name__,
                None,
                raw_inner.__closure__,
            )
            relocated_pkg_inner.__module__ = raw_inner.__module__
            relocated_pkg_inner.__qualname__ = raw_inner.__qualname__

            mp.setattr(checkpoint_mod, "__file__", str(link_pkg_dir / "__init__.py"))
            with monkeypatch.context() as mp_dir_eacces:
                if can_chmod:
                    os.chmod(link_parent, 0o000)
                else:
                    mp_dir_eacces.setattr(
                        os,
                        "stat",
                        lambda p, *a, **kw: (
                            (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
                            if str(p).startswith(str(link_parent))
                            else orig_stat(p, *a, **kw)
                        ),
                    )
                try:
                    assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0
                finally:
                    if can_chmod:
                        os.chmod(link_parent, 0o755)

            # Without cache_clear(), directory symlink must resolve and authenticate.
            assert odc_module._is_recomputation_pack_hook(relocated_pkg_inner) is True
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
    finally:
        if can_chmod:
            os.chmod(link_parent, stat.S_IRWXU)
        _clear_source_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_strict_enoent_and_nonstrict_eacces_does_not_poison_cache(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    Regression test for cold-build cache poisoning when ``os.path.realpath(...,
    strict=True)`` raises ``FileNotFoundError`` and the non-strict fallback
    encounters a temporarily inaccessible parent directory (``chmod 0o000`` on
    ``gate`` in ``alias.py -> gate/step/../checkpoint.py`` where
    ``gate/step -> real/torch/utils/data``) before permissions are restored
    prior to ``os.stat``.

    Because non-strict fallback results are never cacheable, neither
    ``_normalize_abs_source_path_cached`` nor ``_build_checkpoint_source_spec``
    nor ``_build_dynamo_disable_source_spec`` may retain the half-resolved
    ``gate/checkpoint.py`` path. Without calling ``cache_clear()``, subsequent
    real ``Attention(use_recompute_qkv_prep=True)`` and 48B
    ``OutputDiscardCheckpoint`` runs under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages
    and produce bit-exact gradients across C++/Python fallback and
    ``early_stop=True/False``.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    orig_dec_file = decorators_mod.__file__
    orig_ext_file = external_utils_mod.__file__
    orig_realpath = os.path.realpath
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)
    assert type(orig_dec_file) is str and os.path.isabs(orig_dec_file)
    assert type(orig_ext_file) is str and os.path.isabs(orig_ext_file)

    real_utils = tmp_path / "real" / "torch" / "utils"
    real_data = real_utils / "data"
    real_dynamo = tmp_path / "real" / "torch" / "_dynamo"
    real_data.mkdir(parents=True)
    real_dynamo.mkdir(parents=True)

    real_ckpt = real_utils / "checkpoint.py"
    real_eval = real_dynamo / "eval_frame.py"
    real_dec = real_dynamo / "decorators.py"
    real_ext = real_dynamo / "external_utils.py"
    os.symlink(orig_ckpt_file, real_ckpt)
    os.symlink(orig_eval_file, real_eval)
    os.symlink(orig_dec_file, real_dec)
    os.symlink(orig_ext_file, real_ext)

    gate = tmp_path / "gate"
    gate.mkdir()
    os.symlink(real_data, gate / "step")
    alias_ckpt = tmp_path / "alias.py"
    os.symlink(Path("gate") / "step" / ".." / "checkpoint.py", alias_ckpt)

    half_resolved_norm = os.path.normcase(str(gate / "checkpoint.py"))
    expected_real_ckpt_norm = os.path.normcase(os.path.realpath(orig_ckpt_file, strict=True))
    expected_real_eval_norm = os.path.normcase(os.path.realpath(orig_eval_file, strict=True))

    def run_48b_cold(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    can_chmod = os.geteuid() != 0 if hasattr(os, "geteuid") else False
    race_triggered = 0
    captured_half_resolved: List[str] = []

    def _racy_realpath(path: Any, *, strict: bool = False) -> Any:
        nonlocal race_triggered
        if str(path) == str(alias_ckpt):
            if strict:
                race_triggered += 1
                raise FileNotFoundError(errno.ENOENT, "transient strict ENOENT")
            if can_chmod:
                os.chmod(gate, 0o000)
                try:
                    half = orig_realpath(path, strict=False)
                finally:
                    os.chmod(gate, 0o755)
                captured_half_resolved.append(os.path.normcase(half))
                return half
            captured_half_resolved.append(half_resolved_norm)
            return str(gate / "checkpoint.py")
        return orig_realpath(path, strict=strict)

    try:
        _clear_source_path_caches()

        # Phase 1: trigger strict=True ENOENT + non-strict EACCES on `gate`
        # (restoring 0o755 before os.stat so os.stat raises ENOENT, not EACCES).
        with monkeypatch.context() as mp_cold:
            mp_cold.setattr(checkpoint_mod, "__file__", str(alias_ckpt))
            mp_cold.setattr(os.path, "realpath", _racy_realpath)

            x_cold = torch.randn(4, 3, requires_grad=True)
            with set_checkpoint_early_stop(early_stop):
                checkpoint(run_48b_cold, x_cold, use_reentrant=False).sum().backward()

            # Verify the half-resolved non-strict fallback was NEVER written into
            # _normalize_abs_source_path_cached or either source-spec cache.
            if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                norm_cache = odc_module._normalize_abs_source_path_cached
                assert (str(alias_ckpt), False) not in norm_cache
                assert (os.path.normcase(str(alias_ckpt)), False) not in norm_cache
                assert (half_resolved_norm, False) not in norm_cache
            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0
            if hasattr(odc_module, "_build_dynamo_disable_source_spec"):
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0

        # Phase 2: normal os.path.realpath and permissions restored — DO NOT call
        # cache_clear(). Both real Attention and the 48B case must authenticate
        # live recomputation, preserve storages, and match reference gradients.
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(alias_ckpt))

            # (a) Real Attention(use_recompute_qkv_prep=True) under outer non-reentrant AC
            torch.manual_seed(241)
            attn_ref = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=False,
            )
            attn_ckpt = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=True,
            )
            attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

            x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
            x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
            y_attn_ref = attn_ref(x_attn_ref)
            y_attn_ref.square().mean().backward()

            recorded.clear()
            with set_checkpoint_early_stop(early_stop):
                y_attn_ckpt = checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                y_attn_ckpt.square().mean().backward()

            assert torch.equal(y_attn_ckpt, y_attn_ref)
            assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
            assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
            for (name, p_ref), (_, p_ckpt) in zip(
                attn_ref.named_parameters(), attn_ckpt.named_parameters()
            ):
                assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad: {name}"
                assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
            assert len(recorded) == 2
            assert all(nbytes == 0 for nbytes in recorded[0])
            assert all(nbytes > 0 for nbytes in recorded[1])

            # (b) 48B OutputDiscardCheckpoint case under outer non-reentrant AC
            torch.manual_seed(251)
            x_48_ref = torch.randn(4, 3, requires_grad=True)
            x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
            y_48_ref = run_48b(x_48_ref)
            y_48_ref.sum().backward()

            recorded.clear()
            with set_checkpoint_early_stop(early_stop):
                y_48_ckpt = checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
                y_48_ckpt.sum().backward()

            assert torch.equal(y_48_ckpt, y_48_ref)
            assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
            assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], f"post-ENOENT/EACCES 48B storage mismatch (early_stop={early_stop}): {recorded}"

            if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                assert (str(alias_ckpt), False) in odc_module._normalize_abs_source_path_cached
            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
                ckpt_files, _ = odc_module._get_checkpoint_source_spec()
                assert expected_real_ckpt_norm in ckpt_files
                assert half_resolved_norm not in ckpt_files
            if hasattr(odc_module, "_get_dynamo_disable_source_spec"):
                dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
                assert expected_real_eval_norm in dynamo_files
                assert half_resolved_norm not in dynamo_files
            assert race_triggered >= 1
            assert half_resolved_norm in captured_half_resolved
    finally:
        if can_chmod:
            os.chmod(gate, stat.S_IRWXU)
        _clear_source_path_caches()


def test_split_source_candidates_missing_stat_does_not_poison_source_spec_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    When ``os.stat`` inside ``_split_typed_source_candidates_with_status``
    (or its plain-``str`` wrapper ``_split_source_candidates_with_status``,
    which defaults to ``expect_dir=False``) raises ``FileNotFoundError`` or
    ``NotADirectoryError`` (for example, a package directory or source file
    transiently moved away or replaced right after
    ``os.path.realpath(..., strict=True)`` succeeded), ``uncertain_or_transient``
    is set to ``True`` so neither ``_build_checkpoint_source_spec`` nor
    ``_build_dynamo_disable_source_spec`` caches a potentially incomplete spec
    (while ``expect_dir=False`` retains the path in ``file_candidates`` for
    current-call virtual-path matching and ``expect_dir=True`` skips it). Once
    restored, subsequent calls classify directories into ``dir_prefixes`` and
    populate both caches without calling ``cache_clear()``.
    """
    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    target_root = tmp_path / "target_root"
    target_pkg_dir = target_root / "torch" / "utils" / "checkpoint_pkg"
    target_pkg_dir.mkdir(parents=True)
    target_pkg_init = target_pkg_dir / "__init__.py"
    target_pkg_init.write_text("# pkg init\n")
    target_ckpt = target_root / "torch" / "utils" / "checkpoint.py"
    target_ckpt.write_text("# checkpoint\n")
    target_eval = target_root / "torch" / "_dynamo" / "eval_frame.py"
    target_dec = target_root / "torch" / "_dynamo" / "decorators.py"
    target_ext = target_root / "torch" / "_dynamo" / "external_utils.py"
    target_eval.parent.mkdir(parents=True)
    target_eval.write_text("# eval_frame\n")
    target_dec.write_text("# decorators\n")
    target_ext.write_text("# external_utils\n")

    link_root = tmp_path / "link_root"
    link_root.mkdir()
    link_torch = link_root / "torch"
    os.symlink(target_root / "torch", link_torch)
    link_pkg_dir = link_torch / "utils" / "checkpoint_pkg"
    link_pkg_init = link_pkg_dir / "__init__.py"
    link_ckpt = link_torch / "utils" / "checkpoint.py"
    link_eval = link_torch / "_dynamo" / "eval_frame.py"

    target_pkg_dir_norm = os.path.normcase(os.path.realpath(str(target_pkg_dir), strict=True))
    target_pkg_dir_prefix = (
        target_pkg_dir_norm
        if target_pkg_dir_norm.endswith(os.sep)
        else target_pkg_dir_norm + os.sep
    )
    target_pkg_init_norm = os.path.normcase(os.path.realpath(str(target_pkg_init), strict=True))
    link_pkg_abs = os.path.normcase(os.path.abspath(str(link_pkg_dir)))
    target_eval_norm = os.path.normcase(os.path.realpath(str(target_eval), strict=True))
    link_eval_abs = os.path.normcase(os.path.abspath(str(link_eval)))

    orig_stat = os.stat

    try:
        # 1. Direct _split_source_candidates_with_status checks for FileNotFoundError /
        # NotADirectoryError: retain candidate in file_candidates AND flag True.
        for exc in (FileNotFoundError("moved"), NotADirectoryError("replaced by file")):

            def _raise_missing(*args: Any, _exc: Exception = exc, **kwargs: Any) -> Any:
                raise _exc

            with monkeypatch.context() as mp:
                mp.setattr(os, "stat", _raise_missing)
                assert odc_module._split_source_candidates_with_status([target_pkg_dir_norm]) == (
                    (frozenset({target_pkg_dir_norm}), ()),
                    True,
                )
                assert odc_module._split_source_candidates([target_pkg_dir_norm]) == (
                    frozenset({target_pkg_dir_norm}),
                    (),
                )

        # 2. _get_checkpoint_source_spec (package layout: pkg/__init__.py) must not
        # cache when os.stat raises FileNotFoundError / NotADirectoryError on the
        # real package directory, and must classify into dir_prefixes and cache once
        # restored without cache_clear().
        for exc_cls in (FileNotFoundError, NotADirectoryError):
            _clear_source_path_caches()
            tripped_single = 0

            def _fail_pkg_dir_once(
                path: Any, *args: Any, _exc_cls: type[OSError] = exc_cls, **kwargs: Any
            ) -> Any:
                nonlocal tripped_single
                if str(path) == target_pkg_dir_norm and tripped_single == 0:
                    tripped_single += 1
                    raise _exc_cls("transient pkg dir stat failure")
                return orig_stat(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_pkg_init))
                with monkeypatch.context() as mp_stat:
                    mp_stat.setattr(os, "stat", _fail_pkg_dir_once)
                    ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                    assert tripped_single == 1
                    assert target_pkg_init_norm in ckpt_files
                    assert target_pkg_dir_norm not in ckpt_files
                    assert target_pkg_dir_prefix not in ckpt_dirs
                    assert (
                        str(link_pkg_dir),
                        True,
                    ) not in odc_module._normalize_abs_source_path_cached
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

                # Restore os.stat — DO NOT call cache_clear().
                ckpt_files_2, ckpt_dirs_2 = odc_module._get_checkpoint_source_spec()
                assert target_pkg_dir_prefix in ckpt_dirs_2
                assert target_pkg_dir_norm not in ckpt_files_2
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

            # Also verify when both realpath and symlink abspath fail os.stat
            # (dir_prefixes completely empty on the failing call).
            _clear_source_path_caches()
            pkg_targets = {target_pkg_dir_norm, link_pkg_abs}
            tripped_both = 0

            def _fail_both_pkg_dirs(
                path: Any, *args: Any, _exc_cls: type[OSError] = exc_cls, **kwargs: Any
            ) -> Any:
                nonlocal tripped_both
                if str(path) in pkg_targets:
                    tripped_both += 1
                    raise _exc_cls("transient dir unavailable")
                return orig_stat(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_pkg_init))
                with monkeypatch.context() as mp_stat:
                    mp_stat.setattr(os, "stat", _fail_both_pkg_dirs)
                    _, empty_dirs = odc_module._get_checkpoint_source_spec()
                    assert tripped_both == 1
                    assert empty_dirs == ()
                    assert (
                        str(link_pkg_dir),
                        True,
                    ) not in odc_module._normalize_abs_source_path_cached
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

                _, recovered_dirs = odc_module._get_checkpoint_source_spec()
                assert target_pkg_dir_prefix in recovered_dirs
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # 3. _get_dynamo_disable_source_spec must not cache when os.stat raises
        # FileNotFoundError / NotADirectoryError on a real dynamo target, and must
        # populate the cache once restored without cache_clear().
        for exc_cls in (FileNotFoundError, NotADirectoryError):
            _clear_source_path_caches()
            tripped_eval = 0

            def _fail_eval_stat(
                path: Any, *args: Any, _exc_cls: type[OSError] = exc_cls, **kwargs: Any
            ) -> Any:
                nonlocal tripped_eval
                if str(path) in {target_eval_norm, link_eval_abs}:
                    tripped_eval += 1
                    raise _exc_cls("transient eval_frame stat failure")
                return orig_stat(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
                mp.setattr(eval_frame_mod, "__file__", str(link_eval))
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)

                with monkeypatch.context() as mp_stat:
                    mp_stat.setattr(os, "stat", _fail_eval_stat)
                    dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
                    assert tripped_eval >= 1
                    assert target_eval_norm not in dynamo_files
                    assert (
                        str(link_eval),
                        False,
                    ) not in odc_module._normalize_abs_source_path_cached
                    assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0

                # Restore os.stat — DO NOT call cache_clear().
                dynamo_files_2, _ = odc_module._get_dynamo_disable_source_spec()
                assert target_eval_norm in dynamo_files_2
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
    finally:
        _clear_source_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
@pytest.mark.parametrize("stat_exc_cls", [FileNotFoundError, NotADirectoryError])
def test_output_discard_checkpoint_pkg_layout_stat_missing_does_not_poison_cache(
    early_stop: bool,
    force_python_fallback: bool,
    stat_exc_cls: type[OSError],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    End-to-end package-layout regression test: ``checkpoint_mod.__file__``
    points to a symlinked package ``__init__.py`` while the unmodified PyTorch
    checkpoint implementation is loaded from the real target directory's
    ``impl.py``. When ``os.path.realpath(..., strict=True)`` succeeds and
    ``os.stat`` on the real package directory transiently raises
    ``FileNotFoundError`` (directory briefly moved) or ``NotADirectoryError``
    (parent briefly replaced with a regular file), neither
    ``_build_checkpoint_source_spec`` nor ``_build_dynamo_disable_source_spec``
    may cache an incomplete spec. Without calling ``cache_clear()``, subsequent
    real ``Attention(use_recompute_qkv_prep=True)`` and 48B
    ``OutputDiscardCheckpoint`` runs under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages
    and produce bit-exact gradients across C++/Python fallback,
    ``early_stop=True/False``, and both missing-stat error classes.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    orig_dec_file = decorators_mod.__file__
    orig_ext_file = external_utils_mod.__file__
    orig_stat = os.stat
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)
    assert type(orig_dec_file) is str and os.path.isabs(orig_dec_file)
    assert type(orig_ext_file) is str and os.path.isabs(orig_ext_file)

    expected_real_eval_norm = os.path.normcase(os.path.realpath(orig_eval_file, strict=True))

    real_torch = tmp_path / "real" / "torch"
    real_utils = real_torch / "utils"
    real_pkg = real_utils / "checkpoint_pkg"
    real_pkg.mkdir(parents=True)
    (real_pkg / "__init__.py").write_text("# pkg init\n")
    real_impl = real_pkg / "impl.py"
    os.symlink(orig_ckpt_file, real_impl)
    real_ckpt = real_utils / "checkpoint.py"
    os.symlink(orig_ckpt_file, real_ckpt)

    real_dynamo = real_torch / "_dynamo"
    real_dynamo.mkdir(parents=True)
    real_eval = real_dynamo / "eval_frame.py"
    real_dec = real_dynamo / "decorators.py"
    real_ext = real_dynamo / "external_utils.py"
    real_eval.write_text("# eval_frame\n")
    os.symlink(orig_eval_file, real_dec)
    os.symlink(orig_ext_file, real_ext)

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    link_torch = link_parent / "torch"
    os.symlink(real_torch, link_torch)
    link_pkg = link_torch / "utils" / "checkpoint_pkg"
    link_eval = link_torch / "_dynamo" / "eval_frame.py"

    real_pkg_norm = os.path.normcase(os.path.realpath(str(real_pkg), strict=True))
    real_pkg_prefix = real_pkg_norm if real_pkg_norm.endswith(os.sep) else real_pkg_norm + os.sep
    link_pkg_abs = os.path.normcase(os.path.abspath(str(link_pkg)))
    real_eval_norm = os.path.normcase(os.path.realpath(str(real_eval), strict=True))
    link_eval_abs = os.path.normcase(os.path.abspath(str(link_eval)))

    spec = importlib.util.spec_from_file_location("torch.utils.checkpoint", str(real_impl))
    assert spec is not None and spec.loader is not None
    impl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl_mod)

    def run_48b_cold(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    pkg_moved = real_utils / "checkpoint_pkg_moved"
    utils_moved = real_torch / "utils_moved"
    eval_moved = real_dynamo / "eval_frame_moved.py"
    dynamo_moved = real_torch / "_dynamo_moved"

    pkg_state: dict[str, Any] = {
        "mode": "single",
        "active": False,
        "in_restore": False,
        "done": False,
        "trips": 0,
        "seen_types": set(),
    }
    dynamo_state: dict[str, Any] = {
        "active": False,
        "in_restore": False,
        "done": False,
        "pending": set(),
        "trips": 0,
        "seen_types": set(),
    }
    dynamo_targets = {real_eval_norm, link_eval_abs}

    def _activate_pkg_fault() -> None:
        if pkg_state["active"]:
            return
        if stat_exc_cls is FileNotFoundError:
            os.rename(real_pkg, pkg_moved)
        else:
            os.rename(real_utils, utils_moved)
            real_utils.write_text("transient regular file replacing utils dir")
        pkg_state["active"] = True

    def _restore_pkg_fault() -> None:
        if not pkg_state["active"] or pkg_state["in_restore"]:
            return
        pkg_state["in_restore"] = True
        try:
            if stat_exc_cls is FileNotFoundError:
                try:
                    os.rename(pkg_moved, real_pkg)
                except OSError:
                    pass
            else:
                try:
                    os.unlink(real_utils)
                except OSError:
                    pass
                try:
                    os.rename(utils_moved, real_utils)
                except OSError:
                    pass
            pkg_state["active"] = False
        finally:
            pkg_state["in_restore"] = False

    def _activate_dynamo_fault() -> None:
        if dynamo_state["active"]:
            return
        if stat_exc_cls is FileNotFoundError:
            os.rename(real_eval, eval_moved)
        else:
            os.rename(real_dynamo, dynamo_moved)
            real_dynamo.write_text("transient regular file replacing _dynamo dir")
        dynamo_state["active"] = True

    def _restore_dynamo_fault() -> None:
        if not dynamo_state["active"] or dynamo_state["in_restore"]:
            return
        dynamo_state["in_restore"] = True
        try:
            if stat_exc_cls is FileNotFoundError:
                try:
                    os.rename(eval_moved, real_eval)
                except OSError:
                    pass
            else:
                try:
                    os.unlink(real_dynamo)
                except OSError:
                    pass
                try:
                    os.rename(dynamo_moved, real_dynamo)
                except OSError:
                    pass
            dynamo_state["active"] = False
        finally:
            dynamo_state["in_restore"] = False

    def _restore_all() -> None:
        _restore_pkg_fault()
        _restore_dynamo_fault()

    def _real_fault_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if pkg_state["in_restore"] or dynamo_state["in_restore"]:
            return orig_stat(path, *args, **kwargs)
        path_str = str(path)
        if not pkg_state["done"]:
            if path_str == real_pkg_norm:
                _activate_pkg_fault()
                try:
                    return orig_stat(path, *args, **kwargs)
                except OSError as exc:
                    pkg_state["trips"] += 1
                    pkg_state["seen_types"].add(type(exc))
                    if pkg_state["mode"] == "single":
                        _restore_pkg_fault()
                        pkg_state["done"] = True
                    raise
            if pkg_state["active"] and path_str == link_pkg_abs:
                try:
                    return orig_stat(path, *args, **kwargs)
                except OSError as exc:
                    pkg_state["trips"] += 1
                    pkg_state["seen_types"].add(type(exc))
                    _restore_pkg_fault()
                    pkg_state["done"] = True
                    raise
        if not dynamo_state["done"] and path_str in dynamo_targets:
            _activate_dynamo_fault()
            try:
                return orig_stat(path, *args, **kwargs)
            except OSError as exc:
                dynamo_state["trips"] += 1
                dynamo_state["seen_types"].add(type(exc))
                dynamo_state["pending"].add(path_str)
                if len(dynamo_state["pending"]) == len(dynamo_targets):
                    _restore_dynamo_fault()
                    dynamo_state["done"] = True
                raise
        return orig_stat(path, *args, **kwargs)

    try:
        _clear_source_path_caches()

        # Phase 1a: single os.stat FileNotFoundError / NotADirectoryError on
        # real_pkg_norm right after os.path.realpath(..., strict=True) succeeds,
        # immediately restored -> must NOT cache incomplete spec.
        with monkeypatch.context() as mp_single:
            mp_single.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp_single.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp_single.setattr(
                decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py")
            )
            mp_single.setattr(os, "stat", _real_fault_stat)
            if hasattr(odc_module, "_get_checkpoint_source_spec"):
                _ = odc_module._get_checkpoint_source_spec()
                assert pkg_state["trips"] == 1
                assert pkg_state["seen_types"] == {stat_exc_cls}
            if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                assert (str(link_pkg), True) not in odc_module._normalize_abs_source_path_cached
            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

        # Phase 1b: os.stat FileNotFoundError / NotADirectoryError on real_eval
        # right after os.path.realpath(..., strict=True) succeeds -> must NOT
        # cache incomplete dynamo spec.
        with monkeypatch.context() as mp_single_dynamo:
            mp_single_dynamo.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp_single_dynamo.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp_single_dynamo.setattr(
                decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py")
            )
            mp_single_dynamo.setattr(os, "stat", _real_fault_stat)
            try:
                if hasattr(odc_module, "_get_dynamo_disable_source_spec"):
                    _ = odc_module._get_dynamo_disable_source_spec()
                    assert dynamo_state["trips"] == 1
                    assert dynamo_state["seen_types"] == {stat_exc_cls}
                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    assert (
                        str(link_eval),
                        False,
                    ) not in odc_module._normalize_abs_source_path_cached
                if hasattr(odc_module, "_build_dynamo_disable_source_spec"):
                    assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0
            finally:
                _restore_dynamo_fault()
                dynamo_state["done"] = True

        # Phase 1c: real cold outer checkpoint pass where real_pkg / real_utils
        # hits real OS FileNotFoundError / NotADirectoryError inside os.stat and
        # immediately restores -> verify _build_checkpoint_source_spec.currsize
        # stays 0 right after the failing cold lookup (before any later call
        # after restoration naturally populates it).
        pkg_state["mode"] = "single"
        pkg_state["done"] = False
        ckpt_currsize_after_cold_get: List[int] = []
        orig_get_ckpt_spec = getattr(odc_module, "_get_checkpoint_source_spec", None)
        spy_get_ckpt_spec: Any = None
        if callable(orig_get_ckpt_spec):
            _orig_get_ckpt_spec = orig_get_ckpt_spec

            def _spy_get_ckpt_spec(*args: Any, **kwargs: Any) -> Any:
                res = _orig_get_ckpt_spec(*args, **kwargs)
                ckpt_currsize_after_cold_get.append(
                    odc_module._build_checkpoint_source_spec.cache_info().currsize
                )
                return res

            spy_get_ckpt_spec = _spy_get_ckpt_spec

        with monkeypatch.context() as mp_cold:
            mp_cold.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp_cold.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp_cold.setattr(
                decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py")
            )
            mp_cold.setattr(os, "stat", _real_fault_stat)
            if spy_get_ckpt_spec is not None:
                mp_cold.setattr(odc_module, "_get_checkpoint_source_spec", spy_get_ckpt_spec)

            x_cold = torch.randn(4, 3, requires_grad=True)
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                impl_mod.checkpoint(run_48b_cold, x_cold, use_reentrant=False).sum().backward()

            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert pkg_state["trips"] == 2
                assert pkg_state["seen_types"] == {stat_exc_cls}
                assert len(ckpt_currsize_after_cold_get) >= 1
                assert ckpt_currsize_after_cold_get[0] == 0
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # Phase 2: directories restored — DO NOT call cache_clear(). Both real
        # Attention(use_recompute_qkv_prep=True) and the 48B case must classify
        # real_pkg into dir_prefixes, populate spec caches, preserve recomputed
        # storages, and match reference gradients bit-for-bit.
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))

            # (a) Real Attention(use_recompute_qkv_prep=True) under impl_mod.checkpoint
            torch.manual_seed(257)
            attn_ref = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=False,
            )
            attn_ckpt = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=True,
            )
            attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

            x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
            x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
            y_attn_ref = attn_ref(x_attn_ref)
            y_attn_ref.square().mean().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_attn_ckpt = impl_mod.checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                y_attn_ckpt.square().mean().backward()

            assert torch.equal(y_attn_ckpt, y_attn_ref)
            assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
            assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
            for (name, p_ref), (_, p_ckpt) in zip(
                attn_ref.named_parameters(), attn_ckpt.named_parameters()
            ):
                assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad: {name}"
                assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
            assert len(recorded) == 2
            assert all(nbytes == 0 for nbytes in recorded[0])
            assert all(nbytes > 0 for nbytes in recorded[1])

            # (b) 48B OutputDiscardCheckpoint case under impl_mod.checkpoint
            torch.manual_seed(263)
            x_48_ref = torch.randn(4, 3, requires_grad=True)
            x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
            y_48_ref = run_48b(x_48_ref)
            y_48_ref.sum().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_48_ckpt = impl_mod.checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
                y_48_ckpt.sum().backward()

            assert torch.equal(y_48_ckpt, y_48_ref)
            assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
            assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], (
                f"post-stat-missing 48B storage mismatch "
                f"(early_stop={early_stop}, exc={stat_exc_cls.__name__}): {recorded}"
            )

            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
                _, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                assert real_pkg_prefix in ckpt_dirs
            if hasattr(odc_module, "_get_dynamo_disable_source_spec"):
                dynamo_files, _ = odc_module._get_dynamo_disable_source_spec()
                assert expected_real_eval_norm in dynamo_files
                # Standard sibling checkpoint.py layout populates _build_dynamo_disable_source_spec
                # automatically without calling cache_clear().
                mp.setattr(checkpoint_mod, "__file__", str(link_torch / "utils" / "checkpoint.py"))
                dynamo_files_std, _ = odc_module._get_dynamo_disable_source_spec()
                assert expected_real_eval_norm in dynamo_files_std
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
    finally:
        _restore_all()
        _clear_source_path_caches()


def test_split_typed_source_candidates_type_mismatch_does_not_poison_source_spec_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """
    When ``os.stat`` inside ``_split_typed_source_candidates_with_status``
    returns normally without raising an exception but the filesystem object
    type disagrees with ``expect_dir`` (for example, a package directory
    briefly replaced by a regular file or FIFO, or a module source file briefly
    replaced by a directory or FIFO), the mismatched candidate must be added to
    neither ``dir_prefixes`` nor ``file_candidates`` and
    ``uncertain_or_transient`` must be ``True`` so neither
    ``_build_checkpoint_source_spec`` nor ``_build_dynamo_disable_source_spec``
    caches an incomplete/misclassified spec. Once the expected type is
    restored, subsequent calls recover and cache automatically without calling
    ``cache_clear()``.
    """
    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    target_root = tmp_path / "target_root"
    target_pkg_dir = target_root / "torch" / "utils" / "checkpoint_pkg"
    target_pkg_dir.mkdir(parents=True)
    target_pkg_init = target_pkg_dir / "__init__.py"
    target_pkg_init.write_text("# pkg init\n")
    target_ckpt = target_root / "torch" / "utils" / "checkpoint.py"
    target_ckpt.write_text("# checkpoint\n")
    target_eval = target_root / "torch" / "_dynamo" / "eval_frame.py"
    target_dec = target_root / "torch" / "_dynamo" / "decorators.py"
    target_ext = target_root / "torch" / "_dynamo" / "external_utils.py"
    target_eval.parent.mkdir(parents=True)
    target_eval.write_text("# eval_frame\n")
    target_dec.write_text("# decorators\n")
    target_ext.write_text("# external_utils\n")

    link_root = tmp_path / "link_root"
    link_root.mkdir()
    link_torch = link_root / "torch"
    os.symlink(target_root / "torch", link_torch)
    link_pkg_dir = link_torch / "utils" / "checkpoint_pkg"
    link_pkg_init = link_pkg_dir / "__init__.py"
    link_ckpt = link_torch / "utils" / "checkpoint.py"
    link_eval = link_torch / "_dynamo" / "eval_frame.py"

    target_pkg_dir_norm = os.path.normcase(os.path.realpath(str(target_pkg_dir), strict=True))
    target_pkg_dir_prefix = (
        target_pkg_dir_norm
        if target_pkg_dir_norm.endswith(os.sep)
        else target_pkg_dir_norm + os.sep
    )
    link_pkg_abs = os.path.normcase(os.path.abspath(str(link_pkg_dir)))
    link_pkg_prefix = link_pkg_abs if link_pkg_abs.endswith(os.sep) else link_pkg_abs + os.sep
    target_ckpt_norm = os.path.normcase(os.path.realpath(str(target_ckpt), strict=True))
    target_ckpt_prefix = (
        target_ckpt_norm if target_ckpt_norm.endswith(os.sep) else target_ckpt_norm + os.sep
    )
    link_ckpt_abs = os.path.normcase(os.path.abspath(str(link_ckpt)))
    link_ckpt_prefix = link_ckpt_abs if link_ckpt_abs.endswith(os.sep) else link_ckpt_abs + os.sep
    target_eval_norm = os.path.normcase(os.path.realpath(str(target_eval), strict=True))
    target_eval_prefix = (
        target_eval_norm if target_eval_norm.endswith(os.sep) else target_eval_norm + os.sep
    )
    link_eval_abs = os.path.normcase(os.path.abspath(str(link_eval)))
    link_eval_prefix = link_eval_abs if link_eval_abs.endswith(os.sep) else link_eval_abs + os.sep

    orig_stat = os.stat

    def _fake_stat_with_mode(mode: int) -> Any:
        class _FakeStat:
            st_mode = mode

        return _FakeStat()

    try:
        # 1. Direct _split_typed_source_candidates_with_status checks (both
        # simulated modes and real filesystem directory/file/FIFO objects).
        assert hasattr(odc_module, "_split_typed_source_candidates_with_status")
        split_typed = odc_module._split_typed_source_candidates_with_status

        # expect_dir=True encountering S_ISREG / S_ISFIFO / S_IFSOCK -> neither dir nor file, flag True.
        for wrong_mode in (stat.S_IFREG | 0o644, stat.S_IFIFO | 0o644, stat.S_IFSOCK | 0o644):
            with monkeypatch.context() as mp:
                mp.setattr(os, "stat", lambda *a, _m=wrong_mode, **kw: _fake_stat_with_mode(_m))
                assert split_typed([(target_pkg_dir_norm, True)]) == ((frozenset(), ()), True)

        # expect_dir=False encountering S_ISDIR / S_ISFIFO / S_IFSOCK -> neither file nor dir, flag True.
        for wrong_mode in (stat.S_IFDIR | 0o755, stat.S_IFIFO | 0o644, stat.S_IFSOCK | 0o644):
            with monkeypatch.context() as mp:
                mp.setattr(os, "stat", lambda *a, _m=wrong_mode, **kw: _fake_stat_with_mode(_m))
                assert split_typed([(target_ckpt_norm, False)]) == ((frozenset(), ()), True)

        # expect_dir=True encountering FileNotFoundError / NotADirectoryError -> skipped, flag True.
        for exc in (FileNotFoundError("missing dir"), NotADirectoryError("not a dir")):

            def _raise_missing(*args: Any, _exc: Exception = exc, **kwargs: Any) -> Any:
                raise _exc

            with monkeypatch.context() as mp:
                mp.setattr(os, "stat", _raise_missing)
                assert split_typed([(target_pkg_dir_norm, True)]) == ((frozenset(), ()), True)

        # Backward-compatible plain-str wrapper defaults to expect_dir=False:
        # real directory must NOT be placed into dir_prefixes and must flag True.
        assert odc_module._split_source_candidates_with_status([target_pkg_dir_norm]) == (
            (frozenset(), ()),
            True,
        )
        # Matching real filesystem types succeed with flag False.
        assert split_typed([(target_pkg_dir_norm, True), (target_ckpt_norm, False)]) == (
            (frozenset({target_ckpt_norm}), (target_pkg_dir_prefix,)),
            False,
        )
        if hasattr(os, "mkfifo"):
            fifo_path = tmp_path / "transient_fifo"
            os.mkfifo(fifo_path)
            fifo_norm = os.path.normcase(os.path.realpath(str(fifo_path), strict=True))
            assert split_typed([(fifo_norm, True)]) == ((frozenset(), ()), True)
            assert split_typed([(fifo_norm, False)]) == ((frozenset(), ()), True)
        if hasattr(socket, "AF_UNIX"):
            with tempfile.TemporaryDirectory(dir="/tmp", prefix="odcs_") as sock_root:
                sock_path = Path(sock_root) / "s.sock"
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    sock.bind(str(sock_path))
                finally:
                    sock.close()
                sock_norm = os.path.normcase(os.path.realpath(str(sock_path), strict=True))
                assert split_typed([(sock_norm, True)]) == ((frozenset(), ()), True)
                assert split_typed([(sock_norm, False)]) == ((frozenset(), ()), True)

        # 2. _get_checkpoint_source_spec (package layout: pkg/__init__.py) must not
        # cache when the real package directory briefly stats as S_ISREG or S_ISFIFO,
        # and must classify into dir_prefixes and cache once restored without cache_clear().
        for wrong_mode in (stat.S_IFREG | 0o644, stat.S_IFIFO | 0o644, stat.S_IFSOCK | 0o644):
            _clear_source_path_caches()
            pkg_targets = {target_pkg_dir_norm, link_pkg_abs}
            wrong_hits = 0

            def _wrong_type_pkg_dir(
                path: Any, *args: Any, _m: int = wrong_mode, **kwargs: Any
            ) -> Any:
                nonlocal wrong_hits
                if str(path) in pkg_targets:
                    wrong_hits += 1
                    return _fake_stat_with_mode(_m)
                return orig_stat(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_pkg_init))
                with monkeypatch.context() as mp_stat:
                    mp_stat.setattr(os, "stat", _wrong_type_pkg_dir)
                    ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                    assert wrong_hits == 1
                    assert target_pkg_dir_prefix not in ckpt_dirs
                    assert link_pkg_prefix not in ckpt_dirs
                    assert target_pkg_dir_norm not in ckpt_files
                    assert link_pkg_abs not in ckpt_files
                    assert (
                        str(link_pkg_dir),
                        True,
                    ) not in odc_module._normalize_abs_source_path_cached
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

                # Restore os.stat — DO NOT call cache_clear().
                ckpt_files_2, ckpt_dirs_2 = odc_module._get_checkpoint_source_spec()
                assert target_pkg_dir_prefix in ckpt_dirs_2
                assert link_pkg_prefix in ckpt_dirs_2
                assert target_pkg_dir_norm not in ckpt_files_2
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # 3. _get_checkpoint_source_spec (file layout: checkpoint.py) must not cache
        # when checkpoint.py briefly stats as S_ISDIR or S_ISFIFO, and must recover
        # into file_candidates and cache once restored without cache_clear().
        for wrong_mode in (stat.S_IFDIR | 0o755, stat.S_IFIFO | 0o644, stat.S_IFSOCK | 0o644):
            _clear_source_path_caches()
            ckpt_targets = {target_ckpt_norm, link_ckpt_abs}
            wrong_hits = 0

            def _wrong_type_ckpt_file(
                path: Any, *args: Any, _m: int = wrong_mode, **kwargs: Any
            ) -> Any:
                nonlocal wrong_hits
                if str(path) in ckpt_targets:
                    wrong_hits += 1
                    return _fake_stat_with_mode(_m)
                return orig_stat(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
                with monkeypatch.context() as mp_stat:
                    mp_stat.setattr(os, "stat", _wrong_type_ckpt_file)
                    ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                    assert wrong_hits == 1
                    assert target_ckpt_prefix not in ckpt_dirs
                    assert link_ckpt_prefix not in ckpt_dirs
                    assert target_ckpt_norm not in ckpt_files
                    assert (
                        str(link_ckpt),
                        False,
                    ) not in odc_module._normalize_abs_source_path_cached
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

                # Restore os.stat — DO NOT call cache_clear().
                ckpt_files_2, ckpt_dirs_2 = odc_module._get_checkpoint_source_spec()
                assert target_ckpt_norm in ckpt_files_2
                assert target_ckpt_prefix not in ckpt_dirs_2
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # 4. _get_dynamo_disable_source_spec must not cache when eval_frame.py briefly
        # stats as S_ISDIR or S_ISFIFO, and must recover into file_candidates and
        # cache once restored without cache_clear().
        for wrong_mode in (stat.S_IFDIR | 0o755, stat.S_IFIFO | 0o644, stat.S_IFSOCK | 0o644):
            _clear_source_path_caches()
            eval_targets = {target_eval_norm, link_eval_abs}
            wrong_hits = 0

            def _wrong_type_eval_file(
                path: Any, *args: Any, _m: int = wrong_mode, **kwargs: Any
            ) -> Any:
                nonlocal wrong_hits
                if str(path) in eval_targets:
                    wrong_hits += 1
                    return _fake_stat_with_mode(_m)
                return orig_stat(path, *args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
                mp.setattr(eval_frame_mod, "__file__", str(link_eval))
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)
                with monkeypatch.context() as mp_stat:
                    mp_stat.setattr(os, "stat", _wrong_type_eval_file)
                    dynamo_files, dynamo_dirs = odc_module._get_dynamo_disable_source_spec()
                    assert wrong_hits >= 1
                    assert target_eval_prefix not in dynamo_dirs
                    assert link_eval_prefix not in dynamo_dirs
                    assert target_eval_norm not in dynamo_files
                    assert (
                        str(link_eval),
                        False,
                    ) not in odc_module._normalize_abs_source_path_cached
                    assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0

                # Restore os.stat — DO NOT call cache_clear().
                dynamo_files_2, dynamo_dirs_2 = odc_module._get_dynamo_disable_source_spec()
                assert target_eval_norm in dynamo_files_2
                assert target_eval_prefix not in dynamo_dirs_2
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
    finally:
        _clear_source_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_pkg_dir_becomes_file_does_not_poison_cache(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    End-to-end real filesystem regression test (directory -> regular file):
    ``checkpoint_mod.__file__`` points to a symlinked package ``__init__.py``
    while the unmodified PyTorch checkpoint implementation is loaded from the
    real target directory's ``impl.py``. Keeping the parent directory and
    symlink intact, right after ``os.path.realpath(..., strict=True)`` succeeds,
    moving ``checkpoint_pkg`` aside and briefly writing a regular file at the
    same path causes real OS ``os.stat`` to succeed with ``S_ISREG`` instead of
    ``S_ISDIR``. Neither ``_build_checkpoint_source_spec`` nor
    ``_build_dynamo_disable_source_spec`` may cache the misclassified spec, and
    without calling ``cache_clear()`` subsequent real
    ``Attention(use_recompute_qkv_prep=True)`` and 48B
    ``OutputDiscardCheckpoint`` runs under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages
    and produce bit-exact gradients.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    orig_dec_file = decorators_mod.__file__
    orig_ext_file = external_utils_mod.__file__
    orig_stat = os.stat
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)
    assert type(orig_dec_file) is str and os.path.isabs(orig_dec_file)
    assert type(orig_ext_file) is str and os.path.isabs(orig_ext_file)

    real_torch = tmp_path / "real" / "torch"
    real_utils = real_torch / "utils"
    real_pkg = real_utils / "checkpoint_pkg"
    real_pkg.mkdir(parents=True)
    (real_pkg / "__init__.py").write_text("# pkg init\n")
    real_impl = real_pkg / "impl.py"
    os.symlink(orig_ckpt_file, real_impl)

    real_dynamo = real_torch / "_dynamo"
    real_dynamo.mkdir(parents=True)
    os.symlink(orig_eval_file, real_dynamo / "eval_frame.py")
    os.symlink(orig_dec_file, real_dynamo / "decorators.py")
    os.symlink(orig_ext_file, real_dynamo / "external_utils.py")

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    link_torch = link_parent / "torch"
    os.symlink(real_torch, link_torch)
    link_pkg = link_torch / "utils" / "checkpoint_pkg"

    real_pkg_norm = os.path.normcase(os.path.realpath(str(real_pkg), strict=True))
    real_pkg_prefix = real_pkg_norm if real_pkg_norm.endswith(os.sep) else real_pkg_norm + os.sep
    link_pkg_abs = os.path.normcase(os.path.abspath(str(link_pkg)))

    spec = importlib.util.spec_from_file_location("torch.utils.checkpoint", str(real_impl))
    assert spec is not None and spec.loader is not None
    impl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl_mod)

    def run_48b_cold(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    pkg_moved = real_utils / "checkpoint_pkg_moved"
    pkg_state: dict[str, Any] = {
        "mode": "single",
        "active": False,
        "in_restore": False,
        "done": False,
        "trips": 0,
        "seen_modes": [],
    }

    def _activate_pkg_file_swap() -> None:
        if pkg_state["active"]:
            return
        os.rename(real_pkg, pkg_moved)
        real_pkg.write_text("transient regular file replacing checkpoint_pkg dir")
        pkg_state["active"] = True

    def _restore_pkg_dir() -> None:
        if not pkg_state["active"] or pkg_state["in_restore"]:
            return
        pkg_state["in_restore"] = True
        try:
            if real_pkg.exists() and not real_pkg.is_dir() and not real_pkg.is_symlink():
                os.unlink(real_pkg)
            if pkg_moved.exists() and not real_pkg.exists():
                os.rename(pkg_moved, real_pkg)
            pkg_state["active"] = False
        finally:
            pkg_state["in_restore"] = False

    def _pkg_file_swap_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if pkg_state["in_restore"]:
            return orig_stat(path, *args, **kwargs)
        path_str = str(path)
        if not pkg_state["done"]:
            if path_str == real_pkg_norm:
                _activate_pkg_file_swap()
                try:
                    res = orig_stat(path, *args, **kwargs)
                    pkg_state["trips"] += 1
                    pkg_state["seen_modes"].append(res.st_mode)
                    if pkg_state["mode"] == "single":
                        _restore_pkg_dir()
                        pkg_state["done"] = True
                    return res
                except BaseException:
                    _restore_pkg_dir()
                    raise
            if pkg_state["active"] and path_str == link_pkg_abs:
                try:
                    res = orig_stat(path, *args, **kwargs)
                    pkg_state["trips"] += 1
                    pkg_state["seen_modes"].append(res.st_mode)
                    _restore_pkg_dir()
                    pkg_state["done"] = True
                    return res
                except BaseException:
                    _restore_pkg_dir()
                    raise
        return orig_stat(path, *args, **kwargs)

    try:
        # Phase 1a: single-shot swap of real_pkg directory -> regular file right
        # after strict=True succeeds; immediately restored -> must NOT cache.
        _clear_source_path_caches()
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp.setattr(eval_frame_mod, "__file__", str(link_torch / "_dynamo" / "eval_frame.py"))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))
            with monkeypatch.context() as mp_stat:
                mp_stat.setattr(os, "stat", _pkg_file_swap_stat)
                if hasattr(odc_module, "_get_checkpoint_source_spec"):
                    ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                    assert pkg_state["trips"] == 1
                    assert len(pkg_state["seen_modes"]) == 1
                    assert stat.S_ISREG(pkg_state["seen_modes"][0])
                    assert not stat.S_ISDIR(pkg_state["seen_modes"][0])
                    assert real_pkg_norm not in ckpt_files
                    assert real_pkg_prefix not in ckpt_dirs
                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    assert (str(link_pkg), True) not in odc_module._normalize_abs_source_path_cached
                if hasattr(odc_module, "_build_checkpoint_source_spec"):
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

        # Phase 1b: both real_pkg_norm and link_pkg_abs stat as S_ISREG ->
        # dir_prefixes empty and _build_checkpoint_source_spec currsize == 0.
        _clear_source_path_caches()
        pkg_state["mode"] = "both"
        pkg_state["done"] = False
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp.setattr(eval_frame_mod, "__file__", str(link_torch / "_dynamo" / "eval_frame.py"))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))
            with monkeypatch.context() as mp_stat:
                mp_stat.setattr(os, "stat", _pkg_file_swap_stat)
                if hasattr(odc_module, "_get_checkpoint_source_spec"):
                    ckpt_files_b, ckpt_dirs_b = odc_module._get_checkpoint_source_spec()
                    assert pkg_state["trips"] == 2
                    assert all(
                        stat.S_ISREG(m) and not stat.S_ISDIR(m) for m in pkg_state["seen_modes"]
                    )
                    assert ckpt_dirs_b == ()
                    assert real_pkg_norm not in ckpt_files_b
                    assert link_pkg_abs not in ckpt_files_b
                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    assert (str(link_pkg), True) not in odc_module._normalize_abs_source_path_cached
                if hasattr(odc_module, "_build_checkpoint_source_spec"):
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

        # Phase 1c: real cold outer checkpoint pass while real_pkg briefly becomes
        # a regular file (continuing with both source-spec caches still empty) ->
        # verify _build_checkpoint_source_spec stays empty right after the
        # failing cold lookup.
        pkg_state["mode"] = "single"
        pkg_state["done"] = False
        ckpt_currsize_after_cold_get: List[int] = []
        orig_get_ckpt_spec = getattr(odc_module, "_get_checkpoint_source_spec", None)
        spy_get_ckpt_spec: Any = None
        if callable(orig_get_ckpt_spec):
            _orig_get_ckpt_spec = orig_get_ckpt_spec

            def _spy_get_ckpt_spec(*args: Any, **kwargs: Any) -> Any:
                res = _orig_get_ckpt_spec(*args, **kwargs)
                ckpt_currsize_after_cold_get.append(
                    odc_module._build_checkpoint_source_spec.cache_info().currsize
                )
                return res

            spy_get_ckpt_spec = _spy_get_ckpt_spec

        with monkeypatch.context() as mp_cold:
            mp_cold.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp_cold.setattr(
                eval_frame_mod, "__file__", str(link_torch / "_dynamo" / "eval_frame.py")
            )
            mp_cold.setattr(
                decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py")
            )
            mp_cold.setattr(os, "stat", _pkg_file_swap_stat)
            if spy_get_ckpt_spec is not None:
                mp_cold.setattr(odc_module, "_get_checkpoint_source_spec", spy_get_ckpt_spec)

            x_cold = torch.randn(4, 3, requires_grad=True)
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                impl_mod.checkpoint(run_48b_cold, x_cold, use_reentrant=False).sum().backward()

            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert pkg_state["trips"] == 3
                assert len(ckpt_currsize_after_cold_get) >= 1
                assert ckpt_currsize_after_cold_get[0] == 0
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # Phase 2: real_pkg restored — DO NOT call cache_clear(). Consecutive real
        # Attention(use_recompute_qkv_prep=True) runs and 48B OutputDiscardCheckpoint
        # must classify real_pkg into dir_prefixes, preserve recomputed storages,
        # and match reference gradients bit-for-bit.
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp.setattr(eval_frame_mod, "__file__", str(link_torch / "_dynamo" / "eval_frame.py"))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))

            for round_idx in range(2):
                torch.manual_seed(271 + round_idx)
                attn_ref = Attention(
                    d_model=32,
                    n_heads=4,
                    n_kv_heads=2,
                    bias=False,
                    backend=AttentionBackendName.torch,
                    use_recompute_qkv_prep=False,
                )
                attn_ckpt = Attention(
                    d_model=32,
                    n_heads=4,
                    n_kv_heads=2,
                    bias=False,
                    backend=AttentionBackendName.torch,
                    use_recompute_qkv_prep=True,
                )
                attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

                x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
                x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
                y_attn_ref = attn_ref(x_attn_ref)
                y_attn_ref.square().mean().backward()

                recorded.clear()
                with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                    early_stop
                ):
                    y_attn_ckpt = impl_mod.checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                    y_attn_ckpt.square().mean().backward()

                assert torch.equal(y_attn_ckpt, y_attn_ref)
                assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
                assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
                for (name, p_ref), (_, p_ckpt) in zip(
                    attn_ref.named_parameters(), attn_ckpt.named_parameters()
                ):
                    assert (
                        p_ref.grad is not None and p_ckpt.grad is not None
                    ), f"missing grad: {name}"
                    assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
                assert len(recorded) == 2
                assert all(nbytes == 0 for nbytes in recorded[0])
                assert all(nbytes > 0 for nbytes in recorded[1])

            torch.manual_seed(277)
            x_48_ref = torch.randn(4, 3, requires_grad=True)
            x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
            y_48_ref = run_48b(x_48_ref)
            y_48_ref.sum().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_48_ckpt = impl_mod.checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
                y_48_ckpt.sum().backward()

            assert torch.equal(y_48_ckpt, y_48_ref)
            assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
            assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], f"post-pkg-dir-to-file 48B storage mismatch (early_stop={early_stop}): {recorded}"

            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
                ckpt_files_final, ckpt_dirs_final = odc_module._get_checkpoint_source_spec()
                assert real_pkg_prefix in ckpt_dirs_final
                assert real_pkg_norm not in ckpt_files_final
    finally:
        _restore_pkg_dir()
        _clear_source_path_caches()


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_source_file_becomes_dir_does_not_poison_cache(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    End-to-end real filesystem regression test (source file -> directory):
    ``checkpoint_mod.__file__`` points to a symlinked ``checkpoint.py`` copied
    from unmodified PyTorch and ``eval_frame_mod.__file__`` points to a
    symlinked ``eval_frame.py``. Right after ``os.path.realpath(..., strict=True)``
    succeeds, moving ``checkpoint.py`` / ``eval_frame.py`` aside and briefly
    creating a directory at the same path causes real OS ``os.stat`` to succeed
    with ``S_ISDIR`` instead of ``S_ISREG``. Neither
    ``_build_checkpoint_source_spec`` nor ``_build_dynamo_disable_source_spec``
    may cache the misclassified spec, and without calling ``cache_clear()``
    subsequent real ``Attention(use_recompute_qkv_prep=True)`` and 48B
    ``OutputDiscardCheckpoint`` runs under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages
    and produce bit-exact gradients.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    orig_dec_file = decorators_mod.__file__
    orig_ext_file = external_utils_mod.__file__
    orig_stat = os.stat
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)
    assert type(orig_dec_file) is str and os.path.isabs(orig_dec_file)
    assert type(orig_ext_file) is str and os.path.isabs(orig_ext_file)

    real_torch = tmp_path / "real" / "torch"
    real_utils = real_torch / "utils"
    real_utils.mkdir(parents=True)
    real_ckpt = real_utils / "checkpoint.py"
    real_ckpt.write_bytes(Path(orig_ckpt_file).read_bytes())

    real_dynamo = real_torch / "_dynamo"
    real_dynamo.mkdir(parents=True)
    real_eval = real_dynamo / "eval_frame.py"
    real_eval.write_bytes(Path(orig_eval_file).read_bytes())
    real_dec = real_dynamo / "decorators.py"
    real_ext = real_dynamo / "external_utils.py"
    os.symlink(orig_eval_file, real_dec)
    os.symlink(orig_ext_file, real_ext)

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    link_torch = link_parent / "torch"
    os.symlink(real_torch, link_torch)
    link_ckpt = link_torch / "utils" / "checkpoint.py"
    link_eval = link_torch / "_dynamo" / "eval_frame.py"

    real_ckpt_norm = os.path.normcase(os.path.realpath(str(real_ckpt), strict=True))
    real_ckpt_prefix = (
        real_ckpt_norm if real_ckpt_norm.endswith(os.sep) else real_ckpt_norm + os.sep
    )
    link_ckpt_abs = os.path.normcase(os.path.abspath(str(link_ckpt)))
    real_eval_norm = os.path.normcase(os.path.realpath(str(real_eval), strict=True))
    real_eval_prefix = (
        real_eval_norm if real_eval_norm.endswith(os.sep) else real_eval_norm + os.sep
    )
    link_eval_abs = os.path.normcase(os.path.abspath(str(link_eval)))

    spec = importlib.util.spec_from_file_location("torch.utils.checkpoint", str(real_ckpt))
    assert spec is not None and spec.loader is not None
    impl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl_mod)

    def run_48b_cold(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    ckpt_moved = real_utils / "checkpoint_moved.py"
    eval_moved = real_dynamo / "eval_frame_moved.py"

    ckpt_state: dict[str, Any] = {
        "mode": "single",
        "active": False,
        "in_restore": False,
        "done": False,
        "trips": 0,
        "seen_modes": [],
    }
    eval_state: dict[str, Any] = {
        "mode": "hold",
        "active": False,
        "in_restore": False,
        "done": False,
        "trips": 0,
        "seen_modes": [],
    }

    def _activate_ckpt_dir_swap() -> None:
        if ckpt_state["active"]:
            return
        os.rename(real_ckpt, ckpt_moved)
        os.mkdir(real_ckpt)
        ckpt_state["active"] = True

    def _restore_ckpt_file() -> None:
        if not ckpt_state["active"] or ckpt_state["in_restore"]:
            return
        ckpt_state["in_restore"] = True
        try:
            if real_ckpt.is_dir() and not real_ckpt.is_symlink():
                os.rmdir(real_ckpt)
            if ckpt_moved.exists() and not real_ckpt.exists():
                os.rename(ckpt_moved, real_ckpt)
            ckpt_state["active"] = False
        finally:
            ckpt_state["in_restore"] = False

    def _activate_eval_dir_swap() -> None:
        if eval_state["active"]:
            return
        os.rename(real_eval, eval_moved)
        os.mkdir(real_eval)
        eval_state["active"] = True

    def _restore_eval_file() -> None:
        if not eval_state["active"] or eval_state["in_restore"]:
            return
        eval_state["in_restore"] = True
        try:
            if real_eval.is_dir() and not real_eval.is_symlink():
                os.rmdir(real_eval)
            if eval_moved.exists() and not real_eval.exists():
                os.rename(eval_moved, real_eval)
            eval_state["active"] = False
        finally:
            eval_state["in_restore"] = False

    def _restore_all() -> None:
        _restore_ckpt_file()
        _restore_eval_file()

    def _file_dir_swap_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if ckpt_state["in_restore"] or eval_state["in_restore"]:
            return orig_stat(path, *args, **kwargs)
        path_str = str(path)
        if not ckpt_state["done"]:
            if path_str == real_ckpt_norm:
                _activate_ckpt_dir_swap()
                try:
                    res = orig_stat(path, *args, **kwargs)
                    ckpt_state["trips"] += 1
                    ckpt_state["seen_modes"].append(res.st_mode)
                    if ckpt_state["mode"] == "single":
                        _restore_ckpt_file()
                        ckpt_state["done"] = True
                    return res
                except BaseException:
                    _restore_ckpt_file()
                    raise
            if ckpt_state["active"] and path_str == link_ckpt_abs:
                try:
                    res = orig_stat(path, *args, **kwargs)
                    ckpt_state["trips"] += 1
                    ckpt_state["seen_modes"].append(res.st_mode)
                    _restore_ckpt_file()
                    ckpt_state["done"] = True
                    return res
                except BaseException:
                    _restore_ckpt_file()
                    raise
        if not eval_state["done"]:
            if path_str == real_eval_norm:
                _activate_eval_dir_swap()
                try:
                    res = orig_stat(path, *args, **kwargs)
                    eval_state["trips"] += 1
                    eval_state["seen_modes"].append(res.st_mode)
                    if eval_state["mode"] == "single":
                        _restore_eval_file()
                        eval_state["done"] = True
                    return res
                except BaseException:
                    _restore_eval_file()
                    raise
            if eval_state["active"] and path_str == link_eval_abs:
                try:
                    res = orig_stat(path, *args, **kwargs)
                    eval_state["trips"] += 1
                    eval_state["seen_modes"].append(res.st_mode)
                    if eval_state["mode"] == "single":
                        _restore_eval_file()
                        eval_state["done"] = True
                    return res
                except BaseException:
                    _restore_eval_file()
                    raise
        return orig_stat(path, *args, **kwargs)

    try:
        # Phase 1a: checkpoint.py briefly replaced by a directory right after
        # strict=True succeeds -> _build_checkpoint_source_spec must stay empty.
        _clear_source_path_caches()
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))
            with monkeypatch.context() as mp_stat:
                mp_stat.setattr(os, "stat", _file_dir_swap_stat)
                if hasattr(odc_module, "_get_checkpoint_source_spec"):
                    ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                    assert ckpt_state["trips"] == 1
                    assert len(ckpt_state["seen_modes"]) == 1
                    assert stat.S_ISDIR(ckpt_state["seen_modes"][0])
                    assert not stat.S_ISREG(ckpt_state["seen_modes"][0])
                    assert real_ckpt_prefix not in ckpt_dirs
                    assert real_ckpt_norm not in ckpt_files
                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    assert (
                        str(link_ckpt),
                        False,
                    ) not in odc_module._normalize_abs_source_path_cached
                if hasattr(odc_module, "_build_checkpoint_source_spec"):
                    assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

        # Phase 1b: eval_frame.py briefly replaced by a directory right after
        # strict=True succeeds (held as a directory across every stat within
        # this single spec build, then immediately restored) ->
        # _build_dynamo_disable_source_spec must stay empty.
        _clear_source_path_caches()
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))
            with monkeypatch.context() as mp_stat:
                mp_stat.setattr(os, "stat", _file_dir_swap_stat)
                try:
                    if hasattr(odc_module, "_get_dynamo_disable_source_spec"):
                        dynamo_files, dynamo_dirs = odc_module._get_dynamo_disable_source_spec()
                        assert eval_state["trips"] >= 1
                        assert len(eval_state["seen_modes"]) >= 1
                        assert all(
                            stat.S_ISDIR(m) and not stat.S_ISREG(m)
                            for m in eval_state["seen_modes"]
                        )
                        assert real_eval_prefix not in dynamo_dirs
                        assert real_eval_norm not in dynamo_files
                    if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                        assert (
                            str(link_eval),
                            False,
                        ) not in odc_module._normalize_abs_source_path_cached
                    if hasattr(odc_module, "_build_dynamo_disable_source_spec"):
                        assert (
                            odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0
                        )
                finally:
                    _restore_eval_file()
                    eval_state["done"] = True

        # Phase 1c: real cold outer checkpoint pass while checkpoint.py briefly
        # becomes a directory (continuing with both source-spec caches still
        # empty) -> verify _build_checkpoint_source_spec stays empty right after
        # the failing cold lookup.
        ckpt_state["mode"] = "both"
        ckpt_state["done"] = False
        eval_state["done"] = True
        ckpt_currsize_after_cold_get: List[int] = []
        orig_get_ckpt_spec = getattr(odc_module, "_get_checkpoint_source_spec", None)
        spy_get_ckpt_spec: Any = None
        if callable(orig_get_ckpt_spec):
            _orig_get_ckpt_spec = orig_get_ckpt_spec

            def _spy_get_ckpt_spec(*args: Any, **kwargs: Any) -> Any:
                res = _orig_get_ckpt_spec(*args, **kwargs)
                ckpt_currsize_after_cold_get.append(
                    odc_module._build_checkpoint_source_spec.cache_info().currsize
                )
                return res

            spy_get_ckpt_spec = _spy_get_ckpt_spec

        with monkeypatch.context() as mp_cold:
            mp_cold.setattr(checkpoint_mod, "__file__", str(link_ckpt))
            mp_cold.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp_cold.setattr(
                decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py")
            )
            mp_cold.setattr(os, "stat", _file_dir_swap_stat)
            if spy_get_ckpt_spec is not None:
                mp_cold.setattr(odc_module, "_get_checkpoint_source_spec", spy_get_ckpt_spec)

            x_cold = torch.randn(4, 3, requires_grad=True)
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                impl_mod.checkpoint(run_48b_cold, x_cold, use_reentrant=False).sum().backward()

            if hasattr(odc_module, "_build_checkpoint_source_spec"):
                assert ckpt_state["trips"] == 3
                assert len(ckpt_currsize_after_cold_get) >= 1
                assert ckpt_currsize_after_cold_get[0] == 0
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # Phase 2: checkpoint.py and eval_frame.py restored — DO NOT call
        # cache_clear(). Verify both specs populate cleanly with file_candidates
        # (not dir_prefixes), and consecutive real Attention + 48B runs succeed
        # with preserved recomputed storages and bit-exact gradients.
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_ckpt))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", str(link_torch / "_dynamo" / "decorators.py"))

            if hasattr(odc_module, "_get_checkpoint_source_spec"):
                ckpt_files_ok, ckpt_dirs_ok = odc_module._get_checkpoint_source_spec()
                assert real_ckpt_norm in ckpt_files_ok
                assert real_ckpt_prefix not in ckpt_dirs_ok
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
            if hasattr(odc_module, "_get_dynamo_disable_source_spec") and hasattr(
                odc_module, "_matches_source_file"
            ):
                dynamo_files_ok, dynamo_dirs_ok = odc_module._get_dynamo_disable_source_spec()
                assert real_eval_norm in dynamo_files_ok
                assert real_eval_prefix not in dynamo_dirs_ok
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
                assert odc_module._matches_source_file(
                    str(real_eval), dynamo_files_ok, dynamo_dirs_ok
                )

            for round_idx in range(2):
                torch.manual_seed(281 + round_idx)
                attn_ref = Attention(
                    d_model=32,
                    n_heads=4,
                    n_kv_heads=2,
                    bias=False,
                    backend=AttentionBackendName.torch,
                    use_recompute_qkv_prep=False,
                )
                attn_ckpt = Attention(
                    d_model=32,
                    n_heads=4,
                    n_kv_heads=2,
                    bias=False,
                    backend=AttentionBackendName.torch,
                    use_recompute_qkv_prep=True,
                )
                attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

                x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
                x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
                y_attn_ref = attn_ref(x_attn_ref)
                y_attn_ref.square().mean().backward()

                recorded.clear()
                with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                    early_stop
                ):
                    y_attn_ckpt = impl_mod.checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                    y_attn_ckpt.square().mean().backward()

                assert torch.equal(y_attn_ckpt, y_attn_ref)
                assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
                assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
                for (name, p_ref), (_, p_ckpt) in zip(
                    attn_ref.named_parameters(), attn_ckpt.named_parameters()
                ):
                    assert (
                        p_ref.grad is not None and p_ckpt.grad is not None
                    ), f"missing grad: {name}"
                    assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
                assert len(recorded) == 2
                assert all(nbytes == 0 for nbytes in recorded[0])
                assert all(nbytes > 0 for nbytes in recorded[1])

            torch.manual_seed(283)
            x_48_ref = torch.randn(4, 3, requires_grad=True)
            x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
            y_48_ref = run_48b(x_48_ref)
            y_48_ref.sum().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_48_ckpt = impl_mod.checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
                y_48_ckpt.sum().backward()

            assert torch.equal(y_48_ckpt, y_48_ref)
            assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
            assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], f"post-file-to-dir 48B storage mismatch (early_stop={early_stop}): {recorded}"
    finally:
        _restore_all()
        _clear_source_path_caches()


def _create_wrong_type_fs_entry(
    target_path: Path,
    wrong_kind: str,
    short_sock_dir: Path,
    *,
    for_dir: bool = False,
) -> None:
    """
    Create a real filesystem object at ``target_path`` whose ``os.stat`` mode
    disagrees with ``expect_dir`` (directory, FIFO, or ``AF_UNIX`` socket when
    expecting a regular file; regular file, FIFO, or ``AF_UNIX`` socket when
    expecting a directory).
    """
    if wrong_kind == "dir":
        if for_dir:
            target_path.write_text("transient regular file replacing expected dir\n")
        else:
            os.mkdir(target_path)
    elif wrong_kind == "fifo":
        assert hasattr(os, "mkfifo"), "os.mkfifo unavailable"
        os.mkfifo(target_path)
    elif wrong_kind == "sock":
        assert hasattr(socket, "AF_UNIX"), "socket.AF_UNIX unavailable"
        short_sock_dir.mkdir(parents=True, exist_ok=True)
        sock_path = short_sock_dir / "s.sock"
        if sock_path.exists() or sock_path.is_symlink():
            sock_path.unlink()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(sock_path))
        finally:
            sock.close()
        os.symlink(sock_path, target_path)
    else:
        raise ValueError(f"unsupported wrong_kind: {wrong_kind}")


def _remove_wrong_type_fs_entry(target_path: Path) -> None:
    if target_path.is_symlink() or (target_path.exists() and not target_path.is_dir()):
        os.unlink(target_path)
    elif target_path.is_dir():
        os.rmdir(target_path)


@pytest.mark.parametrize("wrong_kind", ["dir", "fifo", "sock"])
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_symlink_target_wrong_type_does_not_poison_normalize_cache(
    wrong_kind: str,
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    End-to-end symlink-target type-confusion regression test (module file):
    ``checkpoint_mod.__file__`` points to ``alias -> gate/checkpoint.py`` while
    the unmodified PyTorch checkpoint implementation is loaded from
    ``original_checkpoint.py``. On cold lookup, ``gate/checkpoint.py`` is
    temporarily a directory, FIFO, or Unix domain socket (all non-``S_ISREG``
    yet resolvable by ``os.path.realpath(..., strict=True)``), and is then
    restored to ``gate/checkpoint.py -> original_checkpoint.py``.

    Neither ``_normalize_abs_source_path_cached`` nor
    ``_build_checkpoint_source_spec`` nor ``_build_dynamo_disable_source_spec``
    may cache the temporary non-regular target. Without calling
    ``cache_clear()``, two consecutive real
    ``Attention(use_recompute_qkv_prep=True)`` runs and a 48B
    ``OutputDiscardCheckpoint`` run under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages
    and produce bit-exact gradients across ``dir``/``fifo``/``sock``,
    ``early_stop=True/False``, and C++/Python fallback.
    """
    if wrong_kind == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo unavailable")
    if wrong_kind == "sock" and not hasattr(socket, "AF_UNIX"):
        pytest.skip("socket.AF_UNIX unavailable")
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)

    real_torch = tmp_path / "real" / "torch"
    real_utils = real_torch / "utils"
    real_utils.mkdir(parents=True)
    real_ckpt = real_utils / "original_checkpoint.py"
    real_ckpt.write_bytes(Path(orig_ckpt_file).read_bytes())

    real_dynamo = real_torch / "_dynamo"
    real_dynamo.mkdir(parents=True)
    real_eval = real_dynamo / "eval_frame.py"
    os.symlink(orig_eval_file, real_eval)

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    gate_dir = link_parent / "gate"
    gate_dir.mkdir()
    gate_ckpt = gate_dir / "checkpoint.py"
    gate_eval = gate_dir / "eval_frame.py"
    os.symlink(real_eval, gate_eval)
    alias_ckpt = link_parent / "alias_checkpoint.py"
    os.symlink(gate_ckpt, alias_ckpt)

    real_ckpt_norm = os.path.normcase(os.path.realpath(str(real_ckpt), strict=True))
    spec = importlib.util.spec_from_file_location("torch.utils.checkpoint", str(real_ckpt))
    assert spec is not None and spec.loader is not None
    impl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl_mod)

    def run_48b_cold(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="odcs_") as short_sock_root:
        short_sock_dir = Path(short_sock_root)
        _create_wrong_type_fs_entry(gate_ckpt, wrong_kind, short_sock_dir, for_dir=False)
        try:
            st_mode = os.stat(gate_ckpt).st_mode
            if wrong_kind == "dir":
                assert stat.S_ISDIR(st_mode) and not stat.S_ISREG(st_mode)
            elif wrong_kind == "fifo":
                assert stat.S_ISFIFO(st_mode) and not stat.S_ISREG(st_mode)
            else:
                assert stat.S_ISSOCK(st_mode) and not stat.S_ISREG(st_mode)

            # Phase 1a: cold spec lookups while gate/checkpoint.py is dir/fifo/sock.
            # Record cold cache sizes and assert them after Phase 2 so regressions
            # also surface the downstream setStorage out-of-bounds crash directly.
            _clear_source_path_caches()
            cold_norm_currsize: int | None = None
            cold_ckpt_spec_currsize: int | None = None
            cold_dynamo_spec_currsize: int | None = None
            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(alias_ckpt))
                mp.setattr(eval_frame_mod, "__file__", None)
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)

                if hasattr(odc_module, "_get_checkpoint_source_spec"):
                    _ = odc_module._get_checkpoint_source_spec()
                with monkeypatch.context() as mp_d:
                    mp_d.setattr(dynamo_mod, "disable", None)
                    if hasattr(odc_module, "_get_dynamo_disable_source_spec"):
                        _ = odc_module._get_dynamo_disable_source_spec()
                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    cold_norm_currsize = (
                        odc_module._normalize_abs_source_path_cached.cache_info().currsize
                    )
                if hasattr(odc_module, "_build_checkpoint_source_spec"):
                    cold_ckpt_spec_currsize = (
                        odc_module._build_checkpoint_source_spec.cache_info().currsize
                    )
                if hasattr(odc_module, "_build_dynamo_disable_source_spec"):
                    cold_dynamo_spec_currsize = (
                        odc_module._build_dynamo_disable_source_spec.cache_info().currsize
                    )

            # Phase 1b: real cold outer checkpoint pass while gate/checkpoint.py is
            # still dir/fifo/sock -> caches must remain clean right after cold lookup.
            ckpt_currsize_after_cold_get: List[int] = []
            alias_in_norm_cache_after_cold: bool | None = None
            gate_in_norm_cache_after_cold: bool | None = None
            orig_get_ckpt_spec = getattr(odc_module, "_get_checkpoint_source_spec", None)
            spy_get_ckpt_spec: Any = None
            if callable(orig_get_ckpt_spec):
                _orig_get_ckpt_spec = orig_get_ckpt_spec

                def _spy_get_ckpt_spec(*args: Any, **kwargs: Any) -> Any:
                    res = _orig_get_ckpt_spec(*args, **kwargs)
                    ckpt_currsize_after_cold_get.append(
                        odc_module._build_checkpoint_source_spec.cache_info().currsize
                    )
                    return res

                spy_get_ckpt_spec = _spy_get_ckpt_spec

            with monkeypatch.context() as mp_cold:
                mp_cold.setattr(checkpoint_mod, "__file__", str(alias_ckpt))
                mp_cold.setattr(eval_frame_mod, "__file__", str(gate_eval))
                mp_cold.setattr(decorators_mod, "__file__", None)
                mp_cold.setattr(external_utils_mod, "__file__", None)
                if spy_get_ckpt_spec is not None:
                    mp_cold.setattr(odc_module, "_get_checkpoint_source_spec", spy_get_ckpt_spec)

                x_cold = torch.randn(4, 3, requires_grad=True)
                with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                    early_stop
                ):
                    impl_mod.checkpoint(run_48b_cold, x_cold, use_reentrant=False).sum().backward()

                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    alias_in_norm_cache_after_cold = (
                        str(alias_ckpt),
                        False,
                    ) in odc_module._normalize_abs_source_path_cached
                    gate_in_norm_cache_after_cold = (
                        str(gate_ckpt),
                        False,
                    ) in odc_module._normalize_abs_source_path_cached
        finally:
            _remove_wrong_type_fs_entry(gate_ckpt)

    # Restore gate/checkpoint.py -> original_checkpoint.py; DO NOT call cache_clear().
    os.symlink(real_ckpt, gate_ckpt)

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_mod, "__file__", str(alias_ckpt))
        mp.setattr(eval_frame_mod, "__file__", str(gate_eval))
        mp.setattr(decorators_mod, "__file__", None)
        mp.setattr(external_utils_mod, "__file__", None)

        for round_idx in range(2):
            torch.manual_seed(293 + round_idx)
            attn_ref = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=False,
            )
            attn_ckpt = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=True,
            )
            attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

            x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
            x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
            y_attn_ref = attn_ref(x_attn_ref)
            y_attn_ref.square().mean().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_attn_ckpt = impl_mod.checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                y_attn_ckpt.square().mean().backward()

            assert torch.equal(y_attn_ckpt, y_attn_ref)
            assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
            assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
            for (name, p_ref), (_, p_ckpt) in zip(
                attn_ref.named_parameters(), attn_ckpt.named_parameters()
            ):
                assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad: {name}"
                assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
            assert len(recorded) == 2
            assert all(nbytes == 0 for nbytes in recorded[0])
            assert all(nbytes > 0 for nbytes in recorded[1])

        torch.manual_seed(307)
        x_48_ref = torch.randn(4, 3, requires_grad=True)
        x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
        y_48_ref = run_48b(x_48_ref)
        y_48_ref.sum().backward()

        recorded.clear()
        with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(early_stop):
            y_48_ckpt = impl_mod.checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
            y_48_ckpt.sum().backward()

        assert torch.equal(y_48_ckpt, y_48_ref)
        assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
        assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
        assert recorded == [
            [0],
            [48],
        ], (
            f"post-symlink-wrong-type 48B storage mismatch "
            f"(wrong_kind={wrong_kind}, early_stop={early_stop}): {recorded}"
        )

        if cold_norm_currsize is not None:
            assert cold_norm_currsize == 0
        if cold_ckpt_spec_currsize is not None:
            assert cold_ckpt_spec_currsize == 0
        if cold_dynamo_spec_currsize is not None:
            assert cold_dynamo_spec_currsize == 0
        if alias_in_norm_cache_after_cold is not None:
            assert alias_in_norm_cache_after_cold is False
        if gate_in_norm_cache_after_cold is not None:
            assert gate_in_norm_cache_after_cold is False
        if hasattr(odc_module, "_build_checkpoint_source_spec"):
            assert len(ckpt_currsize_after_cold_get) >= 1
            assert ckpt_currsize_after_cold_get[0] == 0
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize >= 1
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
            assert (str(alias_ckpt), False) in odc_module._normalize_abs_source_path_cached
            ckpt_files_final, _ = odc_module._get_checkpoint_source_spec()
            assert real_ckpt_norm in ckpt_files_final


@pytest.mark.parametrize("wrong_kind", ["dir", "fifo", "sock"])
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_pkg_init_wrong_type_does_not_poison_normalize_cache(
    wrong_kind: str,
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    End-to-end package-layout symlink-target type-confusion regression test:
    ``checkpoint_mod.__file__`` points to ``alias_pkg_init -> gate/pkg/__init__.py``
    while the unmodified PyTorch checkpoint implementation is loaded from
    ``original_pkg/impl.py``. On cold lookup, ``gate/pkg/__init__.py`` is
    temporarily a directory, FIFO, or Unix domain socket and is then restored
    to ``gate/pkg/__init__.py -> original_pkg/__init__.py``.

    Neither ``_normalize_abs_source_path_cached`` nor
    ``_build_checkpoint_source_spec`` nor ``_build_dynamo_disable_source_spec``
    may cache the temporary non-regular target. Without calling
    ``cache_clear()``, two consecutive real
    ``Attention(use_recompute_qkv_prep=True)`` runs and a 48B
    ``OutputDiscardCheckpoint`` run under outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` must preserve recomputed storages,
    classify ``original_pkg`` into ``dir_prefixes``, and produce bit-exact
    gradients.
    """
    if wrong_kind == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo unavailable")
    if wrong_kind == "sock" and not hasattr(socket, "AF_UNIX"):
        pytest.skip("socket.AF_UNIX unavailable")
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)

    real_torch = tmp_path / "real" / "torch"
    real_pkg = real_torch / "utils" / "original_pkg"
    real_pkg.mkdir(parents=True)
    real_pkg_init = real_pkg / "__init__.py"
    real_pkg_init.write_text("# original pkg init\n")
    real_impl = real_pkg / "impl.py"
    os.symlink(orig_ckpt_file, real_impl)

    real_dynamo = real_torch / "_dynamo"
    real_dynamo.mkdir(parents=True)
    real_eval = real_dynamo / "eval_frame.py"
    os.symlink(orig_eval_file, real_eval)

    link_parent = tmp_path / "link_parent"
    link_parent.mkdir()
    gate_pkg = link_parent / "gate" / "pkg"
    gate_pkg.mkdir(parents=True)
    gate_pkg_init = gate_pkg / "__init__.py"
    alias_pkg_init = link_parent / "alias_pkg_init.py"
    os.symlink(gate_pkg_init, alias_pkg_init)
    link_eval = link_parent / "gate" / "eval_frame.py"
    os.symlink(real_eval, link_eval)

    real_pkg_norm = os.path.normcase(os.path.realpath(str(real_pkg), strict=True))
    real_pkg_prefix = real_pkg_norm if real_pkg_norm.endswith(os.sep) else real_pkg_norm + os.sep
    real_pkg_init_norm = os.path.normcase(os.path.realpath(str(real_pkg_init), strict=True))

    spec = importlib.util.spec_from_file_location("torch.utils.checkpoint", str(real_impl))
    assert spec is not None and spec.loader is not None
    impl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl_mod)

    def run_48b_cold(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="odcs_") as short_sock_root:
        short_sock_dir = Path(short_sock_root)
        _create_wrong_type_fs_entry(gate_pkg_init, wrong_kind, short_sock_dir, for_dir=False)
        try:
            _clear_source_path_caches()
            cold_norm_currsize: int | None = None
            cold_ckpt_spec_currsize: int | None = None
            cold_dynamo_spec_currsize: int | None = None
            alias_in_norm_cache_after_cold: bool | None = None
            gate_in_norm_cache_after_cold: bool | None = None
            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(alias_pkg_init))
                mp.setattr(eval_frame_mod, "__file__", None)
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)

                if hasattr(odc_module, "_get_checkpoint_source_spec"):
                    _ = odc_module._get_checkpoint_source_spec()
                with monkeypatch.context() as mp_d:
                    mp_d.setattr(dynamo_mod, "disable", None)
                    if hasattr(odc_module, "_get_dynamo_disable_source_spec"):
                        _ = odc_module._get_dynamo_disable_source_spec()
                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    cold_norm_currsize = (
                        odc_module._normalize_abs_source_path_cached.cache_info().currsize
                    )
                if hasattr(odc_module, "_build_checkpoint_source_spec"):
                    cold_ckpt_spec_currsize = (
                        odc_module._build_checkpoint_source_spec.cache_info().currsize
                    )
                if hasattr(odc_module, "_build_dynamo_disable_source_spec"):
                    cold_dynamo_spec_currsize = (
                        odc_module._build_dynamo_disable_source_spec.cache_info().currsize
                    )

            with monkeypatch.context() as mp_cold:
                mp_cold.setattr(checkpoint_mod, "__file__", str(alias_pkg_init))
                mp_cold.setattr(eval_frame_mod, "__file__", str(link_eval))
                mp_cold.setattr(decorators_mod, "__file__", None)
                mp_cold.setattr(external_utils_mod, "__file__", None)

                x_cold = torch.randn(4, 3, requires_grad=True)
                with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                    early_stop
                ):
                    impl_mod.checkpoint(run_48b_cold, x_cold, use_reentrant=False).sum().backward()

                if hasattr(odc_module, "_normalize_abs_source_path_cached"):
                    alias_in_norm_cache_after_cold = (
                        str(alias_pkg_init),
                        False,
                    ) in odc_module._normalize_abs_source_path_cached
                    gate_in_norm_cache_after_cold = (
                        str(gate_pkg_init),
                        False,
                    ) in odc_module._normalize_abs_source_path_cached
        finally:
            _remove_wrong_type_fs_entry(gate_pkg_init)

    # Restore gate/pkg/__init__.py -> original_pkg/__init__.py; DO NOT call cache_clear().
    os.symlink(real_pkg_init, gate_pkg_init)

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_mod, "__file__", str(alias_pkg_init))
        mp.setattr(eval_frame_mod, "__file__", str(link_eval))
        mp.setattr(decorators_mod, "__file__", None)
        mp.setattr(external_utils_mod, "__file__", None)

        for round_idx in range(2):
            torch.manual_seed(311 + round_idx)
            attn_ref = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=False,
            )
            attn_ckpt = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=True,
            )
            attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

            x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
            x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
            y_attn_ref = attn_ref(x_attn_ref)
            y_attn_ref.square().mean().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_attn_ckpt = impl_mod.checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                y_attn_ckpt.square().mean().backward()

            assert torch.equal(y_attn_ckpt, y_attn_ref)
            assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
            assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
            for (name, p_ref), (_, p_ckpt) in zip(
                attn_ref.named_parameters(), attn_ckpt.named_parameters()
            ):
                assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad: {name}"
                assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
            assert len(recorded) == 2
            assert all(nbytes == 0 for nbytes in recorded[0])
            assert all(nbytes > 0 for nbytes in recorded[1])

        torch.manual_seed(313)
        x_48_ref = torch.randn(4, 3, requires_grad=True)
        x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
        y_48_ref = run_48b(x_48_ref)
        y_48_ref.sum().backward()

        recorded.clear()
        with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(early_stop):
            y_48_ckpt = impl_mod.checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
            y_48_ckpt.sum().backward()

        assert torch.equal(y_48_ckpt, y_48_ref)
        assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
        assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
        assert recorded == [
            [0],
            [48],
        ], (
            f"post-pkg-init-wrong-type 48B storage mismatch "
            f"(wrong_kind={wrong_kind}, early_stop={early_stop}): {recorded}"
        )

        if cold_norm_currsize is not None:
            assert cold_norm_currsize == 0
        if cold_ckpt_spec_currsize is not None:
            assert cold_ckpt_spec_currsize == 0
        if cold_dynamo_spec_currsize is not None:
            assert cold_dynamo_spec_currsize == 0
        if alias_in_norm_cache_after_cold is not None:
            assert alias_in_norm_cache_after_cold is False
        if gate_in_norm_cache_after_cold is not None:
            assert gate_in_norm_cache_after_cold is False
        if hasattr(odc_module, "_build_checkpoint_source_spec"):
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize >= 1
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
            assert (str(alias_pkg_init), False) in odc_module._normalize_abs_source_path_cached
            _, ckpt_dirs_final = odc_module._get_checkpoint_source_spec()
            assert real_pkg_prefix in ckpt_dirs_final
            assert (
                odc_module._normalize_source_path(str(alias_pkg_init), expect_dir=False)
                == real_pkg_init_norm
            )


@pytest.mark.parametrize("wrong_kind", ["dir", "fifo", "sock"])
def test_output_discard_checkpoint_pkg_parent_dynamo_and_expect_dir_cache_isolation(
    wrong_kind: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    Verify strict ``expect_dir`` validation inside
    ``_normalize_abs_source_path_uncached`` across package parent directories
    (temporarily replaced by a regular file, FIFO, or Unix socket),
    ``torch._dynamo.eval_frame`` symlinks, derived ``_dynamo/*.py`` paths, and
    cross-``expect_dir`` cache key isolation so a cached file never satisfies
    an ``expect_dir=True`` lookup (and vice versa).
    """
    if wrong_kind == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo unavailable")
    if wrong_kind == "sock" and not hasattr(socket, "AF_UNIX"):
        pytest.skip("socket.AF_UNIX unavailable")

    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    orig_dec_file = decorators_mod.__file__
    orig_ext_file = external_utils_mod.__file__
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)
    assert type(orig_dec_file) is str and os.path.isabs(orig_dec_file)
    assert type(orig_ext_file) is str and os.path.isabs(orig_ext_file)

    real_root = tmp_path / "real_root"
    real_pkg = real_root / "pkg_parent" / "checkpoint_pkg"
    real_pkg.mkdir(parents=True)
    real_pkg_init = real_pkg / "__init__.py"
    real_pkg_init.write_text("# real pkg init\n")
    real_pkg_impl = real_pkg / "impl.py"
    real_pkg_impl.write_text("# real pkg impl\n")
    real_ckpt = real_root / "pkg_parent" / "checkpoint.py"
    real_ckpt.write_text("# real ckpt\n")

    real_dynamo_root = real_root / "dyn_root"
    real_dynamo_dir = real_dynamo_root / "_dynamo"
    real_dynamo_dir.mkdir(parents=True)
    real_eval = real_dynamo_dir / "eval_frame.py"
    real_dec = real_dynamo_dir / "decorators.py"
    real_ext = real_dynamo_dir / "external_utils.py"
    real_eval.write_text("# real eval\n")
    real_dec.write_text("# real dec\n")
    real_ext.write_text("# real ext\n")

    real_pkg_norm = os.path.normcase(os.path.realpath(str(real_pkg), strict=True))
    real_pkg_prefix = real_pkg_norm if real_pkg_norm.endswith(os.sep) else real_pkg_norm + os.sep
    real_ckpt_norm = os.path.normcase(os.path.realpath(str(real_ckpt), strict=True))
    real_eval_norm = os.path.normcase(os.path.realpath(str(real_eval), strict=True))
    real_dec_norm = os.path.normcase(os.path.realpath(str(real_dec), strict=True))

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="odcs_") as short_sock_root:
        short_sock_dir = Path(short_sock_root)

        # (a) Package parent directory temporarily becomes file / FIFO / socket
        # (link_pkg -> gate_pkg where link_pkg/__init__.py is passed as checkpoint_mod.__file__).
        link_parent = tmp_path / "link_parent"
        link_parent.mkdir()
        link_pkg = link_parent / "checkpoint_pkg"
        gate_pkg = link_parent / "gate_pkg"
        _create_wrong_type_fs_entry(gate_pkg, wrong_kind, short_sock_dir, for_dir=True)
        os.symlink(gate_pkg, link_pkg)
        try:
            _clear_source_path_caches()
            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
                mp.setattr(eval_frame_mod, "__file__", None)
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)

                assert odc_module._get_checkpoint_source_spec() == (frozenset(), ())
                assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0
        finally:
            _remove_wrong_type_fs_entry(gate_pkg)

        # Restore gate_pkg -> real_pkg directory; DO NOT call cache_clear().
        os.symlink(real_pkg, gate_pkg)
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(link_pkg / "__init__.py"))
            mp.setattr(eval_frame_mod, "__file__", None)
            mp.setattr(decorators_mod, "__file__", None)
            mp.setattr(external_utils_mod, "__file__", None)
            mp.setattr(dynamo_mod, "disable", None)

            ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
            assert real_pkg_prefix in ckpt_dirs
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize >= 1
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1
            assert odc_module._matches_source_file(str(real_pkg_impl), ckpt_files, ckpt_dirs)

        # (b) Direct torch._dynamo.eval_frame symlink target temporarily becomes dir / FIFO / sock.
        gate_eval = link_parent / "gate_eval.py"
        link_eval = link_parent / "link_eval.py"
        _create_wrong_type_fs_entry(gate_eval, wrong_kind, short_sock_dir, for_dir=False)
        os.symlink(gate_eval, link_eval)
        try:
            _clear_source_path_caches()
            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", None)
                mp.setattr(eval_frame_mod, "__file__", str(link_eval))
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)

                assert odc_module._get_dynamo_disable_source_spec() == (frozenset(), ())
                assert odc_module._normalize_abs_source_path_cached.cache_info().currsize == 0
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0
        finally:
            _remove_wrong_type_fs_entry(gate_eval)

        # Restore gate_eval -> real_eval; DO NOT call cache_clear().
        os.symlink(real_eval, gate_eval)
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", None)
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", None)
            mp.setattr(external_utils_mod, "__file__", None)
            mp.setattr(dynamo_mod, "disable", None)

            dynamo_files, dynamo_dirs = odc_module._get_dynamo_disable_source_spec()
            assert real_eval_norm in dynamo_files
            assert odc_module._normalize_abs_source_path_cached.cache_info().currsize >= 1
            assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
            assert odc_module._matches_source_file(str(real_eval), dynamo_files, dynamo_dirs)

        # (c) Derived _dynamo/*.py candidate (via checkpoint_mod.__file__ package root)
        # temporarily becomes dir / FIFO / sock.
        derived_root = tmp_path / "derived_root"
        (derived_root / "utils").mkdir(parents=True)
        (derived_root / "_dynamo").mkdir(parents=True)
        derived_ckpt = derived_root / "utils" / "checkpoint.py"
        derived_ckpt.write_text("# derived ckpt\n")
        derived_eval = derived_root / "_dynamo" / "eval_frame.py"
        derived_ext = derived_root / "_dynamo" / "external_utils.py"
        derived_dec = derived_root / "_dynamo" / "decorators.py"
        os.symlink(orig_eval_file, derived_eval)
        os.symlink(orig_ext_file, derived_ext)
        _create_wrong_type_fs_entry(derived_dec, wrong_kind, short_sock_dir, for_dir=False)
        try:
            _clear_source_path_caches()
            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(derived_ckpt))
                mp.setattr(eval_frame_mod, "__file__", None)
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)

                dynamo_files_c, dynamo_dirs_c = odc_module._get_dynamo_disable_source_spec()
                assert real_dec_norm not in dynamo_files_c
                assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize == 0
                assert not odc_module._matches_source_file(
                    str(derived_dec), dynamo_files_c, dynamo_dirs_c
                )
                assert (str(derived_dec), False) not in odc_module._normalize_abs_source_path_cached
        finally:
            _remove_wrong_type_fs_entry(derived_dec)

        # Restore derived _dynamo/decorators.py -> real_dec; DO NOT call cache_clear().
        os.symlink(real_dec, derived_dec)
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(derived_ckpt))
            mp.setattr(eval_frame_mod, "__file__", None)
            mp.setattr(decorators_mod, "__file__", None)
            mp.setattr(external_utils_mod, "__file__", None)
            mp.setattr(dynamo_mod, "disable", None)

            dynamo_files_c2, dynamo_dirs_c2 = odc_module._get_dynamo_disable_source_spec()
            assert real_dec_norm in dynamo_files_c2
            assert (str(derived_dec), False) in odc_module._normalize_abs_source_path_cached
            assert odc_module._build_dynamo_disable_source_spec.cache_info().currsize >= 1
            assert odc_module._matches_source_file(str(real_dec), dynamo_files_c2, dynamo_dirs_c2)

        # (d) Cross-expect_dir cache isolation: caching a path as expect_dir=False
        # must never satisfy expect_dir=True (and vice versa).
        _clear_source_path_caches()
        assert odc_module._normalize_source_path(str(real_ckpt), expect_dir=False) == real_ckpt_norm
        assert (str(real_ckpt), False) in odc_module._normalize_abs_source_path_cached
        assert odc_module._normalize_source_path(str(real_ckpt), expect_dir=True) is None
        assert (str(real_ckpt), True) not in odc_module._normalize_abs_source_path_cached
        assert odc_module._normalize_source_path(str(real_pkg), expect_dir=True) == real_pkg_norm
        assert (str(real_pkg), True) in odc_module._normalize_abs_source_path_cached
        assert odc_module._normalize_source_path(str(real_pkg), expect_dir=False) is None
        assert (str(real_pkg), False) not in odc_module._normalize_abs_source_path_cached


@pytest.mark.parametrize("sparse_layout", ["csc", "bsr", "bsc", "csr", "coo"])
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_sparse_compressed_shares_values_storage(
    sparse_layout: str,
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    When SAC caches a sparse compressed tensor (``CSC`` / ``BSR`` / ``BSC``,
    with ``CSR`` and ``COO`` controls) via
    ``create_selective_checkpoint_contexts([torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size])``
    (or ``_sparse_coo_tensor_with_dims_and_tensors.default`` for ``COO``) whose
    ``values`` shares storage with an ``OutputDiscardCheckpoint`` 64B dense
    output, ``_is_storage_cached_by_sac`` must detect the storage alias through
    the backing ``values`` tensor and preserve the 64B storage across forward
    and recomputation with matching gradients.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(107)
    x_ref = torch.randn(4, 4, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    crow_1d = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int64)
    col_1d = torch.arange(4, dtype=torch.int64).repeat(4)
    crow_b = torch.tensor([[0, 2, 4]], dtype=torch.int64)
    col_b = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    coo_idx = torch.stack(
        [
            torch.arange(4, dtype=torch.int64).repeat_interleave(4),
            torch.arange(4, dtype=torch.int64).repeat(4),
        ],
        dim=0,
    )

    def make_sparse(v: torch.Tensor) -> torch.Tensor:
        if sparse_layout == "csr":
            return torch.sparse_csr_tensor(crow_1d, col_1d, v.detach().reshape(16), (4, 4))
        if sparse_layout == "csc":
            return torch.sparse_csc_tensor(crow_1d, col_1d, v.detach().reshape(16), (4, 4))
        if sparse_layout == "bsr":
            return torch.sparse_bsr_tensor(crow_b, col_b, v.detach().reshape(1, 4, 2, 2), (1, 4, 4))
        if sparse_layout == "bsc":
            return torch.sparse_bsc_tensor(crow_b, col_b, v.detach().reshape(1, 4, 2, 2), (1, 4, 4))
        if sparse_layout == "coo":
            return torch.sparse_coo_tensor(coo_idx, v.detach().reshape(16), (4, 4))
        raise ValueError(f"unsupported sparse_layout: {sparse_layout}")

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        h = torch.sin(inp)
        s = make_sparse(h)
        vals = s.values() if sparse_layout != "coo" else s._values()
        v = vals.reshape(16).narrow(0, 0, 1).expand_as(h)
        z = h * (2.0 + 0.1 * v)
        return z.cos()

    values_nbytes: List[int] = []

    def f_ckpt(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        s = make_sparse(h)
        vals = s.values() if sparse_layout != "coo" else s._values()
        v_nbytes = vals.untyped_storage().nbytes()
        values_nbytes.append(v_nbytes)
        assert v_nbytes == 64, (
            f"SAC-cached {sparse_layout} values storage was invalidated: "
            f"values_nbytes={values_nbytes}, recorded={recorded}"
        )
        v = vals.reshape(16).narrow(0, 0, 1).expand_as(h)
        z = h * (2.0 + 0.1 * v)
        d.discard_output_and_register_recompute(z)
        return z.cos()

    y_ref = f_ref(x_ref)
    y_ref.sum().backward()

    cached_op = (
        torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors.default
        if sparse_layout == "coo"
        else torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size
    )
    sac_sparse_ctx = functools.partial(create_selective_checkpoint_contexts, [cached_op])
    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            f_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=sac_sparse_ctx,
        )
        y_ckpt.sum().backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    assert recorded == [
        [64],
        [64],
    ], (
        f"SAC-cached {sparse_layout} tensor sharing values storage must preserve 64B dense "
        f"storage: {recorded}"
    )


@pytest.mark.parametrize("sparse_layout", ["csc", "bsr", "bsc", "coo"])
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_with_unrelated_sparse_compressed_tensors(
    sparse_layout: str,
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    When SAC caches an unrelated ``CSC`` / ``BSR`` / ``BSC`` / ``COO`` sparse
    tensor that does not alias an ``OutputDiscardCheckpoint`` 48B dense output,
    ``_is_storage_cached_by_sac`` must not raise ``NotImplementedError`` and
    must still discard the 48B dense output to 0B during forward while
    preserving 48B during recomputation with matching gradients.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(109)
    p2_ref = torch.nn.Linear(3, 3, bias=False)
    p2 = copy.deepcopy(p2_ref)
    x_ref = torch.randn(4, 3, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    crow_1d = torch.tensor([0, 4, 8, 12], dtype=torch.int64)
    col_1d = torch.arange(4, dtype=torch.int64).repeat(3)
    crow_b = torch.tensor([[0, 2, 4]], dtype=torch.int64)
    col_b = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    coo_idx = torch.stack(
        [
            torch.arange(4, dtype=torch.int64).repeat_interleave(3),
            torch.arange(3, dtype=torch.int64).repeat(4),
        ],
        dim=0,
    )

    def make_unrelated_sparse(inp: torch.Tensor) -> torch.Tensor:
        if sparse_layout == "csc":
            vals = inp.detach().reshape(12)
            return torch.sparse_csc_tensor(crow_1d, col_1d, vals, (4, 3))
        if sparse_layout in ("bsr", "bsc"):
            vals = (inp.detach().sum().view(1, 1, 1, 1).expand(1, 4, 2, 2)).contiguous()
            ctor = torch.sparse_bsr_tensor if sparse_layout == "bsr" else torch.sparse_bsc_tensor
            return ctor(crow_b, col_b, vals, (1, 4, 4))
        if sparse_layout == "coo":
            vals = inp.detach().reshape(12)
            return torch.sparse_coo_tensor(coo_idx, vals, (4, 3))
        raise ValueError(f"unsupported sparse_layout: {sparse_layout}")

    def f_ref(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        s = make_unrelated_sparse(inp)
        vals = s.values() if sparse_layout != "coo" else s._values()
        h = torch.sin(inp)
        z = F.linear(h, weight)
        return z.cos().square().sum() + 0.01 * vals.sum()

    def f_ckpt(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        s = make_unrelated_sparse(inp)
        vals = s.values() if sparse_layout != "coo" else s._values()
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = F.linear(h, weight)
        d.discard_output_and_register_recompute(z)
        return z.cos().square().sum() + 0.01 * vals.sum()

    y_ref = f_ref(x_ref, p2_ref.weight)
    y_ref.backward()

    cached_op = (
        torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors.default
        if sparse_layout == "coo"
        else torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size
    )
    sac_sparse_ctx = functools.partial(create_selective_checkpoint_contexts, [cached_op])
    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            f_ckpt,
            x_ckpt,
            p2.weight,
            use_reentrant=False,
            context_fn=sac_sparse_ctx,
        )
        y_ckpt.backward()

    torch.testing.assert_close(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    assert p2_ref.weight.grad is not None and p2.weight.grad is not None
    torch.testing.assert_close(p2.weight.grad, p2_ref.weight.grad, atol=1e-6, rtol=1e-6)
    assert len(recorded) >= 2
    assert recorded[0] == [
        0
    ], f"forward must discard non-aliased 48B dense output to 0B ({sparse_layout}): {recorded}"
    assert all(
        entry == [48] for entry in recorded[1:]
    ), f"recomputation must preserve 48B storage ({sparse_layout}): {recorded}"


def test_is_storage_cached_by_sac_backing_tensors_and_offsets(monkeypatch: pytest.MonkeyPatch):
    """
    ``_extract_backing_tensors`` and ``_is_storage_cached_by_sac`` must detect
    storage aliases through backing tensors of all non-strided and nested
    layouts (``CSR``/``CSC``/``BSR``/``BSC`` values and compressed/plain index
    tensors, ``COO`` values and indices, and jagged/nested ``_values`` and
    ``_offsets``) across both PyTorch 2.10–2.12 (``list``) and PyTorch 2.13
    (``dict``) SAC caches, must never raise ``NotImplementedError`` on
    unrelated sparse tensors, and must not mutate active SAC ``mode.storage``
    or ``mode.func_counter``.
    """
    assert odc_module._CachingTorchDispatchMode is not None
    assert odc_module._get_current_dispatch_mode_stack is not None
    assert hasattr(odc_module, "_extract_backing_tensors")

    class _FakeSACMode(odc_module._CachingTorchDispatchMode):
        def __init__(self, storage: Any):
            self.storage = storage

    torch.manual_seed(113)
    dense_vals = torch.randn(4, 4)
    dense_crow_1d = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int64)
    dense_col_1d = torch.arange(4, dtype=torch.int64).repeat(4)
    dense_crow_b = torch.tensor([[0, 2, 4]], dtype=torch.int64)
    dense_col_b = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    dense_coo_idx = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int64)
    dense_jagged_offsets = torch.tensor([0, 4, 16], dtype=torch.int64)
    unrelated_dense = torch.randn(4, 4)

    shared_csr = torch.sparse_csr_tensor(
        dense_crow_1d, dense_col_1d, dense_vals.reshape(16), (4, 4)
    )
    shared_csc = torch.sparse_csc_tensor(
        dense_crow_1d, dense_col_1d, dense_vals.reshape(16), (4, 4)
    )
    shared_bsr = torch.sparse_bsr_tensor(
        dense_crow_b, dense_col_b, dense_vals.reshape(1, 4, 2, 2), (1, 4, 4)
    )
    shared_bsc = torch.sparse_bsc_tensor(
        dense_crow_b, dense_col_b, dense_vals.reshape(1, 4, 2, 2), (1, 4, 4)
    )
    shared_coo = torch.sparse_coo_tensor(dense_coo_idx, dense_vals.reshape(16)[:3], (4, 4))
    shared_jagged_offsets = torch.nested.nested_tensor_from_jagged(
        torch.randn(16), offsets=dense_jagged_offsets
    )

    # Index-only aliasing (values do not alias the target index/offset tensors).
    idx_csr = torch.sparse_csr_tensor(dense_crow_1d, dense_col_1d, torch.randn(16), (4, 4))
    idx_csc = torch.sparse_csc_tensor(dense_crow_1d, dense_col_1d, torch.randn(16), (4, 4))
    idx_bsr = torch.sparse_bsr_tensor(dense_crow_b, dense_col_b, torch.randn(1, 4, 2, 2), (1, 4, 4))
    idx_bsc = torch.sparse_bsc_tensor(dense_crow_b, dense_col_b, torch.randn(1, 4, 2, 2), (1, 4, 4))
    idx_coo = torch.sparse_coo_tensor(dense_coo_idx, torch.randn(3), (4, 4))

    unrelated_csr = torch.randn(4, 4).to_sparse_csr()
    unrelated_csc = torch.randn(4, 4).to_sparse_csc()
    unrelated_bsr = torch.randn(1, 4, 4).to_sparse_bsr(blocksize=(2, 2))
    unrelated_bsc = torch.randn(1, 4, 4).to_sparse_bsc(blocksize=(2, 2))
    unrelated_coo = torch.randn(4, 4).to_sparse()
    unrelated_jagged = torch.nested.nested_tensor_from_jagged(
        torch.randn(16), offsets=torch.tensor([0, 4, 16], dtype=torch.int64)
    )

    with torch._C._DisableTorchDispatch():
        for sp in (shared_csr, shared_csc, shared_bsr, shared_bsc, shared_coo):
            backing = odc_module._extract_backing_tensors(sp)
            assert len(backing) >= 2
            assert any(torch._C._is_alias_of(sub, dense_vals) for sub in backing)
        jagged_backing = odc_module._extract_backing_tensors(shared_jagged_offsets)
        assert any(torch._C._is_alias_of(sub, dense_jagged_offsets) for sub in jagged_backing)
        assert odc_module._extract_backing_tensors(unrelated_dense) == []

    # Verify values aliasing, index aliasing, and jagged _offsets aliasing across
    # both PyTorch 2.10-2.12 (list) and PyTorch 2.13 (dict) SAC cache layouts.
    for fake_storage in (
        {
            torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size: [
                _VersionWrapper(shared_csc),
                _VersionWrapper(shared_bsr),
                _VersionWrapper(shared_bsc),
                unrelated_csr,
                unrelated_csc,
                unrelated_bsr,
                unrelated_bsc,
            ],
            torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors.default: [
                _VersionWrapper(shared_coo),
                unrelated_coo,
            ],
            torch.ops.aten._nested_view_from_jagged.default: [
                _VersionWrapper(shared_jagged_offsets),
                unrelated_jagged,
            ],
        },
        {
            ("csc", 0): {0: _VersionWrapper(shared_csc)},
            ("bsr", 1): {0: (_VersionWrapper(shared_bsr),)},
            ("bsc", 2): {0: {"nested": [_VersionWrapper(shared_bsc)]}},
            ("coo", 3): {0: _VersionWrapper(shared_coo)},
            ("jagged_offsets", 4): {0: _VersionWrapper(shared_jagged_offsets)},
            ("unrelated", 5): {
                0: [unrelated_csr, unrelated_csc, unrelated_bsr, unrelated_bsc, unrelated_coo]
            },
        },
    ):
        fake_mode = _FakeSACMode(fake_storage)
        with monkeypatch.context() as mp:
            mp.setattr(odc_module, "_get_current_dispatch_mode_stack", lambda m=fake_mode: [m])
            assert odc_module._is_storage_cached_by_sac(dense_vals) is True
            assert odc_module._is_storage_cached_by_sac(dense_jagged_offsets) is True
            assert odc_module._is_storage_cached_by_sac(unrelated_dense) is False

    # Index-tensor aliasing for CSR/CSC/BSR/BSC/COO (values are unrelated).
    for sp, target_idx in (
        (idx_csr, dense_crow_1d),
        (idx_csr, dense_col_1d),
        (idx_csc, dense_crow_1d),
        (idx_csc, dense_col_1d),
        (idx_bsr, dense_crow_b),
        (idx_bsr, dense_col_b),
        (idx_bsc, dense_crow_b),
        (idx_bsc, dense_col_b),
        (idx_coo, dense_coo_idx),
    ):
        fake_mode = _FakeSACMode({("idx", 0): [_VersionWrapper(sp)]})
        with monkeypatch.context() as mp:
            mp.setattr(odc_module, "_get_current_dispatch_mode_stack", lambda m=fake_mode: [m])
            assert odc_module._is_storage_cached_by_sac(target_idx) is True
            assert odc_module._is_storage_cached_by_sac(unrelated_dense) is False

    # Under real active _CachingTorchDispatchMode instances caching CSC/BSR/BSC/COO,
    # scanning SAC storage must not mutate mode.storage or mode.func_counter.
    x_sac = torch.randn(4, 4, requires_grad=True)
    sac_state_checks: List[bool] = []

    def _check_real_sac_compressed_state(inp: torch.Tensor) -> torch.Tensor:
        s_csc = torch.sparse_csc_tensor(
            dense_crow_1d, dense_col_1d, inp.detach().reshape(16), (4, 4)
        )
        s_bsr = torch.sparse_bsr_tensor(
            dense_crow_b, dense_col_b, inp.detach().reshape(1, 4, 2, 2), (1, 4, 4)
        )
        s_bsc = torch.sparse_bsc_tensor(
            dense_crow_b, dense_col_b, inp.detach().reshape(1, 4, 2, 2), (1, 4, 4)
        )
        modes_before = [
            (len(m.storage), dict(m.func_counter) if hasattr(m, "func_counter") else None)
            for m in odc_module._get_current_dispatch_mode_stack()
            if isinstance(m, odc_module._CachingTorchDispatchMode)
        ]
        assert odc_module._is_storage_cached_by_sac(inp) is True
        assert odc_module._is_storage_cached_by_sac(unrelated_dense) is False
        modes_after = [
            (len(m.storage), dict(m.func_counter) if hasattr(m, "func_counter") else None)
            for m in odc_module._get_current_dispatch_mode_stack()
            if isinstance(m, odc_module._CachingTorchDispatchMode)
        ]
        sac_state_checks.append(bool(modes_before) and modes_after == modes_before)
        return (
            inp.sum() + (s_csc.values().sum() + s_bsr.values().sum() + s_bsc.values().sum()) * 0.0
        )

    y_sac = checkpoint(
        _check_real_sac_compressed_state,
        x_sac,
        use_reentrant=False,
        context_fn=functools.partial(
            create_selective_checkpoint_contexts,
            [torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size],
        ),
    )
    y_sac.backward()
    assert sac_state_checks and all(sac_state_checks)


@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_pkg_init_symlink_different_dir(
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    End-to-end package-layout symlink regression test:
    ``checkpoint_mod.__file__`` points to ``<tmp>/alias/__init__.py -> <tmp>/real/__init__.py``
    where ``alias`` and ``real`` are two distinct real directories, while the
    unmodified PyTorch checkpoint implementation lives in ``<tmp>/real/impl.py``.

    ``_compute_checkpoint_source_spec`` must include both ``<tmp>/real`` and
    ``<tmp>/alias`` in ``dir_prefixes`` so outer non-reentrant
    ``checkpoint(..., use_reentrant=False)`` authenticates ``<tmp>/real/impl.py``
    and preserves recomputed storages (``[[0], [48]]`` for 48B and ``> 0`` on
    recomputation for ``Attention(use_recompute_qkv_prep=True)``) with bit-exact
    gradients, while still rejecting unrelated files and keeping
    ``alias/link.py -> real/__init__.py`` restricted to ``<tmp>/real``.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    import torch._dynamo as dynamo_mod
    import torch._dynamo.decorators as decorators_mod
    import torch._dynamo.eval_frame as eval_frame_mod
    import torch._dynamo.external_utils as external_utils_mod

    orig_ckpt_file = checkpoint_mod.__file__
    orig_eval_file = eval_frame_mod.__file__
    assert type(orig_ckpt_file) is str and os.path.isabs(orig_ckpt_file)
    assert type(orig_eval_file) is str and os.path.isabs(orig_eval_file)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_init = real_dir / "__init__.py"
    real_init.write_text("# real pkg init\n")
    real_impl = real_dir / "impl.py"
    os.symlink(orig_ckpt_file, real_impl)

    alias_dir = tmp_path / "alias"
    alias_dir.mkdir()
    alias_init = alias_dir / "__init__.py"
    os.symlink(real_init, alias_init)

    file_link_dir = tmp_path / "file_link"
    file_link_dir.mkdir()
    file_link_init = file_link_dir / "link.py"
    os.symlink(real_init, file_link_init)

    unrelated_dir = tmp_path / "unrelated"
    unrelated_dir.mkdir()
    unrelated_impl = unrelated_dir / "impl.py"
    unrelated_impl.write_text("# unrelated\n")

    real_dynamo = tmp_path / "real_torch" / "_dynamo"
    real_dynamo.mkdir(parents=True)
    real_eval = real_dynamo / "eval_frame.py"
    os.symlink(orig_eval_file, real_eval)
    link_eval = tmp_path / "real_torch" / "link_eval_frame.py"
    os.symlink(real_eval, link_eval)

    real_norm = os.path.normcase(os.path.realpath(str(real_dir), strict=True))
    real_prefix = real_norm if real_norm.endswith(os.sep) else real_norm + os.sep
    alias_norm = os.path.normcase(os.path.realpath(str(alias_dir), strict=True))
    alias_prefix = alias_norm if alias_norm.endswith(os.sep) else alias_norm + os.sep
    file_link_norm = os.path.normcase(os.path.realpath(str(file_link_dir), strict=True))
    file_link_prefix = (
        file_link_norm if file_link_norm.endswith(os.sep) else file_link_norm + os.sep
    )

    spec = importlib.util.spec_from_file_location("torch.utils.checkpoint", str(real_impl))
    assert spec is not None and spec.loader is not None
    impl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl_mod)

    def run_48b(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h * 2.0
        d.discard_output_and_register_recompute(z)
        return z.cos()

    def run_48b_saved(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(torch.sin, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        return z.cos()

    _clear_source_path_caches()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(alias_init))
            mp.setattr(eval_frame_mod, "__file__", str(link_eval))
            mp.setattr(decorators_mod, "__file__", None)
            mp.setattr(external_utils_mod, "__file__", None)

            torch.manual_seed(401)
            x_48_ref = torch.randn(4, 3, requires_grad=True)
            x_48_ckpt = x_48_ref.detach().clone().requires_grad_(True)
            y_48_ref = run_48b(x_48_ref)
            y_48_ref.sum().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_48_ckpt = impl_mod.checkpoint(run_48b, x_48_ckpt, use_reentrant=False)
                y_48_ckpt.sum().backward()

            assert torch.equal(y_48_ckpt, y_48_ref)
            assert x_48_ref.grad is not None and x_48_ckpt.grad is not None
            assert torch.equal(x_48_ckpt.grad, x_48_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], (
                f"symlinked __init__.py in different dir 48B storage mismatch "
                f"(early_stop={early_stop}): {recorded}"
            )

            torch.manual_seed(402)
            x_48s_ref = torch.randn(4, 3, requires_grad=True)
            x_48s_ckpt = x_48s_ref.detach().clone().requires_grad_(True)
            y_48s_ref = run_48b_saved(x_48s_ref)
            y_48s_ref.sum().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_48s_ckpt = impl_mod.checkpoint(run_48b_saved, x_48s_ckpt, use_reentrant=False)
                y_48s_ckpt.sum().backward()

            assert torch.equal(y_48s_ckpt, y_48s_ref)
            assert x_48s_ref.grad is not None and x_48s_ckpt.grad is not None
            assert torch.equal(x_48s_ckpt.grad, x_48s_ref.grad)
            assert recorded == [
                [0],
                [48],
            ], (
                f"symlinked __init__.py in different dir 48B saved-view storage mismatch "
                f"(early_stop={early_stop}): {recorded}"
            )

            torch.manual_seed(403)
            attn_ref = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=False,
            )
            attn_ckpt = Attention(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                bias=False,
                backend=AttentionBackendName.torch,
                use_recompute_qkv_prep=True,
            )
            attn_ckpt.load_state_dict(copy.deepcopy(attn_ref.state_dict()))

            x_attn_ref = torch.randn(2, 8, 32, requires_grad=True)
            x_attn_ckpt = x_attn_ref.detach().clone().requires_grad_(True)
            y_attn_ref = attn_ref(x_attn_ref)
            y_attn_ref.square().mean().backward()

            recorded.clear()
            with impl_mod.set_checkpoint_early_stop(early_stop), set_checkpoint_early_stop(
                early_stop
            ):
                y_attn_ckpt = impl_mod.checkpoint(attn_ckpt, x_attn_ckpt, use_reentrant=False)
                y_attn_ckpt.square().mean().backward()

            assert torch.equal(y_attn_ckpt, y_attn_ref)
            assert x_attn_ref.grad is not None and x_attn_ckpt.grad is not None
            assert torch.equal(x_attn_ckpt.grad, x_attn_ref.grad)
            for (name, p_ref), (_, p_ckpt) in zip(
                attn_ref.named_parameters(), attn_ckpt.named_parameters()
            ):
                assert p_ref.grad is not None and p_ckpt.grad is not None, f"missing grad: {name}"
                assert torch.equal(p_ckpt.grad, p_ref.grad), f"grad mismatch: {name}"
            assert len(recorded) == 2
            assert all(nbytes == 0 for nbytes in recorded[0])
            assert all(nbytes > 0 for nbytes in recorded[1])

            if hasattr(odc_module, "_get_checkpoint_source_spec") and hasattr(
                odc_module, "_matches_source_file"
            ):
                ckpt_files, ckpt_dirs = odc_module._get_checkpoint_source_spec()
                assert real_prefix in ckpt_dirs
                assert alias_prefix in ckpt_dirs
                assert odc_module._matches_source_file(str(real_impl), ckpt_files, ckpt_dirs)
                assert odc_module._matches_source_file(
                    str(alias_dir / "impl.py"), ckpt_files, ckpt_dirs
                )
                assert not odc_module._matches_source_file(
                    str(unrelated_impl), ckpt_files, ckpt_dirs
                )
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize >= 1

        # Verify alias/link.py -> real/__init__.py adds real_prefix only (not file_link_prefix).
        if hasattr(odc_module, "_get_checkpoint_source_spec") and hasattr(
            odc_module, "_matches_source_file"
        ):
            _clear_source_path_caches()
            with monkeypatch.context() as mp:
                mp.setattr(checkpoint_mod, "__file__", str(file_link_init))
                mp.setattr(eval_frame_mod, "__file__", None)
                mp.setattr(decorators_mod, "__file__", None)
                mp.setattr(external_utils_mod, "__file__", None)
                mp.setattr(dynamo_mod, "disable", None)
                ckpt_files_fl, ckpt_dirs_fl = odc_module._get_checkpoint_source_spec()
                assert real_prefix in ckpt_dirs_fl
                assert file_link_prefix not in ckpt_dirs_fl
                assert odc_module._matches_source_file(str(real_impl), ckpt_files_fl, ckpt_dirs_fl)
                assert not odc_module._matches_source_file(
                    str(file_link_dir / "impl.py"), ckpt_files_fl, ckpt_dirs_fl
                )
    finally:
        _clear_source_path_caches()


@pytest.mark.parametrize("sparse_layout", ["csc", "bsr", "bsc"])
@pytest.mark.parametrize("num_outputs", [3, 6])
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("force_python_fallback", [False, True])
def test_output_discard_checkpoint_sac_foreach_neg_multi_output_sparse_preserves_storage(
    sparse_layout: str,
    num_outputs: int,
    early_stop: bool,
    force_python_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Regression test for multi-output sparse tensors cached by SAC
    (``aten._foreach_neg.default``) with ``CSC`` / ``BSR`` / ``BSC`` layouts
    (3 and 6 outputs): ``_value_aliases_storage`` must keep strong references to
    visited temporary backing views until ``_scan`` completes so Python address
    reuse (``id()``) never causes subsequent sparse tensors' ``values()`` views
    to be skipped and the aliased 64B dense output storage to be shrunk to 0B.
    """
    if force_python_fallback:
        monkeypatch.setattr(odc_module._SHARED_STORAGE_LOADER, "_load", lambda: None)
    recorded = _record_discard_nbytes(monkeypatch)

    torch.manual_seed(127)
    x_ref = torch.randn(num_outputs, 16, requires_grad=True)
    x_ckpt = x_ref.detach().clone().requires_grad_(True)

    crow_1d = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int64)
    col_1d = torch.arange(4, dtype=torch.int64).repeat(4)
    crow_b = torch.tensor([[0, 2, 4]], dtype=torch.int64)
    col_b = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)

    def make_sparse(v: torch.Tensor) -> torch.Tensor:
        if sparse_layout == "csc":
            return torch.sparse_csc_tensor(crow_1d, col_1d, v, (4, 4))
        if sparse_layout == "bsr":
            return torch.sparse_bsr_tensor(crow_b, col_b, v.reshape(1, 4, 2, 2), (1, 4, 4))
        if sparse_layout == "bsc":
            return torch.sparse_bsc_tensor(crow_b, col_b, v.reshape(1, 4, 2, 2), (1, 4, 4))
        raise ValueError(f"unsupported sparse_layout: {sparse_layout}")

    def f_ref(inp: torch.Tensor) -> torch.Tensor:
        sp_list = [make_sparse(torch.sin(inp[i])) for i in range(num_outputs)]
        neg_sp = torch._foreach_neg(sp_list)
        return neg_sp[0].values()

    cached_first_sparse: List[torch.Tensor] = []
    sac_cached_nbytes: List[int] = []

    def f_ckpt(inp: torch.Tensor) -> torch.Tensor:
        sp_list = [make_sparse(torch.sin(inp[i])) for i in range(num_outputs)]
        neg_sp = torch._foreach_neg(sp_list)
        cached_first_sparse.append(neg_sp[0])
        return neg_sp[0].values()

    def outer_ckpt(inp: torch.Tensor) -> torch.Tensor:
        d = OutputDiscardCheckpoint()
        h = d.checkpoint(f_ckpt, inp)
        z = h.square()
        d.discard_output_and_register_recompute(z)
        with torch._C._DisableTorchDispatch():
            sac_nbytes = cached_first_sparse[-1].values().untyped_storage().nbytes()
        sac_cached_nbytes.append(sac_nbytes)
        assert sac_nbytes == 64, (
            f"SAC-cached _foreach_neg {sparse_layout} (n={num_outputs}) values storage "
            f"was invalidated: sac_cached_nbytes={sac_cached_nbytes}, recorded={recorded}"
        )
        return z.cos().sum()

    y_ref = f_ref(x_ref).square().cos().sum()
    y_ref.backward()

    sac_foreach_ctx = functools.partial(
        create_selective_checkpoint_contexts,
        [torch.ops.aten._foreach_neg.default],
    )
    with set_checkpoint_early_stop(early_stop):
        y_ckpt = checkpoint(
            outer_ckpt,
            x_ckpt,
            use_reentrant=False,
            context_fn=sac_foreach_ctx,
        )
        y_ckpt.backward()

    assert torch.equal(y_ckpt, y_ref)
    assert x_ref.grad is not None and x_ckpt.grad is not None
    assert torch.equal(x_ckpt.grad, x_ref.grad)
    assert recorded == [
        [64],
        [64],
    ], (
        f"SAC multi-output _foreach_neg {sparse_layout} (n={num_outputs}, "
        f"early_stop={early_stop}) must preserve 64B storage: "
        f"sac_cached_nbytes={sac_cached_nbytes}, recorded={recorded}"
    )
    assert sac_cached_nbytes == [64, 64]


def test_value_aliases_storage_multi_temporary_sparse_views_no_id_reuse():
    """
    Direct unit test for ``_value_aliases_storage`` scanning lists of multiple
    real sparse tensors (``CSC`` / ``BSR`` / ``BSC`` / ``COO``, both plain and
    wrapped in ``_VersionWrapper`` / nested containers) without keeping any
    external strong references to extracted temporary backing views.

    The aliased sparse tensor is placed at index 0 (scanned last after unrelated
    sparse tensors whose temporary views are immediately freed) so a
    ``visited: set[int]`` implementation suffers ``id()`` reuse and falsely
    returns ``False``.
    """
    assert hasattr(odc_module, "_value_aliases_storage")

    torch.manual_seed(131)
    crow_1d = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int64)
    col_1d = torch.arange(4, dtype=torch.int64).repeat(4)
    crow_b = torch.tensor([[0, 2, 4]], dtype=torch.int64)
    col_b = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)
    coo_idx = torch.stack(
        [
            torch.arange(4, dtype=torch.int64).repeat_interleave(4),
            torch.arange(4, dtype=torch.int64).repeat(4),
        ],
        dim=0,
    )

    target_vals = torch.randn(16)
    unrelated_target = torch.randn(16)
    csc_shared_idx = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int64)
    csc_unrelated_idx = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
    block_shared_idx = torch.tensor([0, 2, 4], dtype=torch.int64)
    block_unrelated_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    coo_shared_idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64)
    coo_unrelated_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    coo_other_idx = torch.tensor([[2, 3], [0, 1]], dtype=torch.int64)

    for layout in ("csc", "bsr", "bsc", "coo"):

        def _make_sp(v: torch.Tensor, idx_override: Any = None) -> torch.Tensor:
            if layout == "csc":
                c = idx_override if idx_override is not None else crow_1d
                return torch.sparse_csc_tensor(c, col_1d, v, (4, 4))
            if layout == "bsr":
                c = idx_override.reshape(1, 3) if idx_override is not None else crow_b.clone()
                return torch.sparse_bsr_tensor(c, col_b, v.reshape(1, 4, 2, 2), (1, 4, 4))
            if layout == "bsc":
                c = idx_override.reshape(1, 3) if idx_override is not None else crow_b.clone()
                return torch.sparse_bsc_tensor(c, col_b, v.reshape(1, 4, 2, 2), (1, 4, 4))
            i = idx_override if idx_override is not None else coo_idx
            return torch.sparse_coo_tensor(i, v, (4, 4))

        # No external strong references to any .values() or index views exist.
        # Place the aliased sparse tensor at index 0 (popped last by stack.pop())
        # after unrelated sparse tensors whose temporary backing views are freed
        # and have their addresses recycled by CPython's allocator.
        sp_aliased_val = _make_sp(target_vals)
        sp_unrelated = [
            _make_sp(
                torch.randn(2) if layout == "coo" else torch.randn(16),
                idx_override=coo_other_idx if layout == "coo" else None,
            )
            for _ in range(24)
        ]
        entries_val = [_VersionWrapper(sp_aliased_val)] + [
            _VersionWrapper(sp) for sp in sp_unrelated
        ]
        del sp_unrelated, sp_aliased_val
        gc.collect()

        assert (
            odc_module._value_aliases_storage(entries_val, target_vals) is True
        ), f"_value_aliases_storage missed aliased {layout} values after temporary views"
        assert odc_module._value_aliases_storage(entries_val, unrelated_target) is False

        if layout == "coo":
            target_idx_check, unrelated_idx_check = coo_shared_idx, coo_unrelated_idx
        elif layout == "csc":
            target_idx_check, unrelated_idx_check = csc_shared_idx, csc_unrelated_idx
        else:
            target_idx_check, unrelated_idx_check = block_shared_idx, block_unrelated_idx
        idx_vals = torch.randn(4) if layout == "coo" else torch.randn(16)
        sp_aliased_idx = _make_sp(idx_vals, idx_override=target_idx_check)
        sp_unrelated_idx = [
            _make_sp(
                torch.randn(2) if layout == "coo" else torch.randn(16),
                idx_override=coo_other_idx if layout == "coo" else None,
            )
            for _ in range(24)
        ]
        entries_idx = (sp_aliased_idx,) + tuple(sp_unrelated_idx)
        del sp_unrelated_idx, sp_aliased_idx
        gc.collect()

        assert (
            odc_module._value_aliases_storage(entries_idx, target_idx_check) is True
        ), f"_value_aliases_storage missed aliased {layout} index after temporary views"
        assert odc_module._value_aliases_storage(entries_idx, unrelated_idx_check) is False


def test_checkpoint_source_spec_realpath_resolved_parent_transient_error_does_not_poison_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """
    When ``alias/__init__.py -> real/__init__.py`` spans two distinct directories
    and the non-strict ``os.path.realpath(resolved_parent)`` deduplication call
    inside ``_compute_checkpoint_source_spec`` hits a transient exception
    (``EIO``, ``ValueError``, ``UnicodeEncodeError``, ``RecursionError``),
    ``_compute_checkpoint_source_spec`` must mark ``transient_error=True`` and
    ``all_cacheable=False`` so ``_build_checkpoint_source_spec`` is never
    poisoned, while still returning both package directories for the current
    call and caching automatically once the error clears without ``cache_clear()``.
    """
    assert hasattr(odc_module, "_compute_checkpoint_source_spec")

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_init = real_dir / "__init__.py"
    real_init.write_text("# real init\n")
    real_impl = real_dir / "impl.py"
    real_impl.write_text("# real impl\n")

    alias_dir = tmp_path / "alias"
    alias_dir.mkdir()
    alias_init = alias_dir / "__init__.py"
    os.symlink(real_init, alias_init)

    unrelated_dir = tmp_path / "unrelated"
    unrelated_dir.mkdir()
    unrelated_impl = unrelated_dir / "impl.py"
    unrelated_impl.write_text("# unrelated\n")

    real_norm = os.path.normcase(os.path.realpath(str(real_dir), strict=True))
    real_prefix = real_norm if real_norm.endswith(os.sep) else real_norm + os.sep
    alias_norm = os.path.normcase(os.path.realpath(str(alias_dir), strict=True))
    alias_prefix = alias_norm if alias_norm.endswith(os.sep) else alias_norm + os.sep

    orig_realpath = os.path.realpath
    injected_exc: List[BaseException] = []
    injected_hits: List[int] = []

    def flaky_realpath(path: Any, *, strict: bool = False) -> Any:
        if injected_exc and not strict and os.fspath(path) == str(alias_dir):
            injected_hits.append(1)
            raise injected_exc[0]
        return orig_realpath(path, strict=strict)

    _clear_source_path_caches()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(checkpoint_mod, "__file__", str(alias_init))
            mp.setattr(os.path, "realpath", flaky_realpath)

            transient_errors: List[BaseException] = [
                OSError(errno.EIO, "transient io error"),
                ValueError("transient value error"),
                UnicodeEncodeError("utf-8", "x", 0, 1, "transient surrogate"),
                RecursionError("transient recursion"),
            ]
            for exc in transient_errors:
                _clear_source_path_caches()
                # Pre-populate _normalize_abs_source_path_cached for the file/dir entries
                # so only the non-strict realpath(resolved_parent) call raises.
                real_orig_real = orig_realpath
                mp.setattr(os.path, "realpath", real_orig_real)
                _ = odc_module._normalize_source_path(str(alias_init), None, expect_dir=False)
                _ = odc_module._normalize_source_path(str(alias_dir), None, expect_dir=True)

                injected_exc[:] = [exc]
                injected_hits.clear()
                mp.setattr(os.path, "realpath", flaky_realpath)

                spec_direct, cacheable, transient = odc_module._compute_checkpoint_source_spec(
                    (str(alias_init), None)
                )
                assert (
                    injected_hits
                ), f"transient injection did not trigger for {type(exc).__name__}"
                assert (
                    transient is True
                ), f"{type(exc).__name__} in realpath(resolved_parent) must set transient=True"
                assert (
                    cacheable is False
                ), f"{type(exc).__name__} in realpath(resolved_parent) must set cacheable=False"
                assert real_prefix in spec_direct[1]
                assert alias_prefix in spec_direct[1]

                spec_getter = odc_module._get_checkpoint_source_spec()
                assert real_prefix in spec_getter[1]
                assert alias_prefix in spec_getter[1]
                assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 0

            # Once transient error clears, _get_checkpoint_source_spec recovers and caches
            # automatically without calling cache_clear().
            injected_exc.clear()
            spec_recovered = odc_module._get_checkpoint_source_spec()
            assert odc_module._build_checkpoint_source_spec.cache_info().currsize == 1
            assert real_prefix in spec_recovered[1]
            assert alias_prefix in spec_recovered[1]
            assert odc_module._matches_source_file(
                str(real_impl), spec_recovered[0], spec_recovered[1]
            )
            assert odc_module._matches_source_file(
                str(alias_dir / "impl.py"), spec_recovered[0], spec_recovered[1]
            )
            assert not odc_module._matches_source_file(
                str(unrelated_impl), spec_recovered[0], spec_recovered[1]
            )
    finally:
        _clear_source_path_caches()
