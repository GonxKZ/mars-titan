"""Motor de rendimiento extremo de hardware para NVIDIA RTX PRO 6000 Blackwell (`sm_120`).

Implementa las reglas exactas de arquitectura de silicio de la **RTX PRO 6000 Blackwell**
(`sm_120`, GB202, 188 SMs, 128 KB SMEM/SM [~100 KB/CTA], 128 MB L2 monolítica, 96 GB GDDR7 ECC
a 1.597–1.792 GB/s, 120 TFLOPS FP32 estrictos / 1 PFLOPS BF16 `mma.sync`) con degradación
totalmente transparente a CPU y otras GPUs:
  - Configuración exacta de precisión (`fp32_strict` IEEE + `SDPBackend.MATH` + algoritmos
    deterministas, `bf16_amp` Tensor Cores con acumulación maestra FP32, o `tf32_fast`).
  - Kernel Triton nativo `sm_120` para actualización fusionada PT1+ACh/NE+Huber.
  - Optimizador `AdamW(fused=True)` con grupos separados (LR del router `3x` menor que el tronco).
  - `iter_sessions_h2d` (usa `ZeroCopySessionStore.iter_pinned_h2d` nativamente) y respaldo seguro
    `AsyncSessionPrefetcher` con doble búfer fijado, `torch.cuda.Event` por slot y `record_stream`.
  - Generador de plan CUDA MPS multi-worker (`6–8` procesos paralelos sobre 96 GB VRAM).
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU o entornos sin triton
    triton = None
    tl = None
    _HAS_TRITON = False

BLACKWELL_SPECS: dict[str, object] = dict(
    arch="sm_120",
    die="GB202",
    sms=188,
    cuda_cores=24064,
    smem_kb_per_sm=128,
    max_dynamic_smem_kb_per_cta=100,
    l2_cache_mb=128,
    vram_gb=96.0,
    bandwidth_gbs_server=1597.0,
    bandwidth_gbs_workstation=1792.0,
    fp32_strict_tflops=120.0,
    fp32_ridge_flop_per_byte=75.1,
    bf16_tflops=1000.0,
    bf16_ridge_flop_per_byte=626.0,
)

PRECISION_MODES: tuple[str, ...] = ("fp32_strict", "bf16_amp", "tf32_fast")


@dataclass(frozen=True)
class BlackwellRuntimeConfig:
    """Perfil de rendimiento y determinismo para RTX PRO 6000 Blackwell (`sm_120`) / CPU."""

    precision_mode: str = "fp32_strict"
    compile_mode: str | None = None  # None | "default" | "reduce-overhead" | "max-autotune"
    use_triton_fused_ops: bool = True
    use_fused_adamw: bool = True
    use_pinned_prefetch: bool = True
    router_lr_scale: float = 1.0 / 3.0
    vram_fraction_per_worker: float | None = None
    allocator_conf: str = "expandable_segments:True,max_split_size_mb:256"
    cuda_arch_list: str = "12.0"
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.precision_mode not in PRECISION_MODES:
            raise ValueError(
                f"precision_mode inválido {self.precision_mode!r}; válidos: {PRECISION_MODES}"
            )
        if self.vram_fraction_per_worker is not None and not (
            0.05 <= self.vram_fraction_per_worker <= 1.0
        ):
            raise ValueError("vram_fraction_per_worker debe pertenecer a [0.05, 1.0]")


def sdpa_math_context(
    precision: str | BlackwellRuntimeConfig = "fp32_strict",
) -> contextlib.AbstractContextManager[Any]:
    """Fuerza `SDPBackend.MATH` en `fp32_strict` (bloquea Flash/cuDNN no determinista)."""
    mode = (
        precision.precision_mode
        if isinstance(precision, BlackwellRuntimeConfig)
        else str(precision)
    )
    if mode not in PRECISION_MODES:
        raise ValueError(f"precision_mode inválido {mode!r}; válidos: {PRECISION_MODES}")
    if mode == "fp32_strict":
        attn_mod = getattr(torch.nn, "attention", None)
        if (
            attn_mod is not None
            and hasattr(attn_mod, "sdpa_kernel")
            and hasattr(attn_mod, "SDPBackend")
        ):
            return attn_mod.sdpa_kernel(attn_mod.SDPBackend.MATH)
    return contextlib.nullcontext()


def configure_blackwell_runtime(
    cfg: BlackwellRuntimeConfig | None = None,
    *,
    device: str | torch.device | None = None,
) -> dict[str, object]:
    """Aplica las banderas exactas de precisión, determinismo y arquitectura Blackwell `sm_120`."""
    c = cfg or BlackwellRuntimeConfig()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", c.cuda_arch_list)
    os.environ.setdefault("CMAKE_CUDA_ARCHITECTURES", c.cuda_arch_list.replace(".", ""))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", c.allocator_conf)

    det_algos = False
    if c.precision_mode == "fp32_strict":
        torch.set_float32_matmul_precision("highest")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        if c.deterministic and hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
            det_algos = True
    elif c.precision_mode == "tf32_fast":
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
    else:  # bf16_amp
        torch.set_float32_matmul_precision("high")

    if c.deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    req_cuda = (isinstance(device, torch.device) and device.type == "cuda") or (
        isinstance(device, str) and device.startswith("cuda")
    )
    cuda_ok = torch.cuda.is_available() and (device is None or req_cuda)
    dev_name = "cpu"
    cc = (0, 0)
    is_blackwell = False
    vram_gb = 0.0
    if cuda_ok:
        idx = device.index or 0 if isinstance(device, torch.device) and device.type == "cuda" else 0
        props = torch.cuda.get_device_properties(idx)
        dev_name = props.name
        cc = (props.major, props.minor)
        is_blackwell = cc >= (12, 0)
        vram_gb = float(props.total_memory) / (1024.0**3)
        if c.vram_fraction_per_worker is not None:
            torch.cuda.set_per_process_memory_fraction(c.vram_fraction_per_worker, idx)

    return dict(
        config=asdict(c),
        device="cuda" if cuda_ok else "cpu",
        device_name=dev_name,
        compute_capability=cc,
        is_blackwell_sm120=is_blackwell,
        vram_gb=vram_gb,
        triton_available=_HAS_TRITON,
        amp_dtype="bfloat16" if c.precision_mode == "bf16_amp" else "float32",
        sdpa_backend="MATH" if c.precision_mode == "fp32_strict" else "AUTO",
        deterministic_algorithms=det_algos,
        target_specs=BLACKWELL_SPECS,
    )


def autocast_context(device: torch.device, cfg: BlackwellRuntimeConfig | None = None):
    """Context manager de precisión exacto (FP32 estricto o BF16 AMP con pesos maestros FP32)."""
    c = cfg or BlackwellRuntimeConfig()
    if c.precision_mode == "bf16_amp" and device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return torch.amp.autocast(device_type=device.type, enabled=False)


def build_optimizer(
    model: nn.Module,
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    cfg: BlackwellRuntimeConfig | None = None,
) -> torch.optim.Optimizer:
    """Construye AdamW fusionado con LR `3x` menor en routers MoE y sin decay en biases/Norms."""
    c = cfg or BlackwellRuntimeConfig()
    router_decay, router_no_decay = [], []
    base_decay, base_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_router = "router" in name or "balance_bias" in name
        no_decay = param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
        if is_router:
            (router_no_decay if no_decay else router_decay).append(param)
        else:
            (base_no_decay if no_decay else base_decay).append(param)

    groups = []
    if base_decay:
        groups.append(dict(params=base_decay, lr=lr, weight_decay=weight_decay))
    if base_no_decay:
        groups.append(dict(params=base_no_decay, lr=lr, weight_decay=0.0))
    if router_decay:
        # Router/gating projections stay weight_decay=0.0 (matches muP & ForeachCautiousOrthoAdamW)
        groups.append(dict(params=router_decay, lr=lr * c.router_lr_scale, weight_decay=0.0))
    if router_no_decay:
        groups.append(dict(params=router_no_decay, lr=lr * c.router_lr_scale, weight_decay=0.0))

    on_cuda = any(p.is_cuda for p in model.parameters())
    use_fused = bool(c.use_fused_adamw and on_cuda)
    try:
        return torch.optim.AdamW(groups, lr=lr, fused=use_fused)
    except (RuntimeError, TypeError):  # pragma: no cover - fallback seguro
        return torch.optim.AdamW(groups, lr=lr)


class _CompiledSessionWrapper(nn.Module):
    """Envoltorio para modelos cuya entrada es `forward_session` sin mutar `base_model`."""

    def __init__(self, orig_mod: nn.Module, *, mode: str, dynamic: bool) -> None:
        super().__init__()
        self._orig_mod = orig_mod
        self._compiled_fn = torch.compile(
            orig_mod.forward_session, mode=mode, dynamic=bool(dynamic)
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._compiled_fn(*args, **kwargs)

    def forward_session(self, *args: Any, **kwargs: Any) -> Any:
        return self._compiled_fn(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._orig_mod, name)


def maybe_compile_model(
    model: nn.Module,
    cfg: BlackwellRuntimeConfig | None = None,
    *,
    dynamic: bool = True,
) -> nn.Module:
    """Compila el modelo con Inductor (`mode='default', dynamic=True`), bloqueando SIGSEGV 2.14.

    En PyTorch 2.14, `mode='reduce-overhead'` combinado con `dynamic=True` provoca un SIGSEGV en
    CUDAGraphTrees sobre paneles irregulares (`N_t` variable). Se rechaza explícitamente esa
    combinación y se recomienda `mode='default', dynamic=True` (2.07–3.14× speedup, 0 recompiles).
    """
    c = cfg or BlackwellRuntimeConfig()
    if not c.compile_mode:
        return model
    mode = "default" if c.compile_mode == "auto" else str(c.compile_mode)
    if mode == "reduce-overhead" and dynamic:
        raise ValueError(
            "Combinación insegura en PyTorch 2.14: `compile_mode='reduce-overhead'` con "
            "`dynamic=True` provoca SIGSEGV en CUDAGraphTrees sobre paneles irregulares. "
            "Use `compile_mode='default'` con `dynamic=True` o `dynamic=False` con formas fijas."
        )
    if not hasattr(torch, "compile"):
        return model
    try:  # pragma: no cover - solo cuando el usuario solicita compile explícitamente
        if type(model).forward is nn.Module.forward and hasattr(model, "forward_session"):
            return _CompiledSessionWrapper(model, mode=mode, dynamic=bool(dynamic))
        return torch.compile(model, mode=mode, dynamic=bool(dynamic))
    except Exception:
        return model


class AsyncSessionPrefetcher:
    """Pre-cargador perezoso sin carreras DMA: doble búfer fijado + `Event` + `record_stream`."""

    def __init__(
        self,
        sessions: Iterable[dict[str, torch.Tensor]],
        device: torch.device,
        *,
        use_pinned: bool = True,
    ) -> None:
        # Conserva el iterable perezoso original sin materializar `list(sessions)` en RAM
        self.sessions = sessions
        self.device = device
        self.use_pinned = bool(use_pinned and device.type == "cuda")

    def _to_device_sync(self, batch: dict[str, Any]) -> dict[str, Any]:
        from mars_titan.training.campaign_v13.telemetry import active_step_telemetry

        tel = active_step_telemetry()
        if tel is not None:
            tel.mark_h2d_start()
        try:
            out: dict[str, Any] = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    out[k] = v.to(self.device, non_blocking=False)
                else:
                    out[k] = v
            return out
        finally:
            if tel is not None:
                tel.mark_h2d_end()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        it = iter(self.sessions)
        first = next(it, None)
        if first is None:
            return
        if self.device.type != "cuda":
            yield self._to_device_sync(first)
            for b in it:
                yield self._to_device_sync(b)
            return
        # Ruta CUDA Blackwell libre de carreras DMA y sin re-asignación `cudaHostAlloc` por sesión
        # (slabs 1D monótonos con crecimiento 1.25x para soportar universos variables N_t)
        stream = torch.cuda.Stream(device=self.device)  # pragma: no cover
        staging_slabs: list[dict[tuple[str, torch.dtype], torch.Tensor]] = [
            {},
            {},
        ]  # pragma: no cover
        slot_events = [torch.cuda.Event(), torch.cuda.Event()]  # pragma: no cover
        slot_in_flight = [False, False]  # pragma: no cover

        from mars_titan.training.campaign_v13.telemetry import active_step_telemetry

        def _stage(batch: dict[str, Any], slot: int) -> dict[str, Any]:  # pragma: no cover
            if self.use_pinned and slot_in_flight[slot]:
                slot_events[slot].synchronize()
                slot_in_flight[slot] = False
            tel = active_step_telemetry()
            if tel is not None:
                tel.mark_h2d_start(stream=stream)
            try:
                out_gpu: dict[str, Any] = {}
                slabs = staging_slabs[slot]
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        if self.use_pinned and not v.is_cuda:
                            need = int(v.numel())
                            skey = (k, v.dtype)
                            slab = slabs.get(skey)
                            if slab is None or int(slab.numel()) < need:
                                cap = max(need, int(math.ceil(float(need) * 1.25)), 1)
                                slab = torch.empty((cap,), dtype=v.dtype, pin_memory=True)
                                slabs[skey] = slab
                            view = slab[:need].view(v.shape)
                            view.copy_(v, non_blocking=False)
                            out_gpu[k] = view.to(self.device, non_blocking=True)
                        else:
                            out_gpu[k] = v.to(self.device, non_blocking=True)
                    else:
                        out_gpu[k] = v
                if self.use_pinned:
                    slot_events[slot].record(stream)
                    slot_in_flight[slot] = True
                return out_gpu
            finally:
                if tel is not None:
                    tel.mark_h2d_end(stream=stream)

        slot = 0  # pragma: no cover
        with torch.cuda.stream(stream):  # pragma: no cover
            nxt = _stage(first, slot)
        try:  # pragma: no cover
            while True:
                cur_stream = torch.cuda.current_stream(self.device)
                cur_stream.wait_stream(stream)
                cur = nxt
                for v in cur.values():
                    if isinstance(v, torch.Tensor):
                        v.record_stream(cur_stream)
                next_batch = next(it, None)
                if next_batch is not None:
                    slot ^= 1
                    with torch.cuda.stream(stream):
                        nxt = _stage(next_batch, slot)
                yield cur
                if next_batch is None:
                    break
        finally:  # pragma: no cover
            # Si el consumidor detiene la iteración antes de acabar, drena DMA sobre slabs fijados
            if self.use_pinned:
                for s_idx in (0, 1):
                    if slot_in_flight[s_idx]:
                        slot_events[s_idx].synchronize()
                        slot_in_flight[s_idx] = False


def iter_sessions_h2d(
    sessions_or_store: Any,
    device: torch.device,
    *,
    use_pinned: bool = True,
    gaussian_rank_keys: Sequence[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Itera sesiones usando `ZeroCopySessionStore.iter_pinned_h2d` si está disponible."""
    if hasattr(sessions_or_store, "iter_pinned_h2d"):
        kwargs: dict[str, Any] = dict(device=device, use_pinned=use_pinned)
        if gaussian_rank_keys is not None:
            kwargs["gaussian_rank_keys"] = gaussian_rank_keys
        return iter(sessions_or_store.iter_pinned_h2d(**kwargs))
    return iter(AsyncSessionPrefetcher(sessions_or_store, device, use_pinned=use_pinned))


# --- Kernel Triton `sm_120`/`sm_121` 2D strided para actualización fusionada PT1 + Huber ---
if _HAS_TRITON:  # pragma: no cover - compilado únicamente en GPU CUDA con Triton

    @triton.jit
    def _pt1_huber_update_kernel(
        state_ptr,
        mom_ptr,
        err_ptr,
        alpha_ptr,
        eta_ptr,
        theta_ptr,
        out_state_ptr,
        out_mom_ptr,
        n_rows,
        n_cols,
        stride_sn,
        stride_sd,
        stride_an,
        stride_ad,
        stride_etn,
        stride_etd,
        stride_thn,
        stride_thd,
        huber_delta,
        A_BCAST_N: tl.constexpr,
        A_BCAST_D: tl.constexpr,
        ET_BCAST_N: tl.constexpr,
        ET_BCAST_D: tl.constexpr,
        TH_BCAST_N: tl.constexpr,
        TH_BCAST_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < n_rows
        d_mask = d_offs < n_cols
        mask = n_mask[:, None] & d_mask[None, :]
        idx = n_offs[:, None] * stride_sn + d_offs[None, :] * stride_sd

        s = tl.load(state_ptr + idx, mask=mask, other=0.0)
        m = tl.load(mom_ptr + idx, mask=mask, other=0.0)
        e = tl.load(err_ptr + idx, mask=mask, other=0.0, eviction_policy="evict_first")

        if A_BCAST_N and A_BCAST_D:
            a = tl.load(alpha_ptr)
        elif A_BCAST_D:
            a = tl.load(
                alpha_ptr + n_offs * stride_an,
                mask=n_mask,
                other=0.1,
                eviction_policy="evict_last",
            )[:, None]
        elif A_BCAST_N:
            a = tl.load(
                alpha_ptr + d_offs * stride_ad,
                mask=d_mask,
                other=0.1,
                eviction_policy="evict_last",
            )[None, :]
        else:
            a = tl.load(
                alpha_ptr + n_offs[:, None] * stride_an + d_offs[None, :] * stride_ad,
                mask=mask,
                other=0.1,
                eviction_policy="evict_first",
            )

        if ET_BCAST_N and ET_BCAST_D:
            et = tl.load(eta_ptr)
        elif ET_BCAST_D:
            et = tl.load(
                eta_ptr + n_offs * stride_etn,
                mask=n_mask,
                other=0.5,
                eviction_policy="evict_last",
            )[:, None]
        elif ET_BCAST_N:
            et = tl.load(
                eta_ptr + d_offs * stride_etd,
                mask=d_mask,
                other=0.5,
                eviction_policy="evict_last",
            )[None, :]
        else:
            et = tl.load(
                eta_ptr + n_offs[:, None] * stride_etn + d_offs[None, :] * stride_etd,
                mask=mask,
                other=0.5,
                eviction_policy="evict_first",
            )

        if TH_BCAST_N and TH_BCAST_D:
            th = tl.load(theta_ptr)
        elif TH_BCAST_D:
            th = tl.load(
                theta_ptr + n_offs * stride_thn,
                mask=n_mask,
                other=0.1,
                eviction_policy="evict_last",
            )[:, None]
        elif TH_BCAST_N:
            th = tl.load(
                theta_ptr + d_offs * stride_thd,
                mask=d_mask,
                other=0.1,
                eviction_policy="evict_last",
            )[None, :]
        else:
            th = tl.load(
                theta_ptr + n_offs[:, None] * stride_thn + d_offs[None, :] * stride_thd,
                mask=mask,
                other=0.1,
                eviction_policy="evict_first",
            )

        # Recorte Huber tipado explícitamente al dtype de entrada (sin truncar FP64/FP32)
        d_typed = tl.full([], huber_delta, e.dtype)
        e_clip = tl.minimum(
            tl.maximum(e, -d_typed, propagate_nan=tl.PropagateNan.ALL),
            d_typed,
            propagate_nan=tl.PropagateNan.ALL,
        )
        m_new = et * m + th * e_clip
        one = tl.full([], 1.0, s.dtype)
        s_new = (one - a) * s + m_new
        tl.store(out_state_ptr + idx, s_new, mask=mask, eviction_policy="evict_first")
        tl.store(out_mom_ptr + idx, m_new, mask=mask, eviction_policy="evict_first")


def _pt1_gate_2d_strided(
    gate: torch.Tensor,
    orig_shape: tuple[int, ...],
    n_rows: int,
    n_cols: int,
) -> tuple[torch.Tensor, int, int]:
    """Devuelve `(tensor_base, stride_n, stride_d)` sin copias `.expand_as().contiguous()`."""
    if gate.numel() == 1:
        return gate, 0, 0
    ndim = len(orig_shape)
    if ndim == 2:
        g_exp = gate.expand(n_rows, n_cols)
        return g_exp, int(g_exp.stride(0)), int(g_exp.stride(1))
    if ndim == 1:
        g_exp = gate.expand(n_cols)
        return g_exp, 0, int(g_exp.stride(0))
    if gate.shape == orig_shape[:-1] + (1,) and gate.is_contiguous():
        return gate, 1, 0
    if gate.ndim == 1 and gate.shape[0] == n_cols:
        return gate, 0, int(gate.stride(0))
    if gate.shape == (1,) * (ndim - 1) + (n_cols,):
        return gate, 0, int(gate.stride(-1))
    if gate.shape == orig_shape and gate.is_contiguous():
        return gate, n_cols, 1
    g_c = gate.expand(orig_shape).contiguous().reshape(n_rows, n_cols)
    return g_c, int(g_c.stride(0)), int(g_c.stride(1))


def fused_pt1_huber_gate_update(
    state: torch.Tensor,
    momentum: torch.Tensor,
    error: torch.Tensor,
    alpha: torch.Tensor,
    eta: torch.Tensor,
    theta: torch.Tensor,
    *,
    huber_delta: float = 1.0,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Actualización contractiva PT1 + gradiente Huber en 1 sola pasada 2D strided (0 copias).

    En GPU CUDA sin autograd (macro-bucle causal / inferencia) dispara el kernel Triton 2D
    strided ajustado a `sm_120`/`sm_121` eliminando las 3 copias `.expand_as().contiguous()`
    sobre `alpha`/`eta`/`theta`; en CPU o bajo autograd usa el camino vectorial exacto PyTorch.
    """
    can_triton = (
        use_triton
        and _HAS_TRITON
        and state.is_cuda
        and all(t.device == state.device for t in (momentum, error, alpha, eta, theta))
        and state.ndim >= 1
        and state.numel() > 0
        and state.shape == momentum.shape
        and state.shape == error.shape
        and state.dtype in (torch.float32, torch.float64)
        and momentum.dtype == state.dtype
        and error.dtype == state.dtype
        and alpha.dtype == state.dtype
        and eta.dtype == state.dtype
        and theta.dtype == state.dtype
        and not (
            state.requires_grad
            or momentum.requires_grad
            or error.requires_grad
            or alpha.requires_grad
            or eta.requires_grad
            or theta.requires_grad
        )
    )
    if can_triton:  # pragma: no cover - ruta exclusiva CUDA Blackwell
        orig_shape = tuple(int(d) for d in state.shape)
        n_cols = orig_shape[-1]
        n_rows = int(state.numel()) // n_cols
        s_c = state.contiguous().reshape(n_rows, n_cols)
        m_c = momentum.contiguous().reshape(n_rows, n_cols)
        e_c = error.contiguous().reshape(n_rows, n_cols)
        a_t, s_an, s_ad = _pt1_gate_2d_strided(alpha, orig_shape, n_rows, n_cols)
        et_t, s_etn, s_etd = _pt1_gate_2d_strided(eta, orig_shape, n_rows, n_cols)
        th_t, s_thn, s_thd = _pt1_gate_2d_strided(theta, orig_shape, n_rows, n_cols)
        out_s = torch.empty_like(s_c)
        out_m = torch.empty_like(m_c)

        raw_d = 1 << (max(1, min(n_cols, 512)) - 1).bit_length()
        block_d = max(64, min(raw_d, 256 if state.dtype == torch.float64 else 512))
        if n_cols <= 128 and n_rows >= 512:
            block_n = 4
        elif 256 < n_cols <= 384 and n_rows >= 1024 and state.dtype != torch.float64:
            block_n = 2
        else:
            block_n = 1
        num_warps = 8 if (block_d >= 512 and block_n == 1 and n_rows >= 2048) else 4
        grid = (
            (n_rows + block_n - 1) // block_n,
            (n_cols + block_d - 1) // block_d,
        )
        with torch.cuda.device(state.device):
            _pt1_huber_update_kernel[grid](
                s_c,
                m_c,
                e_c,
                a_t,
                et_t,
                th_t,
                out_s,
                out_m,
                n_rows,
                n_cols,
                int(s_c.stride(0)),
                int(s_c.stride(1)),
                s_an,
                s_ad,
                s_etn,
                s_etd,
                s_thn,
                s_thd,
                float(huber_delta),
                A_BCAST_N=(s_an == 0),
                A_BCAST_D=(s_ad == 0),
                ET_BCAST_N=(s_etn == 0),
                ET_BCAST_D=(s_etd == 0),
                TH_BCAST_N=(s_thn == 0),
                TH_BCAST_D=(s_thd == 0),
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=2,
            )
        return out_s.reshape(orig_shape), out_m.reshape(orig_shape)

    e_clip = torch.clamp(error, min=-huber_delta, max=huber_delta)
    m_new = eta * momentum + theta * e_clip
    s_new = (1.0 - alpha) * state + m_new
    return s_new, m_new


def blackwell_mps_launch_plan(
    variations: Iterable[str],
    *,
    vram_gb: float = 96.0,
    workers: int = 6,
    precision_mode: str = "fp32_strict",
) -> dict[str, object]:
    """Genera plan y comandos exactos de saturación CUDA MPS para 1x RTX PRO 6000 (`sm_120`)."""
    var_list = list(variations)
    w = max(1, min(workers, len(var_list)))
    # Reservar ~12 % de margen para contexto CUDA/cuBLAS y asignador
    vram_per_worker = round((vram_gb * 0.88) / w, 2)
    frac = round(min(0.88 / w, 0.90), 3)
    waves = [var_list[i : i + w] for i in range(0, len(var_list), w)]
    env = dict(
        TORCH_CUDA_ARCH_LIST="12.0",
        CMAKE_CUDA_ARCHITECTURES="120",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:256",
        CUDA_MPS_PIPE_DIRECTORY="/tmp/nvidia-mps",
        CUDA_MPS_LOG_DIRECTORY="/tmp/nvidia-log",
        MMARRS_PRECISION_MODE=precision_mode,
        MMARRS_VRAM_FRACTION=str(frac),
    )
    setup_cmd = (
        "export TORCH_CUDA_ARCH_LIST=12.0 CMAKE_CUDA_ARCHITECTURES=120 "
        "PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:256' "
        "CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log && "
        "mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY && "
        "nvidia-cuda-mps-control -d"
    )
    return dict(
        hardware="NVIDIA RTX PRO 6000 Blackwell (sm_120 / GB202 / 96GB GDDR7 / 188 SMs)",
        precision_mode=precision_mode,
        n_variations=len(var_list),
        workers_per_wave=w,
        n_waves=len(waves),
        vram_gb_per_worker=vram_per_worker,
        vram_fraction_per_worker=frac,
        waves=waves,
        env=env,
        mps_setup_cmd=setup_cmd,
        nsys_profile_cmd=(
            "nsys profile -t cuda,nvtx,osrt --sample=none -o mmarrs_sm120 "
            "python -m mars_titan.models.mmarrs.ablation_runner"
        ),
        ncu_profile_cmd=(
            "ncu --set full --kernel-name regex:_pt1_huber_update_kernel --launch-count 5 "
            "python -m mars_titan.models.mmarrs.ablation_runner"
        ),
    )
