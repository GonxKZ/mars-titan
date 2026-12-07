"""Memoria asociativa funcional con momentum y olvido dependientes de la entrada."""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .associative_gradient import associative_gradients
from .bank_readout import BankReadout
from .causal_convolution import CausalDepthwiseConvolution
from .config import (
    ANALYTIC_INNER_GRADIENT,
    FUSED_INNER_GRADIENT,
    LAYER_NORM_EPS,
    MemoryConfig,
    bounded_integer,
    require_identity,
)
from .huber_memory import huber_elements, huber_threshold
from .key_competition import competitive_normalize
from .plasticity import _advance_validated as advance_plasticity
from .plasticity import initial_history, validate_history
from .state import (
    NeuralMemoryState,
    check_differentiable,
    check_finite,
    copy_state,
    require_payload,
    require_true,
)

# Filas que puede escribir o leer de una vez la memoria compartida de PT4: todas las
# decisiones de una sesión de un mercado.
MAX_SHARED_ROWS = 16384


def _check_clip_precision(limit: float | None, dtype: torch.dtype) -> None:
    if limit is not None and limit < torch.finfo(dtype).tiny:
        raise ValueError("El límite de recorte debe ser normal en la precisión de la memoria")


def clip_rows(gradient: Tensor, limit: float) -> Tensor:
    """Reescala cada fila del gradiente para que su norma euclídea no supere `limit` (PT1).

    Escalar por el máximo de la fila evita elevar al cuadrado valores extremos. El factor
    se separa del grafo porque se cancela en la expresión recortada. Las filas descartadas
    usan una norma auxiliar unitaria para que sus derivadas sean finitas incluso en cero. Las filas
    que ya cumplen conservan sus bits y sus derivadas, sin reasignar una dirección nula.
    """
    _check_clip_precision(limit, gradient.dtype)
    maximum = gradient.detach().abs().amax(dim=-1, keepdim=True)
    scale = maximum.clamp(min=limit)
    normalized = gradient / scale
    squared = normalized.square().sum(dim=-1, keepdim=True)
    needs_clip = (maximum > limit) | (squared > 1)
    inverse_norm = torch.where(needs_clip, squared, torch.ones_like(squared)).rsqrt()
    # El orden también evita perder componentes subnormales que un límite mayor que 1 amplía.
    clipped = normalized * limit if limit <= 1 else gradient * (limit / scale)
    return torch.where(needs_clip, clipped * inverse_norm, gradient)


class NeuralMemory(nn.Module):
    """Los parámetros lentos son compartidos y el estado rápido pertenece al llamante."""

    # Observador de las trazas de #448 (`learning_traces.memory`). Solo se activa en los pasos
    # que tocan registro, lee copias separadas del grafo y no forma parte del estado.
    observer = None

    def __init__(
        self,
        config: MemoryConfig,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if not isinstance(config, MemoryConfig):
            raise ValueError("Se necesita MemoryConfig")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("La memoria admite float32 y float64")
        if config.stability is not None:
            _check_clip_precision(config.stability.gradient_clip, dtype)
        if config.plasticity is not None and not (
            torch.finfo(dtype).tiny <= config.plasticity.epsilon <= torch.finfo(dtype).max
        ):
            raise ValueError("epsilon no es representable como número normal en esta precisión")
        self.config = config
        # Inicializar en CPU aísla la semilla de los flujos científicos existentes.
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.parameter_seed)
            self.initial_weights = nn.ParameterList(
                nn.Parameter(torch.empty(config.dim, config.dim, dtype=dtype))
                for _ in range(config.depth)
            )
            for weight in self.initial_weights:
                nn.init.xavier_uniform_(weight)
            self.key_projection = nn.Linear(config.dim, config.dim, bias=False, dtype=dtype)
            self.value_projection = nn.Linear(config.dim, config.dim, bias=False, dtype=dtype)
            self.alpha_projection = nn.Linear(config.dim, config.dim, bias=False, dtype=dtype)
            self.eta_projection = nn.Linear(config.dim, 1, bias=False, dtype=dtype)
            self.theta_projection = nn.Linear(config.dim, 1, bias=False, dtype=dtype)
            if config.gate_bias is not None:
                # Los bias constantes no consumen RNG: los pesos coinciden con los de v1.
                gates = (self.alpha_projection, self.eta_projection, self.theta_projection)
                logits = config.gate_bias.logits(config.theta_max, config.stability)
                for gate, value in zip(gates, logits, strict=True):
                    gate.bias = nn.Parameter(torch.full((gate.out_features,), value, dtype=dtype))
                if config.time_scales is not None:
                    # U2 da a cada fila de α su propia semivida inicial, también sin RNG.
                    rows = config.time_scales.alpha_logits(
                        config.gate_bias, config.dim, config.theta_max, config.stability
                    )
                    self.alpha_projection.bias = nn.Parameter(torch.tensor(rows, dtype=dtype))
            if config.qkv_convolution:
                # Se sortean después de los parámetros anteriores para que estos conserven
                # sus valores con la misma semilla.
                self.key_convolution = CausalDepthwiseConvolution(
                    config.dim, config.qkv_convolution, dtype=dtype
                )
                self.value_convolution = CausalDepthwiseConvolution(
                    config.dim, config.qkv_convolution, dtype=dtype
                )
        self.bank_readout = (
            BankReadout(config.dim, config.bank_readout, seed=config.parameter_seed, dtype=dtype)
            if config.bank_readout is not None
            else None
        )
        if config.huber is not None:
            # El umbral de R1 empieza con w = 0 y un bias constante, sin consumir RNG.
            self.huber_weight = nn.Parameter(torch.zeros(1, config.dim, dtype=dtype))
            self.huber_bias = nn.Parameter(
                torch.full((config.dim,), config.huber.bias, dtype=dtype)
            )
        self.to(device=device)

    def _reference(self) -> Tensor:
        reference = self.initial_weights[0]
        if reference.dtype not in (torch.float32, torch.float64):
            raise ValueError("La memoria admite float32 y float64")
        if torch.is_autocast_enabled(reference.device.type):
            raise ValueError("El núcleo exige precisión explícita, sin autocast")
        if self.config.stability is not None:
            _check_clip_precision(self.config.stability.gradient_clip, reference.dtype)
        return reference

    def _check_size(self, batch_size: int) -> None:
        bounded_integer(batch_size, "lote", 1, self.config.max_batch)
        element_size = self._reference().element_size()
        required = batch_size * (self.config.matrix_elements * element_size + 8)
        required += batch_size * self.config.modulation_elements * element_size
        # Se cuentan las tres ventanas de q, k y v porque dependen de esta configuración,
        # aunque la de q viaje en el estado de MAC.
        required += batch_size * 3 * self.config.window * self.config.dim * element_size
        if required > self.config.max_state_bytes:
            raise ValueError("El estado supera el presupuesto de bytes")

    def initial_state(self, batch_size: int, *, differentiable: bool = False) -> NeuralMemoryState:
        check_differentiable(differentiable)
        self._check_size(batch_size)
        reference = self._reference()
        with torch.set_grad_enabled(differentiable):
            weights = tuple(w.unsqueeze(0).repeat(batch_size, 1, 1) for w in self.initial_weights)
            # PT5 parte de copias de los pesos iniciales en cada nivel oculto, así que al
            # empezar la lectura coincide con la de la memoria sin niveles.
            levels = tuple(
                w.unsqueeze(0).repeat(batch_size, 1, 1)
                for w in self.initial_weights
                for _ in range(self.config.hidden_levels)
            )
        state = NeuralMemoryState(
            weights,
            tuple(torch.zeros_like(w) for _ in range(self.config.momentum_copies) for w in weights),
            torch.zeros(batch_size, dtype=torch.int64, device=reference.device),
            self.config.fingerprint(),
            self.initial_windows(batch_size, 2),
            levels,
            tuple(value for weight in weights for value in initial_history(weight))
            if self.config.plasticity is not None
            else (),
        )
        self.validate_state(state)
        return state

    def initial_windows(self, batch_size: int, count: int) -> tuple[Tensor, ...]:
        """Ventanas a cero, equivalentes al relleno por la izquierda. Vacío sin convolución."""
        if not self.config.window:
            return ()
        reference = self._reference()
        shape = (batch_size, self.config.window, self.config.dim)
        return tuple(
            torch.zeros(shape, dtype=reference.dtype, device=reference.device) for _ in range(count)
        )

    def validate_windows(
        self,
        windows: object,
        count: int,
        batch: int,
        *,
        device=None,
        storage_ids: set | None = None,
    ) -> int:
        """Comprobar las ventanas declaradas y devolver los bytes de su almacenamiento."""
        expected_count = count if self.config.window else 0
        if type(windows) is not tuple or len(windows) != expected_count:
            raise ValueError("Las ventanas de convolución no corresponden al contrato")
        reference = self._reference()
        expected_device = reference.device if device is None else torch.device(device)
        storage_ids = set() if storage_ids is None else storage_ids
        storage_bytes = 0
        for value in windows:
            if (
                not isinstance(value, Tensor)
                or value.layout != torch.strided
                or value.shape != (batch, self.config.window, self.config.dim)
                or value.dtype != reference.dtype
                or value.device != expected_device
                or not value.is_contiguous()
            ):
                raise ValueError(
                    "La ventana tiene forma, tipo, dispositivo o contigüidad incompatible"
                )
            storage = value.untyped_storage()
            storage_id = (value.device, storage.data_ptr())
            if storage_id in storage_ids:
                raise ValueError(
                    "Los tensores del estado no pueden compartir almacenamiento mutable"
                )
            storage_ids.add(storage_id)
            storage_bytes += storage.nbytes()
            check_finite(value, "La ventana de convolución")
        return storage_bytes

    def validate_state(self, state: NeuralMemoryState, *, device=None) -> None:
        if not isinstance(state, NeuralMemoryState) or state.config_id != self.config.fingerprint():
            raise ValueError("El estado pertenece a otro contrato de configuración")
        if (
            type(state.weights) is not tuple
            or type(state.momentum) is not tuple
            or type(state.levels) is not tuple
            or type(state.modulation) is not tuple
            or len(state.weights) != self.config.depth
            or len(state.momentum) != self.config.depth * self.config.momentum_copies
            or len(state.levels) != self.config.depth * self.config.hidden_levels
            or len(state.modulation)
            != (0 if self.config.plasticity is None else 3 * self.config.depth)
            or not isinstance(state.steps, Tensor)
            or state.steps.ndim != 1
        ):
            raise ValueError("Las capas o los pasos del estado tienen una forma incompatible")
        batch = state.steps.shape[0]
        self._check_size(batch)
        reference = self._reference()
        expected_device = reference.device if device is None else torch.device(device)
        expected = (batch, self.config.dim, self.config.dim)
        storage_ids: set[tuple[torch.device, int]] = set()
        storage_bytes = 0
        tensors = (*state.weights, *state.momentum, *state.levels, state.steps)
        for index, value in enumerate(tensors):
            is_steps = index == len(tensors) - 1
            shape = (batch,) if is_steps else expected
            dtype = torch.int64 if is_steps else reference.dtype
            if (
                not isinstance(value, Tensor)
                or value.layout != torch.strided
                or value.shape != shape
                or value.dtype != dtype
                or value.device != expected_device
                or not value.is_contiguous()
            ):
                raise ValueError(
                    "El estado tiene forma, tipo, dispositivo o contigüidad incompatible"
                )
            storage = value.untyped_storage()
            storage_id = (value.device, storage.data_ptr())
            if storage_id in storage_ids:
                raise ValueError(
                    "Los tensores del estado no pueden compartir almacenamiento mutable"
                )
            storage_ids.add(storage_id)
            storage_bytes += storage.nbytes()
            if storage_bytes > self.config.max_state_bytes:
                raise ValueError("El almacenamiento del estado supera el presupuesto de bytes")
            if is_steps:
                require_true((value >= 0).all(), "Los pasos del estado no pueden ser negativos")
            else:
                check_finite(value, "El estado")
        for index in range(self.config.depth if self.config.plasticity is not None else 0):
            history = state.modulation[3 * index : 3 * index + 3]
            validate_history(history, state.weights[index])
            for value in history:
                storage = value.untyped_storage()
                storage_id = (value.device, storage.data_ptr())
                if storage_id in storage_ids:
                    raise ValueError("La plasticidad no puede compartir almacenamiento mutable")
                storage_ids.add(storage_id)
                storage_bytes += storage.nbytes()
        storage_bytes += self.validate_windows(
            state.convolution, 2, batch, device=expected_device, storage_ids=storage_ids
        )
        if storage_bytes > self.config.max_state_bytes:
            raise ValueError("El almacenamiento del estado supera el presupuesto de bytes")

    def validate_input(self, values: Tensor, state: NeuralMemoryState) -> None:
        self.validate_state(state)
        reference = self._reference()
        if (
            not isinstance(values, Tensor)
            or values.layout != torch.strided
            or values.ndim != 3
            or values.shape[0] != state.steps.shape[0]
            or values.shape[2] != self.config.dim
            or values.dtype != reference.dtype
            or values.device != reference.device
        ):
            raise ValueError(
                "La entrada debe tener forma [lote, secuencia, dimensión] y tipo del módulo"
            )
        if not 1 <= values.shape[1] <= self.config.max_tokens:
            raise ValueError("La secuencia supera el presupuesto de tokens")
        check_finite(values, "La entrada")

    def _apply_memory(self, values: Tensor, weights: tuple[Tensor, ...]) -> Tensor:
        """Aplicar la red de memoria. Con residual_layer_norm, M(x) = x + LN(MLP(x))."""
        result = values
        for index, weight in enumerate(weights):
            result = torch.bmm(result, weight.transpose(1, 2))
            if index + 1 < len(weights):
                result = F.gelu(result)
        if self.config.residual_layer_norm:
            result = values + F.layer_norm(result, (self.config.dim,), eps=LAYER_NORM_EPS)
        return result

    def project(self, values: Tensor, convolution, window: Tensor | None):
        """Convolución causal opcional y SiLU opcional sobre una proyección lineal."""
        if window is not None:
            values, window = convolution(values, window)
        if self.config.qkv_silu:
            values = F.silu(values)
        return values, window

    def _read_memory(self, query, state, translation=None):
        if self.bank_readout is None:
            return self._apply_memory(query, self.readable_weights(state))
        banks = self._banks(state)
        outputs = []
        for bank in banks:
            weights = (
                bank
                if translation is None
                else tuple(w + d for w, d in zip(bank, translation, strict=True))
            )
            outputs.append(self._apply_memory(query, weights))
        return self.bank_readout(query, torch.stack(outputs, dim=2))

    def _banks(self, state):
        return (state.weights,) + tuple(
            tuple(state.levels[2 * layer + region] for layer in range(self.config.depth))
            for region in range(2)
        )

    def _associative_problem(self, keys, state, differentiable):
        if self.bank_readout is None:
            local = tuple(
                (w.clone() if differentiable else w.detach().clone()).requires_grad_(True)
                for w in self.readable_weights(state)
            )
            return local, self._apply_memory(keys, local)
        if self.config.momentum_copies == 3:
            local = tuple(
                (w.clone() if differentiable else w.detach().clone()).requires_grad_(True)
                for bank in self._banks(state)
                for w in bank
            )
            depth = self.config.depth
            outputs = torch.stack(
                [self._apply_memory(keys, local[r * depth : (r + 1) * depth]) for r in range(3)],
                dim=2,
            )
            return local, self.bank_readout(keys, outputs)
        # La variable de derivación es una traslación compartida por los bancos. Su
        # gradiente suma las parciales de cada región sin fingir que se lee una media de pesos.
        local = tuple(torch.zeros_like(w, requires_grad=True) for w in state.weights)
        if not differentiable:
            state = replace(
                state,
                weights=tuple(w.detach() for w in state.weights),
                levels=tuple(w.detach() for w in state.levels),
            )
        return local, self._read_memory(keys, state, local)

    def _gates(
        self, alpha_logits: Tensor, eta_logits: Tensor, theta_logits: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Convierte los logits de un token en las tasas de olvido, momentum y paso.

        α tiene una tasa por fila de salida, con forma [B, D, 1], y η y θ son escalares por
        flujo, con forma [B, 1, 1]. Con la caja de PT1 las tasas quedan dentro de la región
        del certificado para cualquier entrada.
        """
        stability = self.config.stability
        if stability is not None and stability.gate_box:
            # Ninguna entrada puede llevar las puertas fuera de α ∈ [α_lo, 1] y η ∈ [0, η_hi].
            floor = stability.alpha_floor
            alpha = (floor + (1 - floor) * alpha_logits.sigmoid()).unsqueeze(-1)
            eta = (stability.eta_ceiling * eta_logits.sigmoid()).unsqueeze(-1)
        else:
            alpha = alpha_logits.sigmoid().unsqueeze(-1)
            eta = eta_logits.sigmoid().unsqueeze(-1)
        theta = self.config.theta_max * theta_logits.sigmoid().unsqueeze(-1)
        return alpha, eta, theta

    def readable_weights(self, state: NeuralMemoryState) -> tuple[Tensor, ...]:
        """Pesos que lee la memoria: el primer nivel, salvo en el banco de PT5, su media.

        La media se escribe como w + ((z2 - w) + (z3 - w)) / 3. Es la misma cantidad que
        (w + z2 + z3) / 3, pero con tres copias iguales devuelve w sin redondeo, así que el
        banco arranca leyendo exactamente los pesos del control.
        """
        if self.bank_readout is not None:
            raise ValueError("La lectura por consulta no tiene una red equivalente de pesos medios")
        multiscale = self.config.multiscale
        if multiscale is None or multiscale.form == "cascade":
            return state.weights
        hidden = self.config.hidden_levels
        return tuple(
            weight
            + (
                (state.levels[hidden * index] - weight)
                + (state.levels[hidden * index + 1] - weight)
            )
            / 3
            for index, weight in enumerate(state.weights)
        )

    def _advance_levels(
        self, weights, levels, momentum, alpha, capture_gains=None, *, lr_scale=None
    ):
        """Olvido y escritura con PT5: Euler de paso 1 con los valores del token anterior."""
        multiscale = self.config.multiscale
        g12, g23, g34 = multiscale.conductances
        if lr_scale is not None:
            g12 = g12 * lr_scale
            g23 = g23 * lr_scale
            g34 = g34 * lr_scale
        hidden = self.config.hidden_levels
        new_weights, new_levels = [], []
        for index, (first, surprise) in enumerate(zip(weights, momentum, strict=True)):
            second, third = levels[hidden * index], levels[hidden * index + 1]
            if multiscale.form == "cascade":
                # Capacidades 1, 2 y 4. El primer nivel conserva el olvido α de Titans.
                exchange = g12 if capture_gains is None else g12 * capture_gains[index]
                new_weights.append((1 - alpha) * first + surprise + exchange * (second - first))
                new_levels.append(
                    second + (exchange * (first - second) + g23 * (third - second)) / 2
                )
                new_levels.append(third + (g23 * (second - third) - g34 * third) / 4)
            else:
                if multiscale.form == "replica_bank":
                    decay_second, decay_third = alpha, alpha
                else:
                    d2, d3 = multiscale.bank_decays
                    decay_second = d2 * lr_scale if lr_scale is not None else d2
                    decay_third = d3 * lr_scale if lr_scale is not None else d3
                new_weights.append((1 - alpha) * first + surprise)
                new_levels.append((1 - decay_second) * second + surprise)
                new_levels.append((1 - decay_third) * third + surprise)
        return tuple(new_weights), tuple(new_levels)

    def _write(
        self,
        weights,
        momentum,
        levels,
        gradients,
        gates,
        differentiable,
        *,
        modulation=(),
        steps=None,
        observation=None,
        v15_coupling=None,
        v15_context=None,
    ):
        """Momentum, olvido y escritura de un paso con el gradiente asociativo ya calculado."""
        prev_weights, prev_momentum, prev_levels, prev_modulation = (
            weights,
            momentum,
            levels,
            modulation,
        )
        alpha, eta, theta = gates
        v15_lr_b: Tensor | None = None
        v15_frozen_b: Tensor | None = None
        if (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        ):
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                miras_yaad_clip_tensor_fp64,
                resolve_v15_ttt_scales,
            )

            bsz = int(weights[0].shape[0])
            ks_active, lr_t, mom_t, frozen_t, sig = resolve_v15_ttt_scales(
                v15_coupling,
                v15_context,
                device=alpha.device,
                dtype=alpha.dtype,
                n_assets=bsz,
                require_caller_clock=True,
            )
            if ks_active and sig is not None:
                v15_lr_b = lr_t.view(-1, 1, 1) if lr_t.ndim == 1 else lr_t
                mom_b = mom_t.view(-1, 1, 1) if mom_t.ndim == 1 else mom_t
                v15_frozen_b = frozen_t.view(-1, 1, 1) if frozen_t.ndim == 1 else frozen_t
                alpha = alpha * v15_lr_b
                theta = theta * v15_lr_b
                eta = eta * mom_b
                yaad_delta = getattr(sig, "miras_yaad_delta", None)
                if yaad_delta is None:
                    yaad_delta = getattr(sig, "yaad_delta", None)
                if yaad_delta is None:
                    yaad_delta = float(
                        getattr(getattr(v15_coupling, "config", None), "yaad_huber_delta", 0.0)
                    )
                if isinstance(yaad_delta, Tensor):
                    if yaad_delta.dtype not in (torch.float32, torch.float64):
                        raise TypeError(
                            "STRICT_FP32_POLICY_VIOLATION (#1934): miras_yaad_delta rejects "
                            f"forbidden dtype {yaad_delta.dtype} (only float32/float64 allowed)"
                        )
                    yd64 = yaad_delta.to(dtype=torch.float64)
                    yd_pos = yd64 > 0.0
                    yd_safe = torch.where(yd64 == 0.0, torch.ones_like(yd64), yd64)
                    clipped_grads: list[Tensor] = []
                    for g_i in gradients:
                        if yd_pos.ndim == 1 and g_i.ndim > 1:
                            b_shape = (-1,) + (1,) * (g_i.ndim - 1)
                            pos_g = yd_pos.view(b_shape).to(device=g_i.device)
                            safe_g = yd_safe.view(b_shape).to(device=g_i.device)
                        else:
                            pos_g = yd_pos.to(device=g_i.device)
                            safe_g = yd_safe.to(device=g_i.device)
                        g_clip = miras_yaad_clip_tensor_fp64(g_i, delta=safe_g).to(dtype=g_i.dtype)
                        clipped_grads.append(torch.where(pos_g, g_clip, g_i))
                    gradients = tuple(clipped_grads)
                elif yaad_delta is not None and float(yaad_delta) > 0.0:
                    gradients = tuple(
                        miras_yaad_clip_tensor_fp64(g_i, delta=float(yaad_delta)).to(
                            dtype=g_i.dtype
                        )
                        for g_i in gradients
                    )
                yaad_damping = getattr(sig, "miras_yaad_damping_scale", None)
                if yaad_damping is not None:
                    if isinstance(yaad_damping, Tensor):
                        dmp_t = yaad_damping.to(device=theta.device, dtype=theta.dtype)
                        dmp_b = dmp_t.view(-1, 1, 1) if dmp_t.ndim == 1 else dmp_t
                        theta = theta * dmp_b
                    else:
                        theta = theta * float(yaad_damping)
        if self.config.momentum_copies == 3:
            nw, nm, nl, nmod = self._write_banks(
                weights,
                momentum,
                levels,
                gradients,
                (alpha, eta, theta),
                differentiable,
                lr_scale=v15_lr_b,
            )
            if v15_frozen_b is not None:
                nw = tuple(
                    torch.where(v15_frozen_b, pw, w) for pw, w in zip(prev_weights, nw, strict=True)
                )
                nm = tuple(
                    torch.where(v15_frozen_b, pm, m)
                    for pm, m in zip(prev_momentum, nm, strict=True)
                )
                nl = tuple(
                    torch.where(v15_frozen_b, pl, lv)
                    for pl, lv in zip(prev_levels, nl, strict=True)
                )
                if not differentiable:
                    nw = tuple(w.detach() for w in nw)
                    nm = tuple(m.detach() for m in nm)
                    nl = tuple(lv.detach() for lv in nl)
            return nw, nm, nl, nmod
        stability = self.config.stability
        if stability is not None and stability.gradient_clip is not None:
            # PT1 recorta antes del momentum para que cada escritura quede acotada.
            gradients = tuple(
                clip_rows(gradient, stability.gradient_clip) for gradient in gradients
            )
        capture_gains = None
        if self.config.plasticity is None:
            momentum = tuple(
                eta * previous - theta * gradient
                for previous, gradient in zip(momentum, gradients, strict=True)
            )
        else:
            plasticity = self.config.plasticity
            scalar_controls = plasticity.gradient_contract == "scalar_controls_v2"
            updates = tuple(
                advance_plasticity(plasticity, gradient, modulation[3 * i : 3 * i + 3], steps)
                for i, gradient in enumerate(gradients)
            )
            if observation is not None:
                observation.update(
                    plasticity=updates,
                    capture_applied=(
                        self.config.multiscale is not None
                        and self.config.multiscale.form == "cascade"
                    ),
                )
            if scalar_controls and plasticity.write != "coherence":
                # Expandir theta por filas antes de multiplicar g altera su reducción backward.
                if plasticity.write == "constant" and plasticity.write_constant != 1:
                    theta = theta * plasticity.write_constant
                momentum = tuple(
                    eta * previous - theta * gradient
                    for previous, gradient in zip(momentum, gradients, strict=True)
                )
            else:
                momentum = tuple(
                    eta * previous - (theta * update.write_gain) * gradient
                    for previous, gradient, update in zip(momentum, gradients, updates, strict=True)
                )
            modulation = tuple(value for update in updates for value in update.history)
            if scalar_controls and plasticity.capture == "constant":
                if plasticity.capture_constant != 1:
                    capture_gains = (plasticity.capture_constant,) * len(updates)
            elif plasticity.capture != "none":
                capture_gains = tuple(update.capture_gain for update in updates)
        if self.config.multiscale is None:
            weights = tuple(
                (1 - alpha) * weight + surprise
                for weight, surprise in zip(weights, momentum, strict=True)
            )
        else:
            weights, levels = self._advance_levels(
                weights, levels, momentum, alpha, capture_gains, lr_scale=v15_lr_b
            )
        if v15_frozen_b is not None:
            weights = tuple(
                torch.where(v15_frozen_b, pw, w)
                for pw, w in zip(prev_weights, weights, strict=True)
            )
            momentum = tuple(
                torch.where(v15_frozen_b, pm, m)
                for pm, m in zip(prev_momentum, momentum, strict=True)
            )
            levels = tuple(
                torch.where(v15_frozen_b, pl, lv)
                for pl, lv in zip(prev_levels, levels, strict=True)
            )
            if prev_modulation:
                mod_frozen = []
                for pmod, nmod in zip(prev_modulation, modulation, strict=True):
                    fm = (
                        v15_frozen_b.reshape((-1,) + (1,) * (nmod.ndim - 1))
                        if v15_frozen_b.ndim > 0 and nmod.ndim >= 1
                        else v15_frozen_b
                    )
                    mod_frozen.append(torch.where(fm, pmod, nmod))
                modulation = tuple(mod_frozen)
        for value in (*weights, *momentum, *levels, *modulation):
            check_finite(value, "La actualización de memoria")
        if not differentiable:
            weights = tuple(w.detach() for w in weights)
            momentum = tuple(m.detach() for m in momentum)
            levels = tuple(level.detach() for level in levels)
            modulation = tuple(value.detach() for value in modulation)
        return weights, momentum, levels, modulation

    def _write_banks(
        self, weights, momentum, levels, gradients, gates, differentiable, *, lr_scale=None
    ):
        """Parciales de la mezcla, o su proyección media, con un momentum por banco."""
        alpha, eta, theta = gates
        depth = self.config.depth
        if self.config.bank_readout.write_gradient == "mean_partial":
            average = tuple(
                torch.stack([gradients[r * depth + i] for r in range(3)]).mean(0)
                for i in range(depth)
            )
            gradients = average * 3
        following_momentum = tuple(
            eta * old - theta * gradient for old, gradient in zip(momentum, gradients, strict=True)
        )
        if self.config.multiscale.form == "replica_bank":
            decays = (alpha, alpha, alpha)
        else:
            d2, d3 = self.config.multiscale.bank_decays
            decays = (
                (alpha, d2 * lr_scale, d3 * lr_scale) if lr_scale is not None else (alpha, d2, d3)
            )
        matrices = weights + tuple(levels[2 * i + r] for r in range(2) for i in range(depth))
        following = tuple(
            (1 - decays[r]) * matrices[r * depth + i] + following_momentum[r * depth + i]
            for r in range(3)
            for i in range(depth)
        )
        for value in (*following, *following_momentum):
            check_finite(value, "La actualización por banco")
        if not differentiable:
            following = tuple(value.detach() for value in following)
            following_momentum = tuple(value.detach() for value in following_momentum)
        return (
            following[:depth],
            following_momentum,
            tuple(following[(r + 1) * depth + i] for i in range(depth) for r in range(2)),
            (),
        )

    def read_shared(self, query: Tensor, state: NeuralMemoryState) -> Tensor:
        """Leer n consultas [n, dim] con un único estado compartido de lote 1 (PT4)."""
        self._check_shared(query, state)
        result = self._read_memory(query.unsqueeze(0), state).squeeze(0)
        check_finite(result, "La lectura de memoria")
        return result

    def update_shared(
        self, observed: Tensor, state: NeuralMemoryState, *, differentiable: bool = False
    ) -> NeuralMemoryState:
        """Una sola escritura con la media de los gradientes de n observaciones (PT4).

        Todas las filas [n, dim] se escriben a la vez en el estado compartido de lote 1. La
        pérdida asociativa es la media de las n pérdidas en los mismos pesos, así que su
        gradiente es la media de los gradientes internos. Las puertas salen de la media de
        los logits, que coincide con los logits de la observación media porque las
        proyecciones son lineales. El orden de las filas solo cambia el redondeo.
        """
        check_differentiable(differentiable)
        if torch.is_inference_mode_enabled():
            raise ValueError("inference_mode impide el gradiente interno, utilice no_grad")
        if self.config.huber is not None:
            raise ValueError("La memoria compartida de PT4 conserva la pérdida L2")
        self._check_shared(observed, state)
        require_true(
            (state.steps < torch.iinfo(torch.int64).max).all(),
            "El contador de pasos desbordaría int64",
        )
        with torch.enable_grad():
            token = observed if differentiable else observed.detach()
            keys = self.key_projection(token)
            values = self.value_projection(token)
            logits = tuple(
                projection(token).mean(dim=0, keepdim=True)
                for projection in (
                    self.alpha_projection,
                    self.eta_projection,
                    self.theta_projection,
                )
            )
            for projected in (keys, values, *logits):
                check_finite(projected, "Las proyecciones asociativas")
            if self.config.key_competition is not None:
                keys = competitive_normalize(keys, self.config.key_competition)
            elif self.config.normalize_qk:
                keys = F.normalize(keys, dim=-1, eps=1e-12)
            gates = self._gates(*logits)
            local, prediction = self._associative_problem(keys.unsqueeze(0), state, differentiable)
            residual = prediction.squeeze(0) - values
            loss = residual.square().sum() / observed.shape[0]
            check_finite(loss, "La pérdida asociativa")
            gradients = torch.autograd.grad(loss, local, create_graph=differentiable)
            observation = {} if self.observer is not None else None
            weights, momentum, levels, modulation = self._write(
                state.weights,
                state.momentum,
                state.levels,
                gradients,
                gates,
                differentiable,
                modulation=state.modulation,
                steps=state.steps,
                observation=observation,
            )
            if self.observer is not None:
                self.observer(
                    alpha=gates[0],
                    eta=gates[1],
                    theta=gates[2],
                    loss=loss,
                    weights=weights,
                    momentum=momentum,
                    shared_rows=observed.shape[0],
                    **observation,
                )
        return NeuralMemoryState(
            weights, momentum, state.steps + 1, state.config_id, (), levels, modulation
        )

    def _check_shared(self, values: Tensor, state: NeuralMemoryState) -> None:
        self.validate_state(state)
        reference = self._reference()
        if self.config.window or self.config.qkv_silu:
            raise ValueError("La memoria compartida no admite ventanas causales ni SiLU por flujo")
        if (
            state.steps.shape != (1,)
            or not isinstance(values, Tensor)
            or values.layout != torch.strided
            or values.ndim != 2
            or not 1 <= values.shape[0] <= MAX_SHARED_ROWS
            or values.shape[1] != self.config.dim
            or values.dtype != reference.dtype
            or values.device != reference.device
        ):
            raise ValueError("La memoria compartida necesita [n, dim] y un estado de lote 1")
        check_finite(values, "La entrada")

    def read(self, query: Tensor, state: NeuralMemoryState) -> Tensor:
        """Lee sin escribir. La proyección y normalización de queries corresponden a MAC."""
        self.validate_input(query, state)
        result = self._read_memory(query, state)
        check_finite(result, "La lectura de memoria")
        return result

    def update(
        self,
        observed: Tensor,
        state: NeuralMemoryState,
        *,
        differentiable: bool = False,
        gate_shift: dict | None = None,
        surprise: list | None = None,
        v15_coupling=None,
        v15_context=None,
    ) -> NeuralMemoryState:
        """Actualiza por token usando la derivada parcial con la observación fija.

        `gate_shift` suma a los logits de θ y α el desplazamiento por fila de #791, con forma
        [filas, 1], en las claves `write` y `forget`. Si `surprise` es una lista, recibe por
        token la pérdida asociativa de cada fila con la memoria anterior, sin grafo. Con R1 de
        #786 esa pérdida es la de Huber por canal.
        """
        check_differentiable(differentiable)
        if torch.is_inference_mode_enabled():
            raise ValueError("inference_mode impide el gradiente interno, utilice no_grad")
        self.validate_input(observed, state)
        require_true(
            (state.steps <= torch.iinfo(torch.int64).max - observed.shape[1]).all(),
            "El contador de pasos desbordaría int64",
        )
        weights, momentum, levels = state.weights, state.momentum, state.levels
        modulation = state.modulation
        key_window, value_window = state.convolution or (None, None)
        prev_key_window, prev_value_window = key_window, value_window
        v15_active = (
            v15_coupling is not None
            and bool(getattr(v15_coupling, "enabled", False))
            and (v15_context is None or getattr(v15_context, "enabled", True) is not False)
        )
        v15_has_ks = False
        v15_upd_frozen: Tensor | None = None
        if v15_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                resolve_v15_ttt_scales,
            )

            assert_v15_strict_fp32_runtime(observed, module=self)
            ks_on, _, _, frz_t, _ = resolve_v15_ttt_scales(
                v15_coupling,
                v15_context,
                device=observed.device,
                dtype=observed.dtype,
                n_assets=int(observed.shape[0]),
                require_caller_clock=True,
            )
            v15_has_ks = ks_on
            if ks_on:
                v15_upd_frozen = frz_t
        analytic = self.config.inner_gradient == ANALYTIC_INNER_GRADIENT or (
            self.config.inner_gradient == FUSED_INNER_GRADIENT and v15_has_ks
        )
        fused = self.config.inner_gradient == FUSED_INNER_GRADIENT and not v15_has_ks
        if fused:
            # Triton solo se importa si la configuración declara la escritura fusionada.
            from .fused_memory_write import fused_associative_write
        # La derivada cerrada no necesita autograd interno. Sin grafo exterior, el bucle entero
        # corre sin registrar operaciones: los valores son los mismos y no se crean grafos que
        # la escritura descartaría al separar el estado.
        closed = analytic or fused
        mode = torch.no_grad() if closed and not differentiable else torch.enable_grad()
        with mode:
            for index, token in enumerate(observed.unbind(1)):
                if not differentiable:
                    token = token.detach()
                keys = self.key_projection(token)
                values = self.value_projection(token)
                alpha_logits = self.alpha_projection(token)
                eta_logits = self.eta_projection(token)
                theta_logits = self.theta_projection(token)
                for projected in (keys, values, alpha_logits, eta_logits, theta_logits):
                    check_finite(projected, "Las proyecciones asociativas")
                if key_window is not None or self.config.qkv_silu:
                    # La convolución avanza token a token, igual que la proyección, y por eso
                    # cada posición recibe los mismos bits en cualquier partición de la secuencia.
                    keys, key_window = self.project(
                        keys.unsqueeze(1), getattr(self, "key_convolution", None), key_window
                    )
                    values, value_window = self.project(
                        values.unsqueeze(1), getattr(self, "value_convolution", None), value_window
                    )
                    keys, values = keys.squeeze(1), values.squeeze(1)
                if self.config.key_competition is not None:
                    keys = competitive_normalize(keys, self.config.key_competition)
                elif self.config.normalize_qk:
                    keys = F.normalize(keys, dim=-1, eps=1e-12)
                if gate_shift is not None:
                    if "write" in gate_shift:
                        theta_logits = theta_logits + gate_shift["write"]
                    if "forget" in gate_shift:
                        alpha_logits = alpha_logits + gate_shift["forget"]
                alpha, eta, theta = self._gates(alpha_logits, eta_logits, theta_logits)
                observation = {} if self.observer is not None else None
                if fused:
                    # Un kernel por flujo calcula las derivadas cerradas y escribe el momentum y
                    # los pesos del paso. La configuración excluye recorte, plasticidad, bancos y
                    # multiescala, así que no hay niveles ni modulación que avanzar.
                    weights, momentum, elements = fused_associative_write(
                        weights,
                        momentum,
                        keys,
                        values,
                        (alpha, eta, theta),
                        residual_layer_norm=self.config.residual_layer_norm,
                        eps=LAYER_NORM_EPS,
                    )
                    loss = elements.sum()
                    check_finite(loss, "La pérdida asociativa")
                    if surprise is not None:
                        surprise.append(elements.detach().sum(-1))
                    for value in (*weights, *momentum):
                        check_finite(value, "La actualización de memoria")
                    if not differentiable:
                        weights = tuple(w.detach() for w in weights)
                        momentum = tuple(m.detach() for m in momentum)
                elif analytic:
                    # Mismas derivadas en forma cerrada. La configuración excluye bancos,
                    # multiescala y Huber, así que se derivan los pesos legibles del primer nivel.
                    gradients, elements = associative_gradients(
                        weights,
                        keys,
                        values,
                        residual_layer_norm=self.config.residual_layer_norm,
                        eps=LAYER_NORM_EPS,
                    )
                    loss = elements.sum()
                    check_finite(loss, "La pérdida asociativa")
                    if surprise is not None:
                        surprise.append(elements.detach().sum(-1))
                else:
                    # La copia separa la variable de derivación interna de y(M_prev). Con el
                    # banco de PT5 la memoria lee la media de sus niveles, y el gradiente se
                    # toma en ella.
                    local, prediction = self._associative_problem(
                        keys.unsqueeze(1),
                        replace(state, weights=weights, levels=levels),
                        differentiable,
                    )
                    residual = prediction.squeeze(1) - values
                    if self.config.huber is None:
                        elements = residual.square()
                    else:
                        # R1 cambia r² por 2·H_δ en cada canal. Dentro del umbral sigue siendo r².
                        threshold = huber_threshold(
                            self.huber_weight, self.huber_bias, token, values
                        )
                        elements = huber_elements(residual, threshold)
                    loss = elements.sum()
                    check_finite(loss, "La pérdida asociativa")
                    if surprise is not None:
                        surprise.append(elements.detach().sum(-1))
                    gradients = torch.autograd.grad(loss, local, create_graph=differentiable)
                if not fused:
                    weights, momentum, levels, modulation = self._write(
                        weights,
                        momentum,
                        levels,
                        gradients,
                        (alpha, eta, theta),
                        differentiable,
                        modulation=modulation,
                        steps=state.steps + index if self.config.plasticity is not None else None,
                        observation=observation,
                        v15_coupling=v15_coupling,
                        v15_context=v15_context,
                    )
                if self.observer is not None:
                    self.observer(
                        alpha=alpha,
                        eta=eta,
                        theta=theta,
                        loss=loss,
                        weights=weights,
                        momentum=momentum,
                        **observation,
                    )
        if v15_upd_frozen is not None and key_window is not None and prev_key_window is not None:
            f_w = (
                v15_upd_frozen.reshape((-1,) + (1,) * (key_window.ndim - 1))
                if v15_upd_frozen.ndim > 0
                else v15_upd_frozen
            )
            key_window = torch.where(f_w, prev_key_window, key_window)
            value_window = torch.where(f_w, prev_value_window, value_window)
        windows = () if key_window is None else (key_window, value_window)
        if not differentiable:
            windows = tuple(w.detach() for w in windows)
        elif v15_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            weights = tuple(attach_v15_strict_fp32_backward_guard(w) for w in weights)
        next_steps = (
            state.steps
            + torch.where(v15_upd_frozen, 0, observed.shape[1]).to(dtype=state.steps.dtype)
            if v15_upd_frozen is not None
            else state.steps + observed.shape[1]
        )
        return NeuralMemoryState(
            weights,
            momentum,
            next_steps,
            state.config_id,
            windows,
            levels,
            modulation,
        )

    def get_extra_state(self) -> dict:
        return {"configuration": self.config.identity(), "dtype": str(self._reference().dtype)}

    def set_extra_state(self, state: object) -> None:
        require_identity(state, self.get_extra_state())

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        require_identity(state_dict.get(prefix + "_extra_state"), self.get_extra_state())
        if self.bank_readout is not None:
            self.bank_readout.validate_payload(state_dict, prefix + "bank_readout.")
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def export_state(self, state: NeuralMemoryState) -> dict:
        self.validate_state(state)
        copied = copy_state(state, differentiable=False)
        payload = {
            "schema_version": 1,
            "configuration": self.config.identity(),
            "weights": copied.weights,
            "momentum": copied.momentum,
            "steps": copied.steps,
        }
        if self.config.window:
            payload["convolution"] = copied.convolution
        if self.config.hidden_levels:
            payload["levels"] = copied.levels
        if self.config.plasticity is not None:
            payload["modulation"] = copied.modulation
        return payload

    def payload_fields(self) -> set[str]:
        fields = {"schema_version", "configuration", "weights", "momentum", "steps"}
        if self.config.window:
            fields |= {"convolution"}
        if self.config.hidden_levels:
            fields |= {"levels"}
        if self.config.plasticity is not None:
            fields |= {"modulation"}
        return fields

    def restore_state(self, payload: object) -> NeuralMemoryState:
        value = require_payload(payload, self.payload_fields())
        require_identity(value["configuration"], self.config.identity())
        state = NeuralMemoryState(
            value["weights"],
            value["momentum"],
            value["steps"],
            self.config.fingerprint(),
            value.get("convolution", ()),
            value.get("levels", ()),
            value.get("modulation", ()),
        )
        self.validate_state(state)
        return copy_state(state, differentiable=False)
