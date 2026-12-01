# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Prefetch GLM decode weights inside existing execution windows.

Four prefetch classes are supported on the vllm-ascend 0.30.0 tree:

* SFA ``fused_qkv_a_proj`` (NATIVE preprocessor): submitted at the
  decoder-layer entry and consumed right before the projection, so it overlaps
  ``hc_post_pre`` and the SP all-gather. The MLAPO ``wd_qkv`` buffer does not
  exist here because the checkpoint sets ``mla_use_nope=True``.
* SFA ``o_proj``: submitted before the sparse flash-attention kernel and
  consumed in ``_finalize_o_proj``, whose wait precedes every W8A8 flavour
  (static / PD-mixed / dynamic) and the TP all-to-all path.
* KDA ``in_proj_qkvbfg_a``: submitted at the decoder-layer entry, consumed by
  the KDA layer's first projection.
* KDA ``o_proj``: a same-layer plan anchored between ``g_b_proj`` and
  ``o_proj``.

Plans belong to a loaded target model, never to a process-global singleton.
Hooks run inside existing MoE/MLA custom ops, so Dynamo cannot remove the
stream operations. ACL capture records the event chain for every replay.
"""

from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.utils import MLAPO_MAX_SUPPORTED_TOKENS, PreprocessType

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import WeightPrefetchConfig


class DirectWeightPrefetchPlan:
    """One producer MoE and its immediately following Direct consumer.

    ``submitted`` pairs Python eager/warmup/capture calls. During replay the
    captured events execute on device; Python flags are not involved. A model
    worker must serialize target forwards (DBO is deliberately unsupported).
    """

    def __init__(
        self,
        weight: torch.Tensor,
        layer_name: str,
        stream: Any,
        max_prefetch_bytes: int,
    ):
        self.weight = weight
        self.layer_name = layer_name
        self.stream = stream
        # The transformed NZ tensor owns its storage. Use physical bytes,
        # which can differ from numel * element_size for padded layouts.
        # A packed weight can start at a storage offset; prefetch must not read
        # past the end of that storage.
        usable_bytes = weight.untyped_storage().nbytes() - weight.storage_offset() * weight.element_size()
        self.prefetch_bytes = min(usable_bytes, max_prefetch_bytes)
        self.weights = [(weight, self.prefetch_bytes)] if self.prefetch_bytes > 0 else []
        self.producer_ready = torch_npu.npu.Event()
        self.prefetch_done = torch_npu.npu.Event()
        self.submitted = False

    def _can_submit(self, dependency: torch.Tensor) -> bool:
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        if getattr(context, "is_draft_model", False) or getattr(context, "in_profile_run", False):
            return False
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            return False
        metadata = metadata.get(self.layer_name)
        return (
            metadata is not None
            and metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            and getattr(metadata, "num_prefills", 0) == 0
            and 0 < dependency.shape[0] <= MLAPO_MAX_SUPPORTED_TOKENS
        )

    def submit(self, dependency: torch.Tensor) -> None:
        self.submitted = False
        # A plan whose weights were all disabled (0 bytes) must not record
        # events or switch streams: it would add ordering work with no payload.
        if not self.weights or not self._can_submit(dependency):
            return
        # Wait only for the producer stream's work up to this point:
        # shared-expert down for Direct or V-up output for o_proj. A Direct plan
        # must not join the main stream, which would also wait for Combine.
        self.producer_ready.record(torch_npu.npu.current_stream())
        with torch_npu.npu.stream(self.stream):
            self.stream.wait_event(self.producer_ready)
            for weight, prefetch_bytes in self.weights:
                torch_npu.npu_prefetch(weight, dependency, prefetch_bytes)
            # One completion event covers all selected weights before Direct consumes them.
            self.prefetch_done.record(self.stream)
            # Eager execution may otherwise recycle the temporary dependency
            # while the prefetch stream still references it.
            if not getattr(get_forward_context(), "capturing", False):
                dependency.record_stream(self.stream)
        self.submitted = True

    def wait(self) -> None:
        if self.submitted:
            torch_npu.npu.current_stream().wait_event(self.prefetch_done)
            self.submitted = False


class OProjWeightPrefetchPlan(DirectWeightPrefetchPlan):
    """SFA o_proj plan: sparse attention kernel -> V-up -> quant -> o_proj.

    Submitted from ``AscendSFAImpl._execute_sparse_flash_attention_process``
    (right before the sparse attention kernel), not after V-up: the V-up ->
    quant stretch only leaves ~4us for a ~13MB int8 weight, while the sparse
    attention kernel alone is ~100us with aic_mte2 under 5us.
    """

    def _can_submit(self, dependency: torch.Tensor) -> bool:
        # The matching wait lives in _finalize_o_proj, which runs before both
        # the fused matmul/reduce-scatter kernel and the plain o_proj call.
        # mmrs_fusion is a TP-size flag (tp_size <= 8), not a per-layer fact,
        # and it is True even when this layer falls back to plain o_proj.
        return isinstance(dependency, torch.Tensor) and super()._can_submit(dependency)


class KdaDirectWeightPrefetchPlan(DirectWeightPrefetchPlan):
    """Cross-layer plan for a KDA layer's fused qkvbfg input projection.

    A KDA layer keeps the ``in_proj_qkvbfg_a`` weight (bf16, 4096x6416, 52.6MB)
    read once per layer and per step. The producer is
    ``Glm5NextDecoderLayer.forward`` right before the layer's ``hc_post_pre``:
    that is the last stretch of the layer that carries no weight stream. In the
    baseline profile HcPost + HcPre + RmsNorm + the sequence-parallel
    all-gather (the event wait the main stream blocks on) last 6.3 + 28.4 +
    3.2 + 17.6 us while ``aic_mte2_time`` is only ~2 us, i.e. ~55 us of almost
    idle HBM read bandwidth, enough to stage the whole 52.6MB weight.
    Submitting during the previous layer's routed-expert window instead leaves
    the expert and shared-expert weight streams in between, which evict most
    of the prefetched bytes before ``in_proj`` reads them.
    """

    def _can_submit(self, dependency: torch.Tensor) -> bool:
        if not is_forward_context_available():
            return False
        context = get_forward_context()
        if getattr(context, "is_draft_model", False) or getattr(context, "in_profile_run", False):
            return False
        if not isinstance(dependency, torch.Tensor) or not (0 < dependency.shape[0] <= MLAPO_MAX_SUPPORTED_TOKENS):
            return False
        metadata = getattr(context, "attn_metadata", None)
        if not isinstance(metadata, dict) or not metadata:
            return False
        # KDA layers carry GDNAttentionMetadata, which has no ``attn_state``
        # field (only the MLA/SFA entries do), so gate on this layer's prefill
        # counter: a decode / spec-decode step has num_prefills == 0.
        # Look up only this layer's entry (not all ~45), since this runs on the
        # host path of every KDA layer and every step.
        entry = metadata.get(self.layer_name)
        return entry is not None and getattr(entry, "num_prefills", 0) == 0


class KdaOProjWeightPrefetchPlan:
    """Same-layer KDA o_proj plan: g_b_proj done -> recurrent attn -> o_proj.

    The submit point is deliberately *after* the layer's own ``in_proj`` weight
    stream (52.6MB), so the 16.8MB o_proj weight is not evicted from the 168MB
    L2 by the much larger projection that precedes it. The window is the KDA
    recurrent attention kernel plus the output norm.
    """

    def __init__(self, weight: torch.Tensor, stream: Any, max_prefetch_bytes: int):
        self.weight = weight
        self.stream = stream
        self.prefetch_bytes = min(weight.untyped_storage().nbytes(), max_prefetch_bytes)
        self.producer_ready = torch_npu.npu.Event()
        self.prefetch_done = torch_npu.npu.Event()
        self.submitted = False

    def _can_submit(self, dependency: Any) -> bool:
        if self.prefetch_bytes <= 0 or not is_forward_context_available():
            return False
        context = get_forward_context()
        if getattr(context, "is_draft_model", False) or getattr(context, "in_profile_run", False):
            return False
        return (
            isinstance(dependency, torch.Tensor)
            and dependency.device == self.weight.device
            and 0 < dependency.shape[0] <= MLAPO_MAX_SUPPORTED_TOKENS
        )

    def submit(self, dependency: torch.Tensor) -> None:
        self.submitted = False
        if not self._can_submit(dependency):
            return
        self.producer_ready.record(torch_npu.npu.current_stream())
        with torch_npu.npu.stream(self.stream):
            self.stream.wait_event(self.producer_ready)
            torch_npu.npu_prefetch(self.weight, dependency, self.prefetch_bytes)
            self.prefetch_done.record(self.stream)
            if not getattr(get_forward_context(), "capturing", False):
                dependency.record_stream(self.stream)
        self.submitted = True

    def wait(self) -> None:
        if self.submitted:
            torch_npu.npu.current_stream().wait_event(self.prefetch_done)
            self.submitted = False


def _iter_backbones(model: torch.nn.Module):
    """Yield GLM/DeepSeek decoder backbones (PP-sliced layer containers).

    vllm-ascend 0.30.0 builds GLM-5.3-Flash from ``Glm5NextModel`` while other
    DeepSeek-family models use the upstream ``DeepseekV2Model``; both expose
    ``start_layer`` / ``end_layer`` / ``layers``.
    """
    for module in model.modules():
        if (
            hasattr(module, "start_layer")
            and hasattr(module, "end_layer")
            and hasattr(module, "layers")
            and isinstance(getattr(module, "layers", None), (torch.nn.ModuleList, torch.nn.ModuleDict))
        ):
            yield module


def bind_direct_weight_prefetch(
    model: torch.nn.Module, vllm_config: "VllmConfig", config: "WeightPrefetchConfig"
) -> list[DirectWeightPrefetchPlan]:
    """Bind final weight storage after loading, before warmup/graph capture.

    Only decode workers of GLM MoE DSA models with PP-sliced layers, TP > 1,
    no DBO/LoRA get Direct plans.
    The consumer must be an MLAPO SFA layer; sparse-KV-offload layers fall back
    to native preprocessing in this tree and receive no plan.
    """
    if not config.enabled:
        return []

    # Lazy imports: binding happens only after all weight postprocessing and
    # Ascend model/attention construction have completed.
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.quantization.quant_type import QuantType

    parallel = vllm_config.parallel_config
    transfer = vllm_config.kv_transfer_config
    # GLM-5.3-Flash reports "glm5_next_text"; other GLM MoE DSA variants keep
    # the upstream "glm_moe_dsa" text model type.
    if not (
        vllm_config.model_config.hf_text_config.model_type in ("glm_moe_dsa", "glm5_next_text", "glm5_next")
        and transfer is not None
        and transfer.is_kv_consumer
        and not transfer.is_kv_producer
        and parallel.tensor_parallel_size > 1
        and not parallel.enable_dbo
        and vllm_config.lora_config is None
    ):
        logger.warning("Direct weight prefetch skipped: unsupported model or execution configuration.")
        return []
    if not callable(getattr(torch_npu, "npu_prefetch", None)):
        raise RuntimeError("weight_prefetch_config requires torch_npu.npu_prefetch")

    # GLM-5.3-Flash checkpoint sets mla_use_nope=True, so every sparse layer
    # resolves to PreprocessType.NATIVE (see AscendSFAImpl._fused_preprocess_type).
    # The MLAPO-only buffer (wd_qkv) does not exist there; the same plan is
    # therefore bound to the NATIVE consumer's bf16 fused_qkv_a_proj.

    def valid_storage(tensor, device) -> bool:
        return (
            isinstance(tensor, torch.Tensor)
            and tensor.device == device
            and tensor.numel() > 0
            and tensor.storage_offset() == 0
        )

    plans = []
    streams: dict[torch.device, Any] = {}
    for backbone in _iter_backbones(model):
        if not (config.wd_qkv_max_prefetch_bytes or config.kda_in_proj_max_prefetch_bytes):
            continue
        for index in range(backbone.start_layer, backbone.end_layer - 1):
            source = getattr(getattr(backbone.layers[index], "mlp", None), "experts", None)
            if not (
                isinstance(source, AscendMoERunner)
                and source.ascend_shared_experts is not None
                and source.quant_type == QuantType.W8A8
            ):
                continue
            next_attention = getattr(backbone.layers[index + 1], "self_attn", None)
            kda = next_attention if isinstance(next_attention, Glm5NextLinearAttention) else None
            if kda is not None:
                # KDA consumer: the fused qkvbfg projection is the first op of
                # the layer, right after its hc_post_pre and the SP all-gather.
                if config.kda_in_proj_max_prefetch_bytes <= 0:
                    continue
                kda_weight = getattr(getattr(kda, "in_proj_qkvbfg_a", None), "weight", None)
                if not valid_storage(kda_weight, getattr(kda_weight, "device", None)):
                    continue
                kda_device = kda_weight.device
                if kda_device not in streams:
                    streams[kda_device] = torch_npu.npu.Stream(device=kda_device)
                kda_plan = KdaDirectWeightPrefetchPlan(
                    kda_weight,
                    kda.prefix,
                    streams[kda_device],
                    config.kda_in_proj_max_prefetch_bytes,
                )
                # Producer side: Glm5NextDecoderLayer submits right before its
                # hc_post_pre (see models/glm5next/model.py), so the prefetch
                # overlaps HcPost/HcPre/RmsNorm and the SP all-gather.
                kda._kda_in_proj_prefetch = kda_plan
                # Consumer side: Glm5NextLinearAttention.forward awaits it.
                plans.append(kda_plan)
                continue
            if not config.wd_qkv_max_prefetch_bytes:
                # KDA-only runs must not build empty SFA plans.
                continue
            wrapper = getattr(next_attention, "mla_attn", None)
            attention = getattr(wrapper, "mla_attn", None)
            if attention is None:
                continue
            target = getattr(attention, "impl", None)
            if not isinstance(target, AscendSFAImpl):
                logger.warning(
                    "Direct weight prefetch skipped for %s: impl=%s.",
                    attention.layer_name,
                    type(target).__name__,
                )
                continue
            if target.preprocess_type is PreprocessType.MLAPO:
                # MLAPO: single fused QKV weight, consumed by the custom op.
                weight = getattr(target, "wd_qkv", None)
                consumer = target
            else:
                # Native: bf16 fused_qkv_a_proj in AscendSFAImpl.forward holds
                # the consumer wait (baseline profile: MatMulV2 4x4096 @ 2048x4096).
                weight = getattr(getattr(target, "fused_qkv_a_proj", None), "weight", None)
                consumer = target
            if not valid_storage(weight, weight.device if isinstance(weight, torch.Tensor) else None):
                continue
            device = weight.device
            if device not in streams:
                streams[device] = torch_npu.npu.Stream(device=device)
            plan = DirectWeightPrefetchPlan(
                weight,
                attention.layer_name,
                streams[device],
                config.wd_qkv_max_prefetch_bytes,
            )
            # Producer side: submitted at the decoder-layer entry in
            # models/glm5next/model.py, immediately before hc_post_pre, so the
            # prefetch overlaps HcPost/HcPre/RmsNorm/SP all-gather instead of
            # the previous layer's routed-expert gmm1/gmm2 weight stream.
            consumer._direct_weight_prefetch_in = plan
            # Also expose the plan on the attention wrapper: the decoder-layer
            # entry in models/glm5next/model.py holds the submit point
            # (before hc_post_pre) and only sees ``self.self_attn``.
            next_attention._direct_weight_prefetch_in = plan
            plans.append(plan)
    logger.info(
        "Direct weight prefetch bound %d plans (wd_qkv limit=%d bytes, "
        "kda_in_proj limit=%d bytes; 0=disabled).",
        len(plans),
        config.wd_qkv_max_prefetch_bytes,
        config.kda_in_proj_max_prefetch_bytes,
    )
    if config.o_proj_max_prefetch_bytes > 0:
        plans.extend(_bind_o_proj_weight_prefetch(model, config.o_proj_max_prefetch_bytes))
    if config.kda_o_proj_max_prefetch_bytes > 0:
        plans.extend(_bind_kda_o_proj_weight_prefetch(model, config.kda_o_proj_max_prefetch_bytes))
    return plans


def _bind_kda_o_proj_weight_prefetch(
    model: torch.nn.Module, max_prefetch_bytes: int
) -> list[KdaOProjWeightPrefetchPlan]:
    """Bind the lowest-pollution fully L2-resident KDA weight (bf16 o_proj, 16MiB).

    The 34 KDA layers read a ~50MiB fused projection and a 16MiB o_proj every
    step. The on-chip L2 is 168MiB (Ascend910_9362 ``L2_cache_size``), so both
    fit by capacity; the o_proj wins because its prefetch window contains no
    other weight stream, so it is not evicted before use. It therefore gets a
    same-layer plan anchored on the recurrent-attention window instead of the
    cross-layer MoE window.
    """
    from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention
    from vllm_ascend.utils import oproj_tp_enable

    plans: list[KdaOProjWeightPrefetchPlan] = []
    if max_prefetch_bytes <= 0:
        return plans
    if oproj_tp_enable():
        logger.warning("KDA o_proj weight prefetch skipped: OProj TP path bypasses the plain linear call.")
        return plans
    streams: dict[torch.device, Any] = {}
    for backbone in _iter_backbones(model):
        for index in range(backbone.start_layer, backbone.end_layer):
            kda = getattr(backbone.layers[index], "self_attn", None)
            if not isinstance(kda, Glm5NextLinearAttention):
                continue
            projection = getattr(kda, "o_proj", None)
            weight = getattr(projection, "weight", None)
            if not (
                isinstance(weight, torch.Tensor)
                and weight.device.type == "npu"
                and weight.dtype == torch.bfloat16
                and weight.numel() > 0
                and weight.storage_offset() == 0
            ):
                logger.warning("KDA o_proj weight prefetch skipped for layer %d: unsupported weight.", index)
                continue
            if weight.device not in streams:
                streams[weight.device] = torch_npu.npu.Stream(device=weight.device)
            plan = KdaOProjWeightPrefetchPlan(weight, streams[weight.device], max_prefetch_bytes)
            # forward() submits after g_b_proj; _finalize_o_proj awaits it.
            kda._kda_o_proj_prefetch = plan
            plans.append(plan)
    logger.info("KDA o_proj weight prefetch bound %d same-layer plans (limit=%d bytes).", len(plans), max_prefetch_bytes)
    return plans


def _bind_o_proj_weight_prefetch(model: torch.nn.Module, max_prefetch_bytes: int) -> list[OProjWeightPrefetchPlan]:
    # o_proj prefetch does not depend on the preprocessing flavour: the static
    # linear hook runs for both MLAPO and NATIVE (GLM-5.3-Flash is NATIVE).
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
    from vllm_ascend.utils import oproj_tp_enable

    plans = []
    streams: dict[torch.device, Any] = {}
    # o_proj TP folds V-up through all-to-all/reduce-scatter and bypasses the
    # plain static-linear hook; do not bind a plan without its consumer.
    if oproj_tp_enable():
        logger.warning("o_proj weight prefetch skipped: o_proj TP path does not use the static linear hook.")
        return plans
    for backbone in _iter_backbones(model):
        # This is a same-layer plan, including dense/first/last local layers.
        for index in range(backbone.start_layer, backbone.end_layer):
            wrapper = getattr(getattr(backbone.layers[index], "self_attn", None), "mla_attn", None)
            attention = getattr(wrapper, "mla_attn", None)
            if attention is None:
                continue
            target = getattr(attention, "impl", None)
            if not (
                isinstance(target, AscendSFAImpl)
                and not getattr(target, "enable_dsa_cp_with_o_proj_tp", False)
                and getattr(target, "dcp_group", None) is None
            ):
                continue
            projection = getattr(target, "o_proj", None)
            if projection is None:
                continue
            weight = getattr(projection, "weight", None)
            # The matching wait lives in _finalize_o_proj, so binding must not
            # depend on the quantization scheme: static, PD-mixed and dynamic
            # W8A8 all reach the same o_proj call. Only reject unusable weights.
            if (
                weight is None
                or weight.device.type != "npu"
                or weight.dtype not in (torch.int8, torch.bfloat16)
                or weight.numel() == 0
            ):
                logger.warning(
                    "o_proj weight prefetch skipped for %s: unsupported weight "
                    "(dtype=%s, offset=%s).",
                    attention.layer_name,
                    getattr(weight, "dtype", None),
                    weight.storage_offset() if weight is not None else None,
                )
                continue
            if weight.device not in streams:
                streams[weight.device] = torch_npu.npu.Stream(device=weight.device)
            plan = OProjWeightPrefetchPlan(weight, attention.layer_name, streams[weight.device], max_prefetch_bytes)
            target._o_proj_weight_prefetch = projection._o_proj_weight_prefetch = plan
            plans.append(plan)
    logger.info("o_proj weight prefetch bound %d same-layer plans (limit=%d bytes).", len(plans), max_prefetch_bytes)
    return plans
