# SPDX-License-Identifier: Apache-2.0
"""Build the native duplex thinker on the shared generation engine."""

from typing import ClassVar

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import KVCache, MHATokenToKVPool, ReqToTokenPool
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from transformers import PreTrainedTokenizerBase

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.minicpm_o.components.sglang_thinker import (
    MiniCPMOThinkerForCausalLM,
)
from sglang_omni.models.minicpm_o.hf_config import (
    MiniCPMOConfig,
    is_qwen3_5_moe_backbone,
    register_minicpm_o_hf_config,
    text_config_dict,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_WINDOW_SETTINGS,
    DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS,
    SILENCE_HYPOTHESIS_ALGORITHM,
    THINKER_CONTEXT_LENGTH,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.native_thinker_model_runner import (
    MiniCPMOThinkerModelRunner,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor


def install_hybrid_text_config() -> None:
    """Make a hybrid checkpoint's text config an sglang config, not a plain one.

    The attention registry decides whether a model is hybrid by testing the type
    get_text_config returns against sglang's own config classes, and our config
    returns a plain PretrainedConfig to stay free of sglang imports. This override
    lives here, on the construction side, so that module keeps its property and
    the registry still recognises the model.
    """
    if getattr(MiniCPMOConfig, "_hybrid_text_config_installed", False):
        return
    else:
        pass
    from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig

    plain_get_text_config = MiniCPMOConfig.get_text_config

    def hybrid_get_text_config(self, decoder: bool = False):
        if is_qwen3_5_moe_backbone(self):
            return Qwen3_5MoeTextConfig(**text_config_dict(self))
        else:
            return plain_get_text_config(self, decoder)

    MiniCPMOConfig.get_text_config = hybrid_get_text_config
    MiniCPMOConfig._hybrid_text_config_installed = True


def check_window_kv_cache(window: MiniCPMODuplexWindow, kv_cache: KVCache) -> None:
    """Refuse a thinker window over a KV cache whose token rows a cut cannot move in place."""
    # note (0xtoward): A quantized KV recipe reads back a dequantized copy, and other layouts or pools hold no token rows to move.
    if window.sliding_window_mode != "off" and (
        type(kv_cache) is not MHATokenToKVPool
        or kv_cache.is_quantized_kv_cache
        or kv_cache.kv_cache_layout != "nhd"
    ):
        raise ValueError(
            f"window.sliding_window_mode {window.sliding_window_mode} moves retained thinker KV "
            "in place, which needs a bf16 or fp8 KV cache in the NHD layout; got "
            f"{type(kv_cache).__name__}. Serve this cache with --window.sliding_window_mode off."
        )
    else:
        pass


class MiniCPMOThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    model_name: str = "MiniCPM-o thinker"
    model_arch_override: str = "MiniCPMO"
    context_length: int = THINKER_CONTEXT_LENGTH
    supports_context_length_override: ClassVar[bool] = True
    supports_breakable_prefill_cuda_graph = True
    tokenizer: PreTrainedTokenizerBase
    adapter: ThinkerAdapter
    window: MiniCPMODuplexWindow
    random_seed: int
    is_draft_enabled: bool

    def __init__(
        self, *, window: MiniCPMODuplexWindow = DEFAULT_WINDOW_SETTINGS
    ) -> None:
        self.window = window
        self.is_draft_enabled = False

    def generation_defaults(
        self, *, dtype: str
    ) -> dict[str, str | int | float | bool | list[int]]:
        return dict(
            max_running_requests=4,
            dtype=dtype,
            enable_streaming_session=True,
            disable_overlap_schedule=True,
            chunked_prefill_size=-1,
            enable_return_hidden_states=True,
            sampling_backend="pytorch",
            trust_remote_code=False,
            # note (Chenyang): CI serves MiniCPM-o with SGLang torch compile off.
            enable_torch_compile=False,
            cuda_graph_backend_prefill=(
                CudaGraphBackend.BREAKABLE
                if current_platform.is_cuda()
                else CudaGraphBackend.DISABLED
            ),
            cuda_graph_bs_prefill=build_default_prefill_cuda_graph_bs(
                DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS
            ),
        )

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        # note (bianyutong): the thinker drafts in its own code, so its algorithm leaves before SGLang's server args.
        if overrides.get("speculative_algorithm") == SILENCE_HYPOTHESIS_ALGORITHM:
            overrides.pop("speculative_algorithm")
            self.is_draft_enabled = True
        else:
            self.is_draft_enabled = False

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        """With drafts on, refuse a chunked prefill, which would split a unit's prefill, before loading weights."""
        validate_generation_batch_policy(
            model_name=self.model_name,
            server_args=server_args,
            allowed_prefill_backends=self.allowed_prefill_cuda_graph_backends(),
        )
        chunked_prefill_size = resolved_view(server_args).chunked_prefill_size
        if self.is_draft_enabled and chunked_prefill_size > 0:
            raise ValueError(
                "MiniCPM-o draft verification needs the whole unit in one prefill; "
                "set thinker.engine.chunked_prefill_size=-1 "
                f"(got {chunked_prefill_size})"
            )
        else:
            pass

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_minicpm_o_hf_config()
        install_hybrid_text_config()
        ModelRegistry.models["MiniCPMO"] = MiniCPMOThinkerForCausalLM
        self.tokenizer = get_tokenizer(checkpoint_dir, trust_remote_code=True)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> MiniCPMOThinkerModelRunner:
        return MiniCPMOThinkerModelRunner(model_worker, output_proc)

    def make_adapters(self, model: MiniCPMOThinkerForCausalLM) -> tuple[None, None]:
        hybrid = is_qwen3_5_moe_backbone(model.root_config)
        if hybrid and self.window.sliding_window_mode != "off":
            # note (MayDomine): The hybrid thinker keeps its history in recurrent state rather than
            # in KV rows the window could shift, and its partial rotary cannot express that shift.
            raise NotImplementedError(
                "MiniCPM-o 5 duplex needs a session adapter that rebuilds recurrent state after a "
                "history cut; the sliding-window key shift the 4.5 adapter performs does not apply "
                "to the hybrid backbone. Serve with window.sliding_window_mode=off to keep every "
                "unit until the context fills."
            )
        else:
            pass
        self.adapter = ThinkerAdapter(
            self.tokenizer,
            model.config.vocab_size,
            window=self.window,
            rotary_embedding=(
                None if hybrid else model.model.layers[0].self_attn.rotary_emb
            ),
            random_seed=self.random_seed,
            is_draft_enabled=self.is_draft_enabled,
        )
        return None, None

    def extra_scheduler_kwargs(self) -> dict[str, ThinkerAdapter | int]:
        return dict(session_adapter=self.adapter, request_build_max_workers=1)

    def build_runtime(
        self,
        *,
        model_worker: ModelWorker,
        model: MiniCPMOThinkerForCausalLM,
        output_proc: SGLangOutputProcessor,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
    ) -> tuple[OmniScheduler, MiniCPMOThinkerModelRunner]:
        self.random_seed = resolved_view(server_args).random_seed
        if is_qwen3_5_moe_backbone(model.root_config):
            # note (MayDomine): A hybrid cache carries recurrent state beside attention KV, and a
            # history cut rebuilds that state instead of moving token rows, so the window's
            # in-place requirement does not describe this pool.
            pass
        else:
            check_window_kv_cache(self.window, token_to_kv_pool_allocator.get_kvcache())
        output_proc = SGLangOutputProcessor(capture_hidden=True)
        return super().build_runtime(
            model_worker=model_worker,
            model=model,
            output_proc=output_proc,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
        )
