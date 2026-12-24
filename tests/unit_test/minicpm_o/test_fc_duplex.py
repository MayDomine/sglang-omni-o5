# SPDX-License-Identifier: Apache-2.0
"""FC duplex sampler and adapter edge-case tests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.models.minicpm_o.duplex_sampler import (
    build_fc_forbidden_token_index,
    fc_sample_step,
)
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.session_adapters import ThinkerAdapter
from sglang_omni.models.minicpm_o.special_tokens import (
    FC_SPECIAL_TOKENS,
    REQUIRED_SPECIAL_TOKENS,
    SLOT_SPECIAL_TOKENS,
    MiniCPMOSpecialTokenIds,
    resolve_special_token_ids,
)
from sglang_omni.models.minicpm_o.thinker_state import MiniCPMOThinkerSessionState
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk

BAD_TOKEN_IDS = (7, 8)
PLAIN_TOKEN_ID = 42
OTHER_TOKEN_ID = 55
VOCAB_SIZE = 256
TOKEN_ID_START = 60
SESSION = SessionIdentity("fc")


def fc_tokenizer() -> Mock:
    tokenizer = Mock(unk_token_id=0, bad_token_ids=list(BAD_TOKEN_IDS))
    tokens = (
        *REQUIRED_SPECIAL_TOKENS,
        *SLOT_SPECIAL_TOKENS,
        *FC_SPECIAL_TOKENS,
    )
    ids = dict(
        zip(tokens, range(TOKEN_ID_START, TOKEN_ID_START + len(tokens)), strict=True)
    )
    tokenizer.convert_tokens_to_ids.side_effect = lambda token: ids.get(
        token, tokenizer.unk_token_id
    )
    tokenizer.decode.return_value = ""
    return tokenizer


SPECIAL_TOKENS: MiniCPMOSpecialTokenIds = resolve_special_token_ids(
    fc_tokenizer(), bad_token_ids=BAD_TOKEN_IDS
)


def fc_state(**sampling_overrides: object) -> MiniCPMOThinkerSessionState:
    sampling = {
        "duplex_protocol": "fc",
        "greedy": True,
        "repetition_penalty": 1.0,
        **sampling_overrides,
    }
    return MiniCPMOThinkerSessionState(
        sampling=MiniCPMODuplexSampling(**sampling),
        speech_detector=Mock(spec=StatelessVAD),
    )


def logits_for(**values: float) -> torch.Tensor:
    logits = torch.full((VOCAB_SIZE,), -torch.inf)
    for token_id, value in values.items():
        logits[int(token_id)] = value
    return logits


def test_fc_forbidden_mask_blocks_bad_and_slot_tokens_but_keeps_tts_pad_and_chunk_eos() -> (
    None
):
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    ).tolist()

    assert BAD_TOKEN_IDS[0] in forbidden
    assert SPECIAL_TOKENS.ai_spoken_slot_end in forbidden
    assert SPECIAL_TOKENS.ai_spoken_slot_start in forbidden
    assert SPECIAL_TOKENS.tts_pad not in forbidden
    assert SPECIAL_TOKENS.chunk_eos not in forbidden


def test_fc_sample_step_never_draws_a_forbidden_token() -> None:
    state = fc_state()
    forbidden = build_fc_forbidden_token_index(
        SPECIAL_TOKENS, VOCAB_SIZE, torch.device("cpu")
    )
    logits = logits_for(
        **{
            str(BAD_TOKEN_IDS[0]): 100.0,
            str(SPECIAL_TOKENS.ai_spoken_slot_end): 90.0,
            str(PLAIN_TOKEN_ID): 0.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS, forbidden_index=forbidden)

    assert token_id == PLAIN_TOKEN_ID
    assert state.fc_step_kind == "fc_spoken_content"


def test_fc_sample_step_applies_turn_eos_length_penalty() -> None:
    state = fc_state(length_penalty=3.0)
    logits = logits_for(
        **{
            str(SPECIAL_TOKENS.turn_eos): 2.0,
            str(PLAIN_TOKEN_ID): 1.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == PLAIN_TOKEN_ID


def test_fc_sample_step_applies_top_k_and_top_p_on_sampling() -> None:
    state = fc_state(greedy=False, temperature=1.0, top_k=1, top_p=0.1)
    logits = logits_for(
        **{
            str(PLAIN_TOKEN_ID): 5.0,
            str(OTHER_TOKEN_ID): 4.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert token_id == PLAIN_TOKEN_ID


def test_fc_sample_step_applies_repetition_penalty_on_sampling() -> None:
    state = fc_state(
        greedy=False,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        repetition_penalty=100.0,
    )
    state.generated_history = [PLAIN_TOKEN_ID]
    logits = logits_for(
        **{
            str(PLAIN_TOKEN_ID): 5.0,
            str(OTHER_TOKEN_ID): 4.0,
        }
    )

    token_id = fc_sample_step(logits, state, SPECIAL_TOKENS)

    # The repeated token's logit (5.0 / 100) falls below the other token's 4.0.
    assert token_id == OTHER_TOKEN_ID


def test_fc_non_spoken_budget_zero_closes_without_sampling_content() -> None:
    state = fc_state(non_spoken_budget_while_listening=0)
    state.fc_phase = "non_spoken"
    logits = logits_for(**{str(PLAIN_TOKEN_ID): 100.0})

    first = fc_sample_step(logits, state, SPECIAL_TOKENS)
    second = fc_sample_step(logits, state, SPECIAL_TOKENS)

    assert first == SPECIAL_TOKENS.fc.non_spoken_budget_reached
    assert second == SPECIAL_TOKENS.fc.ai_non_spoken_slot_end
    assert state.fc_non_spoken_ids == [
        SPECIAL_TOKENS.fc.non_spoken_budget_reached,
        SPECIAL_TOKENS.fc.ai_non_spoken_slot_end,
    ]
    assert state.fc_non_spoken_count == 0
    assert state.fc_phase == "done"


def adapter_and_request() -> tuple[ThinkerAdapter, OmniRequest, Mock]:
    tokenizer = fc_tokenizer()
    adapter = ThinkerAdapter(
        tokenizer,
        VOCAB_SIZE,
        window=MiniCPMODuplexWindow(sliding_window_mode="off"),
        rotary_embedding=None,
        random_seed=0,
        is_draft_enabled=False,
    )
    request = OmniRequest(
        None,
        params=MiniCPMODuplexSampling(
            duplex_protocol="fc", force_listen_count=0
        ).model_dump(),
    )
    adapter.open(SESSION, request)
    return adapter, request, tokenizer


def plan_payload(request: OmniRequest) -> StagePayload:
    return StagePayload(
        "unit",
        request,
        {
            "token_ids": [SPECIAL_TOKENS.unit, PLAIN_TOKEN_ID],
            "input_embeds": torch.zeros(0, 4),
            "embedding_spans": [],
            "silence_unit_plan": None,
        },
    )


def test_build_fc_increments_the_seeded_noise_unit_index() -> None:
    adapter, request, _ = adapter_and_request()
    payload = plan_payload(request)

    first = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    second = adapter.build(SESSION, TimedChunk("audio", 1000, 1000, 1, b""), payload)

    assert first.noise_unit_index == 0
    assert second.noise_unit_index == 1
    assert adapter.states[SESSION].built_unit_count == 2


def test_fc_result_only_changes_is_turn_ended_when_the_unit_says_so() -> None:
    adapter, request, _ = adapter_and_request()
    state = adapter.states[SESSION]
    payload = plan_payload(request)
    data = adapter.build(SESSION, TimedChunk("audio", 0, 1000, 0, b""), payload)
    data.req = SimpleNamespace(origin_input_ids=[SPECIAL_TOKENS.unit])
    data.output_ids = [SPECIAL_TOKENS.listen]
    data.generated_unit_ids = []

    state.is_turn_ended = True
    state.fc_spoken_ids = [SPECIAL_TOKENS.listen]
    state.fc_turn_eos = False
    adapter.result(SESSION, data)
    assert state.is_turn_ended is True

    state.fc_spoken_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    state.fc_is_speaking = True
    data.generated_unit_ids = [PLAIN_TOKEN_ID]
    data.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID]
    adapter.result(SESSION, data)
    assert state.is_turn_ended is False

    state.fc_spoken_ids = [
        SPECIAL_TOKENS.speak,
        PLAIN_TOKEN_ID,
        SPECIAL_TOKENS.turn_eos,
    ]
    state.fc_turn_eos = True
    data.generated_unit_ids = [PLAIN_TOKEN_ID]
    data.output_ids = [SPECIAL_TOKENS.speak, PLAIN_TOKEN_ID, SPECIAL_TOKENS.turn_eos]
    adapter.result(SESSION, data)
    assert state.is_turn_ended is True
