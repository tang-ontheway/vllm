# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError


@pytest.mark.parametrize("field_name", ["max_tokens", "min_tokens", "n", "seed"])
@pytest.mark.parametrize("bool_value", [False, True])
def test_completion_request_rejects_bool_for_int_fields(field_name, bool_value):
    with pytest.raises(VLLMValidationError) as exc_info:
        CompletionRequest.model_validate(
            {
                "model": "test-model",
                "prompt": "hello",
                field_name: bool_value,
            }
        )
    assert exc_info.value.parameter == field_name
    assert exc_info.value.value is bool_value


@pytest.mark.parametrize(
    "field_name",
    ["max_tokens", "max_completion_tokens", "min_tokens", "n", "seed"],
)
@pytest.mark.parametrize("bool_value", [False, True])
def test_chat_completion_request_rejects_bool_for_int_fields(field_name, bool_value):
    with pytest.raises(VLLMValidationError) as exc_info:
        ChatCompletionRequest.model_validate(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                field_name: bool_value,
            }
        )
    assert exc_info.value.parameter == field_name
    assert exc_info.value.value is bool_value
