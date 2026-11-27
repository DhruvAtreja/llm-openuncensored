import asyncio
import base64
import json
import os
import time

import llm
import pytest
from click.testing import CliRunner
from llm.cli import cli

import llm_openuncensored
from conftest import chat_json, chat_stream

# A 1x1 transparent PNG
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def openuncensored_ids():
    return sorted(
        model.model_id
        for model in llm.get_models()
        if model.model_id.startswith("openuncensored/")
    )


def test_registers_available_text_models(fake_api):
    assert openuncensored_ids() == [
        "openuncensored/glm-5.3-flash-uncensored",
        "openuncensored/inkling-2-mini-uncensored",
    ]


def test_model_settings():
    model = llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    assert isinstance(model, llm_openuncensored.OpenUncensoredChat)
    assert model.model_name == "glm-5.3-flash-uncensored"
    assert model.api_base == "https://api.openuncensored.com/v1"
    assert model.needs_key == "openuncensored"
    assert model.key_env_var == "OPENUNCENSORED_KEY"
    assert model.can_stream
    assert model.supports_tools
    assert not model.attachment_types
    assert str(model) == "OpenUncensored: openuncensored/glm-5.3-flash-uncensored"
    async_model = llm.get_async_model("openuncensored/glm-5.3-flash-uncensored")
    assert isinstance(async_model, llm_openuncensored.OpenUncensoredAsyncChat)


def test_vision_models_accept_images_only():
    model = llm.get_model("openuncensored/inkling-2-mini-uncensored")
    assert model.attachment_types == {
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
    }


def test_model_list_is_cached(fake_api, user_path):
    openuncensored_ids()
    openuncensored_ids()
    llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    assert len(fake_api.model_requests()) == 1
    cached = json.loads((user_path / "openuncensored_models.json").read_text())
    assert cached["data"][0]["id"] == "glm-5.3-flash-uncensored"


def test_stale_cache_is_refetched(fake_api, user_path):
    openuncensored_ids()
    cache = user_path / "openuncensored_models.json"
    old = time.time() - 2 * 3600
    os.utime(cache, (old, old))
    fake_api.models["data"].append(
        {"id": "new-model", "modality": "text", "tags": [], "available": True}
    )
    assert "openuncensored/new-model" in openuncensored_ids()
    assert len(fake_api.model_requests()) == 2


def test_stale_cache_used_when_api_is_down(fake_api, user_path):
    openuncensored_ids()
    cache = user_path / "openuncensored_models.json"
    old = time.time() - 2 * 3600
    os.utime(cache, (old, old))
    fake_api.models_status = 503
    assert len(openuncensored_ids()) == 2
    # After one failure in a process it does not retry on every lookup
    openuncensored_ids()
    assert len(fake_api.model_requests()) == 2


def test_no_cache_and_api_down_does_not_break_llm(fake_api, capsys):
    fake_api.models_status = 503
    assert openuncensored_ids() == []
    assert "Could not fetch" in capsys.readouterr().err
    result = CliRunner().invoke(cli, ["models"])
    assert result.exit_code == 0
    assert len(fake_api.model_requests()) == 1


def test_cli_models():
    result = CliRunner().invoke(cli, ["openuncensored", "models"])
    assert result.exit_code == 0, result.output
    assert result.output == (
        "- id: openuncensored/glm-5.3-flash-uncensored\n"
        "  context_length: 1,048,576\n"
        "  pricing: input $0.12/M, output $0.50/M\n"
        "\n"
        "- id: openuncensored/inkling-2-mini-uncensored\n"
        "  base_model: thinkingmachines/Inkling-2-Mini\n"
        "  context_length: 262,144\n"
        "  tags: vision\n"
        "  pricing: input $0.15/M, output $0.60/M\n"
    )


def test_cli_models_vision_and_json():
    result = CliRunner().invoke(cli, ["openuncensored", "models", "--vision", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [model["id"] for model in data] == ["inkling-2-mini-uncensored"]
    assert "providers" not in data[0]


def test_cli_refresh(fake_api):
    runner = CliRunner()
    runner.invoke(cli, ["openuncensored", "models"])
    fake_api.models["data"].append(
        {"id": "new-model", "modality": "text", "tags": [], "available": True}
    )
    result = runner.invoke(cli, ["openuncensored", "refresh"])
    assert result.exit_code == 0
    assert "Added models: openuncensored/new-model" in result.output
    fake_api.models_status = 503
    result = runner.invoke(cli, ["openuncensored", "refresh"])
    assert result.exit_code == 1
    assert "Could not fetch" in result.output


def test_format_price():
    fmt = llm_openuncensored.format_price
    assert fmt("0.00000012") == "$0.12/M"
    assert fmt("0.000000198") == "$0.198/M"
    assert fmt("0.000001") == "$1.00/M"
    assert fmt("0.0000014999") == "$1.4999/M"
    assert fmt("0") is None
    assert fmt("not a number") is None


def test_needs_key(fake_api):
    model = llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    with pytest.raises(llm.NeedsKeyException) as ex:
        model.prompt("hi").text()
    assert "llm keys set openuncensored" in str(ex.value)
    assert "OPENUNCENSORED_KEY" in str(ex.value)
    assert fake_api.chat_requests() == []


def test_prompt(fake_api):
    fake_api.queue_chat(chat_json(content="Hello there friend"))
    model = llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    response = model.prompt("Say hi", stream=False, key="ou-test", temperature=0.5)
    assert response.text() == "Hello there friend"
    (request,) = fake_api.chat_requests()
    assert str(request.url) == "https://api.openuncensored.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer ou-test"
    assert request.headers["x-title"] == "llm-openuncensored"
    body = json.loads(request.content)
    assert body["model"] == "glm-5.3-flash-uncensored"
    assert body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert body["temperature"] == 0.5
    assert body["stream"] is False
    assert response.usage().input == 5


def test_streaming_with_env_key(fake_api, monkeypatch):
    monkeypatch.setenv("OPENUNCENSORED_KEY", "ou-from-env")
    fake_api.queue_chat(chat_stream(["Hel", "lo"]))
    model = llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    chunks = list(model.prompt("Say hi"))
    assert "".join(chunks) == "Hello"
    (request,) = fake_api.chat_requests()
    assert request.headers["authorization"] == "Bearer ou-from-env"
    body = json.loads(request.content)
    assert body["stream"] is True


def test_cli_prompt_with_stored_key(fake_api, user_path):
    (user_path / "keys.json").write_text(json.dumps({"openuncensored": "ou-stored"}))
    fake_api.queue_chat(chat_stream(["Hi ", "from ", "OU"]))
    result = CliRunner().invoke(
        cli, ["-m", "openuncensored/glm-5.3-flash-uncensored", "Say hi in 3 words"]
    )
    assert result.exit_code == 0, result.output
    assert result.output == "Hi from OU\n"
    (request,) = fake_api.chat_requests()
    assert request.headers["authorization"] == "Bearer ou-stored"


def test_image_attachment(fake_api):
    fake_api.queue_chat(chat_json(content="A tiny image"))
    model = llm.get_model("openuncensored/inkling-2-mini-uncensored")
    response = model.prompt(
        "Describe this",
        attachments=[llm.Attachment(content=TINY_PNG)],
        stream=False,
        key="ou-test",
    )
    assert response.text() == "A tiny image"
    body = json.loads(fake_api.chat_requests()[0].content)
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Describe this"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_text_model_rejects_images():
    model = llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    with pytest.raises(ValueError):
        model.prompt("Describe", attachments=[llm.Attachment(content=TINY_PNG)])


def multiply(x: int, y: int) -> int:
    "Multiply two numbers"
    return x * y


def test_tool_calls(fake_api):
    fake_api.queue_chat(
        chat_json(
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "multiply", "arguments": '{"x": 6, "y": 7}'},
                }
            ]
        )
    )
    fake_api.queue_chat(chat_json(content="6 times 7 is 42"))
    model = llm.get_model("openuncensored/glm-5.3-flash-uncensored")
    chain = model.chain(
        "What is 6 times 7?", tools=[multiply], stream=False, key="ou-test"
    )
    assert chain.text() == "6 times 7 is 42"
    first, second = (json.loads(r.content) for r in fake_api.chat_requests())
    assert first["tools"][0]["function"]["name"] == "multiply"
    assert first["tools"][0]["function"]["parameters"]["properties"] == {
        "x": {"type": "integer"},
        "y": {"type": "integer"},
    }
    tool_message = second["messages"][-1]
    assert tool_message == {"role": "tool", "tool_call_id": "call_1", "content": "42"}


def test_async_prompt(fake_api):
    fake_api.queue_chat(chat_stream(["Async ", "hello"]))
    model = llm.get_async_model("openuncensored/glm-5.3-flash-uncensored")

    async def run():
        chunks = []
        async for chunk in model.prompt("Say hi", key="ou-test"):
            chunks.append(chunk)
        return "".join(chunks)

    assert asyncio.run(run()) == "Async hello"
    assert fake_api.chat_requests()[0].headers["authorization"] == "Bearer ou-test"
