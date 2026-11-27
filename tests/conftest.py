import json
import socket

import httpx
import pytest

import llm_openuncensored

# Newer versions of the OpenAI SDK use httpx2 instead of httpx. Patch both.
try:
    import httpx2
except ImportError:  # pragma: no cover
    httpx2 = None

HTTP_MODULES = [mod for mod in (httpx, httpx2) if mod is not None]

MODELS = {
    "object": "list",
    "data": [
        {
            "id": "glm-5.3-flash-uncensored",
            "object": "model",
            "owned_by": "z-ai",
            "base_model": "unknown",
            "modality": "text",
            "context_length": 1048576,
            "pricing": {"prompt": "0.00000012", "completion": "0.0000005"},
            "tags": [],
            "available": True,
            "providers": [{"name": "upstream-a", "status": "online"}],
        },
        {
            "id": "inkling-2-mini-uncensored",
            "object": "model",
            "owned_by": "openuncensored",
            "base_model": "thinkingmachines/Inkling-2-Mini",
            "modality": "text",
            "context_length": 262144,
            "pricing": {"prompt": "0.00000015", "completion": "0.0000006"},
            "tags": ["vision"],
            "available": True,
        },
        {
            "id": "offline-model",
            "modality": "text",
            "context_length": 8192,
            "pricing": {"prompt": "0.000001", "completion": "0.000001"},
            "tags": [],
            "available": False,
        },
        {
            "id": "some-image-model",
            "modality": "image",
            "tags": [],
            "available": True,
        },
    ],
}


class FakeAPI:
    """Stands in for api.openuncensored.com at the httpx transport layer.

    Both the model list fetch (plain httpx) and the chat calls (the OpenAI SDK,
    which also uses httpx) go through here, so no test touches the network.
    """

    def __init__(self):
        self.models = json.loads(json.dumps(MODELS))
        self.models_status = 200
        self.requests = []
        self.chat_responses = []

    def model_requests(self):
        return [r for r in self.requests if r.url.path == "/v1/models"]

    def chat_requests(self):
        return [r for r in self.requests if r.url.path == "/v1/chat/completions"]

    def queue_chat(self, response):
        self.chat_responses.append(response)

    def handle(self, request, mod):
        request.read()
        self.requests.append(request)
        if request.url.host != "api.openuncensored.com":
            raise AssertionError(f"Unexpected request to {request.url}")
        if request.url.path == "/v1/models":
            return mod.Response(
                self.models_status,
                json=self.models if self.models_status == 200 else {"error": "down"},
                request=request,
            )
        if request.url.path == "/v1/chat/completions":
            if not self.chat_responses:
                raise AssertionError("No chat response queued")
            return self.chat_responses.pop(0)(request, mod)
        raise AssertionError(f"Unexpected path {request.url.path}")


def chat_json(content=None, tool_calls=None):
    def respond(request, mod):
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        body = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": json.loads(request.content)["model"],
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        return mod.Response(200, json=body, request=request)

    return respond


def chat_stream(pieces):
    def respond(request, mod):
        model = json.loads(request.content)["model"]
        events = []
        for piece in pieces:
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            events.append("data: " + json.dumps(chunk))
        final = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model,
            "choices": [],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }
        events.append("data: " + json.dumps(final))
        events.append("data: [DONE]")
        return mod.Response(
            200,
            content=("\n\n".join(events) + "\n\n").encode(),
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    return respond


@pytest.fixture
def user_path(tmp_path):
    path = tmp_path / "llm.datasette.io"
    path.mkdir()
    return path


@pytest.fixture(autouse=True)
def env_setup(monkeypatch, user_path):
    monkeypatch.setenv("LLM_USER_PATH", str(user_path))
    monkeypatch.delenv("OPENUNCENSORED_KEY", raising=False)
    monkeypatch.setattr(llm_openuncensored, "_fetch_failed", False)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail closed: a request that slips past the fake API cannot leave the machine."""

    def blocked(*args, **kwargs):
        raise AssertionError("Tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


@pytest.fixture(autouse=True)
def fake_api(monkeypatch):
    api = FakeAPI()

    for mod in HTTP_MODULES:

        def handle_request(self, request, mod=mod):
            return api.handle(request, mod)

        async def handle_async_request(self, request, mod=mod):
            await request.aread()
            return api.handle(request, mod)

        monkeypatch.setattr(mod.HTTPTransport, "handle_request", handle_request)
        monkeypatch.setattr(
            mod.AsyncHTTPTransport, "handle_async_request", handle_async_request
        )
    return api
