"""LLM plugin for OpenUncensored, one OpenAI compatible API for uncensored models.

Every chat model listed at https://api.openuncensored.com/v1/models is
registered as ``openuncensored/<model-id>``. Requests go through LLM's own
OpenAI compatible Chat Completions classes, so streaming, tool calling and
image attachments behave the same as they do for OpenAI models.
"""

import json
import os
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import click
import httpx
import llm
from llm.default_plugins.openai_models import AsyncChat, Chat

API_BASE = "https://api.openuncensored.com/v1"
MODELS_URL = API_BASE + "/models"
KEY_ALIAS = "openuncensored"
KEY_ENV_VAR = "OPENUNCENSORED_KEY"
MODEL_PREFIX = "openuncensored/"
CACHE_FILENAME = "openuncensored_models.json"
CACHE_TIMEOUT = 3600  # seconds
FETCH_TIMEOUT = 10.0  # seconds
# Images only: models tagged "vision" take image_url parts. PDFs are left out
# because the upstream hosts do not accept OpenAI's "file" content parts.
IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
# X-Title is how the OpenUncensored router (like OpenRouter) labels the app
# that sent a request.
HEADERS = {
    "HTTP-Referer": "https://llm.datasette.io/",
    "X-Title": "llm-openuncensored",
}

# llm calls register_models() several times per process. If the model list
# cannot be fetched and there is no cache, try once per process, not on every
# call, so an offline machine does not wait on repeated timeouts.
_fetch_failed = False


class ModelListError(Exception):
    pass


def cache_path():
    return llm.user_dir() / CACHE_FILENAME


def _read_cache(path):
    try:
        with open(path) as fp:
            data = json.load(fp)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data
    return None


def _write_cache(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".openuncensored-")
    try:
        with os.fdopen(fd, "w") as fp:
            json.dump(data, fp)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def fetch_models_json():
    """Download the model list. The endpoint is public and needs no key."""
    try:
        response = httpx.get(
            MODELS_URL,
            timeout=FETCH_TIMEOUT,
            follow_redirects=True,
            headers=HEADERS,
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as ex:
        raise ModelListError(f"Could not fetch {MODELS_URL}: {ex}") from ex
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ModelListError(f"Unexpected response from {MODELS_URL}")
    return data


def get_models(skip_cache=False):
    """Return the raw model dicts, cached in the LLM user directory for an hour.

    A stale cache is used when the API cannot be reached. With no cache at all
    this returns an empty list (with a warning), unless ``skip_cache`` is set,
    in which case the error is raised.
    """
    global _fetch_failed
    path = cache_path()
    cached = _read_cache(path)
    if not skip_cache and cached is not None:
        try:
            fresh = time.time() - path.stat().st_mtime < CACHE_TIMEOUT
        except OSError:
            fresh = False
        if fresh or _fetch_failed:
            return cached["data"]
    if _fetch_failed and not skip_cache:
        return []
    try:
        data = fetch_models_json()
    except ModelListError as ex:
        if skip_cache:
            raise
        _fetch_failed = True
        if cached is not None:
            return cached["data"]
        print(f"llm-openuncensored: {ex}", file=sys.stderr)
        return []
    _fetch_failed = False
    _write_cache(path, data)
    return data["data"]


def is_chat_model(model):
    """Text chat models that are currently available."""
    if not isinstance(model, dict) or not model.get("id"):
        return False
    if model.get("available") is False:
        return False
    return model.get("modality", "text") == "text"


def chat_models(skip_cache=False):
    return [model for model in get_models(skip_cache=skip_cache) if is_chat_model(model)]


def supports_vision(model):
    return "vision" in (model.get("tags") or [])


class _OpenUncensoredMixin:
    needs_key = KEY_ALIAS
    key_env_var = KEY_ENV_VAR

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.vision:
            self.attachment_types = set(IMAGE_TYPES)

    def __str__(self):
        return f"OpenUncensored: {self.model_id}"


class OpenUncensoredChat(_OpenUncensoredMixin, Chat):
    pass


class OpenUncensoredAsyncChat(_OpenUncensoredMixin, AsyncChat):
    pass


def model_kwargs(model):
    return dict(
        model_id=MODEL_PREFIX + model["id"],
        model_name=model["id"],
        api_base=API_BASE,
        headers=dict(HEADERS),
        can_stream=True,
        vision=supports_vision(model),
        # The router sends tools natively where the upstream supports them
        # and emulates tool calling for the models that do not.
        supports_tools=True,
    )


@llm.hookimpl
def register_models(register):
    for model in chat_models():
        kwargs = model_kwargs(model)
        register(OpenUncensoredChat(**kwargs), OpenUncensoredAsyncChat(**kwargs))


def format_price(value):
    """Per token price string to dollars per million tokens, e.g. $0.12/M."""
    try:
        per_million = (Decimal(str(value)) * 1_000_000).normalize()
    except (InvalidOperation, TypeError, ValueError):
        return None
    if per_million <= 0:
        return None
    if per_million.as_tuple().exponent > -2:
        per_million = per_million.quantize(Decimal("0.01"))
    return f"${per_million:f}/M"


PRICE_LABELS = {"prompt": "input", "completion": "output"}


def format_pricing(pricing):
    parts = []
    for key, value in (pricing or {}).items():
        price = format_price(value)
        if price:
            parts.append(f"{PRICE_LABELS.get(key, key)} {price}")
    return ", ".join(parts)


def public_fields(model):
    # Upstream routing details are an implementation detail of the router.
    return {key: value for key, value in model.items() if key != "providers"}


def format_model(model):
    lines = [f"- id: {MODEL_PREFIX}{model['id']}"]
    if model.get("name") and model["name"] != model["id"]:
        lines.append(f"  name: {model['name']}")
    base_model = model.get("base_model")
    if base_model and base_model != "unknown":
        lines.append(f"  base_model: {base_model}")
    context_length = model.get("context_length")
    if isinstance(context_length, int):
        lines.append(f"  context_length: {context_length:,}")
    tags = model.get("tags") or []
    if tags:
        lines.append(f"  tags: {', '.join(tags)}")
    pricing = format_pricing(model.get("pricing"))
    if pricing:
        lines.append(f"  pricing: {pricing}")
    return "\n".join(lines)


@llm.hookimpl
def register_commands(cli):
    @cli.group()
    def openuncensored():
        "Commands relating to the llm-openuncensored plugin"

    @openuncensored.command()
    @click.option("--vision", is_flag=True, help="Only models that accept images")
    @click.option("json_", "--json", is_flag=True, help="Output as JSON")
    def models(vision, json_):
        "List the OpenUncensored chat models"
        found = chat_models()
        if vision:
            found = [model for model in found if supports_vision(model)]
        if json_:
            click.echo(json.dumps([public_fields(model) for model in found], indent=2))
            return
        if not found:
            click.echo("No models found", err=True)
            return
        click.echo("\n\n".join(format_model(model) for model in found))

    @openuncensored.command()
    def refresh():
        "Refresh the cached list of OpenUncensored models"
        before = {model["id"] for model in chat_models()}
        try:
            after = {model["id"] for model in chat_models(skip_cache=True)}
        except ModelListError as ex:
            raise click.ClickException(str(ex))
        added = sorted(after - before)
        removed = sorted(before - after)
        if added:
            click.echo(
                "Added models: " + ", ".join(MODEL_PREFIX + m for m in added), err=True
            )
        if removed:
            click.echo(
                "Removed models: " + ", ".join(MODEL_PREFIX + m for m in removed),
                err=True,
            )
        if not added and not removed:
            click.echo(f"No changes, {len(after)} models", err=True)
