"""ProsodyAI gateway WebSocket transport: connection config and socket I/O only.

Audio framing and Opus encoding/decoding live in :class:`OpusFrameCodec`
(``frames.py``); this module owns only connection URL/auth resolution and raw
WebSocket transport.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Annotated
from urllib.parse import urlencode

import numpy as np
from opentelemetry.propagate import inject as inject_trace_context
from pydantic import BaseModel, ConfigDict, StringConstraints
from websockets.asyncio.client import ClientConnection, connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from .frames import (
    FRAME_MS,
    FRAME_SAMPLES,
    SAMPLE_RATE,
    AudioFrameCodec,
    GatewayAudio,
    GatewayControlFrame,
    OpusFrameCodec,
)
from .slot import MultilingualMode, PronunciationEntry, TurnTakingProfile
from .wire import KIND_CONTROL

REALTIME_PATH = "/v1/realtime"
API_KEY_HEADER = "x-api-key"
CALL_BINDING_HEADER = "x-prosody-call-binding"
DEFAULT_ORIGIN = "https://api.prosodyai.app"

RECONNECTABLE_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionClosed,
    InvalidHandshake,
    OSError,
)

__all__ = [
    "API_KEY_HEADER",
    "CALL_BINDING_HEADER",
    "DEFAULT_ORIGIN",
    "FRAME_MS",
    "FRAME_SAMPLES",
    "REALTIME_PATH",
    "RECONNECTABLE_ERRORS",
    "SAMPLE_RATE",
    "GatewayConnection",
    "GatewayEnvError",
    "GatewaySession",
    "SessionOptions",
    "gateway_http_origin",
    "gateway_ws_url",
]

_NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class GatewayEnvError(RuntimeError):
    """The gateway connection settings are missing or contradictory."""


class SessionOptions(BaseModel):
    """Validated on-demand speech, listening, bundle, and reasoning selection.

    Forwarded on the ``/v1/realtime`` query string when not overridden by a
    gateway-signed ``call_binding`` JWT.
    """

    model_config = ConfigDict(frozen=True)

    voice: _NonEmptyStr | None = None
    capabilities: tuple[_NonEmptyStr, ...] = ()
    reasoning_model: _NonEmptyStr | None = None
    semantic_authority_base: _NonEmptyStr | None = None
    semantic_context_id: _NonEmptyStr | None = None
    # Compiled directive bundle + directed SemPlex control
    bundle: _NonEmptyStr | None = None
    bundle_fetch: _NonEmptyStr | None = None
    directed: bool | None = None
    # Full SemPlex / Phonic slot tuning options
    role_prompt: _NonEmptyStr | None = None
    voice_prompt: _NonEmptyStr | None = None
    voice_fetch: _NonEmptyStr | None = None
    turn_taking: TurnTakingProfile | None = None
    min_words_to_interrupt: int | None = None
    speech_presence_threshold: float | None = None
    audio_speed: float | None = None
    default_language: _NonEmptyStr | None = None
    additional_languages: tuple[_NonEmptyStr, ...] = ()
    multilingual_mode: MultilingualMode | None = None
    push_to_talk: bool | None = None
    boosted_keywords: tuple[_NonEmptyStr, ...] = ()
    pronunciation_dictionary: tuple[PronunciationEntry, ...] = ()
    detect_voicemail_tone: bool | None = None
    enable_backchannel: bool | None = None
    backchannel_aggressiveness: float | None = None
    external_id: _NonEmptyStr | None = None

    def query_params(self) -> dict[str, str]:
        params: dict[str, str] = {}
        if self.voice is not None:
            params["voice"] = self.voice
        if self.capabilities:
            params["capabilities"] = ",".join(self.capabilities)
        if self.reasoning_model is not None:
            params["reasoning_model"] = self.reasoning_model
        if self.semantic_authority_base is not None:
            params["semantic_authority_base"] = self.semantic_authority_base
        if self.semantic_context_id is not None:
            params["semantic_context_id"] = self.semantic_context_id
        if self.bundle is not None:
            params["bundle"] = self.bundle
        if self.bundle_fetch is not None:
            params["bundle_fetch"] = self.bundle_fetch
        if self.directed is not None:
            params["directed"] = "true" if self.directed else "false"
        if self.role_prompt is not None:
            params["role_prompt"] = self.role_prompt
        if self.voice_prompt is not None:
            params["voice_prompt"] = self.voice_prompt
        if self.voice_fetch is not None:
            params["voice_fetch"] = self.voice_fetch
        if self.turn_taking is not None:
            params["turn_taking"] = self.turn_taking.value
        if self.min_words_to_interrupt is not None:
            params["min_words_to_interrupt"] = str(self.min_words_to_interrupt)
        if self.speech_presence_threshold is not None:
            params["speech_presence_threshold"] = str(self.speech_presence_threshold)
        if self.audio_speed is not None:
            params["audio_speed"] = str(self.audio_speed)
        if self.default_language is not None:
            params["default_language"] = self.default_language
        if self.additional_languages:
            params["additional_languages"] = ",".join(self.additional_languages)
        if self.multilingual_mode is not None:
            params["multilingual_mode"] = self.multilingual_mode.value
        if self.push_to_talk is not None:
            params["push_to_talk"] = "true" if self.push_to_talk else "false"
        if self.boosted_keywords:
            params["boosted_keywords"] = ",".join(self.boosted_keywords)
        if self.pronunciation_dictionary:
            params["pronunciation_dictionary"] = json.dumps(
                [entry.model_dump() for entry in self.pronunciation_dictionary]
            )
        if self.detect_voicemail_tone is not None:
            params["detect_voicemail_tone"] = "true" if self.detect_voicemail_tone else "false"
        if self.enable_backchannel is not None:
            params["enable_backchannel"] = "true" if self.enable_backchannel else "false"
        if self.backchannel_aggressiveness is not None:
            params["backchannel_aggressiveness"] = str(self.backchannel_aggressiveness)
        if self.external_id is not None:
            params["external_id"] = self.external_id
        return params


def gateway_http_origin(base_url: str = DEFAULT_ORIGIN) -> str:
    """Resolve an HTTP(S) origin from a gateway base or WebSocket URL."""
    origin = base_url.strip().rstrip("/")
    if origin.startswith("wss://"):
        origin = "https://" + origin[6:]
    elif origin.startswith("ws://"):
        origin = "http://" + origin[5:]
    if not origin.startswith(("http://", "https://")):
        raise GatewayEnvError(f"not an origin: {base_url!r}")
    if origin.endswith(REALTIME_PATH):
        origin = origin[: -len(REALTIME_PATH)]
    return origin


def gateway_ws_url(
    *,
    base_url: str = DEFAULT_ORIGIN,
    options: SessionOptions | None = None,
) -> str:
    origin = base_url.strip().rstrip("/")
    if origin.startswith("https://"):
        origin = "wss://" + origin[8:]
    elif origin.startswith("http://"):
        origin = "ws://" + origin[7:]
    if not origin.startswith(("ws://", "wss://")):
        raise GatewayEnvError(f"not an origin: {base_url!r}")
    url = origin + REALTIME_PATH
    if options is not None:
        params = options.query_params()
        if params:
            url = f"{url}?{urlencode(params)}"
    return url


@dataclass(frozen=True)
class GatewayConnection:
    """Resolved gateway endpoint. The key is kept out of ``repr``."""

    url: str
    api_key: str = field(repr=False)

    @classmethod
    def from_environment(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        options: SessionOptions | None = None,
        env: Mapping[str, str] | None = None,
    ) -> "GatewayConnection":
        environ = os.environ if env is None else env
        key = (api_key or environ.get("PROSODYAI_API_KEY") or "").strip()
        if not key:
            raise GatewayEnvError(
                "No gateway API key was found: PROSODYAI_API_KEY is unset and no "
                "api_key argument was passed; set the environment variable or pass api_key"
            )
        return cls(
            url=gateway_ws_url(base_url=base_url or DEFAULT_ORIGIN, options=options),
            api_key=key,
        )

    @property
    def headers(self) -> dict[str, str]:
        return {API_KEY_HEADER: self.api_key}


class GatewaySession:
    """One ProsodyAI gateway WebSocket over an injected ``AudioFrameCodec``."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        call_binding: str | None = None,
        codec: AudioFrameCodec | None = None,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._call_binding = call_binding
        self._codec: AudioFrameCodec = codec if codec is not None else OpusFrameCodec()
        self._connect_ctx = None
        self._socket: ClientConnection | None = None

    def _headers(self) -> dict[str, str]:
        headers = {API_KEY_HEADER: self._api_key}
        if self._call_binding:
            headers[CALL_BINDING_HEADER] = self._call_binding
        inject_trace_context(headers)
        return headers

    async def open(self) -> None:
        self._codec.reset()
        connect_ctx = ws_connect(
            self._url,
            additional_headers=self._headers(),
            max_size=16 * 1024 * 1024,
            open_timeout=120.0,
            ping_interval=None,
        )
        self._socket = await connect_ctx.__aenter__()
        self._connect_ctx = connect_ctx

    async def send_control(self, control: BaseModel) -> None:
        """Send one thinking-track control message on the open socket."""
        socket = self._socket
        if socket is None:
            return
        payload = control.model_dump_json(by_alias=True, exclude_none=True).encode("utf-8")
        await socket.send(bytes([KIND_CONTROL]) + payload)

    async def send_audio(self, samples: np.ndarray) -> None:
        socket = self._socket
        if socket is None:
            return
        for frame in self._codec.encode_pcm(samples):
            await socket.send(frame)

    async def receive(self) -> AsyncIterator[GatewayAudio | GatewayControlFrame]:
        socket = self._socket
        if socket is None:
            return
        async for message in socket:
            if isinstance(message, str) or not message:
                continue
            decoded = self._codec.decode_frame(message)
            if decoded is not None:
                yield decoded

    async def close(self) -> None:
        connect_ctx, self._connect_ctx = self._connect_ctx, None
        self._socket = None
        if hasattr(self._codec, "close"):
            self._codec.close()
        if connect_ctx is not None:
            await connect_ctx.__aexit__(None, None, None)
