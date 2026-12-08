"""Binary frames and 80 ms Opus frame codec for the gateway socket."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    import sphn

SAMPLE_RATE = 24_000
FRAME_MS = 80
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

__all__ = [
    "FRAME_MS",
    "FRAME_SAMPLES",
    "SAMPLE_RATE",
    "AudioFrameCodec",
    "GatewayAudio",
    "GatewayControlFrame",
    "OpusFrameCodec",
]


@dataclass(frozen=True)
class GatewayControlFrame:
    """One non-speech frame: handshake, text, identity, transcript, or event."""

    HANDSHAKE = 0x00
    TEXT = 0x02
    CONTROL = 0x03
    IDENTITY = 0x04
    TRANSCRIPT = 0x05
    EVENT = 0x06
    CODES = 0x07

    kind: int
    payload: bytes


@dataclass(frozen=True)
class GatewayAudio:
    """Spoken PCM from the gateway: mono float32 at 24 kHz."""

    KIND = 0x01

    samples: np.ndarray


class AudioFrameCodec(Protocol):
    """Stateful codec framing PCM16/float32 audio into wire packets and decoding back."""

    def reset(self) -> None: ...

    def encode_pcm(self, samples: np.ndarray) -> list[bytes]: ...

    def decode_frame(
        self, message: bytes
    ) -> GatewayAudio | GatewayControlFrame | None: ...


class OpusFrameCodec:
    """80 ms Opus audio framer and wire frame decoder over ``sphn``.

    Keeps PCM buffering and Opus codec state completely out of ``GatewaySession``.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = FRAME_SAMPLES,
    ) -> None:
        self._sample_rate = sample_rate
        self._frame_samples = frame_samples
        self._writer: sphn.OpusStreamWriter | None = None
        self._reader: sphn.OpusStreamReader | None = None
        self._pending = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        """Open fresh Opus stream coder/decoder state for a new socket."""
        try:
            import sphn
        except ImportError as exc:
            raise RuntimeError(
                "sphn is required for Opus bridging "
                "(pip install 'livekit-plugins-prosodyai[duplex]')"
            ) from exc
        self._writer = sphn.OpusStreamWriter(self._sample_rate)
        self._reader = sphn.OpusStreamReader(self._sample_rate)
        self._pending = np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        self._writer = None
        self._reader = None
        self._pending = np.zeros(0, dtype=np.float32)

    def encode_pcm(self, samples: np.ndarray) -> list[bytes]:
        """Buffer mono float32 samples into 80 ms Opus wire frames."""
        writer = self._writer
        if writer is None or samples.size == 0:
            return []
        self._pending = np.concatenate([self._pending, samples])
        frames: list[bytes] = []
        while self._pending.shape[0] >= self._frame_samples:
            block = self._pending[: self._frame_samples]
            self._pending = self._pending[self._frame_samples :]
            packet = writer.append_pcm(block)
            if packet:
                frames.append(bytes([GatewayAudio.KIND]) + packet)
        return frames

    def decode_frame(
        self, message: bytes
    ) -> GatewayAudio | GatewayControlFrame | None:
        """Decode one binary wire message into audio PCM or a typed control frame."""
        reader = self._reader
        if reader is None or not message:
            return None
        kind, payload = message[0], message[1:]
        if kind == GatewayAudio.KIND:
            pcm = reader.append_bytes(payload)
            if pcm is None or pcm.size == 0:
                return None
            return GatewayAudio(samples=np.asarray(pcm, dtype=np.float32).reshape(-1))
        return GatewayControlFrame(
            kind=kind,
            payload=b"" if kind == GatewayControlFrame.HANDSHAKE else payload,
        )
