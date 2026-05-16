from __future__ import annotations

import asyncio
import audioop
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import ctranslate2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def monotonic_now() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

MODEL_SIZE = os.getenv("MODEL_SIZE", "large-v3-turbo")
DEVICE = os.getenv("DEVICE", "auto")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16")
LANGUAGE = os.getenv("LANGUAGE", "ru")
ROLLING_BUFFER_SECONDS = float(os.getenv("ROLLING_BUFFER_SECONDS", "10"))
TRANSCRIBE_INTERVAL_SECONDS = float(os.getenv("TRANSCRIBE_INTERVAL_SECONDS", "4"))
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "1"))
VAD_FILTER = parse_bool(os.getenv("VAD_FILTER", "true"))
ENABLE_INITIAL_PROMPT = parse_bool(os.getenv("ENABLE_INITIAL_PROMPT", "false"))
INITIAL_PROMPT = os.getenv(
    "INITIAL_PROMPT",
    "Это телефонный разговор на русском языке. Распознавай русскую речь дословно.",
)
MIN_AUDIO_SECONDS = float(os.getenv("MIN_AUDIO_SECONDS", "1.0"))
NO_SPEECH_THRESHOLD = float(os.getenv("NO_SPEECH_THRESHOLD", "0.6"))
LOG_PROB_THRESHOLD = float(os.getenv("LOG_PROB_THRESHOLD", "-1.0"))
COMPRESSION_RATIO_THRESHOLD = float(
    os.getenv("COMPRESSION_RATIO_THRESHOLD", "2.4")
)
RTP_HOST = os.getenv("RTP_HOST", "0.0.0.0")
RTP_PORT = int(os.getenv("RTP_PORT", "18000"))
UPSTREAM_CODEC = os.getenv("UPSTREAM_CODEC", "slin16").strip().lower()
SLIN16_ENDIAN = os.getenv("SLIN16_ENDIAN", "little").strip().lower()
SESSION_IDLE_TIMEOUT_SECONDS = float(
    os.getenv("SESSION_IDLE_TIMEOUT_SECONDS", "15")
)
OUTPUT_DIR_RAW = Path(os.getenv("OUTPUT_DIR", "output"))
CURRENT_TEXT_FILENAME = os.getenv("CURRENT_TEXT_FILENAME", "current_buffer.txt")
SESSION_META_FILENAME = "session_info.json"
SESSION_UPDATES_FILENAME = "buffer_updates.jsonl"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

if OUTPUT_DIR_RAW.is_absolute():
    OUTPUT_DIR = OUTPUT_DIR_RAW
else:
    OUTPUT_DIR = (BASE_DIR / OUTPUT_DIR_RAW).resolve()

SESSIONS_OUTPUT_DIR = OUTPUT_DIR / "sessions"

SUPPORTED_UPSTREAM_CODECS = {"slin16", "ulaw"}
SUPPORTED_SLIN16_ENDIAN = {"little", "big"}
UPSTREAM_SAMPLE_RATES = {
    "slin16": SAMPLE_RATE,
    "ulaw": 8000,
}
CUDA_CHECK_COMMAND = (
    "python -c \"import torch; print(torch.cuda.is_available()); print(torch.version.cuda); "
    "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')\""
)

logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))
logger = logging.getLogger("voice-stream-mvp")

app = FastAPI(title="Voice Stream RTP ASR")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@dataclass(slots=True)
class RTPPacket:
    payload_type: int
    sequence: int
    timestamp: int
    ssrc: int
    marker: bool
    payload: bytes


class RTPDatagramProtocol(asyncio.DatagramProtocol):
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = cast(asyncio.DatagramTransport, transport)
        sockname = transport.get_extra_info("sockname")
        self.state["listener_running"] = True
        self.state["listener_sockname"] = sockname
        logger.info("RTP listener started on %s", sockname)

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            handle_rtp_datagram(self.state, data, addr)
        except Exception:
            self.state["total_rtp_parse_errors"] += 1
            logger.exception("Failed to process RTP packet from %s", format_source(addr))

    def error_received(self, exc: Exception) -> None:
        logger.warning("RTP listener received error: %s", exc)

    def connection_lost(self, exc: Exception | None) -> None:
        self.state["listener_running"] = False
        if exc is None:
            logger.info("RTP listener stopped")
        else:
            logger.warning("RTP listener stopped with error: %s", exc)


def normalize_text(text: str) -> str:
    return " ".join(text.split()).strip()


BANNED_TRANSCRIPT_PATTERNS = (
    re.compile(
        r"редактор\s+субтитров\s+а\.?\s*семкин\s+корректор\s+а\.?\s*егорова",
        re.IGNORECASE,
    ),
    re.compile(
        r"субтитры\s+сделал\s+dimatorzok",
        re.IGNORECASE,
    ),
)


def clean_transcript_text(text: str) -> str:
    cleaned_text = normalize_text(text)
    if not cleaned_text:
        return ""

    for pattern in BANNED_TRANSCRIPT_PATTERNS:
        cleaned_text = pattern.sub(" ", cleaned_text)

    return normalize_text(cleaned_text)


def format_source(source: tuple[str, int] | str | None) -> str | None:
    if source is None:
        return None
    if isinstance(source, str):
        return source
    return f"{source[0]}:{source[1]}"


def ensure_runtime_config() -> None:
    if UPSTREAM_CODEC not in SUPPORTED_UPSTREAM_CODECS:
        raise RuntimeError(
            f"Unsupported UPSTREAM_CODEC={UPSTREAM_CODEC!r}. "
            f"Supported: {sorted(SUPPORTED_UPSTREAM_CODECS)}"
        )

    if SLIN16_ENDIAN not in SUPPORTED_SLIN16_ENDIAN:
        raise RuntimeError(
            f"Unsupported SLIN16_ENDIAN={SLIN16_ENDIAN!r}. "
            f"Supported: {sorted(SUPPORTED_SLIN16_ENDIAN)}"
        )

    if RTP_PORT <= 0 or RTP_PORT > 65535:
        raise RuntimeError(f"Invalid RTP_PORT={RTP_PORT}")

    if OUTPUT_DIR.exists() and not OUTPUT_DIR.is_dir():
        raise RuntimeError(
            f"OUTPUT_DIR={OUTPUT_DIR} существует, но это не каталог."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if SESSIONS_OUTPUT_DIR.exists() and not SESSIONS_OUTPUT_DIR.is_dir():
        raise RuntimeError(
            f"SESSIONS_OUTPUT_DIR={SESSIONS_OUTPUT_DIR} существует, но это не каталог."
        )

    SESSIONS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_cuda_device_count() -> int:
    try:
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def resolve_runtime() -> dict[str, Any]:
    requested_device = DEVICE.strip().lower()
    requested_compute_type = COMPUTE_TYPE.strip().lower()
    cuda_available = get_cuda_device_count() > 0
    warnings: list[str] = []

    if requested_device == "auto":
        resolved_device = "cuda" if cuda_available else "cpu"
    elif requested_device in {"cpu", "cuda"}:
        resolved_device = requested_device
    else:
        resolved_device = "cuda" if cuda_available else "cpu"
        warnings.append(
            f"DEVICE={DEVICE!r} не поддерживается. Используется {resolved_device!r}."
        )

    if resolved_device == "cuda" and not cuda_available:
        warnings.append(
            "CUDA недоступна. Будет использован CPU. "
            "large-v3-turbo на CPU работает заметно медленнее."
        )
        warnings.append(f"Проверка CUDA: {CUDA_CHECK_COMMAND}")
        resolved_device = "cpu"

    resolved_compute_type = requested_compute_type
    if resolved_device == "cpu" and requested_compute_type == "float16":
        resolved_compute_type = "int8"
        warnings.append(
            "COMPUTE_TYPE=float16 не подходит для CPU. Автоматически переключено на int8."
        )

    return {
        "requested_device": requested_device,
        "device": resolved_device,
        "compute_type": resolved_compute_type,
        "warnings": warnings,
    }


def load_whisper_model() -> tuple[WhisperModel, dict[str, Any]]:
    runtime = resolve_runtime()
    warnings = list(runtime["warnings"])

    try:
        model = WhisperModel(
            MODEL_SIZE,
            device=runtime["device"],
            compute_type=runtime["compute_type"],
        )
        return model, {**runtime, "warnings": warnings}
    except Exception as exc:
        if runtime["device"] != "cpu":
            warnings.append(
                f"Не удалось загрузить модель на {runtime['device']}: {exc}. "
                "Повторная попытка на CPU."
            )
            warnings.append(
                "Если CPU слишком медленный, проверьте CUDA и драйверы, "
                "либо явно задайте DEVICE=cpu."
            )
            warnings.append(f"Проверка CUDA: {CUDA_CHECK_COMMAND}")

            cpu_compute_type = runtime["compute_type"]
            if cpu_compute_type == "float16":
                cpu_compute_type = "int8"

            model = WhisperModel(
                MODEL_SIZE,
                device="cpu",
                compute_type=cpu_compute_type,
            )
            runtime["device"] = "cpu"
            runtime["compute_type"] = cpu_compute_type
            return model, {**runtime, "warnings": warnings}

        raise RuntimeError(
            "Не удалось загрузить faster-whisper. "
            f"Если вы хотели использовать GPU, проверьте CUDA: {CUDA_CHECK_COMMAND}"
        ) from exc


def is_cuda_runtime_error(exc: Exception) -> bool:
    error_text = str(exc).lower()
    markers = [
        "cublas",
        "cudnn",
        "cuda",
        "curand",
        "cufft",
        "cannot be loaded",
    ]
    return any(marker in error_text for marker in markers)


def load_cpu_whisper_model() -> tuple[WhisperModel, dict[str, Any]]:
    cpu_compute_type = COMPUTE_TYPE.strip().lower()
    warnings: list[str] = []

    if cpu_compute_type == "float16":
        cpu_compute_type = "int8"
        warnings.append("COMPUTE_TYPE=float16 не подходит для CPU. Для CPU используется int8.")

    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type=cpu_compute_type,
    )
    runtime = {
        "requested_device": "cpu",
        "device": "cpu",
        "compute_type": cpu_compute_type,
        "warnings": warnings,
    }
    return model, runtime


def switch_app_to_cpu(reason: Exception | str) -> list[str]:
    current_runtime = dict(getattr(app.state, "runtime", {}))
    if current_runtime.get("device") == "cpu":
        return []

    cpu_model, cpu_runtime = load_cpu_whisper_model()
    messages = [
        "Во время распознавания обнаружена проблема с CUDA runtime. Backend переключен на CPU.",
        f"Причина: {reason}",
        "large-v3-turbo на CPU будет работать медленно.",
        "Чтобы больше не пытаться использовать GPU, запускайте backend с DEVICE=cpu и COMPUTE_TYPE=int8.",
        f"Проверка CUDA: {CUDA_CHECK_COMMAND}",
    ]

    merged_warnings = list(current_runtime.get("warnings", []))
    for message in cpu_runtime["warnings"] + messages:
        if message not in merged_warnings:
            merged_warnings.append(message)
        logger.warning(message)

    cpu_runtime["warnings"] = merged_warnings
    app.state.whisper_model = cpu_model
    app.state.runtime = cpu_runtime
    return messages


def probe_current_runtime() -> None:
    runtime = getattr(app.state, "runtime", {})
    if runtime.get("device") != "cuda":
        return

    time_axis = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    probe_audio = (0.01 * np.sin(2 * np.pi * 220 * time_axis)).astype(np.float32)
    try:
        segments, _ = app.state.whisper_model.transcribe(
            np.ascontiguousarray(probe_audio),
            language=LANGUAGE,
            task="transcribe",
            beam_size=1,
            temperature=0.0,
            vad_filter=False,
            initial_prompt=INITIAL_PROMPT,
            condition_on_previous_text=False,
        )
        for _ in segments:
            pass
    except Exception as exc:
        if is_cuda_runtime_error(exc):
            switch_app_to_cpu(exc)
            return
        raise


def should_use_initial_prompt() -> bool:
    return ENABLE_INITIAL_PROMPT and bool(normalize_text(INITIAL_PROMPT))


def create_service_state() -> dict[str, Any]:
    return {
        "listener_running": False,
        "listener_sockname": None,
        "sessions": {},
        "transcribing_session_key": None,
        "total_packets_received": 0,
        "total_bytes_received": 0,
        "total_rtp_parse_errors": 0,
        "total_sessions_started": 0,
        "total_sessions_completed": 0,
    }


def build_session_key(source: tuple[str, int], ssrc: int) -> str:
    return f"{source[0]}:{source[1]}:{ssrc}"


def build_session_output_dir(session_id: str) -> Path:
    return SESSIONS_OUTPUT_DIR / session_id


def build_session_text_path(session_id: str) -> Path:
    return build_session_output_dir(session_id) / CURRENT_TEXT_FILENAME


def build_session_meta_path(session_id: str) -> Path:
    return build_session_output_dir(session_id) / SESSION_META_FILENAME


def build_session_updates_path(session_id: str) -> Path:
    return build_session_output_dir(session_id) / SESSION_UPDATES_FILENAME


def compact_timestamp(iso_timestamp: str) -> str:
    return (
        iso_timestamp.replace(":", "")
        .replace("-", "")
        .replace(".", "_")
        .replace("+00:00", "Z")
    )


def sanitize_session_token(value: str) -> str:
    result: list[str] = []
    last_was_separator = False
    for char in value:
        if char.isalnum():
            result.append(char)
            last_was_separator = False
        else:
            if not last_was_separator:
                result.append("_")
                last_was_separator = True
    normalized = "".join(result).strip("_")
    return normalized or "unknown"


def build_session_id(
    source: tuple[str, int],
    ssrc: int,
    session_started_at: str,
) -> str:
    source_host = sanitize_session_token(source[0])
    started_at = compact_timestamp(session_started_at)
    return f"src-{source_host}-p{source[1]}-ssrc-{ssrc}-t{started_at}"


def create_session_state(
    session_id: str,
    session_key: str,
    source: tuple[str, int],
    ssrc: int,
    media_encoding: str,
    media_sample_rate: int,
) -> dict[str, Any]:
    return {
        "session_key": session_key,
        "session_id": session_id,
        "session_active": True,
        "session_started_at": utc_now_iso(),
        "session_ended_at": None,
        "source": source,
        "ssrc": ssrc,
        "media_encoding": media_encoding,
        "media_sample_rate": media_sample_rate,
        "audio_buffer": np.zeros(0, dtype=np.float32),
        "transcribing": False,
        "ulaw_rate_state": None,
        "linear_rate_state": None,
        "last_packet_at_monotonic": None,
        "last_packet_at_iso": None,
        "next_transcription_at": None,
        "packets_received": 0,
        "bytes_received": 0,
        "packet_gaps": 0,
        "out_of_order": 0,
        "last_sequence": None,
        "last_timestamp": None,
        "payload_type": None,
        "last_transcription_duration_ms": None,
        "last_transcription_finished_at": None,
        "last_speech_seconds_after_vad": None,
        "last_transcript_text": "",
        "last_written_current_text": "",
        "last_update_id": 0,
        "session_output_dir": build_session_output_dir(session_id),
        "current_text_path": build_session_text_path(session_id),
        "session_meta_path": build_session_meta_path(session_id),
        "session_updates_path": build_session_updates_path(session_id),
    }


def parse_rtp_packet(packet_bytes: bytes) -> RTPPacket:
    if len(packet_bytes) < 12:
        raise ValueError("RTP packet is too short")

    first_byte = packet_bytes[0]
    second_byte = packet_bytes[1]
    version = first_byte >> 6
    if version != 2:
        raise ValueError(f"Unsupported RTP version={version}")

    padding = bool(first_byte & 0x20)
    extension = bool(first_byte & 0x10)
    csrc_count = first_byte & 0x0F
    marker = bool(second_byte & 0x80)
    payload_type = second_byte & 0x7F
    sequence = int.from_bytes(packet_bytes[2:4], "big")
    timestamp = int.from_bytes(packet_bytes[4:8], "big")
    ssrc = int.from_bytes(packet_bytes[8:12], "big")

    offset = 12 + csrc_count * 4
    if len(packet_bytes) < offset:
        raise ValueError("RTP packet has truncated CSRC list")

    if extension:
        if len(packet_bytes) < offset + 4:
            raise ValueError("RTP packet has truncated extension header")
        extension_length_words = int.from_bytes(packet_bytes[offset + 2 : offset + 4], "big")
        offset += 4 + extension_length_words * 4
        if len(packet_bytes) < offset:
            raise ValueError("RTP packet has truncated extension payload")

    payload_end = len(packet_bytes)
    if padding:
        padding_size = packet_bytes[-1]
        if padding_size <= 0 or padding_size > len(packet_bytes) - offset:
            raise ValueError("RTP packet has invalid padding")
        payload_end -= padding_size

    payload = packet_bytes[offset:payload_end]
    if not payload:
        raise ValueError("RTP packet has empty payload")

    return RTPPacket(
        payload_type=payload_type,
        sequence=sequence,
        timestamp=timestamp,
        ssrc=ssrc,
        marker=marker,
        payload=payload,
    )


def decode_linear16_payload(
    payload: bytes,
    source_rate: int,
    rate_state: Any = None,
    byteorder: str = "little",
) -> tuple[np.ndarray, Any]:
    if len(payload) < 2:
        return np.zeros(0, dtype=np.float32), rate_state

    if len(payload) % 2 != 0:
        payload = payload[:-1]

    if byteorder == "big":
        pcm16 = np.frombuffer(payload, dtype=">i2")
        pcm16_bytes = pcm16.astype("<i2", copy=False).tobytes()
    else:
        pcm16_bytes = payload

    next_state = rate_state
    output_bytes = pcm16_bytes
    if source_rate != SAMPLE_RATE:
        output_bytes, next_state = audioop.ratecv(
            pcm16_bytes,
            2,
            1,
            source_rate,
            SAMPLE_RATE,
            rate_state,
        )

    if not output_bytes:
        return np.zeros(0, dtype=np.float32), next_state

    pcm16 = np.frombuffer(output_bytes, dtype="<i2")
    if pcm16.size == 0:
        return np.zeros(0, dtype=np.float32), next_state

    return pcm16.astype(np.float32) / 32768.0, next_state


def decode_ulaw_payload(
    payload: bytes,
    rate_state: Any = None,
    source_rate: int = 8000,
) -> tuple[np.ndarray, Any]:
    if not payload:
        return np.zeros(0, dtype=np.float32), rate_state

    pcm16_bytes = audioop.ulaw2lin(payload, 2)
    resampled_bytes, next_state = audioop.ratecv(
        pcm16_bytes,
        2,
        1,
        source_rate,
        SAMPLE_RATE,
        rate_state,
    )
    if not resampled_bytes:
        return np.zeros(0, dtype=np.float32), next_state

    pcm16 = np.frombuffer(resampled_bytes, dtype="<i2")
    if pcm16.size == 0:
        return np.zeros(0, dtype=np.float32), next_state

    return pcm16.astype(np.float32) / 32768.0, next_state


def decode_audio_payload_for_codec(
    state: dict[str, Any],
    payload: bytes,
    codec: str,
    source_rate: int,
) -> np.ndarray:
    if codec == "slin16":
        state["ulaw_rate_state"] = None
        decoded_audio, next_state = decode_linear16_payload(
            payload,
            source_rate=source_rate,
            rate_state=state["linear_rate_state"],
            byteorder=SLIN16_ENDIAN,
        )
        state["linear_rate_state"] = next_state
        return decoded_audio

    state["linear_rate_state"] = None
    decoded_audio, next_state = decode_ulaw_payload(
        payload,
        state["ulaw_rate_state"],
        source_rate=source_rate,
    )
    state["ulaw_rate_state"] = next_state
    return decoded_audio


def decode_audio_payload(state: dict[str, Any], payload: bytes) -> np.ndarray:
    return decode_audio_payload_for_codec(
        state,
        payload,
        codec=UPSTREAM_CODEC,
        source_rate=UPSTREAM_SAMPLE_RATES[UPSTREAM_CODEC],
    )


def append_audio_chunk(
    current_buffer: np.ndarray,
    new_chunk: np.ndarray,
    max_samples: int,
) -> np.ndarray:
    if new_chunk.size == 0:
        return current_buffer

    if current_buffer.size == 0:
        updated_buffer = new_chunk.copy()
    else:
        updated_buffer = np.concatenate([current_buffer, new_chunk])

    if updated_buffer.size > max_samples:
        updated_buffer = updated_buffer[-max_samples:]

    return updated_buffer


def session_buffer_seconds(session_state: dict[str, Any]) -> float:
    return round(session_state["audio_buffer"].size / SAMPLE_RATE, 2)


def atomic_write_text(file_path: Path, text: str) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = file_path.with_name(f"{file_path.name}.tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(file_path)


def clear_current_text_file(file_path: Path) -> None:
    atomic_write_text(file_path, "")


def write_session_metadata(session_state: dict[str, Any]) -> None:
    metadata = {
        "session_id": session_state["session_id"],
        "session_key": session_state["session_key"],
        "source": format_source(session_state["source"]),
        "ssrc": session_state["ssrc"],
        "media_encoding": session_state["media_encoding"],
        "media_sample_rate": session_state["media_sample_rate"],
        "session_started_at": session_state["session_started_at"],
        "session_ended_at": session_state["session_ended_at"],
        "current_text_path": str(session_state["current_text_path"]),
        "session_updates_path": str(session_state["session_updates_path"]),
    }
    atomic_write_text(
        session_state["session_meta_path"],
        json.dumps(metadata, ensure_ascii=False, indent=2),
    )


def read_session_metadata(session_dir: Path) -> dict[str, Any] | None:
    meta_path = session_dir / SESSION_META_FILENAME
    if not meta_path.exists():
        return None

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to read session metadata from %s", meta_path)
        return None

    if not isinstance(metadata, dict):
        return None
    return metadata


def append_session_update(
    session_state: dict[str, Any],
    text: str,
) -> dict[str, Any]:
    update_id = int(session_state["last_update_id"]) + 1
    update_record = {
        "update_id": update_id,
        "created_at": utc_now_iso(),
        "text": text,
    }
    updates_path = session_state["session_updates_path"]
    updates_path.parent.mkdir(parents=True, exist_ok=True)
    with updates_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(update_record, ensure_ascii=False) + "\n")
    session_state["last_update_id"] = update_id
    return update_record


def read_session_updates(
    session_dir: Path,
    after_id: int = 0,
) -> list[dict[str, Any]]:
    updates_path = session_dir / SESSION_UPDATES_FILENAME
    if not updates_path.exists():
        return []

    updates: list[dict[str, Any]] = []
    try:
        with updates_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    continue
                update_id = int(record.get("update_id", 0))
                if update_id <= after_id:
                    continue
                text = str(record.get("text", "")).strip()
                if not text:
                    continue
                updates.append(
                    {
                        "update_id": update_id,
                        "created_at": record.get("created_at"),
                        "text": text,
                    }
                )
    except Exception:
        logger.exception("Failed to read session updates from %s", updates_path)
        return []

    return updates


def build_session_summary_from_state(session_state: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": session_state["session_id"],
        "session_key": session_state["session_key"],
        "source": format_source(session_state["source"]),
        "ssrc": session_state["ssrc"],
        "session_started_at": session_state["session_started_at"],
        "session_ended_at": session_state["session_ended_at"],
        "media_encoding": session_state["media_encoding"],
        "media_sample_rate": session_state["media_sample_rate"],
        "current_text_path": str(session_state["current_text_path"]),
        "session_updates_path": str(session_state["session_updates_path"]),
        "active": session_state["session_active"],
        "buffer_seconds": session_buffer_seconds(session_state),
        "last_packet_at": session_state["last_packet_at_iso"],
        "last_transcript_text": session_state["last_transcript_text"],
        "last_update_id": session_state["last_update_id"],
    }


def list_known_sessions(service_state: dict[str, Any]) -> list[dict[str, Any]]:
    sessions_by_id: dict[str, dict[str, Any]] = {}

    if SESSIONS_OUTPUT_DIR.exists():
        for session_dir in SESSIONS_OUTPUT_DIR.iterdir():
            if not session_dir.is_dir():
                continue
            metadata = read_session_metadata(session_dir)
            if metadata is None:
                continue
            session_id = str(metadata.get("session_id") or session_dir.name)
            sessions_by_id[session_id] = {
                "session_id": session_id,
                "session_key": metadata.get("session_key"),
                "source": metadata.get("source"),
                "ssrc": metadata.get("ssrc"),
                "session_started_at": metadata.get("session_started_at"),
                "session_ended_at": metadata.get("session_ended_at"),
                "media_encoding": metadata.get("media_encoding"),
                "media_sample_rate": metadata.get("media_sample_rate"),
                "current_text_path": metadata.get("current_text_path"),
                "session_updates_path": metadata.get("session_updates_path"),
                "active": False,
                "buffer_seconds": None,
                "last_packet_at": None,
                "last_transcript_text": "",
                "last_update_id": None,
            }

    for session_state in service_state["sessions"].values():
        summary = build_session_summary_from_state(session_state)
        sessions_by_id[summary["session_id"]] = summary

    sessions = list(sessions_by_id.values())
    sessions.sort(
        key=lambda item: item.get("session_started_at") or "",
        reverse=True,
    )
    return sessions


def resolve_session_dir(session_id: str) -> Path:
    session_dir = (SESSIONS_OUTPUT_DIR / session_id).resolve()
    sessions_root = SESSIONS_OUTPUT_DIR.resolve()
    if sessions_root not in session_dir.parents and session_dir != sessions_root:
        raise HTTPException(status_code=400, detail="Invalid session id")
    if not session_dir.exists() or not session_dir.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    return session_dir


def is_session_metadata_active(
    service_state: dict[str, Any],
    metadata: dict[str, Any],
) -> bool:
    active_session = service_state["sessions"].get(metadata["session_key"])
    if active_session is None:
        return False
    return active_session["session_id"] == metadata["session_id"]


def write_transcript_outputs(
    session_state: dict[str, Any],
    text: str,
) -> None:
    normalized_text = clean_transcript_text(text)
    if not normalized_text:
        return

    if normalized_text != session_state["last_written_current_text"]:
        atomic_write_text(session_state["current_text_path"], normalized_text)
        append_session_update(session_state, normalized_text)
        session_state["last_written_current_text"] = normalized_text
        logger.info(
            "Updated current text file: session_id=%s",
            session_state["session_id"],
        )


def start_new_session(
    service_state: dict[str, Any],
    source: tuple[str, int],
    ssrc: int,
    media_encoding: str,
    media_sample_rate: int,
) -> dict[str, Any]:
    """
    Инициализирует новую аудиосессию и полностью сбрасывает состояние прошлого потока.

    Функция привязывает сессию к конкретному источнику, очищает rolling buffer,
    обнуляет счётчики пакетов и заново подготавливает таймер первого распознавания.
    Отдельно очищается выходной текстовый файл, чтобы новый поток не наследовал
    текст от предыдущего звонка или тестового прогона.
    """
    session_started_at = utc_now_iso()
    session_id = build_session_id(source, ssrc, session_started_at)
    session_key = build_session_key(source, ssrc)
    session_state = create_session_state(
        session_id=session_id,
        session_key=session_key,
        source=source,
        ssrc=ssrc,
        media_encoding=media_encoding,
        media_sample_rate=media_sample_rate,
    )
    session_state["session_started_at"] = session_started_at
    session_state["next_transcription_at"] = monotonic_now() + min(
        1.0,
        TRANSCRIBE_INTERVAL_SECONDS,
    )
    clear_current_text_file(session_state["current_text_path"])
    atomic_write_text(session_state["session_updates_path"], "")
    write_session_metadata(session_state)
    service_state["sessions"][session_key] = session_state
    service_state["total_sessions_started"] += 1
    logger.info(
        "Started new audio session: session_id=%s, session_key=%s, source=%s, ssrc=%s, codec=%s, sample_rate=%s",
        session_id,
        session_key,
        format_source(source),
        ssrc,
        media_encoding,
        media_sample_rate,
    )
    return session_state


def end_session(
    service_state: dict[str, Any],
    session_key: str,
    reason: str,
) -> None:
    session_state = service_state["sessions"].get(session_key)
    if session_state is None or not session_state["session_active"]:
        return

    session_id = session_state["session_id"] or "unknown-session"
    clear_current_text_file(session_state["current_text_path"])

    logger.info(
        "Ended audio session: session_id=%s, session_key=%s, reason=%s, packets=%s, gaps=%s, out_of_order=%s",
        session_id,
        session_key,
        reason,
        session_state["packets_received"],
        session_state["packet_gaps"],
        session_state["out_of_order"],
    )

    session_state["session_active"] = False
    session_state["session_ended_at"] = utc_now_iso()
    session_state["transcribing"] = False
    write_session_metadata(session_state)
    service_state["sessions"].pop(session_key, None)
    if service_state["transcribing_session_key"] == session_key:
        service_state["transcribing_session_key"] = None
    service_state["total_sessions_completed"] += 1


def update_sequence_stats(session_state: dict[str, Any], sequence: int) -> None:
    previous_sequence = session_state["last_sequence"]
    if previous_sequence is None:
        session_state["last_sequence"] = sequence
        return

    delta = (sequence - previous_sequence) & 0xFFFF
    if delta == 1:
        session_state["last_sequence"] = sequence
        return

    if delta == 0:
        session_state["out_of_order"] += 1
        return

    if delta < 0x8000:
        session_state["packet_gaps"] += delta - 1
        session_state["last_sequence"] = sequence
        return

    session_state["out_of_order"] += 1


def ingest_audio_chunk(
    service_state: dict[str, Any],
    session_state: dict[str, Any],
    audio_chunk: np.ndarray,
    payload_size: int,
) -> None:
    if audio_chunk.size == 0:
        return

    max_samples = int(ROLLING_BUFFER_SECONDS * SAMPLE_RATE)
    session_state["audio_buffer"] = append_audio_chunk(
        session_state["audio_buffer"],
        audio_chunk,
        max_samples=max_samples,
    )
    session_state["packets_received"] += 1
    session_state["bytes_received"] += payload_size
    service_state["total_packets_received"] += 1
    service_state["total_bytes_received"] += payload_size


def handle_rtp_datagram(
    service_state: dict[str, Any],
    packet_bytes: bytes,
    source: tuple[str, int],
) -> None:
    packet = parse_rtp_packet(packet_bytes)
    session_key = build_session_key(source, packet.ssrc)
    session_state = service_state["sessions"].get(session_key)
    if session_state is None:
        session_state = start_new_session(
            service_state,
            source,
            packet.ssrc,
            media_encoding=UPSTREAM_CODEC,
            media_sample_rate=UPSTREAM_SAMPLE_RATES[UPSTREAM_CODEC],
        )

    now_monotonic = monotonic_now()
    session_state["last_packet_at_monotonic"] = now_monotonic
    session_state["last_packet_at_iso"] = utc_now_iso()
    session_state["payload_type"] = packet.payload_type
    session_state["last_timestamp"] = packet.timestamp

    update_sequence_stats(session_state, packet.sequence)

    audio_chunk = decode_audio_payload(session_state, packet.payload)
    ingest_audio_chunk(service_state, session_state, audio_chunk, len(packet.payload))


def transcribe_buffer(
    model: WhisperModel,
    audio_buffer: np.ndarray,
    language: str,
) -> dict[str, Any]:
    contiguous_audio = np.ascontiguousarray(audio_buffer, dtype=np.float32)
    segments, info = model.transcribe(
        contiguous_audio,
        language=language,
        task="transcribe",
        beam_size=BEAM_SIZE,
        temperature=0.0,
        log_prob_threshold=LOG_PROB_THRESHOLD,
        no_speech_threshold=NO_SPEECH_THRESHOLD,
        compression_ratio_threshold=COMPRESSION_RATIO_THRESHOLD,
        vad_filter=VAD_FILTER,
        initial_prompt=INITIAL_PROMPT if should_use_initial_prompt() else None,
        condition_on_previous_text=False,
        without_timestamps=True,
    )

    parts: list[str] = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            parts.append(text)

    return {
        "raw_text": normalize_text(" ".join(parts)),
        "speech_seconds_after_vad": round(
            float(getattr(info, "duration_after_vad", 0.0)),
            2,
        ),
    }


async def transcribe_with_runtime_recovery(
    audio_buffer: np.ndarray,
    language: str,
) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            transcribe_buffer,
            app.state.whisper_model,
            audio_buffer,
            language,
        )
    except Exception as exc:
        if not is_cuda_runtime_error(exc):
            raise

        fallback_messages = await asyncio.to_thread(switch_app_to_cpu, exc)
        for message in fallback_messages:
            logger.warning(message)

        return await asyncio.to_thread(
            transcribe_buffer,
            app.state.whisper_model,
            audio_buffer,
            language,
        )


async def run_single_transcription(
    service_state: dict[str, Any],
    session_key: str,
) -> None:
    """
    Выполняет один проход распознавания по rolling buffer конкретной сессии.

    В сервисе модель одна, поэтому распознавания разных звонков идут по очереди.
    Функция берёт снимок буфера выбранной сессии, отдаёт его в faster-whisper и
    после завершения обновляет только эту сессию. Если звонок успел завершиться
    или быть пересоздан заново под тем же ключом, результат отбрасывается как
    устаревший. Это позволяет безопасно принимать RTP от нескольких звонков
    параллельно, даже если сама модель работает последовательно.
    """
    session_state = service_state["sessions"].get(session_key)
    if session_state is None or service_state["transcribing_session_key"] is not None:
        return

    if session_state["transcribing"] or not session_state["session_active"]:
        return

    audio_buffer = session_state["audio_buffer"]
    buffer_seconds = audio_buffer.size / SAMPLE_RATE
    if audio_buffer.size == 0 or buffer_seconds < MIN_AUDIO_SECONDS:
        return

    session_state["transcribing"] = True
    service_state["transcribing_session_key"] = session_key
    session_id_snapshot = session_state["session_id"]
    buffer_snapshot = audio_buffer.copy()
    transcription_started_at = time.perf_counter()

    try:
        result = await transcribe_with_runtime_recovery(buffer_snapshot, LANGUAGE)
        raw_text = clean_transcript_text(result["raw_text"])
        speech_seconds_after_vad = float(result["speech_seconds_after_vad"])
        duration_ms = round((time.perf_counter() - transcription_started_at) * 1000, 2)

        current_session_state = service_state["sessions"].get(session_key)
        if (
            current_session_state is None
            or current_session_state["session_id"] != session_id_snapshot
            or not current_session_state["session_active"]
        ):
            logger.info(
                "Discarding stale transcription result: session_id=%s, session_key=%s",
                session_id_snapshot,
                session_key,
            )
            return

        current_session_state["last_transcription_duration_ms"] = duration_ms
        current_session_state["last_transcription_finished_at"] = utc_now_iso()
        current_session_state["last_speech_seconds_after_vad"] = speech_seconds_after_vad

        if not raw_text:
            logger.info(
                "Rolling buffer produced empty text: session_id=%s, session_key=%s, buffer_seconds=%.2f, speech_seconds_after_vad=%.2f, duration_ms=%.2f",
                current_session_state["session_id"],
                session_key,
                buffer_seconds,
                speech_seconds_after_vad,
                duration_ms,
            )
            return

        current_session_state["last_transcript_text"] = raw_text
        write_transcript_outputs(current_session_state, raw_text)
        logger.info(
            "Current rolling buffer text: session_id=%s, session_key=%s, text=%s",
            current_session_state["session_id"],
            session_key,
            raw_text,
        )
        logger.info(
            "Transcription complete: session_id=%s, session_key=%s, buffer_seconds=%.2f, speech_seconds_after_vad=%.2f, duration_ms=%.2f",
            current_session_state["session_id"],
            session_key,
            buffer_seconds,
            speech_seconds_after_vad,
            duration_ms,
        )
    except Exception:
        logger.exception("Ошибка во время распознавания rolling buffer")
    finally:
        current_session_state = service_state["sessions"].get(session_key)
        if current_session_state is not None:
            current_session_state["transcribing"] = False
        if service_state["transcribing_session_key"] == session_key:
            service_state["transcribing_session_key"] = None


async def transcription_loop() -> None:
    service_state = app.state.service_state
    try:
        while True:
            now = asyncio.get_running_loop().time()
            expired_session_keys: list[str] = []
            for session_key, session_state in list(service_state["sessions"].items()):
                last_packet_at = session_state["last_packet_at_monotonic"]
                if (
                    last_packet_at is not None
                    and not session_state["transcribing"]
                    and now - last_packet_at >= SESSION_IDLE_TIMEOUT_SECONDS
                ):
                    expired_session_keys.append(session_key)

            for session_key in expired_session_keys:
                end_session(
                    service_state=service_state,
                    session_key=session_key,
                    reason=f"idle_timeout_{SESSION_IDLE_TIMEOUT_SECONDS}",
                )

            if service_state["transcribing_session_key"] is None:
                due_sessions = [
                    (session_state["next_transcription_at"], session_key)
                    for session_key, session_state in service_state["sessions"].items()
                    if session_state["session_active"]
                    and not session_state["transcribing"]
                    and session_state["next_transcription_at"] is not None
                    and now >= session_state["next_transcription_at"]
                ]
                if due_sessions:
                    _, session_key = min(due_sessions, key=lambda item: item[0])
                    await run_single_transcription(service_state, session_key)
                    session_state = service_state["sessions"].get(session_key)
                    if session_state is not None and session_state["session_active"]:
                        session_state["next_transcription_at"] = (
                            asyncio.get_running_loop().time()
                            + TRANSCRIBE_INTERVAL_SECONDS
                        )

            await asyncio.sleep(0.25)
    except asyncio.CancelledError:
        raise


@app.on_event("startup")
async def on_startup() -> None:
    ensure_runtime_config()

    model, runtime = load_whisper_model()
    app.state.whisper_model = model
    app.state.runtime = runtime
    app.state.service_state = create_service_state()
    await asyncio.to_thread(probe_current_runtime)

    loop = asyncio.get_running_loop()
    transport, protocol = await loop.create_datagram_endpoint(
        lambda: RTPDatagramProtocol(app.state.service_state),
        local_addr=(RTP_HOST, RTP_PORT),
    )
    app.state.rtp_transport = transport
    app.state.rtp_protocol = protocol
    app.state.transcription_task = asyncio.create_task(transcription_loop())

    logger.info(
        "Модель загружена: model=%s, device=%s, compute_type=%s",
        MODEL_SIZE,
        app.state.runtime["device"],
        app.state.runtime["compute_type"],
    )
    logger.info(
        "RTP ingress config: host=%s, port=%s, codec=%s, slin16_endian=%s, output_dir=%s",
        RTP_HOST,
        RTP_PORT,
        UPSTREAM_CODEC,
        SLIN16_ENDIAN,
        OUTPUT_DIR,
    )
    for warning in app.state.runtime["warnings"]:
        logger.warning(warning)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    service_state = getattr(app.state, "service_state", None)
    task = getattr(app.state, "transcription_task", None)
    transport = getattr(app.state, "rtp_transport", None)

    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    if transport is not None:
        transport.close()

    if service_state is not None:
        for session_key in list(service_state["sessions"].keys()):
            end_session(
                service_state=service_state,
                session_key=session_key,
                reason="service_shutdown",
            )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/sessions")
async def api_sessions() -> JSONResponse:
    service_state = app.state.service_state
    sessions = list_known_sessions(service_state)
    return JSONResponse(
        {
            "sessions": sessions,
            "active_sessions_count": sum(1 for session in sessions if session["active"]),
        }
    )


@app.get("/api/sessions/{session_id}/updates")
async def api_session_updates(session_id: str, after_id: int = 0) -> JSONResponse:
    session_dir = resolve_session_dir(session_id)
    metadata = read_session_metadata(session_dir)
    if metadata is None:
        raise HTTPException(status_code=404, detail="Session metadata not found")

    updates = read_session_updates(session_dir, after_id=after_id)
    last_update_id = after_id
    if updates:
        last_update_id = int(updates[-1]["update_id"])

    return JSONResponse(
        {
            "session_id": metadata["session_id"],
            "session_key": metadata["session_key"],
            "source": metadata.get("source"),
            "ssrc": metadata.get("ssrc"),
            "active": is_session_metadata_active(app.state.service_state, metadata),
            "updates": updates,
            "last_update_id": last_update_id,
        }
    )


@app.get("/health")
async def health() -> JSONResponse:
    """
    Возвращает текущее состояние сервиса для диагностики и внешнего мониторинга.

    В ответе собраны настройки рантайма, параметры входящего аудио, состояние
    RTP listener, статистика текущей сессии и данные последнего распознавания.
    Этот endpoint нужен не для пользовательского интерфейса, а для быстрой
    проверки того, что сервис поднялся, слушает нужный порт и реально получает
    аудиопакеты.
    """
    service_state = app.state.service_state
    runtime = app.state.runtime
    active_sessions = sorted(
        service_state["sessions"].values(),
        key=lambda session_state: session_state["session_started_at"],
    )
    return JSONResponse(
        {
            "status": "ok",
            "service": "voice-stream-rtp-asr",
            "model_size": MODEL_SIZE,
            "device": runtime["device"],
            "compute_type": runtime["compute_type"],
            "language": LANGUAGE,
            "rolling_buffer_seconds": ROLLING_BUFFER_SECONDS,
            "transcribe_interval_seconds": TRANSCRIBE_INTERVAL_SECONDS,
            "sample_rate": SAMPLE_RATE,
            "beam_size": BEAM_SIZE,
            "vad_filter": VAD_FILTER,
            "enable_initial_prompt": ENABLE_INITIAL_PROMPT,
            "no_speech_threshold": NO_SPEECH_THRESHOLD,
            "log_prob_threshold": LOG_PROB_THRESHOLD,
            "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD,
            "rtp_host": RTP_HOST,
            "rtp_port": RTP_PORT,
            "upstream_codec": UPSTREAM_CODEC,
            "slin16_endian": SLIN16_ENDIAN,
            "upstream_sample_rate": UPSTREAM_SAMPLE_RATES[UPSTREAM_CODEC],
            "session_idle_timeout_seconds": SESSION_IDLE_TIMEOUT_SECONDS,
            "output_dir": str(OUTPUT_DIR),
            "sessions_output_dir": str(SESSIONS_OUTPUT_DIR),
            "current_text_filename": CURRENT_TEXT_FILENAME,
            "listener_running": service_state["listener_running"],
            "listener_sockname": service_state["listener_sockname"],
            "active_sessions_count": len(active_sessions),
            "transcribing_session_key": service_state["transcribing_session_key"],
            "active_sessions": [
                {
                    "session_key": session_state["session_key"],
                    "session_id": session_state["session_id"],
                    "source": format_source(session_state["source"]),
                    "ssrc": session_state["ssrc"],
                    "session_started_at": session_state["session_started_at"],
                    "media_encoding": session_state["media_encoding"],
                    "media_sample_rate": session_state["media_sample_rate"],
                    "current_text_path": str(session_state["current_text_path"]),
                    "last_packet_at": session_state["last_packet_at_iso"],
                    "buffer_seconds": session_buffer_seconds(session_state),
                    "packets_received": session_state["packets_received"],
                    "bytes_received": session_state["bytes_received"],
                    "packet_gaps": session_state["packet_gaps"],
                    "out_of_order": session_state["out_of_order"],
                    "payload_type": session_state["payload_type"],
                    "last_transcription_duration_ms": session_state["last_transcription_duration_ms"],
                    "last_transcription_finished_at": session_state["last_transcription_finished_at"],
                    "last_speech_seconds_after_vad": session_state["last_speech_seconds_after_vad"],
                    "last_transcript_text": session_state["last_transcript_text"],
                }
                for session_state in active_sessions
            ],
            "total_packets_received": service_state["total_packets_received"],
            "total_bytes_received": service_state["total_bytes_received"],
            "total_rtp_parse_errors": service_state["total_rtp_parse_errors"],
            "total_sessions_started": service_state["total_sessions_started"],
            "total_sessions_completed": service_state["total_sessions_completed"],
            "warnings": runtime["warnings"],
        }
    )
