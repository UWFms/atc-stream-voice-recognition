from __future__ import annotations

import argparse
import audioop
import socket
import subprocess
import time
import wave
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Отправка одного или нескольких аудиофайлов как RTP-потоков в ingress сервиса.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--codec", choices=["slin16", "ulaw"], default="slin16")
    parser.add_argument("--packet-ms", type=int, default=20)
    parser.add_argument("--source-port", type=int, default=0)
    parser.add_argument(
        "--stream",
        action="append",
        required=True,
        help="Описание потока в формате path:ssrc[:session_name], например test.wav:101:test_call",
    )
    return parser.parse_args()


def load_audio_pcm16(audio_path: Path) -> tuple[bytes, int]:
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
    except wave.Error:
        completed = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Не удалось декодировать аудиофайл через ffmpeg: {audio_path}\n"
                f"{completed.stderr.decode('utf-8', errors='replace')}"
            )
        return completed.stdout, 16000

    if channels != 1:
        raise RuntimeError(f"Файл должен быть mono: {audio_path}")
    if sample_width != 2:
        raise RuntimeError(f"Файл должен быть PCM16: {audio_path}")

    return frames, sample_rate


def convert_audio_for_codec(
    pcm16_bytes: bytes,
    input_sample_rate: int,
    codec: str,
) -> tuple[bytes, int, int]:
    if codec == "slin16":
        target_sample_rate = 16000
        payload_type = 96
        if input_sample_rate != target_sample_rate:
            pcm16_bytes, _ = audioop.ratecv(
                pcm16_bytes,
                2,
                1,
                input_sample_rate,
                target_sample_rate,
                None,
            )
        return pcm16_bytes, target_sample_rate, payload_type

    target_sample_rate = 8000
    payload_type = 0
    if input_sample_rate != target_sample_rate:
        pcm16_bytes, _ = audioop.ratecv(
            pcm16_bytes,
            2,
            1,
            input_sample_rate,
            target_sample_rate,
            None,
        )
    ulaw_bytes = audioop.lin2ulaw(pcm16_bytes, 2)
    return ulaw_bytes, target_sample_rate, payload_type


def build_rtp_packet(
    payload: bytes,
    sequence: int,
    timestamp: int,
    ssrc: int,
    payload_type: int,
) -> bytes:
    header = bytearray(12)
    header[0] = 0x80
    header[1] = payload_type & 0x7F
    header[2:4] = sequence.to_bytes(2, "big")
    header[4:8] = timestamp.to_bytes(4, "big")
    header[8:12] = ssrc.to_bytes(4, "big")
    return bytes(header) + payload


def parse_stream_definition(stream_definition: str) -> tuple[Path, int, str]:
    parts = stream_definition.rsplit(":", 2)
    if len(parts) not in {2, 3}:
        raise RuntimeError(
            f"Неверный формат --stream={stream_definition!r}. Ожидается path:ssrc[:session_name]"
        )

    audio_path = Path(parts[0]).resolve()
    try:
        ssrc = int(parts[1])
    except ValueError as exc:
        raise RuntimeError(f"Неверный ssrc в {stream_definition!r}") from exc

    session_name = parts[2] if len(parts) == 3 else audio_path.stem
    return audio_path, ssrc, session_name


def main() -> None:
    args = parse_args()
    stream_states: list[dict[str, object]] = []

    for stream_definition in args.stream:
        audio_path, ssrc, session_name = parse_stream_definition(stream_definition)
        pcm16_bytes, input_sample_rate = load_audio_pcm16(audio_path)
        payload_bytes, stream_sample_rate, payload_type = convert_audio_for_codec(
            pcm16_bytes,
            input_sample_rate,
            args.codec,
        )
        samples_per_packet = int(stream_sample_rate * args.packet_ms / 1000)
        if samples_per_packet <= 0:
            raise RuntimeError("packet-ms слишком маленький")

        bytes_per_packet = samples_per_packet * 2 if args.codec == "slin16" else samples_per_packet
        stream_states.append(
            {
                "audio_path": audio_path,
                "ssrc": ssrc,
                "session_name": session_name,
                "payload_bytes": payload_bytes,
                "payload_type": payload_type,
                "samples_per_packet": samples_per_packet,
                "bytes_per_packet": bytes_per_packet,
                "sequence": 1,
                "timestamp": 0,
                "offset": 0,
                "finished": False,
            }
        )

    print(
        f"Sending {len(stream_states)} RTP streams to {args.host}:{args.port}, "
        f"codec={args.codec}, packet_ms={args.packet_ms}, source_port={args.source_port or 'auto'}"
    )
    for stream_state in stream_states:
        print(
            f"  session_name={stream_state['session_name']} path={stream_state['audio_path']} ssrc={stream_state['ssrc']}",
            flush=True,
        )

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if args.source_port > 0:
        sock.bind(("0.0.0.0", args.source_port))

    try:
        active_streams = len(stream_states)
        while active_streams > 0:
            for stream_state in stream_states:
                if stream_state["finished"]:
                    continue

                payload_bytes = stream_state["payload_bytes"]
                offset = stream_state["offset"]
                bytes_per_packet = stream_state["bytes_per_packet"]
                chunk = payload_bytes[offset : offset + bytes_per_packet]
                if not chunk:
                    stream_state["finished"] = True
                    active_streams -= 1
                    continue

                packet = build_rtp_packet(
                    payload=chunk,
                    sequence=stream_state["sequence"],
                    timestamp=stream_state["timestamp"],
                    ssrc=stream_state["ssrc"],
                    payload_type=stream_state["payload_type"],
                )
                sock.sendto(packet, (args.host, args.port))

                stream_state["offset"] = offset + bytes_per_packet
                stream_state["sequence"] = (stream_state["sequence"] + 1) & 0xFFFF
                stream_state["timestamp"] = (
                    stream_state["timestamp"] + stream_state["samples_per_packet"]
                ) & 0xFFFFFFFF

            time.sleep(args.packet_ms / 1000.0)
    finally:
        sock.close()

    print("RTP send completed")


if __name__ == "__main__":
    main()
