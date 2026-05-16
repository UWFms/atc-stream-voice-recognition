from __future__ import annotations

import audioop
import tempfile
import unittest
from pathlib import Path

import numpy as np

import app.main as root_app


def build_rtp_packet(
    payload: bytes,
    sequence: int = 1,
    timestamp: int = 160,
    ssrc: int = 1234,
    payload_type: int = 96,
) -> bytes:
    header = bytearray(12)
    header[0] = 0x80
    header[1] = payload_type & 0x7F
    header[2:4] = sequence.to_bytes(2, "big")
    header[4:8] = timestamp.to_bytes(4, "big")
    header[8:12] = ssrc.to_bytes(4, "big")
    return bytes(header) + payload


class RTPMicroserviceTests(unittest.TestCase):
    def test_build_session_key_uses_source_and_ssrc(self) -> None:
        session_key = root_app.build_session_key(("127.0.0.1", 4000), 777)
        self.assertEqual(session_key, "127.0.0.1:4000:777")

    def test_build_session_id_is_human_readable(self) -> None:
        session_id = root_app.build_session_id(
            ("127.0.0.1", 4000),
            777,
            "2026-05-12T13:15:19.637464Z",
        )
        self.assertEqual(
            session_id,
            "src-127_0_0_1-p4000-ssrc-777-t20260512T131519_637464Z",
        )

    def test_parse_rtp_packet_extracts_payload(self) -> None:
        payload = b"\x01\x02\x03\x04"
        packet_bytes = build_rtp_packet(payload, sequence=77, timestamp=320, ssrc=55)

        packet = root_app.parse_rtp_packet(packet_bytes)

        self.assertEqual(packet.sequence, 77)
        self.assertEqual(packet.timestamp, 320)
        self.assertEqual(packet.ssrc, 55)
        self.assertEqual(packet.payload, payload)

    def test_decode_linear16_payload_little_endian(self) -> None:
        pcm16 = np.array([0, 1000, -1000], dtype="<i2")

        decoded, next_state = root_app.decode_linear16_payload(
            pcm16.tobytes(),
            source_rate=root_app.SAMPLE_RATE,
            byteorder="little",
        )

        self.assertIsNone(next_state)
        self.assertEqual(decoded.shape[0], 3)
        self.assertAlmostEqual(float(decoded[1]), 1000 / 32768.0, places=5)
        self.assertAlmostEqual(float(decoded[2]), -1000 / 32768.0, places=5)

    def test_decode_ulaw_payload_resamples_to_16k(self) -> None:
        pcm16 = (np.arange(160, dtype=np.int16) - 80).astype("<i2").tobytes()
        ulaw = audioop.lin2ulaw(pcm16, 2)

        decoded, next_state = root_app.decode_ulaw_payload(ulaw, None)

        self.assertIsNotNone(next_state)
        self.assertGreaterEqual(decoded.shape[0], 319)
        self.assertLessEqual(decoded.shape[0], 321)

    def test_append_audio_chunk_trims_to_max_samples(self) -> None:
        current = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        incoming = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        updated = root_app.append_audio_chunk(current, incoming, max_samples=4)

        np.testing.assert_array_equal(
            updated,
            np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32),
        )

    def test_clean_transcript_text_removes_known_subtitle_phrases(self) -> None:
        source_text = (
            "Редактор субтитров А.Семкин Корректор А.Егорова "
            "Субтитры сделал DimaTorzok"
        )

        cleaned_text = root_app.clean_transcript_text(source_text)

        self.assertEqual(cleaned_text, "")

    def test_clean_transcript_text_keeps_regular_text(self) -> None:
        source_text = "Киров до 5 декабря 1934 года."

        cleaned_text = root_app.clean_transcript_text(source_text)

        self.assertEqual(cleaned_text, source_text)

    def test_write_transcript_outputs_updates_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            current_path = temp_dir / "current_buffer.txt"
            updates_path = temp_dir / "buffer_updates.jsonl"
            session_state = root_app.create_session_state(
                session_id="session-1",
                session_key="127.0.0.1:4000:1",
                source=("127.0.0.1", 4000),
                ssrc=1,
                media_encoding="ulaw",
                media_sample_rate=8000,
            )
            session_state["current_text_path"] = current_path
            session_state["session_updates_path"] = updates_path

            root_app.write_transcript_outputs(session_state, "Привет мир")
            root_app.write_transcript_outputs(session_state, "Привет мир")

            self.assertEqual(current_path.read_text(encoding="utf-8"), "Привет мир")
            updates = root_app.read_session_updates(temp_dir)
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0]["update_id"], 1)
            self.assertEqual(updates[0]["text"], "Привет мир")

    def test_read_session_updates_respects_after_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            session_state = root_app.create_session_state(
                session_id="session-3",
                session_key="127.0.0.1:4000:3",
                source=("127.0.0.1", 4000),
                ssrc=3,
                media_encoding="ulaw",
                media_sample_rate=8000,
            )
            session_state["current_text_path"] = temp_dir / "current_buffer.txt"
            session_state["session_updates_path"] = temp_dir / "buffer_updates.jsonl"

            root_app.write_transcript_outputs(session_state, "Первый фрагмент")
            root_app.write_transcript_outputs(session_state, "Второй фрагмент")

            updates = root_app.read_session_updates(temp_dir, after_id=1)
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0]["update_id"], 2)
            self.assertEqual(updates[0]["text"], "Второй фрагмент")

    def test_end_session_clears_current_file_and_updates_meta(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            current_path = temp_dir / "current_buffer.txt"
            meta_path = temp_dir / "session_info.json"
            updates_path = temp_dir / "buffer_updates.jsonl"
            service_state = root_app.create_service_state()
            session_state = root_app.create_session_state(
                session_id="session-2",
                session_key="127.0.0.1:4000:2",
                source=("127.0.0.1", 4000),
                ssrc=2,
                media_encoding="ulaw",
                media_sample_rate=8000,
            )
            session_state["current_text_path"] = current_path
            session_state["session_meta_path"] = meta_path
            session_state["session_updates_path"] = updates_path
            session_state["audio_buffer"] = np.ones(root_app.SAMPLE_RATE, dtype=np.float32)
            service_state["sessions"][session_state["session_key"]] = session_state

            root_app.atomic_write_text(current_path, "текущий текст")
            root_app.end_session(
                service_state=service_state,
                session_key=session_state["session_key"],
                reason="idle_timeout_15",
            )

            self.assertEqual(current_path.read_text(encoding="utf-8"), "")
            self.assertEqual(service_state["sessions"], {})
            self.assertIn('"session_ended_at":', meta_path.read_text(encoding="utf-8"))

    def test_handle_rtp_datagram_creates_two_sessions_for_same_source_and_different_ssrc(self) -> None:
        service_state = root_app.create_service_state()
        source = ("127.0.0.1", 4000)
        packet_one = build_rtp_packet(b"\x00" * 160, ssrc=101, payload_type=0)
        packet_two = build_rtp_packet(b"\x00" * 160, ssrc=202, payload_type=0)

        root_app.handle_rtp_datagram(service_state, packet_one, source)
        root_app.handle_rtp_datagram(service_state, packet_two, source)

        self.assertEqual(len(service_state["sessions"]), 2)
        self.assertIn("127.0.0.1:4000:101", service_state["sessions"])
        self.assertIn("127.0.0.1:4000:202", service_state["sessions"])

    def test_is_session_metadata_active_requires_same_session_id(self) -> None:
        service_state = root_app.create_service_state()
        session_state = root_app.create_session_state(
            session_id="active-session",
            session_key="127.0.0.1:4000:101",
            source=("127.0.0.1", 4000),
            ssrc=101,
            media_encoding="ulaw",
            media_sample_rate=8000,
        )
        service_state["sessions"][session_state["session_key"]] = session_state

        old_metadata = {
            "session_id": "ended-session",
            "session_key": "127.0.0.1:4000:101",
        }
        active_metadata = {
            "session_id": "active-session",
            "session_key": "127.0.0.1:4000:101",
        }

        self.assertFalse(root_app.is_session_metadata_active(service_state, old_metadata))
        self.assertTrue(root_app.is_session_metadata_active(service_state, active_metadata))


if __name__ == "__main__":
    unittest.main()
