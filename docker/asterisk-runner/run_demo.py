import base64
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from websocket import WebSocket, WebSocketConnectionClosedException, create_connection


ARI_BASE_URL = os.getenv("ASTERISK_ARI_BASE_URL", "http://asterisk:8088/ari").rstrip("/")
ARI_USERNAME = os.getenv("ASTERISK_ARI_USERNAME", "voice-stream")
ARI_PASSWORD = os.getenv("ASTERISK_ARI_PASSWORD", "voice-stream-secret")
ARI_APP = os.getenv("ASTERISK_ARI_APP", "voice-stream-demo")
EXTERNAL_HOST = os.getenv("ASTERISK_EXTERNAL_HOST", "asr:5004")
EXTERNAL_FORMAT = os.getenv("ASTERISK_EXTERNAL_FORMAT", "ulaw")
EXTERNAL_TRANSPORT = os.getenv("ASTERISK_EXTERNAL_TRANSPORT", "udp")
EXTERNAL_ENCAPSULATION = os.getenv("ASTERISK_EXTERNAL_ENCAPSULATION", "rtp")
EXTERNAL_CONNECTION_TYPE = os.getenv("ASTERISK_EXTERNAL_CONNECTION_TYPE", "client")
PLAYBACK_MEDIA = os.getenv("ASTERISK_PLAYBACK_MEDIA", "sound:test")
PLAYBACK_LANGUAGE = os.getenv("ASTERISK_PLAYBACK_LANGUAGE", "recordings")
STARTUP_TIMEOUT_SECONDS = float(os.getenv("ASTERISK_STARTUP_TIMEOUT_SECONDS", "90"))
POST_PLAYBACK_WAIT_SECONDS = float(os.getenv("ASTERISK_POST_PLAYBACK_WAIT_SECONDS", "70"))


def log(message: str) -> None:
    print(f"[asterisk-runner] {message}", flush=True)


def build_auth_header() -> str:
    token = base64.b64encode(f"{ARI_USERNAME}:{ARI_PASSWORD}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def build_ws_url() -> str:
    if ARI_BASE_URL.startswith("https://"):
        base = "wss://" + ARI_BASE_URL[len("https://") :]
    elif ARI_BASE_URL.startswith("http://"):
        base = "ws://" + ARI_BASE_URL[len("http://") :]
    else:
        base = ARI_BASE_URL

    query = urllib.parse.urlencode(
        {
            "app": ARI_APP,
            "api_key": f"{ARI_USERNAME}:{ARI_PASSWORD}",
        }
    )
    return f"{base}/events?{query}"


def ari_request(
    method: str,
    path: str,
    *,
    params: dict[str, str] | None = None,
    body: dict[str, object] | None = None,
) -> object:
    query = ""
    if params:
        query = "?" + urllib.parse.urlencode(params)

    url = f"{ARI_BASE_URL}/{path.lstrip('/')}{query}"
    payload = None
    headers = {
        "Accept": "application/json",
        "Authorization": build_auth_header(),
    }
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(url, data=payload, method=method, headers=headers)

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed: {exc.code} {error_body}") from exc

    if not raw:
        return None

    text = raw.decode("utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def wait_for_ari() -> None:
    deadline = time.time() + STARTUP_TIMEOUT_SECONDS
    while time.time() < deadline:
        try:
            info = ari_request("GET", "/asterisk/info")
            log(f"ARI is ready: {info}")
            return
        except Exception as exc:
            log(f"Waiting for ARI: {exc}")
            time.sleep(2)

    raise TimeoutError("Asterisk ARI did not become ready in time")


def websocket_reader(
    ws: WebSocket,
    stop_event: threading.Event,
    event_queue: queue.Queue[dict[str, object]],
) -> None:
    while not stop_event.is_set():
        try:
            payload = ws.recv()
        except WebSocketConnectionClosedException:
            return
        except Exception:
            return

        if not payload:
            continue

        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue

        if isinstance(event, dict):
            event_queue.put(event)


def open_stasis_websocket() -> tuple[
    WebSocket,
    threading.Event,
    threading.Thread,
    queue.Queue[dict[str, object]],
]:
    ws_url = build_ws_url()
    ws = create_connection(ws_url, subprotocols=["ari"], timeout=30)
    stop_event = threading.Event()
    event_queue: queue.Queue[dict[str, object]] = queue.Queue()
    reader_thread = threading.Thread(
        target=websocket_reader,
        args=(ws, stop_event, event_queue),
        daemon=True,
    )
    reader_thread.start()
    log(f"Connected ARI WebSocket for app {ARI_APP}: {ws_url}")
    return ws, stop_event, reader_thread, event_queue


def create_external_media_channel() -> str:
    response = ari_request(
        "POST",
        "/channels/externalMedia",
        params={
            "app": ARI_APP,
            "external_host": EXTERNAL_HOST,
            "format": EXTERNAL_FORMAT,
            "transport": EXTERNAL_TRANSPORT,
            "encapsulation": EXTERNAL_ENCAPSULATION,
            "connection_type": EXTERNAL_CONNECTION_TYPE,
        },
    )
    if not isinstance(response, dict) or "id" not in response:
        raise RuntimeError(f"Unexpected external media response: {response!r}")
    channel_id = str(response["id"])
    log(f"Created external media channel: {channel_id}")
    return channel_id


def create_bridge() -> str:
    response = ari_request(
        "POST",
        "/bridges",
        params={
            "type": "mixing",
            "name": "voice-stream-demo-bridge",
        },
    )
    if not isinstance(response, dict) or "id" not in response:
        raise RuntimeError(f"Unexpected bridge response: {response!r}")
    bridge_id = str(response["id"])
    log(f"Created bridge: {bridge_id}")
    return bridge_id


def add_channel_to_bridge(bridge_id: str, channel_id: str) -> None:
    ari_request(
        "POST",
        f"/bridges/{bridge_id}/addChannel",
        params={"channel": channel_id},
    )
    log(f"Added channel to bridge: bridge={bridge_id}, channel={channel_id}")


def wait_for_stasis_channel(
    event_queue: queue.Queue[dict[str, object]],
    channel_id: str,
    timeout_seconds: float = 10.0,
) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        timeout_left = max(0.1, deadline - time.time())
        try:
            event = event_queue.get(timeout=timeout_left)
        except queue.Empty:
            continue

        event_type = str(event.get("type", ""))
        channel = event.get("channel")
        if not isinstance(channel, dict):
            continue

        if str(channel.get("id")) != channel_id:
            continue

        if event_type == "StasisStart":
            log(f"External media channel entered Stasis: {channel_id}")
            return

    raise TimeoutError(
        f"External media channel {channel_id} did not enter Stasis in time"
    )


def wait_for_playback_finished(
    event_queue: queue.Queue[dict[str, object]],
    playback_id: str,
    timeout_seconds: float,
) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        timeout_left = max(0.1, deadline - time.time())
        try:
            event = event_queue.get(timeout=timeout_left)
        except queue.Empty:
            continue

        if str(event.get("type", "")) != "PlaybackFinished":
            continue

        playback = event.get("playback")
        if not isinstance(playback, dict):
            continue

        if str(playback.get("id")) != playback_id:
            continue

        log(f"Playback finished: {playback_id}")
        return True

    return False


def start_bridge_playback(bridge_id: str) -> str | None:
    params = {"media": PLAYBACK_MEDIA}
    if PLAYBACK_LANGUAGE.strip():
        params["lang"] = PLAYBACK_LANGUAGE.strip()

    response = ari_request(
        "POST",
        f"/bridges/{bridge_id}/play",
        params=params,
    )
    if isinstance(response, dict) and "id" in response:
        playback_id = str(response["id"])
        log(f"Started bridge playback: {playback_id}")
        return playback_id

    log(f"Started bridge playback without id payload: {response!r}")
    return None


def delete_channel(channel_id: str) -> None:
    try:
        ari_request("DELETE", f"/channels/{channel_id}")
        log(f"Deleted channel: {channel_id}")
    except Exception as exc:
        log(f"Failed to delete channel {channel_id}: {exc}")


def delete_bridge(bridge_id: str) -> None:
    try:
        ari_request("DELETE", f"/bridges/{bridge_id}")
        log(f"Deleted bridge: {bridge_id}")
    except Exception as exc:
        log(f"Failed to delete bridge {bridge_id}: {exc}")


def main() -> int:
    bridge_id: str | None = None
    channel_id: str | None = None
    ws: WebSocket | None = None
    ws_stop_event: threading.Event | None = None
    event_queue: queue.Queue[dict[str, object]] | None = None

    try:
        wait_for_ari()
        ws, ws_stop_event, _, event_queue = open_stasis_websocket()
        bridge_id = create_bridge()
        channel_id = create_external_media_channel()
        wait_for_stasis_channel(event_queue, channel_id)
        add_channel_to_bridge(bridge_id, channel_id)
        playback_id = start_bridge_playback(bridge_id)
        log(
            "Playback launched. Waiting so Asterisk can push RTP into the ASR service."
        )
        if playback_id is not None and event_queue is not None:
            playback_finished = wait_for_playback_finished(
                event_queue,
                playback_id,
                POST_PLAYBACK_WAIT_SECONDS,
            )
            if not playback_finished:
                log(
                    f"Playback did not finish within {POST_PLAYBACK_WAIT_SECONDS} seconds. Cleaning up demo session."
                )
        else:
            time.sleep(POST_PLAYBACK_WAIT_SECONDS)
        log("Demo playback finished")
        return 0
    except Exception as exc:
        log(f"Demo failed: {exc}")
        return 1
    finally:
        if ws_stop_event is not None:
            ws_stop_event.set()
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if channel_id:
            delete_channel(channel_id)
        if bridge_id:
            delete_bridge(bridge_id)


if __name__ == "__main__":
    sys.exit(main())
