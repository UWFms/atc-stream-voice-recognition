const sessionSelect = document.getElementById("session-select");
const clearButton = document.getElementById("clear-button");
const transcriptArea = document.getElementById("transcript-area");
const statusLine = document.getElementById("status-line");
const statusChip = document.getElementById("session-status-chip");

const metaSessionId = document.getElementById("meta-session-id");
const metaSource = document.getElementById("meta-source");
const metaSsrc = document.getElementById("meta-ssrc");
const metaCodec = document.getElementById("meta-codec");
const metaStarted = document.getElementById("meta-started");
const metaEnded = document.getElementById("meta-ended");

let selectedSessionId = "";
let sessionsMap = new Map();
let sessionUiState = new Map();
let sessionsPollTimer = null;
let bufferPollTimer = null;

function formatSessionOption(session) {
  const state = session.active ? "Активна" : "Завершена";
  const source = session.source || "unknown-source";
  return `${state} | ${source} | ssrc=${session.ssrc}`;
}

function setStatus(message) {
  statusLine.textContent = message;
}

function setStatusChip(isActive, hasSession) {
  if (!hasSession) {
    statusChip.textContent = "Нет данных";
    statusChip.className = "status-chip ended";
    return;
  }

  statusChip.textContent = isActive ? "Активная сессия" : "Завершённая сессия";
  statusChip.className = isActive ? "status-chip active" : "status-chip ended";
}

function setMetaValue(element, value) {
  element.textContent = value || "—";
}

function renderSessionMeta(session) {
  if (!session) {
    setStatusChip(false, false);
    setMetaValue(metaSessionId, "");
    setMetaValue(metaSource, "");
    setMetaValue(metaSsrc, "");
    setMetaValue(metaCodec, "");
    setMetaValue(metaStarted, "");
    setMetaValue(metaEnded, "");
    return;
  }

  setStatusChip(Boolean(session.active), true);
  setMetaValue(metaSessionId, session.session_id);
  setMetaValue(metaSource, session.source);
  setMetaValue(metaSsrc, session.ssrc != null ? String(session.ssrc) : "");
  setMetaValue(
    metaCodec,
    session.media_encoding && session.media_sample_rate
      ? `${session.media_encoding} / ${session.media_sample_rate} Hz`
      : session.media_encoding || ""
  );
  setMetaValue(metaStarted, session.session_started_at);
  setMetaValue(metaEnded, session.session_ended_at);
}

function appendRollingBuffer(existingText, currentBuffer) {
  const nextBuffer = currentBuffer.trim();
  if (!nextBuffer) {
    return existingText;
  }

  if (!existingText) {
    return nextBuffer;
  }

  if (existingText.endsWith(nextBuffer)) {
    return existingText;
  }

  const maxOverlap = Math.min(existingText.length, nextBuffer.length);
  for (let overlapLength = maxOverlap; overlapLength > 0; overlapLength -= 1) {
    const existingTail = existingText.slice(-overlapLength);
    const nextHead = nextBuffer.slice(0, overlapLength);
    if (existingTail === nextHead) {
      return existingText + nextBuffer.slice(overlapLength);
    }
  }

  return `${existingText}\n${nextBuffer}`;
}

function ensureSessionUiState(sessionId) {
  if (!sessionUiState.has(sessionId)) {
    sessionUiState.set(sessionId, {
      accumulatedText: "",
      lastUpdateId: 0,
    });
  }
  return sessionUiState.get(sessionId);
}

async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return await response.json();
}

async function refreshSessions() {
  try {
    const payload = await fetchJson("/api/sessions");
    const sessions = payload.sessions || [];
    const previousSelectedId = selectedSessionId;

    sessionsMap = new Map();
    sessionSelect.innerHTML = "";

    if (sessions.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "Сессий пока нет";
      sessionSelect.appendChild(option);
      selectedSessionId = "";
      transcriptArea.value = "";
      renderSessionMeta(null);
      setStatus("Сервис работает, но сессий пока нет.");
      return;
    }

    for (const session of sessions) {
      sessionsMap.set(session.session_id, session);
      ensureSessionUiState(session.session_id);
      const option = document.createElement("option");
      option.value = session.session_id;
      option.textContent = formatSessionOption(session);
      sessionSelect.appendChild(option);
    }

    if (previousSelectedId && sessionsMap.has(previousSelectedId)) {
      selectedSessionId = previousSelectedId;
    } else if (!selectedSessionId || !sessionsMap.has(selectedSessionId)) {
      selectedSessionId = sessions[0].session_id;
    }

    sessionSelect.value = selectedSessionId;
    transcriptArea.value = ensureSessionUiState(selectedSessionId).accumulatedText;
    renderSessionMeta(sessionsMap.get(selectedSessionId));
    setStatus(`Найдено сессий: ${sessions.length}.`);
  } catch (error) {
    setStatus(`Не удалось загрузить список сессий: ${error}`);
  }
}

async function refreshCurrentBuffer() {
  if (!selectedSessionId) {
    return;
  }

  try {
    const uiState = ensureSessionUiState(selectedSessionId);
    const payload = await fetchJson(
      `/api/sessions/${encodeURIComponent(selectedSessionId)}/updates?after_id=${uiState.lastUpdateId}`
    );
    const updates = payload.updates || [];

    for (const update of updates) {
      uiState.accumulatedText = appendRollingBuffer(
        uiState.accumulatedText,
        update.text || ""
      );
      uiState.lastUpdateId = Number(update.update_id || uiState.lastUpdateId);
    }

    transcriptArea.value = uiState.accumulatedText;
    transcriptArea.scrollTop = transcriptArea.scrollHeight;

    const session = sessionsMap.get(selectedSessionId);
    if (session) {
      session.active = payload.active;
      session.last_update_id = payload.last_update_id;
      renderSessionMeta(session);
    }

    setStatus(
      `Сессия ${selectedSessionId}. active=${payload.active ? "yes" : "no"}. new_updates=${updates.length}. last_update_id=${payload.last_update_id}.`
    );
  } catch (error) {
    setStatus(`Не удалось загрузить обновления текста: ${error}`);
  }
}

function startPolling() {
  if (sessionsPollTimer !== null) {
    clearInterval(sessionsPollTimer);
  }
  if (bufferPollTimer !== null) {
    clearInterval(bufferPollTimer);
  }

  sessionsPollTimer = setInterval(refreshSessions, 3000);
  bufferPollTimer = setInterval(refreshCurrentBuffer, 1000);
}

sessionSelect.addEventListener("change", () => {
  selectedSessionId = sessionSelect.value;
  transcriptArea.value = ensureSessionUiState(selectedSessionId).accumulatedText;
  renderSessionMeta(sessionsMap.get(selectedSessionId));
  setStatus(`Выбрана сессия ${selectedSessionId}.`);
  refreshCurrentBuffer();
});

clearButton.addEventListener("click", () => {
  if (selectedSessionId) {
    const uiState = ensureSessionUiState(selectedSessionId);
    uiState.accumulatedText = "";
  }
  transcriptArea.value = "";
  setStatus("Текстовый блок очищен вручную.");
});

async function init() {
  await refreshSessions();
  await refreshCurrentBuffer();
  startPolling();
}

init();
