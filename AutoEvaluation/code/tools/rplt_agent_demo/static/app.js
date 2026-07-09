const ui = {
  chatFeed: document.getElementById("chat-feed"),
  composer: document.getElementById("composer"),
  statusPill: document.getElementById("status-pill"),
  restartButton: document.getElementById("restart-button"),
  finishButton: document.getElementById("finish-button"),
};

const state = {
  sessionId: null,
  completed: false,
  loading: false,
  transcript: [],
  question: null,
  result: null,
};

function setLoading(flag) {
  state.loading = flag;
  ui.restartButton.disabled = flag;
  ui.finishButton.disabled = flag || state.completed || !state.sessionId;
  ui.composer.querySelectorAll("button").forEach((button) => {
    button.disabled = flag;
  });
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `Request failed: ${response.status}`);
  }
  return data;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function resultMarkup() {
  if (!state.result) {
    return "";
  }

  const prediction = state.result.model_prediction || {};
  const summary = state.result.summary || {};

  return `
    <div class="result-bubble">
      <div class="result-line"><strong>ESI:</strong> ESI ${escapeHtml(
        prediction.predicted_esi ?? "-",
      )}</div>
      <div class="result-line"><strong>Suggestion:</strong> ${escapeHtml(
        prediction.suggestion || "-",
      )}</div>
      <div class="result-line"><strong>Summary:</strong> ${escapeHtml(
        summary.sbar_summary || "Not available.",
      )}</div>
    </div>
  `;
}

function renderTranscript() {
  ui.chatFeed.innerHTML = "";
  state.transcript.forEach((item) => {
    const bubble = document.createElement("div");
    bubble.className = `message ${item.role}`;
    bubble.innerHTML = escapeHtml(item.content);
    ui.chatFeed.appendChild(bubble);
  });

  if (state.completed && state.result) {
    const wrapper = document.createElement("div");
    wrapper.innerHTML = resultMarkup();
    ui.chatFeed.appendChild(wrapper.firstElementChild);
  }

  ui.chatFeed.scrollTop = ui.chatFeed.scrollHeight;
}

function choiceButton(option, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "choice-button";
  button.textContent = option.label;
  button.addEventListener("click", () => onClick(option.value));
  return button;
}

function renderComposer() {
  ui.composer.innerHTML = "";
  if (!state.question || state.completed) {
    return;
  }

  const helper = document.createElement("p");
  helper.className = "helper-text";
  helper.textContent =
    state.question.helper || "Answer the current question to continue the triage chat.";
  ui.composer.appendChild(helper);

  if (state.question.kind === "choice") {
    const grid = document.createElement("div");
    grid.className = "option-grid";
    state.question.options.forEach((option) => {
      grid.appendChild(choiceButton(option, submitAnswer));
    });
    ui.composer.appendChild(grid);
    return;
  }

  const form = document.createElement("form");
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const input = form.querySelector("textarea, input");
    if (!input || input.value === "") {
      input?.focus();
      return;
    }
    const value = state.question.kind === "number" ? Number(input.value) : input.value.trim();
    submitAnswer(value);
  });

  if (state.question.kind === "textarea") {
    const textarea = document.createElement("textarea");
    textarea.name = "answer";
    textarea.placeholder = state.question.placeholder || "";
    form.appendChild(textarea);
  } else {
    const input = document.createElement("input");
    input.type = "number";
    input.name = "answer";
    input.min = state.question.min_value ?? 0;
    input.max = state.question.max_value ?? 10;
    input.step = state.question.step ?? 1;
    input.placeholder =
      state.question.feature_id === "age" ? "Enter age in years" : "Enter a number";
    form.appendChild(input);
  }

  const submit = document.createElement("button");
  submit.type = "submit";
  submit.className = "primary-button";
  submit.textContent = "Send";
  form.appendChild(submit);
  ui.composer.appendChild(form);
}

function renderStatus() {
  if (state.loading) {
    ui.statusPill.textContent = "Working on your answer...";
    return;
  }
  if (state.completed) {
    ui.statusPill.textContent = "Triage output generated.";
    return;
  }
  if (!state.question) {
    ui.statusPill.textContent = "Preparing the next question...";
    return;
  }
  ui.statusPill.textContent = "Chatbot Conversation";
}

function updateFromPayload(payload) {
  state.sessionId = payload.session_id;
  state.completed = payload.completed;
  state.transcript = payload.transcript || [];
  state.question = payload.question;
  state.result = payload.result;
  renderTranscript();
  renderComposer();
  renderStatus();
  ui.finishButton.disabled = state.loading || state.completed || !state.sessionId;
}

async function submitAnswer(value) {
  if (!state.sessionId || state.loading) {
    return;
  }
  setLoading(true);
  renderStatus();
  try {
    const payload = await api("/api/session/answer", {
      method: "POST",
      body: JSON.stringify({
        session_id: state.sessionId,
        value,
      }),
    });
    updateFromPayload(payload);
  } catch (error) {
    ui.statusPill.textContent = `Error: ${error.message}`;
  } finally {
    setLoading(false);
    renderStatus();
  }
}

async function startSession() {
  setLoading(true);
  state.completed = false;
  state.result = null;
  state.transcript = [];
  state.question = null;
  ui.chatFeed.innerHTML = "";
  ui.composer.innerHTML = "";
  ui.statusPill.textContent = "Starting triage session...";
  try {
    const payload = await api("/api/session/new", { method: "POST" });
    updateFromPayload(payload);
  } catch (error) {
    ui.statusPill.textContent = `Error: ${error.message}`;
  } finally {
    setLoading(false);
    renderStatus();
  }
}

async function finishNow() {
  if (!state.sessionId || state.loading || state.completed) {
    return;
  }
  setLoading(true);
  renderStatus();
  try {
    const payload = await api("/api/session/finish", {
      method: "POST",
      body: JSON.stringify({ session_id: state.sessionId }),
    });
    updateFromPayload(payload);
  } catch (error) {
    ui.statusPill.textContent = `Error: ${error.message}`;
  } finally {
    setLoading(false);
    renderStatus();
  }
}

ui.restartButton.addEventListener("click", startSession);
ui.finishButton.addEventListener("click", finishNow);

startSession();
