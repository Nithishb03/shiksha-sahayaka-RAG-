const $ = (selector) => document.querySelector(selector);

let mediaRecorder = null;
let recordedChunks = [];
let pendingImage = null;

function getRecordingMimeType() {
  if (!window.MediaRecorder) {
    return "";
  }

  const preferredTypes = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
    "audio/ogg",
  ];
  return preferredTypes.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function appendMessage(text, type = "bot", variant = "") {
  const conversation = $("#conversation");
  const welcome = $("#welcome");
  if (welcome) {
    welcome.hidden = true;
  }

  const row = document.createElement("div");
  row.className = `message-row ${type}`;

  const bubble = document.createElement("div");
  bubble.className = `message ${type}${variant ? ` ${variant}` : ""}`;
  bubble.textContent = text;

  row.appendChild(bubble);
  conversation.appendChild(row);
  conversation.scrollTop = conversation.scrollHeight;
  return row;
}

function appendAudio(src) {
  if (!src) {
    return;
  }

  const row = appendMessage("", "bot", "status");
  const bubble = row.querySelector(".message");
  bubble.textContent = "";
  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = src;
  bubble.appendChild(audio);
}

function showTyping() {
  const row = appendMessage("", "bot");
  row.id = "typingLoader";
  row.querySelector(".message").appendChild(Object.assign(document.createElement("div"), {
    className: "loader",
  }));
}

function removeTyping() {
  const loader = $("#typingLoader");
  if (loader) {
    loader.remove();
  }
}

function setBusy(isBusy) {
  const send = $("#sendBtn");
  const attach = $("#attachBtn");
  const mic = $("#micBtn");
  if (send) send.disabled = isBusy;
  if (attach) attach.disabled = isBusy;
  // Only adjust mic if the element exists (UI may not include it)
  if (mic) mic.disabled = isBusy && !mic.classList.contains("recording");
}

function setFileStatus(text, isError = false) {
  const status = $("#fileStatus");
  status.textContent = text;
  status.hidden = false;
  status.classList.toggle("error", isError);
}

function autosize(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 150)}px`;
}

function showResponse(data) {
  appendMessage(data.text || "No response returned.", "bot");
  if (data.voice) {
    appendAudio(data.voice);
  }
}

async function sendMessage(text) {
  appendMessage(text, "user");
  showTyping();
  setBusy(true);

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json().catch(() => ({}));
    removeTyping();

    if (!response.ok || data.error) {
      appendMessage(data.error || "The server could not answer that request.", "bot", "error");
      return;
    }

    showResponse(data);
  } catch (error) {
    removeTyping();
    appendMessage("Unable to reach the server. Please check that Flask is running.", "bot", "error");
    console.error(error);
  } finally {
    setBusy(false);
  }
}

async function uploadPdf(file) {
  setBusy(true);
  setFileStatus(`Uploading ${file.name}...`);
  const uploadStatusRow = appendMessage("Uploading and indexing your PDF notes. This can take a moment.", "bot", "status");
  showTyping();

  try {
    if (!file || !file.size) {
      throw new Error("The selected PDF is empty or the browser could not read it.");
    }

    // XMLHttpRequest exposes upload progress and distinguishes HTTP errors
    // from browser/network failures (which fetch reports only as TypeError).
    const { response, data } = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/ingest", true);
      xhr.timeout = 90000;
      xhr.withCredentials = true;
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable) {
          const percent = Math.round((event.loaded / event.total) * 100);
          setFileStatus(`Uploading ${file.name}: ${percent}%`);
        }
      });
      xhr.addEventListener("load", () => {
        let payload = {};
        try { payload = JSON.parse(xhr.responseText || "{}"); } catch (_) {}
        resolve({ response: { ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status }, data: payload });
      });
      xhr.addEventListener("error", () => reject(new Error(
        "The browser could not connect to the upload endpoint. Check your connection, then retry."
      )));
      xhr.addEventListener("timeout", () => reject(new Error(
        "The PDF upload timed out after 90 seconds. Try a smaller PDF or a more stable connection."
      )));
      xhr.addEventListener("abort", () => reject(new Error("The PDF upload was cancelled.")));
      const formData = new FormData();
      formData.append("file", file, file.name);
      xhr.send(formData);
    });
    removeTyping();

    if (!response.ok || data.error) {
      const message = data.error || `PDF upload failed (HTTP ${response.status}).`;
      setFileStatus(message, true);
      const statusBubble = uploadStatusRow.querySelector(".message");
      if (statusBubble) {
        statusBubble.textContent = message;
        statusBubble.classList.add("error");
      }
      return;
    }

    const count = data.count || 0;
    const documentName = data.document || file.name;
    const statusBubble = uploadStatusRow.querySelector(".message");
    if (statusBubble) {
      statusBubble.textContent = count > 0
        ? `Indexed ${count} text chunks from ${documentName}. You can now ask questions.`
        : `No readable text was found in ${documentName}. Please try a text-based PDF.`;
      if (count <= 0) statusBubble.classList.add("error");
    }
    // Hide the persistent file status after upload (user requested it removed)
    const fileStatusEl = $("#fileStatus");
    if (fileStatusEl) {
      fileStatusEl.hidden = true;
    }

    // Remove any existing Back button, then add a Back button that returns to the welcome/home view
    const existingBack = $("#backBtn");
    if (existingBack) {
      existingBack.remove();
    }

    const backBtn = document.createElement("button");
    backBtn.id = "backBtn";
    backBtn.className = "tool-button";
    backBtn.type = "button";
    backBtn.textContent = "Back";
    backBtn.title = "Back to home";
    backBtn.addEventListener("click", async () => {
      await fetch("/chat/clear", { method: "POST" }).catch(() => {});
      pendingImage = null;
      $("#conversation").innerHTML = '<section id="welcome" class="welcome"><h2>Ask from your notes</h2><p>Upload a PDF or image. I will use your study material when it is available.</p></section>';
      if (fileStatusEl) fileStatusEl.hidden = true;
      backBtn.remove();
    });

    // Place the Back button in the header actions for easy access
    const headerActions = document.querySelector('.header-actions');
    if (headerActions) {
      headerActions.appendChild(backBtn);
    }
  } catch (error) {
    removeTyping();
    const detail = error && error.message ? error.message : "Unknown browser upload error.";
    setFileStatus(detail, true);
    const statusBubble = uploadStatusRow.querySelector(".message");
    if (statusBubble) {
      statusBubble.textContent = detail;
      statusBubble.classList.add("error");
    }
    console.error("PDF upload failed:", error);
  } finally {
    setBusy(false);
    $("#fileInput").value = "";
  }
}

async function sendImageMessage(file, question) {
  appendMessage(`[Image] ${question}`, "user");
  showTyping();
  setBusy(true);

  try {
    const formData = new FormData();
    formData.append("image", file);
    formData.append("text", question);
    const response = await fetch("/chat", { method: "POST", body: formData });
    const data = await response.json().catch(() => ({}));
    removeTyping();

    if (!response.ok || data.error) {
      appendMessage(data.error || "Image analysis failed.", "bot", "error");
      return;
    }

    showResponse(data);
  } catch (error) {
    removeTyping();
    appendMessage("Image upload failed. Please check the server.", "bot", "error");
    console.error(error);
  } finally {
    setBusy(false);
  }
}

function stageImage(file) {
  pendingImage = file;
  setFileStatus(`${file.name} is ready. Enter a question, then send it.`);
  $("#fileInput").value = "";
  $("#messageInput").focus();
}

function handleFile(file) {
  if (!file) {
    return;
  }

  if (file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
    uploadPdf(file);
    return;
  }

  if (file.type.startsWith("image/")) {
    stageImage(file);
    return;
  }

  setFileStatus("Please upload a PDF or image file.", true);
}

async function sendAudio(blob) {
  appendMessage("[Voice question]", "user");
  showTyping();
  setBusy(true);

  try {
    const formData = new FormData();
    formData.append("audio", blob, "voice.webm");
    const response = await fetch("/chat", { method: "POST", body: formData });
    const data = await response.json().catch(() => ({}));
    removeTyping();

    if (!response.ok || data.error) {
      appendMessage(data.error || "Voice processing failed.", "bot", "error");
      return;
    }

    if (data.transcription) {
      appendMessage(`Transcription: ${data.transcription}`, "bot", "status");
    }
    showResponse(data);
  } catch (error) {
    removeTyping();
    appendMessage("Voice upload failed. Please check microphone permission and server status.", "bot", "error");
    console.error(error);
  } finally {
    setBusy(false);
  }
}

async function toggleRecording() {
  const micBtn = $("#micBtn");
  // If the UI does not include a mic button, abort gracefully.
  if (!micBtn) {
    appendMessage("Microphone UI is disabled.", "bot", "error");
    return;
  }

  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    micBtn.classList.remove("recording");
    micBtn.innerHTML = '<i class="fa-solid fa-microphone"></i>';
    setFileStatus("Processing voice question...");
    return;
  }

  if (!window.isSecureContext) {
    appendMessage("Microphone recording needs a secure browser context. Open the app as http://127.0.0.1:5000 on this computer, or use HTTPS if you open it from another device.", "bot", "error");
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    appendMessage("This browser does not expose microphone recording here. Try Chrome or Edge, and open the app from http://127.0.0.1:5000 instead of a LAN IP.", "bot", "error");
    return;
  }

  if (!window.MediaRecorder) {
    appendMessage("This browser can access the microphone but cannot record audio with MediaRecorder. Please use Chrome or Edge.", "bot", "error");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = getRecordingMimeType();
    if (!mimeType) {
      stream.getTracks().forEach((track) => track.stop());
      appendMessage("This browser does not support a recording format the server can receive. Please use Chrome or Edge.", "bot", "error");
      return;
    }

    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream, { mimeType });

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size > 0) {
        recordedChunks.push(event.data);
      }
    });

    mediaRecorder.addEventListener("stop", () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(recordedChunks, { type: mimeType });
      sendAudio(blob);
    });

    mediaRecorder.start();
    micBtn.classList.add("recording");
    micBtn.innerHTML = '<i class="fa-solid fa-stop"></i>';
    setFileStatus("Recording... tap the stop button when finished.");
  } catch (error) {
    appendMessage("Microphone permission was denied or unavailable.", "bot", "error");
    console.error(error);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const form = $("#chatForm");
  const input = $("#messageInput");
  const fileInput = $("#fileInput");

  input.addEventListener("input", () => autosize(input));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text) {
      return;
    }
    input.value = "";
    autosize(input);
    if (pendingImage) {
      const image = pendingImage;
      pendingImage = null;
      setFileStatus(`Analyzing ${image.name}...`);
      sendImageMessage(image, text);
      return;
    }

    sendMessage(text);
  });

  const attachBtnEl = $("#attachBtn");
  if (attachBtnEl) attachBtnEl.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
  const micBtnEl = $("#micBtn");
  if (micBtnEl) micBtnEl.addEventListener("click", toggleRecording);

  document.querySelectorAll("[data-action]").forEach((button) => {
    // All quick-action buttons now open the file picker (voice action removed from UI)
    button.addEventListener("click", () => fileInput.click());
  });

  $("#clearBtn").addEventListener("click", async () => {
    await fetch("/chat/clear", { method: "POST" }).catch(() => {});
    pendingImage = null;
    $("#conversation").innerHTML = '<section id="welcome" class="welcome"><h2>Ask from your notes</h2><p>Upload a PDF or image. I will use your study material when it is available.</p></section>';
    $("#fileStatus").hidden = true;
  });
});
