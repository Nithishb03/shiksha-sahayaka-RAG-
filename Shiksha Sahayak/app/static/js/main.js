const $ = (selector) => document.querySelector(selector);
let pendingImage = null;

function appendMessage(text, type = "bot", variant = "") {
  const conversation = $("#conversation");
  const welcome = $("#welcome");
  if (welcome) welcome.hidden = true;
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
  if (!src) return;
  const row = appendMessage("", "bot", "status");
  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = src;
  row.querySelector(".message").appendChild(audio);
}

function appendCitations(citations) {
  if (!Array.isArray(citations) || citations.length === 0) return;
  const conversation = $("#conversation");
  const panel = document.createElement("section");
  panel.className = "citations";
  const heading = document.createElement("div");
  heading.className = "citations-heading";
  const icon = document.createElement("i");
  icon.className = "fa-solid fa-book-bookmark";
  heading.append(icon, document.createTextNode(" SOURCES FROM YOUR MATERIAL"));
  panel.appendChild(heading);
  const list = document.createElement("div");
  list.className = "citation-list";
  citations.forEach((citation, index) => {
    const item = document.createElement("div");
    item.className = "citation-item";
    const source = citation.source || citation.document || citation.filename || citation.source_name || "Source " + (index + 1);
    const page = citation.page ?? citation.page_number;
    const chunk = citation.chunk_id || citation.id;
    const strong = document.createElement("strong");
    strong.textContent = String(source);
    item.appendChild(strong);
    if (page !== undefined && page !== null) {
      const small = document.createElement("small");
      small.textContent = "Page " + page;
      item.appendChild(small);
    }
    if (chunk) {
      const small = document.createElement("small");
      small.textContent = "Chunk " + String(chunk);
      item.appendChild(small);
    }
    list.appendChild(item);
  });
  panel.appendChild(list);
  conversation.appendChild(panel);
  conversation.scrollTop = conversation.scrollHeight;
}

function showTyping() {
  const row = appendMessage("", "bot");
  row.id = "typingLoader";
  const loader = document.createElement("div");
  loader.className = "loader";
  row.querySelector(".message").appendChild(loader);
}
function removeTyping() { $("#typingLoader")?.remove(); }
function setBusy(isBusy) {
  $("#sendBtn").disabled = isBusy;
  $("#attachBtn").disabled = isBusy;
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
  appendCitations(data.citations);
  if (data.voice) appendAudio(data.voice);
}
async function requestChat(url, options, fallback) {
  showTyping();
  setBusy(true);
  try {
    const response = await fetch(url, options);
    const data = await response.json().catch(() => ({}));
    removeTyping();
    if (!response.ok || data.error) {
      appendMessage(data.error || fallback, "bot", "error");
      return null;
    }
    return data;
  } catch (error) {
    removeTyping();
    appendMessage("Unable to reach the server. Please check your connection and try again.", "bot", "error");
    console.error(error);
    return null;
  } finally {
    setBusy(false);
  }
}
async function sendMessage(text) {
  appendMessage(text, "user");
  const data = await requestChat("/chat", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  }, "The server could not answer that request.");
  if (data) showResponse(data);
}
async function uploadPdf(file) {
  setBusy(true);
  setFileStatus(`Uploading and indexing ${file.name}...`);
  const statusRow = appendMessage("Your PDF is being uploaded and indexed. This may take a moment.", "bot", "status");
  showTyping();
  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/ingest", { method: "POST", body: formData });
    const data = await response.json().catch(() => ({}));
    removeTyping();
    if (!response.ok || data.error) {
      const message = data.error || "PDF indexing failed. Please try again.";
      setFileStatus(message, true);
      const bubble = statusRow.querySelector(".message");
      bubble.textContent = message;
      bubble.classList.add("error");
      return;
    }
    const count = Number(data.count || 0);
    const name = data.document || file.name;
    const bubble = statusRow.querySelector(".message");
    if (count > 0) {
      bubble.textContent = `Your document is ready. Indexed ${count} text chunks from ${name}. You can now ask questions based on it.`;
      $("#documentEmpty").hidden = true;
      $("#documentCard").hidden = false;
      $("#documentName").textContent = name;
      $("#documentDetails").textContent = `${count} text chunks · Ready to study`;
      setFileStatus(`${name} is ready to use.`);
    } else {
      bubble.textContent = `No readable text was found in ${name}. Try a text-based PDF.`;
      bubble.classList.add("error");
      setFileStatus("No readable text found in the PDF.", true);
    }
  } catch (error) {
    removeTyping();
    setFileStatus("PDF upload failed. Please try again.", true);
    statusRow.querySelector(".message").textContent = "PDF upload failed. Please check your connection and try again.";
    statusRow.querySelector(".message").classList.add("error");
    console.error(error);
  } finally {
    setBusy(false);
    $("#fileInput").value = "";
  }
}
function stageImage(file) {
  pendingImage = file;
  $("#attachmentName").textContent = file.name;
  $("#attachmentPreview").hidden = false;
  setFileStatus("Image attached. Add a question and send it.");
  $("#messageInput").focus();
}
async function sendImageMessage(file, question) {
  appendMessage(`Image: ${file.name}\n${question}`, "user");
  const formData = new FormData();
  formData.append("image", file);
  formData.append("text", question);
  const data = await requestChat("/chat", { method: "POST", body: formData }, "Image analysis failed.");
  if (data) showResponse(data);
}
function handleFile(file) {
  if (!file) return;
  if (file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
    uploadPdf(file);
  } else if (file.type.startsWith("image/")) {
    stageImage(file);
  } else {
    setFileStatus("Please upload a PDF or image file.", true);
  }
  $("#fileInput").value = "";
}
function resetWelcome() {
  const conversation = $("#conversation");
  conversation.replaceChildren();
  const welcome = document.createElement("section");
  welcome.id = "welcome";
  welcome.className = "welcome";
  const title = document.createElement("div");
  title.className = "welcome-title";
  const mark = document.createElement("span");
  mark.className = "sparkle";
  const icon = document.createElement("i");
  icon.className = "fa-solid fa-wand-magic-sparkles";
  mark.appendChild(icon);
  const copy = document.createElement("div");
  const heading = document.createElement("strong");
  heading.textContent = "Where should we begin?";
  const sub = document.createElement("small");
  sub.textContent = "Choose a starting point or type your own question.";
  copy.append(heading, sub);
  title.append(mark, copy);
  welcome.appendChild(title);
  conversation.appendChild(welcome);
}
async function clearConversation() {
  try {
    const response = await fetch("/chat/clear", { method: "POST" });
    if (!response.ok) throw new Error("Could not clear conversation");
  } catch (error) {
    appendMessage("Could not clear the conversation on the server. Please try again.", "bot", "error");
    return;
  }
  pendingImage = null;
  $("#attachmentPreview").hidden = true;
  $("#fileStatus").hidden = true;
  resetWelcome();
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
    if (!text) return;
    input.value = "";
    autosize(input);
    if (pendingImage) {
      const image = pendingImage;
      pendingImage = null;
      $("#attachmentPreview").hidden = true;
      sendImageMessage(image, text);
    } else {
      sendMessage(text);
    }
  });
  $("#attachBtn").addEventListener("click", () => { fileInput.accept = "application/pdf,image/*"; fileInput.click(); });
  fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
  $("#removeAttachment").addEventListener("click", () => {
    pendingImage = null;
    $("#attachmentPreview").hidden = true;
    $("#fileStatus").hidden = true;
  });
  document.querySelectorAll('[data-action="upload"]').forEach((button) => button.addEventListener("click", () => {
    fileInput.accept = "application/pdf";
    fileInput.click();
  }));
  document.querySelectorAll('[data-action="image"]').forEach((button) => button.addEventListener("click", () => {
    fileInput.accept = "image/*";
    fileInput.click();
  }));
  document.querySelectorAll("[data-prompt]").forEach((button) => button.addEventListener("click", () => {
    input.value = button.dataset.prompt || "";
    autosize(input);
    form.requestSubmit();
  }));
  $("#clearBtn").addEventListener("click", clearConversation);
  $("#mobileNewChat").addEventListener("click", clearConversation);
});
