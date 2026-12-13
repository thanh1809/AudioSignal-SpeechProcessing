const form = document.querySelector("#synthesis-form");
const textInput = document.querySelector("#text-input");
const charCount = document.querySelector("#char-count");
const referenceInput = document.querySelector("#reference-audio");
const uploadTitle = document.querySelector("#upload-title");
const uploadSubtitle = document.querySelector("#upload-subtitle");
const uploadBox = document.querySelector("#upload-box");
const statusMessage = document.querySelector("#status-message");
const generateButton = document.querySelector("#generate-button");
const buttonLabel = document.querySelector("#button-label");
const resultCard = document.querySelector("#result-card");
const audioPlayer = document.querySelector("#audio-player");
const downloadLink = document.querySelector("#download-link");
const speakerSelect = document.querySelector("#speaker");
const speedInput = document.querySelector("#speed");
const speedValue = document.querySelector("#speed-value");
let currentMode = "clone";
let outputUrl = null;

const phrases = [
  "Tôi cần giúp đỡ.",
  "Vui lòng cho tôi một chút thời gian.",
  "Tôi muốn nói chuyện với gia đình.",
];

document.querySelectorAll(".mode-option").forEach((button) => {
  button.addEventListener("click", () => {
    currentMode = button.dataset.mode;
    document.querySelectorAll(".mode-option").forEach((option) => {
      const active = option === button;
      option.classList.toggle("selected", active);
      option.setAttribute("aria-checked", String(active));
    });
    document.querySelector("#reference-panel").classList.toggle("hidden", currentMode !== "clone");
    document.querySelector("#preset-panel").classList.toggle("hidden", currentMode !== "preset");
    referenceInput.required = currentMode === "clone";
    statusMessage.textContent = "";
  });
});

document.querySelector(".mode-switch").addEventListener("keydown", (event) => {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const options = [...document.querySelectorAll(".mode-option")];
  const current = options.indexOf(document.activeElement);
  const next = event.key === "Home" ? 0
    : event.key === "End" ? options.length - 1
      : (current + (event.key === "ArrowRight" ? 1 : -1) + options.length) % options.length;
  options[next].focus();
  options[next].click();
});

textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} / 1200`;
});

document.querySelectorAll(".phrase-chip").forEach((button, index) => {
  button.addEventListener("click", () => {
    textInput.value = phrases[index];
    textInput.dispatchEvent(new Event("input"));
    textInput.focus();
  });
});

speedInput.addEventListener("input", () => {
  speedValue.value = `${Number(speedInput.value).toFixed(2)}×`;
});

referenceInput.addEventListener("change", () => {
  const file = referenceInput.files?.[0];
  if (!file) {
    uploadTitle.textContent = "Chọn file WAV hoặc thả file vào đây";
    uploadSubtitle.textContent = "Một người nói · 3–10 giây · ít tạp âm";
    return;
  }
  uploadTitle.textContent = file.name;
  uploadSubtitle.textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · WAV`;
});

uploadBox.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadBox.classList.add("dragging");
});
uploadBox.addEventListener("dragleave", () => uploadBox.classList.remove("dragging"));
uploadBox.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadBox.classList.remove("dragging");
  const [file] = event.dataTransfer.files;
  if (file) {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    referenceInput.files = transfer.files;
    referenceInput.dispatchEvent(new Event("change"));
  }
});

async function loadVoices() {
  const response = await fetch("/api/v1/voices");
  if (!response.ok) return;
  const { voices } = await response.json();
  speakerSelect.replaceChildren(...voices.map((voice) => {
    const option = document.createElement("option");
    option.value = voice.id;
    option.textContent = `${voice.name} · ${voice.gender}, ${voice.region}`;
    return option;
  }));
}

function setBusy(busy) {
  generateButton.disabled = busy;
  buttonLabel.textContent = busy ? "Đang tạo giọng nói…" : "Tạo giọng nói";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  statusMessage.className = "status-message";
  statusMessage.textContent = "";
  if (!textInput.value.trim()) {
    statusMessage.classList.add("error");
    statusMessage.textContent = "Nhập câu bạn muốn nói trước nhé.";
    textInput.focus();
    return;
  }
  if (currentMode === "clone" && !referenceInput.files?.length) {
    statusMessage.classList.add("error");
    statusMessage.textContent = "Chọn WAV tham chiếu để tạo giọng cá nhân.";
    referenceInput.focus();
    return;
  }

  const payload = new FormData();
  payload.set("text", textInput.value.trim());
  payload.set("mode", currentMode);
  payload.set("speaker", speakerSelect.value || "NF");
  payload.set("speed", speedInput.value);
  if (currentMode === "clone") payload.set("reference_audio", referenceInput.files[0]);

  setBusy(true);
  statusMessage.textContent = "Model đang chuẩn bị bản nói. Lần đầu có thể mất thêm thời gian để tải model.";
  try {
    const response = await fetch("/api/v1/synthesize", { method: "POST", body: payload });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || "Không tạo được bản nói. Thử lại sau nhé.");
    }
    const audioBlob = await response.blob();
    if (outputUrl) URL.revokeObjectURL(outputUrl);
    outputUrl = URL.createObjectURL(audioBlob);
    audioPlayer.src = outputUrl;
    downloadLink.href = outputUrl;
    resultCard.classList.remove("hidden");
    statusMessage.textContent = "";
    resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    statusMessage.classList.add("error");
    statusMessage.textContent = error.message;
  } finally {
    setBusy(false);
  }
});

document.querySelector("#new-audio").addEventListener("click", () => {
  textInput.focus();
  textInput.scrollIntoView({ behavior: "smooth", block: "center" });
});

loadVoices().catch(() => {
  speakerSelect.innerHTML = '<option value="NF">Nữ miền Bắc</option>';
});
