import { AsrClient } from "./asr/client";
import type { InferenceDevice } from "./asr/protocol";
import { createCaptureSession, type AudioCaptureSession } from "./lib/audio/capture";
import { concatChunks, findQuietSplit, joinText, SAMPLE_RATE, SEGMENT_LIMIT_SECONDS } from "./lib/audio/segments";
import "./style.css";

const MIN_SAMPLES = Math.round(0.1 * SAMPLE_RATE);
const LIVE_GAP_MS = 300;
const MIN_LIVE_SAMPLES = Math.round(0.4 * SAMPLE_RATE);

function element<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
}

const statusEl = element<HTMLSpanElement>("status");
const backendEl = element<HTMLSpanElement>("backend");
const progressEl = element<HTMLDivElement>("progress");
const progressFill = element<HTMLSpanElement>("progress-fill");
const errorEl = element<HTMLParagraphElement>("error");
const retryButton = element<HTMLButtonElement>("retry");
const micButton = element<HTMLButtonElement>("mic");
const micHint = element<HTMLParagraphElement>("mic-hint");
const levelEl = element<HTMLSpanElement>("level");
const committedEl = element<HTMLSpanElement>("committed");
const provisionalEl = element<HTMLSpanElement>("provisional");
const placeholderEl = element<HTMLSpanElement>("placeholder");
const copyButton = element<HTMLButtonElement>("copy");
const clearButton = element<HTMLButtonElement>("clear");
const transcriptEl = element<HTMLDivElement>("transcript");

const baseUrl = new URL(import.meta.env.BASE_URL, window.location.href);
const modelBaseUrl = new URL("models/parakeet-unified/", baseUrl).href;
const ortBaseUrl = new URL("ort/", baseUrl).href;
const forceWasm = new URLSearchParams(window.location.search).get("wasm") === "1";

const client = new AsrClient();

let modelReady = false;
let modelLoading = false;
let device: InferenceDevice | null = null;

let recording = false;
let acceptingAudio = false;
let finalizing = false;
let session: AudioCaptureSession | null = null;
let dictationId = 0;

let committedText = "";
let sessionCommitted = "";
let provisionalText = "";

let activeChunks: Float32Array[] = [];
let activeLength = 0;
let segmentId = 0;

type Job =
  | { kind: "partial"; dictationId: number; segmentId: number; pcm: Float32Array }
  | { kind: "commit"; dictationId: number; segmentId: number; pcm: Float32Array }
  | { kind: "final"; dictationId: number; segmentId: number; pcm: Float32Array };

const jobs: Job[] = [];
let processing = false;
let liveTimer: number | null = null;
let partialQueued = false;

function setStatus(text: string) {
  statusEl.textContent = text;
}

function showError(message: string | null) {
  if (!message) {
    errorEl.hidden = true;
    errorEl.textContent = "";
    return;
  }
  errorEl.hidden = false;
  errorEl.textContent = message;
}

function formatMb(bytes: number) {
  return (bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1);
}

function visibleText() {
  return joinText(joinText(committedText, sessionCommitted), provisionalText);
}

function renderTranscript() {
  const stable = joinText(committedText, sessionCommitted);
  const provisional = provisionalText.trim();
  committedEl.textContent = stable;
  provisionalEl.textContent = provisional ? `${stable && !/^[,.;:!?%)\]}]/.test(provisional) ? " " : ""}${provisional}` : "";
  const hasText = Boolean(stable || provisional);
  placeholderEl.hidden = hasText;
  copyButton.disabled = !hasText;
  clearButton.disabled = !hasText || recording || finalizing;
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function updateControls() {
  micButton.disabled = !modelReady || finalizing || (!recording && session !== null);
  micButton.classList.toggle("recording", recording);
  micButton.classList.toggle("busy", finalizing);
  micButton.setAttribute("aria-pressed", recording ? "true" : "false");
  const label = recording ? "Stop recording" : finalizing ? "Finishing transcription" : "Start recording";
  micButton.setAttribute("aria-label", label);
  micButton.title = label;

  if (!modelReady) {
    micHint.textContent = modelLoading ? "Preparing the model…" : "The model is not loaded.";
  } else if (recording) {
    micHint.textContent = "Listening… click the microphone again to stop.";
  } else if (finalizing) {
    micHint.textContent = "Finishing transcription…";
  } else {
    micHint.textContent = "Click the microphone to start recording.";
  }
  renderTranscript();
}

function readyStatus() {
  if (device === "webgpu") {
    setStatus("Ready. The encoder is running on WebGPU.");
    backendEl.textContent = "WebGPU";
  } else {
    setStatus("Ready. WebGPU is unavailable here, so the encoder is running on WebAssembly and will be slower.");
    backendEl.textContent = "WebAssembly";
  }
  backendEl.hidden = false;
}

async function loadModel() {
  if (modelLoading || modelReady) return;
  modelLoading = true;
  retryButton.hidden = true;
  showError(null);
  progressEl.hidden = false;
  progressFill.style.width = "0%";
  setStatus("Downloading the model…");
  updateControls();

  try {
    device = await client.load(
      { modelBaseUrl, ortBaseUrl, forceWasm },
      {
        onProgress: (loaded, total, fromCache) => {
          const percent = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
          progressFill.style.width = `${percent.toFixed(1)}%`;
          setStatus(
            fromCache
              ? `Reading the model from this browser, ${formatMb(loaded)} of ${formatMb(total)} MB`
              : `Downloading the model, ${formatMb(loaded)} of ${formatMb(total)} MB (${percent.toFixed(0)}%). This happens on the first visit.`,
          );
        },
        onStatus: (text) => setStatus(text),
      },
    );
    modelReady = true;
    progressEl.hidden = true;
    readyStatus();
  } catch (error) {
    progressEl.hidden = true;
    setStatus("The model could not be loaded.");
    showError(error instanceof Error ? error.message : String(error));
    retryButton.hidden = false;
  } finally {
    modelLoading = false;
    updateControls();
  }
}

function activeAudio(): Float32Array {
  return concatChunks(activeChunks);
}

function resetActive() {
  activeChunks = [];
  activeLength = 0;
}

function scheduleLive() {
  if (!recording || liveTimer !== null || partialQueued) return;
  liveTimer = window.setTimeout(() => {
    liveTimer = null;
    if (!recording || partialQueued || activeLength < MIN_LIVE_SAMPLES) return;
    if (jobs.some((job) => job.kind === "commit")) return;
    partialQueued = true;
    jobs.push({
      kind: "partial",
      dictationId,
      segmentId,
      pcm: activeAudio(),
    });
    void processJobs();
  }, LIVE_GAP_MS);
}

function maybeSplitSegment() {
  if (activeLength < SEGMENT_LIMIT_SECONDS * SAMPLE_RATE) return;
  const audio = activeAudio();
  const split = findQuietSplit(audio);
  const prefix = audio.slice(0, split);
  const remainder = audio.slice(split);

  // Drop partial requests for the segment being committed.
  for (let i = jobs.length - 1; i >= 0; i -= 1) {
    if (jobs[i].kind === "partial" && jobs[i].segmentId === segmentId) {
      jobs.splice(i, 1);
    }
  }
  partialQueued = false;

  jobs.push({ kind: "commit", dictationId, segmentId, pcm: prefix });
  segmentId += 1;
  provisionalText = "";
  activeChunks = remainder.length > 0 ? [remainder] : [];
  activeLength = remainder.length;
  renderTranscript();
  void processJobs();
}

function onFrame(pcm: Float32Array) {
  if (!acceptingAudio) return;
  activeChunks.push(pcm);
  activeLength += pcm.length;
  maybeSplitSegment();
  scheduleLive();
}

async function processJobs() {
  if (processing) return;
  processing = true;
  try {
    while (jobs.length > 0) {
      const job = jobs.shift()!;
      if (job.kind === "partial") partialQueued = false;

      if (job.dictationId !== dictationId) continue;
      if (job.kind === "partial" && (job.segmentId !== segmentId || !recording)) continue;

      let text = "";
      try {
        text = job.pcm.length < MIN_SAMPLES ? "" : await client.transcribe(job.pcm, job.dictationId);
      } catch (error) {
        showError(error instanceof Error ? `Transcription failed: ${error.message}` : "Transcription failed.");
        if (job.kind === "final") finishDictation();
        continue;
      }

      if (job.dictationId !== dictationId) continue;

      if (job.kind === "partial") {
        if (job.segmentId === segmentId && recording) {
          provisionalText = text;
          renderTranscript();
        }
      } else if (job.kind === "commit") {
        sessionCommitted = joinText(sessionCommitted, text);
        renderTranscript();
      } else {
        sessionCommitted = joinText(sessionCommitted, text);
        provisionalText = "";
        finishDictation();
      }
    }
  } finally {
    processing = false;
    if (recording) scheduleLive();
  }
}

function finishDictation() {
  committedText = joinText(committedText, sessionCommitted);
  sessionCommitted = "";
  provisionalText = "";
  finalizing = false;
  if (modelReady && !errorEl.textContent) readyStatus();
  else if (modelReady && device) {
    setStatus(device === "webgpu" ? "Ready. The encoder is running on WebGPU." : "Ready. The encoder is running on WebAssembly.");
  }
  updateControls();
}

async function startRecording() {
  if (!modelReady || recording || finalizing) return;
  showError(null);
  dictationId += 1;
  segmentId += 1;
  sessionCommitted = "";
  provisionalText = "";
  resetActive();
  jobs.length = 0;
  partialQueued = false;

  const capture = createCaptureSession({
    onFrame,
    onLevel: (level) => {
      levelEl.style.width = `${Math.min(100, Math.round(level * 400))}%`;
    },
  });
  session = capture;
  try {
    await capture.start();
    recording = true;
    acceptingAudio = true;
    setStatus("Listening. Transcription updates as you speak.");
    updateControls();
  } catch (error) {
    session = null;
    const name = error instanceof DOMException ? error.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") {
      showError("Microphone permission was denied. Allow microphone access for this page and try again.");
    } else if (name === "NotFoundError") {
      showError("No microphone was found.");
    } else {
      showError(error instanceof Error ? `Could not start the microphone: ${error.message}` : "Could not start the microphone.");
    }
    updateControls();
  }
}

async function stopRecording() {
  if (!recording || !session) return;
  recording = false;
  finalizing = true;
  if (liveTimer !== null) {
    clearTimeout(liveTimer);
    liveTimer = null;
  }
  updateControls();
  setStatus("Finishing transcription…");

  const capture = session;
  session = null;
  try {
    await capture.stop();
  } catch (error) {
    showError(error instanceof Error ? error.message : "Could not stop the microphone.");
  }
  acceptingAudio = false;
  levelEl.style.width = "0%";

  for (let i = jobs.length - 1; i >= 0; i -= 1) {
    if (jobs[i].kind === "partial") jobs.splice(i, 1);
  }
  partialQueued = false;

  jobs.push({
    kind: "final",
    dictationId,
    segmentId,
    pcm: activeAudio(),
  });
  resetActive();
  void processJobs();
}

micButton.addEventListener("click", () => {
  if (recording) void stopRecording();
  else void startRecording();
});

retryButton.addEventListener("click", () => {
  void loadModel();
});

copyButton.addEventListener("click", async () => {
  const text = visibleText();
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    copyButton.textContent = "Copied";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(transcriptEl);
    selection?.removeAllRanges();
    selection?.addRange(range);
    copyButton.textContent = "Selected";
  }
  window.setTimeout(() => {
    copyButton.textContent = "Copy";
  }, 1400);
});

clearButton.addEventListener("click", () => {
  if (recording || finalizing) return;
  committedText = "";
  sessionCommitted = "";
  provisionalText = "";
  renderTranscript();
});

window.addEventListener("pagehide", () => {
  if (recording) void session?.stop();
});

updateControls();
void loadModel();
