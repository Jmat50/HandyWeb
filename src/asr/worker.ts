/// <reference lib="webworker" />
import * as ort from "onnxruntime-web/webgpu";
import type {
  InferenceDevice,
  ModelFileManifest,
  ModelManifest,
  WorkerRequest,
  WorkerResponse,
} from "./protocol";

const CACHE_NAME = "parakeet-unified-q4-v1";
const SAMPLE_RATE = 16000;
const BLANK = 1024;
const VOCAB_SIZE = 1025;
const MAX_SYMBOLS = 10;
const DOWNLOAD_CONCURRENCY = 3;

const scope = self as unknown as DedicatedWorkerGlobalScope;

let preprocessor: ort.InferenceSession | null = null;
let encoder: ort.InferenceSession | null = null;
let decoder: ort.InferenceSession | null = null;
let vocab: string[] = [];
let device: InferenceDevice = "wasm";
let ready = false;

function post(message: WorkerResponse, transfer: Transferable[] = []) {
  scope.postMessage(message, transfer);
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes as BufferSource);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function joinUrl(base: string, name: string): string {
  return new URL(name, base).href;
}

async function openCache(): Promise<Cache | null> {
  try {
    if (!("caches" in scope)) return null;
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

async function readCached(
  cache: Cache | null,
  key: string,
  file: ModelFileManifest,
): Promise<Uint8Array | null> {
  if (!cache) return null;
  try {
    const hit = await cache.match(key);
    if (!hit) return null;
    const bytes = new Uint8Array(await hit.arrayBuffer());
    if (bytes.byteLength !== file.size) {
      await cache.delete(key);
      return null;
    }
    if ((await sha256Hex(bytes)) !== file.sha256) {
      await cache.delete(key);
      return null;
    }
    return bytes;
  } catch {
    return null;
  }
}

async function storeCached(cache: Cache | null, key: string, bytes: Uint8Array) {
  if (!cache) return;
  try {
    await cache.put(
      key,
      new Response(bytes as BodyInit, {
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(bytes.byteLength),
        },
      }),
    );
  } catch (error) {
    console.warn("Could not cache model file", key, error);
  }
}

async function fetchPart(
  url: string,
  expectedSize: number,
  onBytes: (delta: number) => void,
): Promise<Uint8Array> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    let received = 0;
    try {
      const response = await fetch(url, { cache: "no-cache" });
      if (!response.ok) {
        throw new Error(`Could not download ${url} (${response.status})`);
      }
      const buffer = new Uint8Array(expectedSize);
      if (!response.body) {
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (bytes.byteLength !== expectedSize) {
          throw new Error(`${url} has ${bytes.byteLength} bytes; expected ${expectedSize}`);
        }
        onBytes(bytes.byteLength);
        return bytes;
      }
      const reader = response.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (received + value.byteLength > expectedSize) {
          throw new Error(`${url} is larger than expected`);
        }
        buffer.set(value, received);
        received += value.byteLength;
        onBytes(value.byteLength);
      }
      if (received !== expectedSize) {
        throw new Error(`${url} has ${received} bytes; expected ${expectedSize}`);
      }
      return buffer;
    } catch (error) {
      lastError = error;
      if (received > 0) onBytes(-received);
      if (attempt < 3) {
        await new Promise((resolve) => setTimeout(resolve, 500 * attempt));
      }
    }
  }
  throw lastError instanceof Error ? lastError : new Error(`Could not download ${url}`);
}

async function downloadFile(
  modelBaseUrl: string,
  file: ModelFileManifest,
  onBytes: (delta: number) => void,
): Promise<Uint8Array> {
  const output = new Uint8Array(file.size);
  let offset = 0;
  let next = 0;
  const offsets = file.parts.map((part) => {
    const start = offset;
    offset += part.size;
    return start;
  });
  if (offset !== file.size) {
    throw new Error(`Manifest parts for ${file.name} do not add up to ${file.size} bytes`);
  }

  const run = async () => {
    for (;;) {
      const index = next;
      next += 1;
      if (index >= file.parts.length) return;
      const part = file.parts[index];
      const bytes = await fetchPart(joinUrl(modelBaseUrl, part.name), part.size, onBytes);
      if (part.sha256 && (await sha256Hex(bytes)) !== part.sha256) {
        throw new Error(`${part.name} failed its integrity check`);
      }
      output.set(bytes, offsets[index]);
    }
  };

  await Promise.all(
    Array.from({ length: Math.min(DOWNLOAD_CONCURRENCY, file.parts.length) }, () => run()),
  );

  if (output.byteLength !== file.size || (await sha256Hex(output)) !== file.sha256) {
    throw new Error(`${file.name} failed its integrity check after joining its parts`);
  }
  return output;
}

async function loadModelFiles(
  modelBaseUrl: string,
): Promise<{ files: Map<string, Uint8Array>; fromCache: boolean }> {
  const manifestResponse = await fetch(joinUrl(modelBaseUrl, "manifest.json"), { cache: "no-cache" });
  if (!manifestResponse.ok) {
    throw new Error(
      `Model manifest is unavailable (${manifestResponse.status}). Run "npm run prepare:model" before building.`,
    );
  }
  let manifest: ModelManifest;
  try {
    manifest = (await manifestResponse.json()) as ModelManifest;
  } catch {
    throw new Error(
      'Model manifest could not be read. Run "npm run prepare:model" before building.',
    );
  }
  if (!Array.isArray(manifest.files)) {
    throw new Error("Model manifest is invalid.");
  }
  const total = manifest.files.reduce((sum, file) => sum + file.size, 0);
  let loaded = 0;
  let fromCache = true;
  let lastPost = 0;

  const report = (force = false) => {
    const now = performance.now();
    if (!force && now - lastPost < 80) return;
    lastPost = now;
    post({ type: "progress", loaded: Math.max(0, loaded), total, fromCache });
  };

  const cache = await openCache();
  const files = new Map<string, Uint8Array>();

  for (const file of manifest.files) {
    const key = joinUrl(modelBaseUrl, `assembled/${manifest.revision}/${file.name}`);
    const cached = await readCached(cache, key, file);
    if (cached) {
      files.set(file.name, cached);
      loaded += cached.byteLength;
      report();
      continue;
    }

    fromCache = false;
    const bytes = await downloadFile(modelBaseUrl, file, (delta) => {
      loaded += delta;
      report();
    });
    files.set(file.name, bytes);
    post({ type: "status", text: `Saving ${file.name} in this browser…` });
    await storeCached(cache, key, bytes);
  }

  report(true);
  return { files, fromCache };
}

function parseVocab(bytes: Uint8Array): string[] {
  const result: string[] = [];
  const text = new TextDecoder().decode(bytes);
  for (const line of text.split(/\r?\n/)) {
    if (!line) continue;
    const index = line.lastIndexOf(" ");
    if (index < 0) continue;
    const id = Number(line.slice(index + 1));
    if (Number.isInteger(id)) result[id] = line.slice(0, index);
  }
  return result;
}

async function hasWebGPU(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return false;
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    return adapter !== null;
  } catch {
    return false;
  }
}

async function createSessions(files: Map<string, Uint8Array>, forceWasm: boolean) {
  const required = (name: string) => {
    const bytes = files.get(name);
    if (!bytes) throw new Error(`Model file ${name} is missing`);
    return bytes;
  };

  vocab = parseVocab(required("vocab.txt"));
  const wasmOptions: ort.InferenceSession.SessionOptions = {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  };

  post({ type: "status", text: "Preparing the speech model…" });
  preprocessor = await ort.InferenceSession.create(required("preprocessor.onnx"), wasmOptions);
  decoder = await ort.InferenceSession.create(required("decoder_joint-model.int8.onnx"), wasmOptions);

  const encoderBytes = required("encoder-model.q4.onnx");
  if (!forceWasm && (await hasWebGPU())) {
    try {
      post({ type: "status", text: "Loading the encoder on WebGPU…" });
      encoder = await ort.InferenceSession.create(encoderBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      device = "webgpu";
    } catch (error) {
      console.warn("WebGPU encoder session failed; using WebAssembly", error);
      encoder = null;
    }
  }

  if (!encoder) {
    post({ type: "status", text: "Loading the encoder on WebAssembly…" });
    encoder = await ort.InferenceSession.create(encoderBytes, wasmOptions);
    device = "wasm";
  }
}

async function encode(pcm: Float32Array) {
  if (!preprocessor || !encoder) throw new Error("Model is not loaded");
  const waveform = new ort.Tensor("float32", pcm, [1, pcm.length]);
  const waveformLength = new ort.Tensor("int64", BigInt64Array.from([BigInt(pcm.length)]), [1]);
  const features = await preprocessor.run({
    waveforms: waveform,
    waveforms_lens: waveformLength,
  });
  const featureTensor = features[preprocessor.outputNames[0]];
  const featureLength = features[preprocessor.outputNames[1]];

  const encoded = await encoder.run({
    audio_signal: featureTensor,
    length: featureLength,
  });
  const output = encoded[encoder.outputNames[0]];
  const lengthTensor = encoded[encoder.outputNames[1]];
  const [, channels, time] = output.dims;
  const encodedLength = Number(lengthTensor.data[0]);
  const frames = Math.max(0, Math.min(encodedLength, time));
  const source = output.data as Float32Array;
  const frameMajor = new Float32Array(frames * channels);
  for (let channel = 0; channel < channels; channel += 1) {
    const row = channel * time;
    for (let frame = 0; frame < frames; frame += 1) {
      frameMajor[frame * channels + channel] = source[row + frame];
    }
  }

  waveform.dispose();
  waveformLength.dispose();
  featureTensor.dispose();
  featureLength.dispose();
  output.dispose();
  lengthTensor.dispose();
  return { frameMajor, frames, channels };
}

async function greedyDecode(frameMajor: Float32Array, frames: number, channels: number) {
  if (!decoder) throw new Error("Model is not loaded");
  let state1: ort.Tensor = new ort.Tensor("float32", new Float32Array(2 * 640), [2, 1, 640]);
  let state2: ort.Tensor = new ort.Tensor("float32", new Float32Array(2 * 640), [2, 1, 640]);
  let lastToken = BLANK;
  const tokens: number[] = [];
  const targetLength = new ort.Tensor("int32", Int32Array.from([1]), [1]);
  const outputs = ["outputs", "output_states_1", "output_states_2"];

  for (let frame = 0; frame < frames; frame += 1) {
    const encoderFrame = new ort.Tensor(
      "float32",
      frameMajor.subarray(frame * channels, (frame + 1) * channels),
      [1, channels, 1],
    );
    for (let symbol = 0; symbol < MAX_SYMBOLS; symbol += 1) {
      const target = new ort.Tensor("int32", Int32Array.from([lastToken]), [1, 1]);
      const result = await decoder.run(
        {
          encoder_outputs: encoderFrame,
          targets: target,
          target_length: targetLength,
          input_states_1: state1,
          input_states_2: state2,
        },
        outputs,
      );
      target.dispose();

      const logits = result.outputs.data as Float32Array;
      let best = 0;
      let bestScore = -Infinity;
      const limit = Math.min(VOCAB_SIZE, logits.length);
      for (let index = 0; index < limit; index += 1) {
        if (logits[index] > bestScore) {
          bestScore = logits[index];
          best = index;
        }
      }
      result.outputs.dispose();

      if (best === BLANK) {
        result.output_states_1.dispose();
        result.output_states_2.dispose();
        break;
      }

      tokens.push(best);
      lastToken = best;
      state1.dispose();
      state2.dispose();
      state1 = result.output_states_1;
      state2 = result.output_states_2;
    }
    encoderFrame.dispose();
  }

  state1.dispose();
  state2.dispose();
  targetLength.dispose();
  return tokens;
}

function decodeTokens(tokens: number[]): string {
  let text = "";
  for (const id of tokens) {
    const piece = vocab[id];
    if (piece === undefined || piece === "<unk>" || piece === "<blk>") continue;
    text += piece;
  }
  return text.replaceAll("▁", " ").replace(/\s+/g, " ").trim();
}

async function transcribe(pcm: Float32Array): Promise<string> {
  if (pcm.length < 400) return "";
  const encoded = await encode(pcm);
  const tokens = await greedyDecode(encoded.frameMajor, encoded.frames, encoded.channels);
  return decodeTokens(tokens);
}

async function load(request: Extract<WorkerRequest, { type: "load" }>) {
  ready = false;
  ort.env.wasm.wasmPaths = request.ortBaseUrl;
  ort.env.wasm.numThreads = scope.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 4)
    : 1;
  ort.env.logLevel = "error";

  try {
    await navigator.storage?.persist?.();
  } catch {
    // Persistent storage is optional.
  }

  const { files, fromCache } = await loadModelFiles(request.modelBaseUrl);
  await createSessions(files, request.forceWasm);
  files.clear();

  post({ type: "status", text: "Warming up the model…" });
  await transcribe(new Float32Array(SAMPLE_RATE));
  ready = true;
  post({ type: "loaded", device, fromCache });
}

let queue: Promise<void> = Promise.resolve();

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  queue = queue.then(async () => {
    try {
      if (request.type === "load") {
        await load(request);
        return;
      }
      if (!ready) throw new Error("Model is not loaded");
      const started = performance.now();
      const text = await transcribe(request.pcm);
      post({
        type: "result",
        id: request.id,
        dictationId: request.dictationId,
        text,
        inferenceMs: performance.now() - started,
      });
    } catch (error) {
      post({
        type: "error",
        id: request.type === "transcribe" ? request.id : undefined,
        phase: request.type === "load" ? "load" : "transcribe",
        message: error instanceof Error ? error.message : String(error),
      });
    }
  });
};
