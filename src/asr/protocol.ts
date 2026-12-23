export type InferenceDevice = "webgpu" | "wasm";

export type ModelFileManifest = {
  name: string;
  size: number;
  sha256: string;
  parts: { name: string; size: number; sha256: string }[];
};

export type ModelManifest = {
  model: string;
  source: string;
  revision: string;
  files: ModelFileManifest[];
};

export type WorkerRequest =
  | {
      type: "load";
      modelBaseUrl: string;
      ortBaseUrl: string;
      forceWasm: boolean;
    }
  | {
      type: "transcribe";
      id: number;
      dictationId: number;
      pcm: Float32Array;
    };

export type WorkerResponse =
  | { type: "progress"; loaded: number; total: number; fromCache: boolean }
  | { type: "status"; text: string }
  | { type: "loaded"; device: InferenceDevice; fromCache: boolean }
  | {
      type: "result";
      id: number;
      dictationId: number;
      text: string;
      inferenceMs: number;
    }
  | { type: "error"; id?: number; message: string; phase: "load" | "transcribe" };
