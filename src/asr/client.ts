import type { InferenceDevice, WorkerRequest, WorkerResponse } from "./protocol";

export type LoadHandlers = {
  onProgress?: (loaded: number, total: number, fromCache: boolean) => void;
  onStatus?: (text: string) => void;
};

type Pending = {
  resolve: (text: string) => void;
  reject: (error: Error) => void;
};

export class AsrClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  private loadPromise: Promise<InferenceDevice> | null = null;
  private loadResolve: ((device: InferenceDevice) => void) | null = null;
  private loadReject: ((error: Error) => void) | null = null;
  private loadHandlers: LoadHandlers = {};

  constructor() {
    this.worker = this.createWorker();
  }

  private createWorker() {
    const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => this.handle(event.data);
    worker.onerror = (event) => {
      const error = new Error(event.message || "The transcription worker failed");
      this.loadReject?.(error);
      for (const pending of this.pending.values()) pending.reject(error);
      this.pending.clear();
    };
    return worker;
  }

  private handle(message: WorkerResponse) {
    switch (message.type) {
      case "progress":
        this.loadHandlers.onProgress?.(message.loaded, message.total, message.fromCache);
        break;
      case "status":
        this.loadHandlers.onStatus?.(message.text);
        break;
      case "loaded":
        this.loadResolve?.(message.device);
        break;
      case "result": {
        const pending = this.pending.get(message.id);
        if (pending) {
          this.pending.delete(message.id);
          pending.resolve(message.text);
        }
        break;
      }
      case "error": {
        const error = new Error(message.message);
        if (message.phase === "load") {
          this.loadReject?.(error);
        } else if (message.id !== undefined) {
          const pending = this.pending.get(message.id);
          this.pending.delete(message.id);
          pending?.reject(error);
        }
        break;
      }
    }
  }

  load(options: { modelBaseUrl: string; ortBaseUrl: string; forceWasm: boolean }, handlers: LoadHandlers) {
    if (this.loadPromise) return this.loadPromise;
    this.loadHandlers = handlers;
    this.loadPromise = new Promise<InferenceDevice>((resolve, reject) => {
      this.loadResolve = resolve;
      this.loadReject = (error) => {
        this.loadPromise = null;
        reject(error);
      };
    });
    const request: WorkerRequest = { type: "load", ...options };
    this.worker.postMessage(request);
    return this.loadPromise;
  }

  transcribe(pcm: Float32Array, dictationId: number): Promise<string> {
    const id = this.nextId;
    this.nextId += 1;
    const copy = pcm.slice();
    return new Promise<string>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      const request: WorkerRequest = {
        type: "transcribe",
        id,
        dictationId,
        pcm: copy,
      };
      this.worker.postMessage(request, [copy.buffer]);
    });
  }
}
