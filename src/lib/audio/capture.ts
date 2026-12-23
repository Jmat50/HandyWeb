import { concatFloat32 } from "./resample";

export type CaptureHandlers = {
  onFrame?: (pcm: Float32Array, level: number) => void;
  onLevel?: (level: number) => void;
};

export type AudioCaptureSession = {
  start: () => Promise<void>;
  stop: () => Promise<Float32Array>;
};

const TARGET_RATE = 16000;

async function createContext(): Promise<AudioContext> {
  try {
    return new AudioContext({ sampleRate: TARGET_RATE });
  } catch {
    return new AudioContext();
  }
}

export function createCaptureSession(handlers: CaptureHandlers = {}): AudioCaptureSession {
  let stream: MediaStream | null = null;
  let context: AudioContext | null = null;
  let workletNode: AudioWorkletNode | null = null;
  let source: MediaStreamAudioSourceNode | null = null;
  const chunks: Float32Array[] = [];
  let recording = false;

  function release() {
    workletNode?.disconnect();
    source?.disconnect();
    stream?.getTracks().forEach((track) => track.stop());
    workletNode = null;
    source = null;
    stream = null;
  }

  return {
    async start() {
      if (recording) return;
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });

      try {
        context = await createContext();
        if (context.state === "suspended") {
          await context.resume();
        }
        const workletUrl = new URL("./worklet/resample-processor.js", import.meta.url);
        await context.audioWorklet.addModule(workletUrl);
        source = context.createMediaStreamSource(stream);
        workletNode = new AudioWorkletNode(context, "resample-processor", {
          processorOptions: { targetRate: TARGET_RATE },
        });
        workletNode.port.onmessage = (event: MessageEvent) => {
          const data = event.data as { type: string; pcm?: Float32Array; level?: number };
          if (data.type !== "frame" || !data.pcm) return;
          chunks.push(data.pcm);
          const level = data.level ?? 0;
          handlers.onLevel?.(level);
          handlers.onFrame?.(data.pcm, level);
        };
        source.connect(workletNode);
        const silent = context.createGain();
        silent.gain.value = 0;
        workletNode.connect(silent);
        silent.connect(context.destination);
        recording = true;
      } catch (error) {
        release();
        await context?.close().catch(() => undefined);
        context = null;
        throw error;
      }
    },

    async stop() {
      recording = false;
      const node = workletNode;
      if (node) {
        await new Promise<void>((resolve) => {
          const timeout = setTimeout(resolve, 250);
          const previous = node.port.onmessage;
          node.port.onmessage = (event: MessageEvent) => {
            previous?.call(node.port, event);
            if ((event.data as { type?: string })?.type === "flushed") {
              clearTimeout(timeout);
              resolve();
            }
          };
          node.port.postMessage({ type: "flush" });
        });
      }
      node?.port.close();
      release();
      const current = context;
      context = null;
      await current?.close().catch(() => undefined);
      const pcm = concatFloat32(chunks);
      chunks.length = 0;
      handlers.onLevel?.(0);
      return pcm;
    },
  };
}
