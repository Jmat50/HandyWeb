/**
 * AudioWorklet processor: downmix to mono and resample to 16 kHz,
 * posting Float32 frames to the main thread.
 */
class ResampleProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions ?? {};
    this.targetRate = opts.targetRate || 16000;
    this.ratio = sampleRate / this.targetRate;
    this.inputBuffer = [];
    this.frac = 0;
    this.port.onmessage = (event) => {
      if (event.data?.type === "flush") {
        this.emit();
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  emit() {
    const out = [];
    while (this.frac + this.ratio < this.inputBuffer.length) {
      const idx = this.frac;
      const left = Math.floor(idx);
      const right = Math.min(left + 1, this.inputBuffer.length - 1);
      const t = idx - left;
      const value = this.inputBuffer[left] * (1 - t) + this.inputBuffer[right] * t;
      out.push(value);
      this.frac += this.ratio;
    }

    const consumed = Math.floor(this.frac);
    if (consumed > 0) {
      this.inputBuffer.splice(0, consumed);
      this.frac -= consumed;
    }

    if (out.length > 0) {
      const pcm = new Float32Array(out);
      let sum = 0;
      for (let i = 0; i < pcm.length; i += 1) {
        sum += pcm[i] * pcm[i];
      }
      const level = Math.sqrt(sum / pcm.length);
      this.port.postMessage({ type: "frame", pcm, level }, [pcm.buffer]);
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const channelCount = input.length;
    const frameLength = input[0]?.length ?? 0;
    if (frameLength === 0) {
      return true;
    }

    for (let i = 0; i < frameLength; i += 1) {
      let sample = 0;
      for (let c = 0; c < channelCount; c += 1) {
        sample += input[c][i] ?? 0;
      }
      sample /= channelCount;
      this.inputBuffer.push(sample);
    }

    this.emit();
    return true;
  }
}

registerProcessor("resample-processor", ResampleProcessor);
