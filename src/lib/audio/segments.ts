import { concatFloat32 } from "./resample";

export const SAMPLE_RATE = 16000;
export const SEGMENT_LIMIT_SECONDS = 30;
export const SPLIT_SEARCH_START_SECONDS = 20;

export function concatChunks(chunks: Float32Array[]): Float32Array {
  return concatFloat32(chunks);
}

/**
 * Find a quiet point between 20 and 30 seconds so a long recording can be
 * divided without cutting through a word when a pause is available.
 */
export function findQuietSplit(pcm: Float32Array, sampleRate = SAMPLE_RATE): number {
  const limit = Math.min(pcm.length, SEGMENT_LIMIT_SECONDS * sampleRate);
  const searchStart = SPLIT_SEARCH_START_SECONDS * sampleRate;
  const window = Math.round(sampleRate / 10);
  if (limit - searchStart <= window) return limit;

  let bestEnergy = Infinity;
  let bestIndex = limit;
  const step = Math.max(1, Math.floor(window / 2));
  for (let start = searchStart; start + window <= limit; start += step) {
    let energy = 0;
    for (let i = start; i < start + window; i += 1) {
      energy += pcm[i] * pcm[i];
    }
    if (energy < bestEnergy) {
      bestEnergy = energy;
      bestIndex = start + Math.floor(window / 2);
    }
  }
  return bestIndex;
}

export function joinText(left: string, right: string): string {
  const a = left.trim();
  const b = right.trim();
  if (!a) return b;
  if (!b) return a;
  if (/^[,.;:!?%)\]}]/.test(b)) return `${a}${b}`;
  return `${a} ${b}`;
}
