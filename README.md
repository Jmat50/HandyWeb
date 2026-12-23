# HandyWeb

A static dictation page that transcribes English speech in the browser with [nvidia/parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b).

## What it does

1. The page downloads the speech model from the same site that serves the page.
2. Click the microphone button to start recording.
3. The transcript updates on screen while you speak.
4. Click the same button again to stop. The final transcription replaces the live text.
5. Each new dictation is added after the text already on screen. **Copy** copies the transcript, and **Clear** removes it.

The encoder runs on WebGPU. If WebGPU is unavailable, or the WebGPU session cannot be created, the encoder runs on WebAssembly and the page says so. The preprocessor and the RNN-T decoder run on WebAssembly. Audio is processed in the browser and is not sent to a transcription server.

Live text is produced by repeatedly transcribing the audio recorded so far with the model's full-context mode. Words in the live text can change as more speech arrives. Recordings longer than 30 seconds are divided at a quiet point, and the earlier part is committed.

## Model files

The browser uses the ONNX conversion of `nvidia/parakeet-unified-en-0.6b` published at [mrfakename/parakeet-unified-ONNX](https://huggingface.co/mrfakename/parakeet-unified-ONNX), revision `a34b30ffd9dc312a4012ec0305d28f92a1c86c66`:

| File | Purpose | Size |
| --- | --- | --- |
| `encoder-model.q4.onnx` | 4-bit FastConformer encoder | 436 MB |
| `decoder_joint-model.int8.onnx` | int8 RNN-T decoder and joint network | 9 MB |
| `preprocessor.onnx` | 128-bin log-mel features | 0.1 MB |
| `vocab.txt` | SentencePiece vocabulary | 9 KB |
| `config.json` | Decoding constants | < 1 KB |

`npm run prepare:model` downloads these files into `.model-cache/` and writes them to `public/models/parakeet-unified/`. The encoder is split into five parts of at most 90 MiB, because GitHub rejects repository files larger than 100 MB. The browser downloads the parts from this site, joins them, and checks their SHA-256 hashes. Downloaded model files are cached in the browser for later visits.

The same script copies the ONNX Runtime WebAssembly files into `public/ort/`. The generated model and runtime files are ignored by Git. The build and the deployment workflow create them.

The first visit downloads about 445 MB of model data. GitHub Pages has a soft bandwidth limit of 100 GB per month.

## Development

```bash
npm install
npm run prepare:model
npm run dev
```

```bash
npm run build
npm run preview
```

`npm run build` runs the model preparation step first.

Add `?wasm=1` to the page URL to force the WebAssembly encoder.

## GitHub Pages

1. Push this repository to GitHub.
2. Open Settings → Pages and set Source to **GitHub Actions**.
3. Push to `main`, or run the **Deploy to GitHub Pages** workflow.

The workflow downloads and splits the model, builds the site, and uploads `dist` as the Pages artifact. Vite sets the base path from `GITHUB_REPOSITORY`, for example `/HandyWeb/`.

GitHub Pages cannot set response headers. `public/coi-serviceworker.js` adds cross-origin isolation headers so multithreaded WebAssembly can run. The first visit may reload once while that service worker starts.

Use a current Chromium browser for WebGPU. Microphone access requires HTTPS or localhost.

## License

The application code is MIT licensed. See [LICENSE](LICENSE).

The model weights are licensed under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). ONNX Runtime Web is MIT licensed. `coi-serviceworker.js` is MIT licensed.
