/**
 * Downloads the pinned Parakeet Unified ONNX files and prepares them for static hosting.
 *
 * GitHub rejects repository files over 100 MB, so the 4-bit encoder is split into
 * 90 MiB parts. The browser downloads the parts from this site and joins them.
 * ONNX Runtime WebAssembly files are copied next to the site so inference never
 * requests a CDN.
 */
import { createHash } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { copyFile, mkdir, open, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const REPO = "mrfakename/parakeet-unified-ONNX";
const REVISION = "a34b30ffd9dc312a4012ec0305d28f92a1c86c66";
const SOURCE_MODEL = "nvidia/parakeet-unified-en-0.6b";
const PART_SIZE = 90 * 1024 * 1024;
const MAX_PART_SIZE = 100 * 1024 * 1024;

const cacheDir = path.join(rootDir, ".model-cache", REVISION);
const outputDir = path.join(rootDir, "public", "models", "parakeet-unified");
const ortOutputDir = path.join(rootDir, "public", "ort");
const ortSourceDir = path.join(rootDir, "node_modules", "onnxruntime-web", "dist");

const FILES = [
  { name: "preprocessor.onnx", size: 136430, split: false },
  { name: "encoder-model.q4.onnx", size: 435936308, split: true },
  { name: "decoder_joint-model.int8.onnx", size: 8995073, split: false },
  { name: "vocab.txt", size: 8952, split: false },
  { name: "config.json", size: 273, split: false },
];

const ORT_FILES = [
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
];

async function fileSize(file) {
  try {
    return (await stat(file)).size;
  } catch {
    return -1;
  }
}

async function sha256File(file) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

async function download(name, expectedSize) {
  const target = path.join(cacheDir, name);
  if ((await fileSize(target)) === expectedSize) {
    console.log(`Using cached ${name}`);
    return target;
  }

  const url = `https://huggingface.co/${REPO}/resolve/${REVISION}/${name}`;
  const partial = `${target}.download`;
  for (let attempt = 1; attempt <= 4; attempt += 1) {
    try {
      console.log(`Downloading ${name} (${(expectedSize / 1e6).toFixed(1)} MB), attempt ${attempt}`);
      const response = await fetch(url);
      if (!response.ok || !response.body) {
        throw new Error(`${url} returned ${response.status}`);
      }
      await pipeline(Readable.fromWeb(response.body), createWriteStream(partial));
      const size = await fileSize(partial);
      if (size !== expectedSize) {
        throw new Error(`${name}: expected ${expectedSize} bytes, received ${size}`);
      }
      await rename(partial, target);
      return target;
    } catch (error) {
      await rm(partial, { force: true });
      if (attempt === 4) throw error;
      console.warn(`Download failed: ${error instanceof Error ? error.message : error}`);
      await new Promise((resolve) => setTimeout(resolve, 1500 * attempt));
    }
  }
  throw new Error(`Could not download ${name}`);
}

async function copyWhole(source, destination) {
  await copyFile(source, destination);
}

async function splitFile(source, baseName, totalSize) {
  const parts = [];
  const handle = await open(source, "r");
  try {
    let offset = 0;
    let index = 0;
    while (offset < totalSize) {
      const length = Math.min(PART_SIZE, totalSize - offset);
      if (length >= MAX_PART_SIZE) {
        throw new Error(`Part ${index} would be ${length} bytes, which is not under 100 MB`);
      }
      const buffer = Buffer.allocUnsafe(length);
      let read = 0;
      while (read < length) {
        const result = await handle.read(buffer, read, length - read, offset + read);
        if (result.bytesRead === 0) throw new Error(`Unexpected end of ${source}`);
        read += result.bytesRead;
      }
      const partName = `${baseName}.part${String(index).padStart(2, "0")}`;
      await writeFile(path.join(outputDir, partName), buffer);
      parts.push({
        name: partName,
        size: length,
        sha256: createHash("sha256").update(buffer).digest("hex"),
      });
      offset += length;
      index += 1;
    }
  } finally {
    await handle.close();
  }
  return parts;
}

async function copyRuntime() {
  await mkdir(ortOutputDir, { recursive: true });
  for (const name of ORT_FILES) {
    const source = path.join(ortSourceDir, name);
    if ((await fileSize(source)) <= 0) {
      throw new Error(`Missing ONNX Runtime file ${source}. Run npm install first.`);
    }
    await copyFile(source, path.join(ortOutputDir, name));
  }
  const license = path.join(rootDir, "node_modules", "onnxruntime-web", "LICENSE");
  if ((await fileSize(license)) > 0) {
    await copyFile(license, path.join(ortOutputDir, "LICENSE"));
  }
  console.log(`Copied ONNX Runtime files to ${path.relative(rootDir, ortOutputDir)}`);
}

async function main() {
  await mkdir(cacheDir, { recursive: true });
  await rm(outputDir, { recursive: true, force: true });
  await mkdir(outputDir, { recursive: true });

  const manifestFiles = [];
  for (const file of FILES) {
    const source = await download(file.name, file.size);
    const sha256 = await sha256File(source);
    if (file.split) {
      const parts = await splitFile(source, file.name, file.size);
      manifestFiles.push({ name: file.name, size: file.size, sha256, parts });
      console.log(`Split ${file.name} into ${parts.length} parts`);
    } else {
      await copyWhole(source, path.join(outputDir, file.name));
      manifestFiles.push({
        name: file.name,
        size: file.size,
        sha256,
        parts: [{ name: file.name, size: file.size, sha256 }],
      });
    }
  }

  const manifest = {
    model: SOURCE_MODEL,
    source: `${REPO}@${REVISION}`,
    revision: REVISION,
    license: "NVIDIA Open Model License",
    files: manifestFiles,
  };
  await writeFile(path.join(outputDir, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);

  const written = JSON.parse(await readFile(path.join(outputDir, "manifest.json"), "utf8"));
  for (const file of written.files) {
    for (const part of file.parts) {
      const size = await fileSize(path.join(outputDir, part.name));
      if (size !== part.size || size >= MAX_PART_SIZE) {
        throw new Error(`${part.name} has unexpected size ${size}`);
      }
    }
  }

  await copyRuntime();
  console.log(`Model files ready in ${path.relative(rootDir, outputDir)}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
