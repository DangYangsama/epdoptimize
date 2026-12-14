#!/usr/bin/env node
// Binary frame protocol on stdin/stdout: [uint32 BE metaLen][UTF-8 JSON][raw RGBA payload...]

import { pathToFileURL } from "node:url";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

// Keep stdout reserved for binary frames; route library logs to stderr.
const originalStderrLog = console.error.bind(console);
console.log = (...args) => originalStderrLog(...args);
console.info = (...args) => originalStderrLog(...args);
console.debug = (...args) => originalStderrLog(...args);

if (typeof globalThis.ImageData === "undefined") {
  globalThis.ImageData = class ImageData {
    constructor(data, width, height) {
      if (typeof data === "number") {
        this.width = data;
        this.height = width;
        this.data = new Uint8ClampedArray(this.width * this.height * 4);
      } else {
        this.data =
          data instanceof Uint8ClampedArray
            ? data
            : new Uint8ClampedArray(data);
        this.width = width;
        this.height = height ?? Math.floor(this.data.length / (width * 4));
      }
    }
    get [Symbol.toStringTag]() {
      return "ImageData";
    }
  };
}

function createCanvas(rgbaData, width, height) {
  const canvas = {
    width,
    height,
    data: new Uint8ClampedArray(rgbaData),
    getContext(contextId) {
      if (contextId !== "2d") return null;
      return {
        getImageData(sx = 0, sy = 0, sw = canvas.width, sh = canvas.height) {
          if (
            sx === 0 &&
            sy === 0 &&
            sw === canvas.width &&
            sh === canvas.height
          ) {
            return new ImageData(
              new Uint8ClampedArray(canvas.data),
              canvas.width,
              canvas.height
            );
          }
          const out = new Uint8ClampedArray(sw * sh * 4);
          for (let y = 0; y < sh; y++) {
            const srcY = sy + y;
            if (srcY < 0 || srcY >= canvas.height) continue;
            for (let x = 0; x < sw; x++) {
              const srcX = sx + x;
              if (srcX < 0 || srcX >= canvas.width) continue;
              const srcIdx = (srcY * canvas.width + srcX) * 4;
              const dstIdx = (y * sw + x) * 4;
              out[dstIdx] = canvas.data[srcIdx];
              out[dstIdx + 1] = canvas.data[srcIdx + 1];
              out[dstIdx + 2] = canvas.data[srcIdx + 2];
              out[dstIdx + 3] = canvas.data[srcIdx + 3];
            }
          }
          return new ImageData(out, sw, sh);
        },
        putImageData(imageData, dx = 0, dy = 0) {
          if (
            dx === 0 &&
            dy === 0 &&
            imageData.width === canvas.width &&
            imageData.height === canvas.height
          ) {
            canvas.data = new Uint8ClampedArray(imageData.data);
            return;
          }
          const expectedLen = canvas.width * canvas.height * 4;
          if (canvas.data.length !== expectedLen) {
            canvas.data = new Uint8ClampedArray(expectedLen);
          }
          for (let y = 0; y < imageData.height; y++) {
            const dstY = dy + y;
            if (dstY < 0 || dstY >= canvas.height) continue;
            for (let x = 0; x < imageData.width; x++) {
              const dstX = dx + x;
              if (dstX < 0 || dstX >= canvas.width) continue;
              const srcIdx = (y * imageData.width + x) * 4;
              const dstIdx = (dstY * canvas.width + dstX) * 4;
              canvas.data[dstIdx] = imageData.data[srcIdx];
              canvas.data[dstIdx + 1] = imageData.data[srcIdx + 1];
              canvas.data[dstIdx + 2] = imageData.data[srcIdx + 2];
              canvas.data[dstIdx + 3] = imageData.data[srcIdx + 3];
            }
          }
        },
      };
    },
  };
  return canvas;
}

class BinaryStreamReader {
  constructor(stream) {
    this.stream = stream;
    this.chunks = [];
    this.bufferedBytes = 0;
    this.ended = false;
    this.error = null;
    this.waiter = null;

    stream.on("data", (chunk) => {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      if (buf.length > 0) {
        this.chunks.push(buf);
        this.bufferedBytes += buf.length;
        this._notify();
      }
    });
    stream.on("end", () => {
      this.ended = true;
      this._notify();
    });
    stream.on("error", (err) => {
      this.error = err;
      this._notify();
    });
  }

  _notify() {
    if (!this.waiter) return;
    const { needed, allowEof, resolve: res, reject: rej } = this.waiter;
    if (this.error) {
      this.waiter = null;
      rej(this.error);
      return;
    }
    if (this.bufferedBytes >= needed) {
      this.waiter = null;
      res(this._consume(needed));
      return;
    }
    if (this.ended) {
      this.waiter = null;
      if (allowEof && this.bufferedBytes === 0) {
        res(null);
      } else {
        rej(
          new Error(
            `Unexpected EOF on stdin: needed ${needed} bytes, got ${this.bufferedBytes}`
          )
        );
      }
    }
  }

  _consume(n) {
    if (n === 0) return Buffer.alloc(0);
    if (this.chunks.length > 0 && this.chunks[0].length === n) {
      const out = this.chunks.shift();
      this.bufferedBytes -= n;
      return out;
    }
    const out = Buffer.allocUnsafe(n);
    let offset = 0;
    while (offset < n) {
      const head = this.chunks[0];
      const take = Math.min(head.length, n - offset);
      head.copy(out, offset, 0, take);
      offset += take;
      if (take === head.length) {
        this.chunks.shift();
      } else {
        this.chunks[0] = head.subarray(take);
      }
    }
    this.bufferedBytes -= n;
    return out;
  }

  readExact(n, allowEof = false) {
    if (this.error) return Promise.reject(this.error);
    if (this.bufferedBytes >= n) return Promise.resolve(this._consume(n));
    if (this.ended) {
      if (allowEof && this.bufferedBytes === 0) return Promise.resolve(null);
      return Promise.reject(
        new Error(
          `Unexpected EOF on stdin: needed ${n} bytes, got ${this.bufferedBytes}`
        )
      );
    }
    return new Promise((res, rej) => {
      this.waiter = { needed: n, allowEof, resolve: res, reject: rej };
    });
  }
}

function writeAll(stream, buffers) {
  return new Promise((resolveWrite, rejectWrite) => {
    const combined = Buffer.concat(buffers);
    const onError = (err) => {
      stream.off("drain", onDrain);
      rejectWrite(err);
    };
    const onDrain = () => {
      stream.off("error", onError);
      resolveWrite();
    };
    stream.once("error", onError);
    if (stream.write(combined)) {
      stream.off("error", onError);
      resolveWrite();
    } else {
      stream.once("drain", onDrain);
    }
  });
}

function isPaletteEntryArray(palette) {
  return (
    Array.isArray(palette) &&
    palette.length > 0 &&
    palette.every(
      (entry) =>
        typeof entry === "object" &&
        entry !== null &&
        typeof entry.color === "string" &&
        typeof entry.deviceColor === "string"
    )
  );
}

function resolvePaletteInputs(lib, palette, deviceColorsPalette) {
  if (typeof palette === "string") {
    const calibratedColors = lib.getDefaultPalettes(palette);
    let deviceColors;
    if (typeof deviceColorsPalette === "string") {
      deviceColors = lib.getDeviceColorsForPalette(palette, deviceColorsPalette);
    } else if (Array.isArray(deviceColorsPalette)) {
      deviceColors = deviceColorsPalette;
    } else {
      deviceColors = lib.getDeviceColors(palette);
    }
    return {
      paletteForDither: palette,
      paletteForSuggest: calibratedColors,
      paletteForReplace: {
        originalColors: calibratedColors,
        replaceColors: deviceColors,
      },
      calibratedColors,
      deviceColors,
    };
  }

  if (isPaletteEntryArray(palette)) {
    const calibratedColors = palette.map((e) => e.color);
    const deviceColors = Array.isArray(deviceColorsPalette)
      ? deviceColorsPalette
      : palette.map((e) => e.deviceColor);
    const replacePalette = Array.isArray(deviceColorsPalette)
      ? { originalColors: calibratedColors, replaceColors: deviceColors }
      : palette;
    return {
      paletteForDither: palette,
      paletteForSuggest: palette,
      paletteForReplace: replacePalette,
      calibratedColors,
      deviceColors,
    };
  }

  if (Array.isArray(palette)) {
    const calibratedColors = palette;
    let deviceColors = palette;
    let paletteForReplace = null;
    if (typeof deviceColorsPalette === "string") {
      deviceColors = lib.getDeviceColors(deviceColorsPalette);
      paletteForReplace = {
        originalColors: calibratedColors,
        replaceColors: deviceColors,
      };
    } else if (Array.isArray(deviceColorsPalette)) {
      deviceColors = deviceColorsPalette;
      paletteForReplace = {
        originalColors: calibratedColors,
        replaceColors: deviceColors,
      };
    }
    return {
      paletteForDither: palette,
      paletteForSuggest: palette,
      paletteForReplace,
      calibratedColors,
      deviceColors,
    };
  }

  throw new Error("Unsupported palette format.");
}

async function processRequest(lib, meta, rgbaBytes) {
  const {
    width,
    height,
    palette = "aitjcize-spectra6",
    deviceColorsPalette = null,
    ditherOptions = {},
    auto = false,
    autoLayered = false,
    autoIntent = null,
    outputMode = "device",
    skipAdjustments = false,
  } = meta;

  const expectedLen = width * height * 4;
  if (rgbaBytes.length !== expectedLen) {
    throw new Error(
      `RGBA buffer size mismatch: expected ${expectedLen} bytes for ${width}x${height}, got ${rgbaBytes.length}`
    );
  }

  const resolved = resolvePaletteInputs(lib, palette, deviceColorsPalette);
  const sourceCanvas = createCanvas(rgbaBytes, width, height);
  const ditheredCanvas = createCanvas(new Uint8ClampedArray(expectedLen), width, height);

  let suggestionSummary = null;
  let mergedOptions = { ...ditherOptions, palette: resolved.paletteForDither };

  if (auto) {
    const suggestInput = autoIntent ? { intent: autoIntent } : {};
    const suggestion = autoLayered
      ? lib.suggestLayeredCanvasProcessingOptions(
          sourceCanvas,
          resolved.paletteForSuggest,
          suggestInput
        )
      : lib.suggestCanvasProcessingOptions(
          sourceCanvas,
          resolved.paletteForSuggest,
          suggestInput
        );
    mergedOptions = {
      ...suggestion.ditherOptions,
      ...ditherOptions,
      palette: resolved.paletteForDither,
    };
    suggestionSummary = {
      imageKind: suggestion.imageKind,
      intent: suggestion.intent,
      strategy: suggestion.strategy ?? null,
      reasons: suggestion.reasons,
      scores: suggestion.scores,
      ditherOptions: suggestion.ditherOptions,
      classification: suggestion.classification,
    };
  }

  if (skipAdjustments) {
    await lib.ditherCanvas(sourceCanvas, ditheredCanvas, mergedOptions);
  } else {
    await lib.ditherImage(sourceCanvas, ditheredCanvas, mergedOptions);
  }

  const wantPreview = outputMode === "preview" || outputMode === "both";
  const wantDevice = outputMode === "device" || outputMode === "both";

  let deviceBuffer = null;
  if (wantDevice) {
    if (resolved.paletteForReplace) {
      const deviceCanvas = createCanvas(
        new Uint8ClampedArray(expectedLen),
        width,
        height
      );
      lib.replaceColors(ditheredCanvas, deviceCanvas, resolved.paletteForReplace);
      deviceBuffer = Buffer.from(
        deviceCanvas.data.buffer,
        deviceCanvas.data.byteOffset,
        deviceCanvas.data.byteLength
      );
    } else {
      deviceBuffer = Buffer.from(
        ditheredCanvas.data.buffer,
        ditheredCanvas.data.byteOffset,
        ditheredCanvas.data.byteLength
      );
    }
  }

  const previewBuffer = wantPreview
    ? Buffer.from(
        ditheredCanvas.data.buffer,
        ditheredCanvas.data.byteOffset,
        ditheredCanvas.data.byteLength
      )
    : null;

  const responseMeta = {
    ok: true,
    width: ditheredCanvas.width,
    height: ditheredCanvas.height,
    hasPreview: wantPreview,
    hasDevice: wantDevice,
    calibratedColors: resolved.calibratedColors,
    deviceColors: resolved.deviceColors,
    suggestion: suggestionSummary,
  };

  const payloadBuffers = [];
  if (previewBuffer) payloadBuffers.push(previewBuffer);
  if (deviceBuffer) payloadBuffers.push(deviceBuffer);
  return { responseMeta, payloadBuffers };
}

function parseArgs(argv) {
  let worker = false;
  let distPath = null;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--worker") {
      worker = true;
    } else if (arg === "--dist" && i + 1 < argv.length) {
      distPath = argv[++i];
    }
  }
  return { worker, distPath };
}

async function sendFrame(metaObj, payloadBuffers = []) {
  const metaBuf = Buffer.from(JSON.stringify(metaObj), "utf8");
  const header = Buffer.allocUnsafe(4);
  header.writeUInt32BE(metaBuf.length, 0);
  await writeAll(process.stdout, [header, metaBuf, ...payloadBuffers]);
}

async function main() {
  const { worker, distPath } = parseArgs(process.argv.slice(2));
  const here = dirname(fileURLToPath(import.meta.url));
  const targetDist = distPath
    ? resolve(distPath)
    : resolve(here, "..", "..", "dist", "index.mjs");

  const lib = await import(pathToFileURL(targetDist).href);
  const reader = new BinaryStreamReader(process.stdin);

  do {
    const lenBuf = await reader.readExact(4, true);
    if (lenBuf === null) break;

    const metaLen = lenBuf.readUInt32BE(0);
    const metaBuf = await reader.readExact(metaLen);
    const meta = JSON.parse(metaBuf.toString("utf8"));

    const pixelByteCount = meta.width * meta.height * 4;
    const rgbaBytes = await reader.readExact(pixelByteCount);

    try {
      const { responseMeta, payloadBuffers } = await processRequest(
        lib,
        meta,
        rgbaBytes
      );
      await sendFrame(responseMeta, payloadBuffers);
    } catch (err) {
      await sendFrame({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
        stack: err instanceof Error ? err.stack : null,
      });
      if (!worker) {
        process.exitCode = 1;
        break;
      }
    }
  } while (worker);
}

main().catch((err) => {
  originalStderrLog(err instanceof Error ? err.stack || err.message : String(err));
  process.exit(1);
});
