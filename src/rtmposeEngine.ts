import * as ort from 'onnxruntime-web/wasm';
import type { Landmark2D } from './types';

export interface RtmHandDetection {
  landmarks: Landmark2D[]; // 21 normalized [0..1] landmarks in raw video coordinates
  score: number;
}

interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
}

const CACHE_NAME = 'pop-balloon-rtm-models-v1';
const DET_SIZE = 320;
const POSE_SIZE = 256;
const SIMCC_BINS = 512;
const NUM_KPTS = 21;

// RTMDet uses BGR mean/std (MMDeploy pipeline.json: to_rgb=false)
const DET_MEAN_B = 103.53;
const DET_MEAN_G = 116.28;
const DET_MEAN_R = 123.675;
const DET_INV_STD_B = 1 / 57.375;
const DET_INV_STD_G = 1 / 57.12;
const DET_INV_STD_R = 1 / 58.395;

// RTMPose-m-Hand5 uses RGB mean/std (MMDeploy pipeline.json: to_rgb=true)
const POSE_MEAN_R = 123.675;
const POSE_MEAN_G = 116.28;
const POSE_MEAN_B = 103.53;
const POSE_INV_STD_R = 1 / 58.395;
const POSE_INV_STD_G = 1 / 57.12;
const POSE_INV_STD_B = 1 / 57.375;

function boxIoU(a: BBox, b: BBox): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
  return inter / (areaA + areaB - inter);
}

function nmsBoxes(boxes: BBox[], iouThr = 0.42, maxKeep = 2): BBox[] {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept: BBox[] = [];
  for (const cand of sorted) {
    if (kept.length >= maxKeep) break;
    if (kept.every((k) => boxIoU(k, cand) < iouThr)) {
      kept.push(cand);
    }
  }
  return kept;
}

/**
 * Fetches an ONNX model binary with persistent Cache API storage (instant <0.8s repeat opens!)
 * and real-time byte-level download progress across CDN + local fallbacks.
 */
async function fetchBinaryWithCache(
  urls: string[],
  cacheKey: string,
  expectedBytes: number,
  onBytes: (loaded: number, total: number) => void
): Promise<Uint8Array> {
  let cache: Cache | null = null;
  try {
    if (typeof caches !== 'undefined') {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(cacheKey);
      if (cached && cached.ok) {
        const buf = new Uint8Array(await cached.arrayBuffer());
        if (buf.byteLength > 100_000) {
          onBytes(buf.byteLength, buf.byteLength);
          return buf;
        }
      }
    }
  } catch {
    cache = null;
  }

  let lastErr: unknown = null;
  for (let uIdx = 0; uIdx < urls.length; uIdx++) {
    const url = urls[uIdx];
    const isSameOrigin = url.startsWith(window.location.origin);
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    // Strict connect/idle timeout so stalled CDNs fail over rapidly instead of hanging forever on mobile!
    let timeoutId = window.setTimeout(() => controller?.abort(), isSameOrigin ? 20000 : 8000);
    const bumpWatchdog = () => {
      window.clearTimeout(timeoutId);
      timeoutId = window.setTimeout(() => controller?.abort(), 12000);
    };

    try {
      const resp = await fetch(url, {
        mode: isSameOrigin ? 'same-origin' : 'cors',
        signal: controller?.signal,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
      bumpWatchdog();
      const contentLen = Number(resp.headers.get('content-length') || 0);
      const total = contentLen > 0 ? contentLen : expectedBytes;

      let bytes: Uint8Array;
      if (resp.body && typeof resp.body.getReader === 'function') {
        const reader = resp.body.getReader();
        const chunks: Uint8Array[] = [];
        let loaded = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          bumpWatchdog();
          if (value) {
            chunks.push(value);
            loaded += value.byteLength;
            onBytes(loaded, Math.max(total, loaded));
          }
        }
        bytes = new Uint8Array(loaded);
        let offset = 0;
        for (const chunk of chunks) {
          bytes.set(chunk, offset);
          offset += chunk.byteLength;
        }
      } else {
        bytes = new Uint8Array(await resp.arrayBuffer());
        onBytes(bytes.byteLength, bytes.byteLength);
      }
      window.clearTimeout(timeoutId);

      if (bytes.byteLength < 100_000) {
        throw new Error(`Truncated model (${bytes.byteLength}B) from ${url}`);
      }

      // Persist in Cache API so subsequent loads are instant!
      if (cache) {
        try {
          const copy = new Uint8Array(bytes.byteLength);
          copy.set(bytes);
          await cache.put(
            cacheKey,
            new Response(copy.buffer, {
              headers: { 'Content-Type': 'application/octet-stream' },
            })
          );
        } catch {
          // Ignore quota errors
        }
      }

      return bytes;
    } catch (err) {
      window.clearTimeout(timeoutId);
      lastErr = err;
    }
  }

  throw lastErr ?? new Error(`Failed to fetch ${cacheKey}`);
}

/**
 * Glove-Resilient 2D Hand Pose Engine:
 *   Stage 1: RTMDet-nano-hand (Color + Luminance Grayscale dual-pass for black/blue/white/robot gloves)
 *   Stage 2: RTMPose-m-Hand5 INT8 (SimCC 21-keypoint detector trained on 5 diverse hand datasets)
 *   Fast Load: Background Cache API prefetch at page boot + live % progress!
 */
export class RtmPoseHandEngine {
  private detSession: ort.InferenceSession | null = null;
  private poseSession: ort.InferenceSession | null = null;
  private initPromise: Promise<void> | null = null;
  private prefetchPromise: Promise<{ detBytes: Uint8Array; poseBytes: Uint8Array }> | null = null;

  private progressListeners: Array<(pct: number) => void> = [];
  private lastProgressPct = 0;

  private detCanvas: HTMLCanvasElement;
  private detCtx: CanvasRenderingContext2D;
  private detInputBuf = new Float32Array(3 * DET_SIZE * DET_SIZE);

  private poseCanvas: HTMLCanvasElement;
  private poseCtx: CanvasRenderingContext2D;
  private poseInputBuf = new Float32Array(3 * POSE_SIZE * POSE_SIZE);

  private trackedBoxes: BBox[] = [];
  private framesSinceDet = 999;

  constructor() {
    this.detCanvas = document.createElement('canvas');
    this.detCanvas.width = DET_SIZE;
    this.detCanvas.height = DET_SIZE;
    this.detCtx = this.detCanvas.getContext('2d', { willReadFrequently: true })!;

    this.poseCanvas = document.createElement('canvas');
    this.poseCanvas.width = POSE_SIZE;
    this.poseCanvas.height = POSE_SIZE;
    this.poseCtx = this.poseCanvas.getContext('2d', { willReadFrequently: true })!;
  }

  public isReady(): boolean {
    return Boolean(this.detSession && this.poseSession);
  }

  public getProgressPct(): number {
    return this.lastProgressPct;
  }

  public onProgress(cb: (pct: number) => void): () => void {
    this.progressListeners.push(cb);
    if (this.lastProgressPct > 0) cb(this.lastProgressPct);
    return () => {
      this.progressListeners = this.progressListeners.filter((fn) => fn !== cb);
    };
  }

  private emitProgress(pct: number): void {
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    if (clamped !== this.lastProgressPct) {
      this.lastProgressPct = clamped;
      for (const cb of this.progressListeners) cb(clamped);
    }
  }

  public resetTracking(): void {
    this.trackedBoxes = [];
    this.framesSinceDet = 999;
  }

  private getModelUrls(): {
    wasmPrefixes: Array<string | undefined>;
    detUrls: string[];
    poseUrls: string[];
  } {
    const baseUrl = new URL('./', window.location.href).href;
    const localDet = `${baseUrl}models/rtmdet_hand.onnx`;
    const localPose = `${baseUrl}models/rtmpose_hand5_int8.onnx`;

    const jsdDet = 'https://cdn.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/models/rtmdet_hand.onnx';
    const jsdPose = 'https://cdn.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/models/rtmpose_hand5_int8.onnx';

    const fastlyDet = 'https://fastly.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/models/rtmdet_hand.onnx';
    const fastlyPose = 'https://fastly.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/models/rtmpose_hand5_int8.onnx';

    // Same-origin FIRST: reuses existing HTTP/2 TLS connection with zero CORS/ITP stalls on iPhone Safari,
    // with fastly + jsdelivr CDN fallbacks if ever needed!
    const isGitHubPages = window.location.hostname.endsWith('.github.io');
    return isGitHubPages
      ? {
          wasmPrefixes: [
            undefined,
            'https://fastly.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
            'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/',
          ],
          detUrls: [localDet, fastlyDet, jsdDet],
          poseUrls: [localPose, fastlyPose, jsdPose],
        }
      : {
          wasmPrefixes: [undefined, 'https://fastly.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'],
          detUrls: [localDet, fastlyDet],
          poseUrls: [localPose, fastlyPose],
        };
  }

  /**
   * Starts downloading ONNX model binaries into Cache API immediately (zero WASM RAM spike!).
   * Safe to call at page boot on both Desktop & Mobile; init() reuses the exact in-flight download.
   */
  public prefetchWeights(): Promise<{ detBytes: Uint8Array; poseBytes: Uint8Array }> {
    if (this.prefetchPromise) return this.prefetchPromise;

    const { detUrls, poseUrls } = this.getModelUrls();
    let detLoaded = 0;
    let detTotal = 4_010_667;
    let poseLoaded = 0;
    let poseTotal = 13_880_000;

    const updatePct = () => {
      const total = detTotal + poseTotal;
      const loaded = detLoaded + poseLoaded;
      // Reserve 92..100% for WASM session compile
      this.emitProgress(Math.min(92, (loaded / Math.max(1, total)) * 92));
    };

    this.prefetchPromise = Promise.all([
      fetchBinaryWithCache(detUrls, '/cache/rtmdet_hand_v1.onnx', detTotal, (l, t) => {
        detLoaded = l;
        detTotal = t;
        updatePct();
      }),
      fetchBinaryWithCache(poseUrls, '/cache/rtmpose_hand5_int8_v1.onnx', poseTotal, (l, t) => {
        poseLoaded = l;
        poseTotal = t;
        updatePct();
      }),
    ])
      .then(([detBytes, poseBytes]) => ({ detBytes, poseBytes }))
      .catch((err) => {
        this.prefetchPromise = null;
        throw err;
      });

    return this.prefetchPromise;
  }

  public async init(): Promise<void> {
    if (this.detSession && this.poseSession) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;
      ort.env.wasm.numThreads =
        typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated
          ? Math.min(4, navigator.hardwareConcurrency || 2)
          : 1;

      const { detBytes, poseBytes } = await this.prefetchWeights();
      this.emitProgress(94);

      const { wasmPrefixes } = this.getModelUrls();
      let lastErr: unknown = null;

      for (const prefix of wasmPrefixes) {
        try {
          ort.env.wasm.wasmPaths = prefix;
          const opts: ort.InferenceSession.SessionOptions = {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
          };
          const detSess = await ort.InferenceSession.create(detBytes, opts);
          this.emitProgress(97);
          const poseSess = await ort.InferenceSession.create(poseBytes, opts);
          this.detSession = detSess;
          this.poseSession = poseSess;
          this.emitProgress(100);
          return;
        } catch (err) {
          lastErr = err;
        }
      }
      throw lastErr ?? new Error('Unable to initialize RTMPose-Hand5 ONNX engine');
    })().catch((err) => {
      this.initPromise = null;
      throw err;
    });

    return this.initPromise;
  }

  public async detect(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcW: number,
    srcH: number
  ): Promise<RtmHandDetection[]> {
    if (!this.detSession || !this.poseSession || srcW <= 0 || srcH <= 0) {
      return [];
    }

    this.framesSinceDet++;
    const needFullDet =
      this.trackedBoxes.length === 0 ||
      this.framesSinceDet >= 8 ||
      (this.trackedBoxes.length < 2 && this.framesSinceDet >= 12);

    let candidateBoxes: BBox[] = [...this.trackedBoxes];

    if (needFullDet) {
      this.framesSinceDet = 0;
      const freshBoxes = await this.runDetectorDualPass(source, srcW, srcH);

      if (this.trackedBoxes.length === 0) {
        candidateBoxes = freshBoxes;
      } else {
        const merged: BBox[] = [...this.trackedBoxes];
        for (const fb of freshBoxes) {
          if (merged.length >= 2) break;
          if (merged.every((tb) => boxIoU(tb, fb) < 0.35)) {
            merged.push(fb);
          }
        }
        candidateBoxes = merged.slice(0, 2);
      }
    }

    if (candidateBoxes.length === 0) {
      this.trackedBoxes = [];
      return [];
    }

    const detections: RtmHandDetection[] = [];
    const nextTracked: BBox[] = [];

    for (const box of candidateBoxes.slice(0, 2)) {
      const poseRes = await this.runPoseOnBox(source, srcW, srcH, box);
      if (!poseRes) continue;
      detections.push(poseRes.detection);
      nextTracked.push(poseRes.tightBox);
    }

    if (nextTracked.length === 2 && boxIoU(nextTracked[0], nextTracked[1]) > 0.55) {
      if (detections[0].score >= detections[1].score) {
        detections.pop();
        nextTracked.pop();
      } else {
        detections.shift();
        nextTracked.shift();
      }
    }

    this.trackedBoxes = nextTracked;
    return detections;
  }

  private async runDetectorDualPass(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcW: number,
    srcH: number
  ): Promise<BBox[]> {
    const ratio = Math.min(DET_SIZE / srcH, DET_SIZE / srcW);
    const nw = Math.max(1, Math.floor(srcW * ratio));
    const nh = Math.max(1, Math.floor(srcH * ratio));

    this.detCtx.fillStyle = 'rgb(114,114,114)';
    this.detCtx.fillRect(0, 0, DET_SIZE, DET_SIZE);
    this.detCtx.drawImage(source, 0, 0, srcW, srcH, 0, 0, nw, nh);
    const rgba = this.detCtx.getImageData(0, 0, DET_SIZE, DET_SIZE).data;

    // Pass 1: Standard BGR pass
    const colorBoxes = await this.runDetPass(rgba, ratio, srcW, srcH, false, 0.28);

    // Pass 2: Luminance Grayscale pass (boosts black, blue, white & colored gloves)
    if (colorBoxes.length < 2) {
      const grayBoxes = await this.runDetPass(rgba, ratio, srcW, srcH, true, 0.25);
      return nmsBoxes([...colorBoxes, ...grayBoxes], 0.42, 2);
    }

    return nmsBoxes(colorBoxes, 0.42, 2);
  }

  private async runDetPass(
    rgba: Uint8ClampedArray,
    ratio: number,
    srcW: number,
    srcH: number,
    grayscale: boolean,
    scoreThr: number
  ): Promise<BBox[]> {
    const plane = DET_SIZE * DET_SIZE;
    const buf = this.detInputBuf;

    if (grayscale) {
      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        const lum = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
        buf[i] = (lum - DET_MEAN_B) * DET_INV_STD_B;
        buf[plane + i] = (lum - DET_MEAN_G) * DET_INV_STD_G;
        buf[2 * plane + i] = (lum - DET_MEAN_R) * DET_INV_STD_R;
      }
    } else {
      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        buf[i] = (rgba[p + 2] - DET_MEAN_B) * DET_INV_STD_B;
        buf[plane + i] = (rgba[p + 1] - DET_MEAN_G) * DET_INV_STD_G;
        buf[2 * plane + i] = (rgba[p] - DET_MEAN_R) * DET_INV_STD_R;
      }
    }

    const tensor = new ort.Tensor('float32', buf, [1, 3, DET_SIZE, DET_SIZE]);
    const outputs = await this.detSession!.run({ input: tensor });
    const detsTensor = outputs.dets ?? outputs[this.detSession!.outputNames[0]];
    const data = detsTensor.data as Float32Array;
    const count = Math.floor(data.length / 5);

    const minSize = Math.min(srcW, srcH) * 0.05;
    const boxes: BBox[] = [];
    for (let i = 0; i < count; i++) {
      const off = i * 5;
      const score = data[off + 4];
      if (score < scoreThr) continue;
      const x1 = Math.max(0, data[off] / ratio);
      const y1 = Math.max(0, data[off + 1] / ratio);
      const x2 = Math.min(srcW, data[off + 2] / ratio);
      const y2 = Math.min(srcH, data[off + 3] / ratio);
      if (x2 - x1 < minSize || y2 - y1 < minSize) continue;
      boxes.push({ x1, y1, x2, y2, score });
    }
    return boxes;
  }

  private async runPoseOnBox(
    source: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    srcW: number,
    srcH: number,
    box: BBox
  ): Promise<{ detection: RtmHandDetection; tightBox: BBox } | null> {
    const cx = (box.x1 + box.x2) * 0.5;
    const cy = (box.y1 + box.y2) * 0.5;
    const side = Math.max(
      Math.max(box.x2 - box.x1, box.y2 - box.y1) * 1.32,
      Math.min(srcW, srcH) * 0.14
    );
    const cropX0 = cx - side * 0.5;
    const cropY0 = cy - side * 0.5;

    const sx1 = Math.max(0, cropX0);
    const sy1 = Math.max(0, cropY0);
    const sx2 = Math.min(srcW, cropX0 + side);
    const sy2 = Math.min(srcH, cropY0 + side);
    if (sx2 - sx1 < 4 || sy2 - sy1 < 4) return null;

    const scaleToPose = POSE_SIZE / side;
    const dx = (sx1 - cropX0) * scaleToPose;
    const dy = (sy1 - cropY0) * scaleToPose;
    const dw = (sx2 - sx1) * scaleToPose;
    const dh = (sy2 - sy1) * scaleToPose;

    this.poseCtx.fillStyle = 'rgb(114,114,114)';
    this.poseCtx.fillRect(0, 0, POSE_SIZE, POSE_SIZE);
    this.poseCtx.drawImage(source, sx1, sy1, sx2 - sx1, sy2 - sy1, dx, dy, dw, dh);

    const rgba = this.poseCtx.getImageData(0, 0, POSE_SIZE, POSE_SIZE).data;
    const plane = POSE_SIZE * POSE_SIZE;
    const buf = this.poseInputBuf;

    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      buf[i] = (rgba[p] - POSE_MEAN_R) * POSE_INV_STD_R;
      buf[plane + i] = (rgba[p + 1] - POSE_MEAN_G) * POSE_INV_STD_G;
      buf[2 * plane + i] = (rgba[p + 2] - POSE_MEAN_B) * POSE_INV_STD_B;
    }

    const tensor = new ort.Tensor('float32', buf, [1, 3, POSE_SIZE, POSE_SIZE]);
    const outputs = await this.poseSession!.run({ input: tensor });
    const simccX = (outputs.simcc_x ?? outputs[this.poseSession!.outputNames[0]]).data as Float32Array;
    const simccY = (outputs.simcc_y ?? outputs[this.poseSession!.outputNames[1]]).data as Float32Array;

    const landmarks: Landmark2D[] = new Array(NUM_KPTS);
    const kptScores = new Float32Array(NUM_KPTS);
    let scoreSum = 0;
    let minPx = Infinity;
    let minPy = Infinity;
    let maxPx = -Infinity;
    let maxPy = -Infinity;

    for (let k = 0; k < NUM_KPTS; k++) {
      const base = k * SIMCC_BINS;
      let bestX = 0;
      let maxValX = -Infinity;
      let bestY = 0;
      let maxValY = -Infinity;

      for (let b = 0; b < SIMCC_BINS; b++) {
        const vx = simccX[base + b];
        if (vx > maxValX) {
          maxValX = vx;
          bestX = b;
        }
        const vy = simccY[base + b];
        if (vy > maxValY) {
          maxValY = vy;
          bestY = b;
        }
      }

      const px = ((bestX * 0.5) / POSE_SIZE) * side + cropX0;
      const py = ((bestY * 0.5) / POSE_SIZE) * side + cropY0;
      const sc = Math.min(maxValX, maxValY);
      kptScores[k] = sc;
      scoreSum += sc;

      landmarks[k] = {
        x: Math.min(1, Math.max(0, px / srcW)),
        y: Math.min(1, Math.max(0, py / srcH)),
      };

      if (px < minPx) minPx = px;
      if (py < minPy) minPy = py;
      if (px > maxPx) maxPx = px;
      if (py > maxPy) maxPy = py;
    }

    const meanScore = scoreSum / NUM_KPTS;
    const keyTriadScore = (kptScores[0] + kptScores[4] + kptScores[8]) / 3;
    if (meanScore < 0.22 || keyTriadScore < 0.2) {
      return null;
    }

    const padX = Math.max(12, (maxPx - minPx) * 0.12);
    const padY = Math.max(12, (maxPy - minPy) * 0.12);
    const tightBox: BBox = {
      x1: Math.max(0, minPx - padX),
      y1: Math.max(0, minPy - padY),
      x2: Math.min(srcW, maxPx + padX),
      y2: Math.min(srcH, maxPy + padY),
      score: meanScore,
    };

    return {
      detection: { landmarks, score: meanScore },
      tightBox,
    };
  }
}
