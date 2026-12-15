import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import { fetchCachedAssetWithRace, formatMB } from './fastAssetLoader';
import { OneEuroFilter, OneEuroFilter2D } from './filters';
import type { RtmHandDetection, RtmPoseHandEngine } from './rtmposeEngine';
import type {
  CameraDeviceInfo,
  CameraFacingMode,
  CameraSelection,
  CameraStatus,
  HandModelMode,
  Landmark2D,
  ModelLoadProgress,
  PinchState,
  TrackedHand,
} from './types';

export interface VideoCoverRect {
  drawX: number;
  drawY: number;
  drawW: number;
  drawH: number;
}

/**
 * Computes natural uncropped stage rectangle (object-fit: contain) so the full camera
 * field of view is ALWAYS visible without telephoto zoom or hand cut-off, while keeping
 * video rendering and 2D hand landmarks 1:1 aligned on any viewport (PC 16:9, Mobile 9:16,
 * or 4:3 external USB cameras like RealSense D405).
 */
export function getVideoCoverRect(
  videoW: number,
  videoH: number,
  canvasW: number,
  canvasH: number
): VideoCoverRect {
  if (videoW <= 0 || videoH <= 0) {
    return { drawX: 0, drawY: 0, drawW: canvasW, drawH: canvasH };
  }
  const padFactor = canvasW >= 720 ? 0.94 : 0.98;
  const scale = Math.min((canvasW * padFactor) / videoW, (canvasH * padFactor) / videoH);
  const drawW = videoW * scale;
  const drawH = videoH * scale;
  const drawX = (canvasW - drawW) * 0.5;
  const drawY = (canvasH - drawH) * 0.5;
  return { drawX, drawY, drawW, drawH };
}

export function isMobileBrowser(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  if (/Android|iPhone|iPad|iPod|Mobile|MicroMessenger|WeChat/i.test(ua)) return true;
  if (typeof window !== 'undefined' && window.matchMedia?.('(pointer: coarse)').matches) return true;
  return false;
}

function isInAppWebView(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /MicroMessenger|WeChat|QQ\/|Weibo|DingTalk|Lark|Feishu|ByteDance/i.test(navigator.userAgent || '');
}

function isDepthOrIrCameraLabel(label: string): boolean {
  return /(realsense|depth|\bir\b|infrared|kinect|orbbec|tof)/i.test(label);
}

function classifyCameraLabel(label: string): CameraDeviceInfo['kindHint'] {
  const lower = label.toLowerCase();
  if (/(back|rear|environment|world|后置|背面)/.test(lower)) return 'rear';
  if (/(front|user|selfie|facetime|integrated|built-in|前置|内置)/.test(lower)) return 'front';
  if (/(usb|external|logitech|brio|c920|c922|elgato|obs|capture|cam link|realsense|kinect|insta360|外接)/.test(lower)) {
    return 'external';
  }
  return 'unknown';
}

function formatDeviceLabel(rawLabel: string, index: number, hint: CameraDeviceInfo['kindHint']): string {
  const trimmed = rawLabel.trim();
  if (trimmed) {
    if (hint === 'external' && !trimmed.includes('外接')) return `🔌 ${trimmed}`;
    if (hint === 'rear') return `📷 ${trimmed}`;
    if (hint === 'front') return `🤳 ${trimmed}`;
    return trimmed;
  }
  return `摄像头 ${index + 1}`;
}

interface HandSlot {
  id: string;
  landmarkFilters: OneEuroFilter2D[];
  pinchRatioFilter: OneEuroFilter;
  state: PinchState;
  lastTriggerMs: number;
  lastSeenMs: number;
  pinchPulse: number;
  lastHand: TrackedHand | null;
}

function createHandSlot(id: string): HandSlot {
  const landmarkFilters: OneEuroFilter2D[] = [];
  for (let i = 0; i < 21; i++) {
    // Snappy low-latency OneEuro tuning modeled on shadow-pong:
    // steady when still (2.0 Hz), near-zero lag (<1 frame) during fast balloon-popping motion!
    landmarkFilters.push(new OneEuroFilter2D(2.0, 0.08, 1.2));
  }
  return {
    id,
    landmarkFilters,
    // Fast pinch-ratio filter so OPEN -> PINCH snaps on the very first closing frame
    pinchRatioFilter: new OneEuroFilter(4.5, 0.35, 1.2),
    state: 'OPEN',
    lastTriggerMs: -1000,
    lastSeenMs: -1000,
    pinchPulse: 0,
    lastHand: null,
  };
}

const MP_TV_VERSION = '0.10.14';
const PINCH_DEBOUNCE_MS = 85;
const HAND_PERSIST_MS = 180; // Tight persistence: Pose+Hand fusion handles dropouts without ghost lag

type RawLandmark = { x: number; y: number; z?: number; visibility?: number };
type FusedDetection = {
  lms: Landmark2D[];
  score: number;
  source: 'hand+pose' | 'hand' | 'pose' | 'rtmpose';
  canPinch: boolean;
};

/**
 * Synthesizes a geometrically clean 21-point cartoon glove hand from MediaPipe Pose arm/hand
 * landmarks (wrist, elbow, pinky, index, thumb) so gloved hands stay smoothly visible even on
 * frames where HandLandmarker temporarily loses dark/thick gloves.
 */
function synthesizeHandFromPose(
  wrist: Landmark2D,
  elbow: Landmark2D,
  pinky: Landmark2D,
  index: Landmark2D,
  thumb: Landmark2D,
  aspect: number
): Landmark2D[] {
  // Vector along palm forward direction (wrist -> midpoint of index & pinky)
  const midX = (index.x + pinky.x) * 0.5;
  const midY = (index.y + pinky.y) * 0.5;
  let fx = (midX - wrist.x) * aspect;
  let fy = midY - wrist.y;
  let flen = Math.hypot(fx, fy);

  // Fallback to forearm extension if pose hand tips collapsed onto wrist
  if (flen < 0.025) {
    fx = (wrist.x - elbow.x) * aspect;
    fy = wrist.y - elbow.y;
    const armLen = Math.hypot(fx, fy);
    flen = Math.max(0.055, armLen * 0.38);
    if (armLen > 1e-4) {
      fx = (fx / armLen) * flen;
      fy = (fy / armLen) * flen;
    } else {
      fx = 0;
      fy = -0.07;
      flen = 0.07;
    }
  }

  // Unit forward & right axes in aspect-corrected isotropic space
  const ufx = fx / flen;
  const ufy = fy / flen;
  // Determine handedness / lateral side using actual index -> pinky direction
  const ipx = (pinky.x - index.x) * aspect;
  const ipy = pinky.y - index.y;
  let urx = -ufy;
  let ury = ufx;
  if (ipx * urx + ipy * ury < 0) {
    urx = -urx;
    ury = -ury;
  }

  // Clamp hand scale to realistic normalized proportions
  const palmLen = Math.max(0.055, Math.min(0.18, flen * 1.08));
  const palmWid = palmLen * 0.78;

  const pt = (fwd: number, lat: number): Landmark2D => ({
    x: wrist.x + (ufx * fwd * palmLen + urx * lat * palmWid) / aspect,
    y: wrist.y + (ufy * fwd * palmLen + ury * lat * palmWid),
  });

  // Also gently pull thumb/index tips toward actual Pose landmarks if well-separated
  const thumbTipEst = pt(0.95, -0.82);
  const indexTipEst = pt(1.78, -0.34);
  const thumbValid = Math.hypot((thumb.x - wrist.x) * aspect, thumb.y - wrist.y) > 0.02;
  const indexValid = Math.hypot((index.x - wrist.x) * aspect, index.y - wrist.y) > 0.02;

  const lms: Landmark2D[] = new Array(21);
  lms[0] = { x: wrist.x, y: wrist.y };
  // Thumb (1..4) — positioned open to avoid false pass-through pops in pose-only mode
  lms[1] = pt(0.24, -0.32);
  lms[2] = pt(0.48, -0.52);
  lms[3] = pt(0.72, -0.68);
  lms[4] = thumbValid
    ? { x: thumbTipEst.x * 0.72 + thumb.x * 0.28, y: thumbTipEst.y * 0.72 + thumb.y * 0.28 }
    : thumbTipEst;
  // Index (5..8)
  lms[5] = pt(0.92, -0.34);
  lms[6] = pt(1.26, -0.35);
  lms[7] = pt(1.54, -0.35);
  lms[8] = indexValid
    ? { x: indexTipEst.x * 0.75 + index.x * 0.25, y: indexTipEst.y * 0.75 + index.y * 0.25 }
    : indexTipEst;
  // Middle (9..12)
  lms[9] = pt(0.98, -0.06);
  lms[10] = pt(1.36, -0.06);
  lms[11] = pt(1.66, -0.06);
  lms[12] = pt(1.92, -0.06);
  // Ring (13..16)
  lms[13] = pt(0.92, 0.22);
  lms[14] = pt(1.26, 0.23);
  lms[15] = pt(1.54, 0.24);
  lms[16] = pt(1.76, 0.25);
  // Pinky (17..20)
  lms[17] = pt(0.82, 0.46);
  lms[18] = pt(1.08, 0.49);
  lms[19] = pt(1.30, 0.52);
  lms[20] = pt(1.48, 0.54);

  return lms;
}

export class HandTracker {
  private rtmEngine: RtmPoseHandEngine | null = null;
  private landmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private landmarkerPromise: Promise<'GPU' | 'CPU'> | null = null;
  private activeDelegate: 'GPU' | 'CPU' = 'GPU';
  private requestedModel: HandModelMode = 'mediapipe';
  private activeEngine: HandModelMode = 'mediapipe';

  // Pose + Hand fusion state (modeled on shadow-pong)
  private frameNo = 0;
  private inferMs = 0;
  private lastRawHands: Array<{ lms: RawLandmark[]; score: number }> = [];
  private lastRawPoses: RawLandmark[][] = [];
  private poseOffsets: Record<string, { du: number; dv: number }> = {};
  private lastTrackSrc = '--';

  // Async non-blocking RTMPose state (optional CPU fallback in Settings)
  private rtmBusy = false;
  private pendingRtmResult: { dets: RtmHandDetection[]; nowMs: number } | null = null;

  private video: HTMLVideoElement;
  private stream: MediaStream | null = null;
  private initPromise: Promise<boolean> | null = null;
  private lastVideoTime = -1;
  private lastDetectTs = 0;
  private lastPlayRetryMs = 0;
  private mpDetectFailCount = 0;
  private mpCpuFallbackStarted = false;
  private mpAssetsPromise: Promise<{
    handBytes: Uint8Array;
    poseBytes: Uint8Array;
    wasmBytes: Uint8Array;
    wasmJsBytes: Uint8Array;
    allCached: boolean;
  }> | null = null;
  private mpBlobUrls: string[] = [];
  private modelProgress: ModelLoadProgress = {
    state: 'idle',
    pct: 0,
    loadedBytes: 0,
    totalBytes: 0,
    label: '准备加载 GPU 手部+姿态融合引擎…',
    engineName: 'MediaPipe GPU',
  };
  private modelProgressListeners: Array<(p: ModelLoadProgress) => void> = [];
  private slots: HandSlot[] = [createHandSlot('hand-0'), createHandSlot('hand-1')];
  private status: CameraStatus = { state: 'idle', message: '等待启动摄像头' };
  private statusListeners: Array<(status: CameraStatus) => void> = [];
  private deviceListeners: Array<(devices: CameraDeviceInfo[]) => void> = [];
  private devices: CameraDeviceInfo[] = [];
  private probedStreamKinds = new Map<string, 'rgb' | 'gray'>();
  private currentSelection: CameraSelection = { mode: 'facing', facingMode: 'user', deviceId: '' };

  // FPS tracking
  private detectCount = 0;
  private fpsWindowStart = performance.now();
  private currentFps = 0;

  // Mouse/Touch fallback simulation state
  private mouseFallback = false;
  private pointerX = 0;
  private pointerY = 0;
  private pointerActive = false;
  private pointerDown = false;
  private pointerJustPressed = false;
  private pointerPulse = 0;

  constructor(videoElement: HTMLVideoElement, initialModel: HandModelMode = 'mediapipe') {
    this.video = videoElement;
    this.requestedModel = initialModel;
    this.activeEngine = initialModel;
    const poseExpected = isMobileBrowser() ? 5_777_746 : 9_398_198;
    this.modelProgress = {
      state: 'idle',
      pct: 0,
      loadedBytes: 0,
      totalBytes: initialModel === 'mediapipe' ? 7_819_105 + poseExpected + 9_423_986 + 209_826 : 32_730_000,
      label: '准备加载 GPU 手部+姿态融合引擎…',
      engineName: initialModel === 'mediapipe' ? 'MediaPipe GPU' : 'RTMPose-Hand5',
    };

    // Hot-plug detection for external USB cameras / capture devices
    if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === 'function') {
      navigator.mediaDevices.addEventListener('devicechange', () => {
        void this.refreshCameras();
      });
    }
    void this.refreshCameras();
  }

  public getTelemetry(): { fps: number; inferMs: number; delegate: 'GPU' | 'CPU'; engine: HandModelMode; trackSrc: string } {
    return {
      fps: this.currentFps,
      inferMs: Math.round(this.inferMs * 10) / 10,
      delegate: this.activeDelegate,
      engine: this.activeEngine,
      trackSrc: this.lastTrackSrc,
    };
  }

  public resumeVideoIfPaused(): void {
    if (this.stream && this.stream.active && this.video.paused) {
      this.primeVideoForIOS();
      this.video.play().catch(() => {});
    }
  }

  public isMobile(): boolean {
    return isMobileBrowser();
  }

  public getVideo(): HTMLVideoElement {
    return this.video;
  }

  public hasLiveStream(): boolean {
    return Boolean(this.stream && this.stream.active);
  }

  /**
   * Synchronously prepares the <video> element inside the user's tap gesture on iOS Safari
   * before any async getUserMedia call runs.
   */
  public primeVideoForIOS(): void {
    this.video.setAttribute('playsinline', 'true');
    this.video.setAttribute('webkit-playsinline', 'true');
    this.video.setAttribute('muted', 'true');
    this.video.setAttribute('autoplay', 'true');
    this.video.playsInline = true;
    this.video.muted = true;
    this.video.defaultMuted = true;
    this.video.autoplay = true;
  }

  public getStatus(): CameraStatus {
    return this.status;
  }

  public getDevices(): CameraDeviceInfo[] {
    return [...this.devices];
  }

  public getCurrentSelection(): CameraSelection {
    return { ...this.currentSelection };
  }

  public getActiveModel(): HandModelMode {
    return this.activeEngine;
  }

  public isMouseFallback(): boolean {
    return this.mouseFallback;
  }

  public onStatusChange(cb: (status: CameraStatus) => void): () => void {
    this.statusListeners.push(cb);
    cb(this.status);
    return () => {
      this.statusListeners = this.statusListeners.filter((fn) => fn !== cb);
    };
  }

  public onDevicesChange(cb: (devices: CameraDeviceInfo[]) => void): () => void {
    this.deviceListeners.push(cb);
    cb([...this.devices]);
    return () => {
      this.deviceListeners = this.deviceListeners.filter((fn) => fn !== cb);
    };
  }

  public getModelProgress(): ModelLoadProgress {
    return { ...this.modelProgress };
  }

  public onModelProgress(cb: (p: ModelLoadProgress) => void): () => void {
    this.modelProgressListeners.push(cb);
    cb({ ...this.modelProgress });
    return () => {
      this.modelProgressListeners = this.modelProgressListeners.filter((fn) => fn !== cb);
    };
  }

  private emitModelProgress(next: ModelLoadProgress): void {
    const pct = Math.max(0, Math.min(100, Math.round(next.pct)));
    const prev = this.modelProgress;
    if (pct === prev.pct && next.state === prev.state && next.label === prev.label) {
      return;
    }
    this.modelProgress = { ...next, pct };
    for (const cb of this.modelProgressListeners) {
      cb({ ...this.modelProgress });
    }
  }

  private setStatus(next: CameraStatus): void {
    this.status = next;
    for (const cb of this.statusListeners) {
      cb(next);
    }
  }

  private emitDevices(): void {
    const snap = [...this.devices];
    for (const cb of this.deviceListeners) {
      cb(snap);
    }
  }

  /**
   * Enumerates all available videoinput devices (built-in laptop webcam, mobile front/rear lenses,
   * and external USB webcams / capture cards / RealSense).
   */
  public async refreshCameras(): Promise<CameraDeviceInfo[]> {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== 'function') {
      return this.devices;
    }
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = all.filter((d) => d.kind === 'videoinput');
      const baseLabels = videoInputs.map((d, idx) => {
        const hint = classifyCameraLabel(d.label || '');
        return {
          deviceId: d.deviceId,
          baseLabel: formatDeviceLabel(d.label || '', idx, hint),
          kindHint: hint,
        };
      });

      const counts = new Map<string, number>();
      for (const item of baseLabels) {
        counts.set(item.baseLabel, (counts.get(item.baseLabel) ?? 0) + 1);
      }
      const seen = new Map<string, number>();
      this.devices = baseLabels.map((item) => {
        const total = counts.get(item.baseLabel) ?? 1;
        let label = item.baseLabel;
        if (total > 1) {
          const n = (seen.get(item.baseLabel) ?? 0) + 1;
          seen.set(item.baseLabel, n);
          label = `${item.baseLabel} (#${n})`;
        }
        const probed = this.probedStreamKinds.get(item.deviceId);
        if (probed === 'rgb') {
          label = `🎨 [RGB 彩色] ${label}`;
        } else if (probed === 'gray') {
          label = `⬛ [深度/黑白] ${label}`;
        }
        return {
          deviceId: item.deviceId,
          label,
          kindHint: item.kindHint,
        };
      });
      this.emitDevices();
      return [...this.devices];
    } catch {
      return this.devices;
    }
  }

  public enableMouseFallback(): void {
    this.mouseFallback = true;
    this.setStatus({
      state: 'mouse-fallback',
      message: '触屏/鼠标模拟模式已开启（点击即捏合）',
    });
  }

  public disableMouseFallback(): void {
    this.mouseFallback = false;
  }

  public setPointerState(x: number, y: number, active: boolean, down?: boolean): void {
    this.pointerX = x;
    this.pointerY = y;
    this.pointerActive = active;
    if (typeof down === 'boolean') {
      if (down && !this.pointerDown) {
        this.pointerJustPressed = true;
        this.pointerPulse = 1;
      }
      this.pointerDown = down;
    }
  }

  /**
   * Immediately prefetches ALL AI assets (WASM + JS + model weights) into Cache API at page boot
   * using Multi-CDN Racing so by the time the player clicks Start it's already mostly/fully loaded!
   */
  private async getRtmEngine(): Promise<RtmPoseHandEngine> {
    if (this.rtmEngine) return this.rtmEngine;
    const { RtmPoseHandEngine: EngineCls } = await import('./rtmposeEngine');
    this.rtmEngine = new EngineCls();
    this.rtmEngine.onProgress((p) => {
      if (this.requestedModel === 'rtmpose') {
        this.emitModelProgress(p);
      }
    });
    return this.rtmEngine;
  }

  public preloadModel(): void {
    if (this.requestedModel === 'rtmpose') {
      void this.getRtmEngine()
        .then(async (eng) => {
          if (isMobileBrowser()) await eng.prefetchWeights();
          else await eng.init();
        })
        .catch(() => {
          void this.ensureMediaPipeLandmarker().catch(() => {});
        });
    } else {
      void this.prefetchMediaPipeAssets().catch(() => {});
      if (!isMobileBrowser()) {
        void this.ensureMediaPipeLandmarker().catch(() => {});
      }
    }
  }

  public async setModelMode(mode: HandModelMode): Promise<void> {
    this.requestedModel = mode;
    this.pendingRtmResult = null;
    this.rtmEngine?.resetTracking();
    this.resetAllFilters();

    if (this.stream && this.stream.active && !this.mouseFallback) {
      await this.ensureSelectedModelReady();
    } else {
      this.preloadModel();
    }
  }

  private getMediaPipeAssetUrls(simd: boolean): {
    handModelUrls: string[];
    poseModelUrls: string[];
    poseModelName: string;
    poseExpectedBytes: number;
    wasmUrls: string[];
    wasmJsUrls: string[];
    wasmName: string;
    wasmDirFallbacks: string[];
  } {
    const baseUrl = new URL('./', window.location.href).href;
    const mobile = isMobileBrowser();
    const poseModelName = mobile ? 'pose_landmarker_lite' : 'pose_landmarker_full';
    const poseExpectedBytes = mobile ? 5_777_746 : 9_398_198;
    const wasmName = simd ? 'vision_wasm_internal' : 'vision_wasm_nosimd_internal';

    const localHand = `${baseUrl}mediapipe/hand_landmarker.task`;
    const localPose = `${baseUrl}mediapipe/${poseModelName}.task`;
    const localWasm = `${baseUrl}mediapipe/wasm/${wasmName}.wasm`;
    const localWasmJs = `${baseUrl}mediapipe/wasm/${wasmName}.js`;
    const localWasmDir = `${baseUrl}mediapipe/wasm`;

    const fastlyHand =
      'https://fastly.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/hand_landmarker.task';
    const cdnHand =
      'https://cdn.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/hand_landmarker.task';
    const gcoreHand =
      'https://gcore.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/hand_landmarker.task';

    const fastlyPose = `https://fastly.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/${poseModelName}.task`;
    const cdnPose = `https://cdn.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/${poseModelName}.task`;
    const gcorePose = `https://gcore.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/${poseModelName}.task`;

    const fastlyWasm = `https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm/${wasmName}.wasm`;
    const cdnWasm = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm/${wasmName}.wasm`;
    const npmWasm = `https://registry.npmmirror.com/@mediapipe/tasks-vision/${MP_TV_VERSION}/files/wasm/${wasmName}.wasm`;
    const gcoreWasm = `https://gcore.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm/${wasmName}.wasm`;

    const fastlyWasmJs = `https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm/${wasmName}.js`;
    const cdnWasmJs = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm/${wasmName}.js`;
    const npmWasmJs = `https://registry.npmmirror.com/@mediapipe/tasks-vision/${MP_TV_VERSION}/files/wasm/${wasmName}.js`;
    const gcoreWasmJs = `https://gcore.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm/${wasmName}.js`;

    const isGitHubPages = window.location.hostname.endsWith('.github.io');
    if (isGitHubPages) {
      return {
        handModelUrls: [fastlyHand, cdnHand, gcoreHand, localHand],
        poseModelUrls: [fastlyPose, cdnPose, gcorePose, localPose],
        poseModelName,
        poseExpectedBytes,
        wasmUrls: [fastlyWasm, cdnWasm, npmWasm, localWasm, gcoreWasm],
        wasmJsUrls: [fastlyWasmJs, cdnWasmJs, npmWasmJs, localWasmJs, gcoreWasmJs],
        wasmName,
        wasmDirFallbacks: [
          localWasmDir,
          `https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm`,
          `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm`,
        ],
      };
    }

    return {
      handModelUrls: [localHand, fastlyHand, cdnHand],
      poseModelUrls: [localPose, fastlyPose, cdnPose],
      poseModelName,
      poseExpectedBytes,
      wasmUrls: [localWasm, fastlyWasm, cdnWasm],
      wasmJsUrls: [localWasmJs, fastlyWasmJs, cdnWasmJs],
      wasmName,
      wasmDirFallbacks: [
        localWasmDir,
        `https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_TV_VERSION}/wasm`,
      ],
    };
  }

  /**
   * Downloads HandLandmarker + PoseLandmarker + lightweight 0.10.14 WASM (9MB raw / ~2MB brotli)
   * ALL IN PARALLEL with Multi-CDN Racing and persistent Cache API storage!
   */
  private prefetchMediaPipeAssets(): Promise<{
    handBytes: Uint8Array;
    poseBytes: Uint8Array;
    wasmBytes: Uint8Array;
    wasmJsBytes: Uint8Array;
    allCached: boolean;
  }> {
    if (this.mpAssetsPromise) return this.mpAssetsPromise;

    this.mpAssetsPromise = (async () => {
      const simd = (await FilesetResolver.isSimdSupported?.().catch(() => true)) ?? true;
      const {
        handModelUrls,
        poseModelUrls,
        poseModelName,
        poseExpectedBytes,
        wasmUrls,
        wasmJsUrls,
        wasmName,
      } = this.getMediaPipeAssetUrls(simd);

      let handLoaded = 0;
      let handTotal = 7_819_105;
      let poseLoaded = 0;
      let poseTotal = poseExpectedBytes;
      let wasmLoaded = 0;
      let wasmTotal = simd ? 9_423_986 : 9_294_247;
      let jsLoaded = 0;
      let jsTotal = 209_826;
      let handCached = false;
      let poseCached = false;
      let wasmCached = false;
      let jsCached = false;

      const updateProgress = () => {
        const total = handTotal + poseTotal + wasmTotal + jsTotal;
        const loaded = handLoaded + poseLoaded + wasmLoaded + jsLoaded;
        const pct = Math.min(88, (loaded / Math.max(1, total)) * 88);
        const fromCache = handCached && poseCached && wasmCached && jsCached;
        this.emitModelProgress({
          state: 'downloading',
          pct,
          loadedBytes: loaded,
          totalBytes: total,
          label: fromCache
            ? '已命中本地缓存，秒启 GPU 识别引擎…'
            : `正在下载 GPU 手部+姿态融合模型 (${formatMB(loaded)} / ${formatMB(total)})`,
          engineName: 'MediaPipe GPU',
          fromCache,
        });
      };

      updateProgress();

      const [h, p, w, j] = await Promise.all([
        fetchCachedAssetWithRace({
          cacheKey: '/ai-cache/hand_landmarker_v1.task',
          urls: handModelUrls,
          expectedBytes: handTotal,
          minValidBytes: 500_000,
          onProgress: (pr) => {
            handLoaded = pr.loaded;
            handTotal = pr.total;
            handCached = pr.fromCache;
            updateProgress();
          },
        }),
        fetchCachedAssetWithRace({
          cacheKey: `/ai-cache/${poseModelName}_v1.task`,
          urls: poseModelUrls,
          expectedBytes: poseTotal,
          minValidBytes: 500_000,
          onProgress: (pr) => {
            poseLoaded = pr.loaded;
            poseTotal = pr.total;
            poseCached = pr.fromCache;
            updateProgress();
          },
        }),
        fetchCachedAssetWithRace({
          cacheKey: `/ai-cache/mp_${wasmName}_${MP_TV_VERSION}.wasm`,
          urls: wasmUrls,
          expectedBytes: wasmTotal,
          minValidBytes: 1_000_000,
          onProgress: (pr) => {
            wasmLoaded = pr.loaded;
            wasmTotal = pr.total;
            wasmCached = pr.fromCache;
            updateProgress();
          },
        }),
        fetchCachedAssetWithRace({
          cacheKey: `/ai-cache/mp_${wasmName}_${MP_TV_VERSION}.js`,
          urls: wasmJsUrls,
          expectedBytes: jsTotal,
          minValidBytes: 20_000,
          onProgress: (pr) => {
            jsLoaded = pr.loaded;
            jsTotal = pr.total;
            jsCached = pr.fromCache;
            updateProgress();
          },
        }),
      ]);

      return {
        handBytes: h.bytes,
        poseBytes: p.bytes,
        wasmBytes: w.bytes,
        wasmJsBytes: j.bytes,
        allCached: h.fromCache && p.fromCache && w.fromCache && j.fromCache,
      };
    })().catch((err) => {
      this.mpAssetsPromise = null;
      throw err;
    });

    return this.mpAssetsPromise;
  }

  private async ensureMediaPipeLandmarker(forceCpu = false): Promise<'GPU' | 'CPU'> {
    if (this.landmarker && !forceCpu) return this.activeDelegate;
    if (this.landmarkerPromise && !forceCpu) return this.landmarkerPromise;

    const promise = (async () => {
      const { handBytes, poseBytes, wasmBytes, wasmJsBytes, allCached } = await this.prefetchMediaPipeAssets();
      const totalBytes = handBytes.byteLength + poseBytes.byteLength + wasmBytes.byteLength + wasmJsBytes.byteLength;

      this.emitModelProgress({
        state: 'compiling',
        pct: 92,
        loadedBytes: totalBytes,
        totalBytes,
        label: '正在初始化 MediaPipe GPU 手部+姿态融合引擎…',
        engineName: 'MediaPipe GPU',
        fromCache: allCached,
      });

      // Lowered confidence thresholds (modeled on shadow-pong): gloved hands score lower,
      // and PoseLandmarker fusion anchors wrists so gloved hands never drop out!
      const handOpts = {
        runningMode: 'VIDEO' as const,
        numHands: 2,
        minHandDetectionConfidence: 0.28,
        minHandPresenceConfidence: 0.28,
        minTrackingConfidence: 0.26,
      };
      const poseOpts = {
        runningMode: 'VIDEO' as const,
        numPoses: 1,
        minPoseDetectionConfidence: 0.4,
        minPosePresenceConfidence: 0.4,
        minTrackingConfidence: 0.4,
      };
      const delegates: Array<'GPU' | 'CPU'> = forceCpu ? ['CPU'] : ['GPU', 'CPU'];

      const initWithVision = async (vision: { wasmLoaderPath: string; wasmBinaryPath: string }): Promise<'GPU' | 'CPU'> => {
        let lastErr: unknown = null;
        for (const delegate of delegates) {
          try {
            const handBuf = new Uint8Array(handBytes.byteLength);
            handBuf.set(handBytes);
            this.landmarker = await HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetBuffer: handBuf, delegate },
              ...handOpts,
            });
            this.activeDelegate = delegate;
            this.mpDetectFailCount = 0;

            // Also spin up PoseLandmarker (for glove-resilient arm/wrist fusion!).
            // If Pose fails on any weird browser, HandLandmarker still works cleanly solo.
            try {
              const poseBuf = new Uint8Array(poseBytes.byteLength);
              poseBuf.set(poseBytes);
              this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
                baseOptions: { modelAssetBuffer: poseBuf, delegate },
                ...poseOpts,
              });
            } catch (poseErr) {
              console.warn('[POP! HandTracker] PoseLandmarker GPU/CPU fallback failed, running HandLandmarker solo:', poseErr);
              this.poseLandmarker = null;
            }

            this.emitModelProgress({
              state: 'ready',
              pct: 100,
              loadedBytes: totalBytes,
              totalBytes,
              label: allCached
                ? `MediaPipe ${delegate} 融合引擎已缓存秒开！`
                : `MediaPipe ${delegate} 融合引擎已就绪！`,
              engineName: 'MediaPipe GPU',
              fromCache: allCached,
            });
            return delegate;
          } catch (delErr) {
            lastErr = delErr;
          }
        }
        throw lastErr ?? new Error('Unable to create MediaPipe tasks');
      };

      // Fast path: create local Blob URLs from our pre-fetched + cached WASM & JS (ZERO extra network!)
      let lastErr: unknown = null;
      try {
        const jsBlobUrl = URL.createObjectURL(new Blob([wasmJsBytes.slice().buffer], { type: 'application/javascript' }));
        const wasmBlobUrl = URL.createObjectURL(new Blob([wasmBytes.slice().buffer], { type: 'application/wasm' }));
        this.mpBlobUrls.push(jsBlobUrl, wasmBlobUrl);
        return await initWithVision({
          wasmLoaderPath: jsBlobUrl,
          wasmBinaryPath: wasmBlobUrl,
        });
      } catch (blobErr) {
        lastErr = blobErr;
      }

      // Safe fallback: standard FilesetResolver
      const { wasmDirFallbacks } = this.getMediaPipeAssetUrls(true);
      for (const wasmDir of wasmDirFallbacks) {
        try {
          const vision = await FilesetResolver.forVisionTasks(wasmDir);
          return await initWithVision(vision);
        } catch (err) {
          lastErr = err;
        }
      }

      throw lastErr ?? new Error('Unable to load MediaPipe Hand+Pose Landmarker');
    })().catch((err) => {
      this.landmarkerPromise = null;
      this.emitModelProgress({
        state: 'error',
        pct: this.modelProgress.pct,
        loadedBytes: this.modelProgress.loadedBytes,
        totalBytes: this.modelProgress.totalBytes,
        label: '手部识别模型加载失败，请重试或使用触屏模式',
        engineName: 'MediaPipe GPU',
      });
      throw err;
    });

    this.landmarkerPromise = promise;
    return promise;
  }

  private async ensureSelectedModelReady(): Promise<{ engineLabel: string; delegate: 'GPU' | 'CPU' }> {
    const unsubStatusMirror = this.onModelProgress((p) => {
      if (this.status.state === 'loading' && (p.state === 'downloading' || p.state === 'compiling')) {
        this.setStatus({
          state: 'loading',
          message: `📷 摄像头已开启 · ${p.label} (${p.pct}%)`,
        });
      }
    });

    try {
      if (this.requestedModel === 'rtmpose') {
        try {
          const eng = await this.getRtmEngine();
          await eng.init();
          this.activeEngine = 'rtmpose';
          return { engineLabel: 'RTMPose-Hand5', delegate: 'CPU' };
        } catch {
          this.setStatus({
            state: 'loading',
            message: '正在切换至 MediaPipe 轻量手部识别模型…',
          });
          const delegate = await this.ensureMediaPipeLandmarker();
          this.activeEngine = 'mediapipe';
          return { engineLabel: `MediaPipe ${delegate}`, delegate };
        }
      } else {
        const delegate = await this.ensureMediaPipeLandmarker();
        this.activeEngine = 'mediapipe';
        return {
          engineLabel: this.poseLandmarker ? `MediaPipe ${delegate} 手+姿态融合` : `MediaPipe ${delegate}`,
          delegate,
        };
      }
    } finally {
      unsubStatusMirror();
    }
  }
  /**
   * Starts webcam (using optional preferred CameraSelection) + selected AI Hand Model.
   */
  public async start(preferredSelection?: CameraSelection): Promise<boolean> {
    if (preferredSelection) {
      this.currentSelection = { ...preferredSelection };
    }
    if (this.initPromise) return this.initPromise;
    this.initPromise = this.doStart(this.currentSelection).finally(() => {
      this.initPromise = null;
    });
    return this.initPromise;
  }

  /**
   * Stops only the active media stream tracks (keeps AI models loaded in memory!).
   */
  public stopStream(): void {
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.video.srcObject = null;
    this.lastVideoTime = -1;
    this.pendingRtmResult = null;
    this.rtmEngine?.resetTracking();
  }

  /**
   * Hot-switches to a different camera (front/rear/external USB) without reloading models.
   */
  public async switchCamera(nextSelection: CameraSelection): Promise<boolean> {
    this.currentSelection = { ...nextSelection };
    this.mouseFallback = false;
    this.stopStream();
    this.resetAllFilters();
    return this.start(nextSelection);
  }

  /**
   * One-tap quick camera cycle: cycles through enumerated devices if >=2 exist,
   * otherwise flips front <-> rear facingMode (ideal for phones & tablets).
   */
  public async cycleCamera(): Promise<{ ok: boolean; selection: CameraSelection }> {
    // On mobile phones, flipping facingMode (user <-> environment) is far more reliable
    // than cycling raw multi-lens deviceIds (wide / ultrawide / telephoto / macro)!
    if (isMobileBrowser()) {
      const nextFacing: CameraFacingMode =
        this.currentSelection.facingMode === 'user' ? 'environment' : 'user';
      const nextSel: CameraSelection = {
        mode: 'facing',
        facingMode: nextFacing,
        deviceId: '',
      };
      const ok = await this.switchCamera(nextSel);
      return { ok, selection: nextSel };
    }

    await this.refreshCameras();
    // Skip known greyscale Depth/IR streams during quick camera cycle!
    const allValid = this.devices.filter((d) => Boolean(d.deviceId));
    const rgbPreferred = allValid.filter((d) => this.probedStreamKinds.get(d.deviceId) !== 'gray');
    const validWithIds = rgbPreferred.length >= 1 ? rgbPreferred : allValid;
    if (validWithIds.length >= 2) {
      const currentId = this.status.activeDeviceId || this.currentSelection.deviceId;
      const curIdx = validWithIds.findIndex((d) => d.deviceId === currentId);
      const nextDev = validWithIds[(curIdx + 1) % validWithIds.length];
      const nextSel: CameraSelection = {
        mode: 'device',
        facingMode: nextDev.kindHint === 'rear' ? 'environment' : 'user',
        deviceId: nextDev.deviceId,
      };
      const ok = await this.switchCamera(nextSel);
      return { ok, selection: nextSel };
    }

    const nextFacing: CameraFacingMode =
      this.currentSelection.facingMode === 'user' ? 'environment' : 'user';
    const nextSel: CameraSelection = {
      mode: 'facing',
      facingMode: nextFacing,
      deviceId: '',
    };
    const ok = await this.switchCamera(nextSel);
    return { ok, selection: nextSel };
  }

  private buildConstraintCandidates(sel: CameraSelection): MediaStreamConstraints[] {
    const mobile = isMobileBrowser();
    const candidates: MediaStreamConstraints[] = [];

    if (mobile) {
      // Mobile-first constraints: omit forced landscape width/height so iPhone Safari & Android
      // deliver native portrait orientation video automatically without OverconstrainedError!
      if (sel.mode === 'device' && sel.deviceId) {
        candidates.push({
          video: { deviceId: { ideal: sel.deviceId } },
          audio: false,
        });
      }
      candidates.push({
        video: { facingMode: { ideal: sel.facingMode } },
        audio: false,
      });
      candidates.push({
        video: { facingMode: sel.facingMode },
        audio: false,
      });
      candidates.push({ video: true, audio: false });
      return candidates;
    }

    // Desktop / External USB constraints: 640x480@30fps (modeled on shadow-pong!)
    // Uploads 3x fewer pixels to WebGL GPU per frame vs 1280x720 -> dramatically lower tracking latency!
    const isPortraitViewport = window.innerHeight > window.innerWidth;
    const idealW = isPortraitViewport ? 480 : 640;
    const idealH = isPortraitViewport ? 640 : 480;

    if (sel.mode === 'device' && sel.deviceId) {
      candidates.push({
        video: {
          deviceId: { exact: sel.deviceId },
          width: { ideal: idealW },
          height: { ideal: idealH },
          frameRate: { min: 24, ideal: 30, max: 60 },
        },
        audio: false,
      });
      candidates.push({
        video: {
          deviceId: { exact: sel.deviceId },
          width: { ideal: idealW },
          height: { ideal: idealH },
          frameRate: { ideal: 30, max: 60 },
        },
        audio: false,
      });
      candidates.push({
        video: { deviceId: { exact: sel.deviceId } },
        audio: false,
      });
      // Fallback if saved USB device was unplugged
      candidates.push({
        video: { facingMode: { ideal: sel.facingMode } },
        audio: false,
      });
    } else {
      candidates.push({
        video: {
          facingMode: { ideal: sel.facingMode },
          width: { ideal: idealW },
          height: { ideal: idealH },
          frameRate: { min: 24, ideal: 30, max: 60 },
        },
        audio: false,
      });
      candidates.push({
        video: {
          facingMode: { ideal: sel.facingMode },
          width: { ideal: idealW },
          height: { ideal: idealH },
          frameRate: { ideal: 30, max: 60 },
        },
        audio: false,
      });
      candidates.push({
        video: { facingMode: sel.facingMode },
        audio: false,
      });
    }

    candidates.push({ video: true, audio: false });
    return candidates;
  }

  private async openCameraStream(sel: CameraSelection): Promise<MediaStream> {
    const candidates = this.buildConstraintCandidates(sel);
    let lastErr: unknown = null;
    for (const constraints of candidates) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        lastErr = err;
        const errName = (err as { name?: string } | null)?.name || '';
        // Stop retrying immediately on explicit permission denial or insecure context
        if (
          errName === 'NotAllowedError' ||
          errName === 'PermissionDeniedError' ||
          errName === 'SecurityError'
        ) {
          throw err;
        }
      }
    }
    throw lastErr ?? new Error('未检测到可用摄像头');
  }

  private formatCameraError(err: unknown): string {
    const name = (err as { name?: string } | null)?.name || '';
    const msg = err instanceof Error ? err.message : String(err);

    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      if (isInAppWebView()) {
        return '摄像头权限被拦截。如在微信/App 内打开，请点右上角「用 Safari / Chrome 浏览器打开」，或使用触屏模式。';
      }
      return '未授予摄像头权限，请在浏览器地址栏/系统设置中允许摄像头，或点击「触屏/鼠标模式」试玩。';
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return '摄像头正被其他应用占用，请关闭占用摄像头的程序后重试，或切换摄像头。';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return '未检测到可用摄像头，可直接使用「触屏/鼠标模式」试玩。';
    }
    if (isInAppWebView()) {
      return `当前内置浏览器无法开启摄像头（${msg}），请点右上角用系统 Safari / Chrome 打开！`;
    }
    return `无法打开摄像头：${msg}。可切换摄像头或使用“触屏/鼠标模式”。`;
  }

  private async doStart(sel: CameraSelection): Promise<boolean> {
    this.mouseFallback = false;
    this.setStatus({ state: 'loading', message: '正在连接摄像头…' });

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const hint = isInAppWebView()
        ? '当前 App 内置浏览器不支持网页摄像头，请点右上角用系统 Safari / Chrome 打开！'
        : '当前浏览器不支持摄像头访问（请使用 HTTPS 链接 + Chrome / Safari / Edge）';
      this.setStatus({ state: 'error', message: hint });
      return false;
    }

    // 1. Open webcam stream if needed
    if (!this.stream || !this.stream.active) {
      // On Desktop auto-select, prefer any already-known RGB device or explicitly RGB-labeled camera first!
      let initialSel = sel;
      if (!isMobileBrowser() && sel.mode === 'facing' && this.devices.length >= 2) {
        const knownRgb =
          this.devices.find((d) => d.deviceId && this.probedStreamKinds.get(d.deviceId) === 'rgb') ||
          this.devices.find(
            (d) =>
              d.deviceId &&
              /(rgb|color|彩色)/i.test(d.label) &&
              !/(depth|ir|infrared)/i.test(d.label)
          );
        if (knownRgb) {
          initialSel = { mode: 'device', facingMode: 'user', deviceId: knownRgb.deviceId };
        }
      }

      try {
        this.stream = await this.openCameraStream(initialSel);
        await this.attachStreamToVideo(this.stream);
        this.setStatus({
          state: 'loading',
          message: '📷 摄像头已开启！正在准备 2D 手部识别…',
        });
      } catch (err) {
        this.stopStream();
        this.setStatus({
          state: 'error',
          message: this.formatCameraError(err),
        });
        return false;
      }

      // Re-enumerate devices now that permission is granted so real USB / Front / Rear labels appear
      const allDevs = await this.refreshCameras();

      // Bulletproof RGB auto-selection on Desktop:
      // RealSense D405/D435/etc. expose Z16 Depth (avgChroma=0) + IR GREY (avgChroma=0) + RGB Color (avgChroma~80)
      // under identical labels! Probe & ALWAYS pick the highest-chroma RGB stream unless user explicitly chose a known gray stream.
      const curTrack = this.stream.getVideoTracks()[0];
      const curLabel = curTrack?.label || '';
      const curDevId = curTrack?.getSettings?.()?.deviceId || '';
      const userExplicitlyPickedGray =
        sel.mode === 'device' && Boolean(sel.deviceId) && this.probedStreamKinds.get(sel.deviceId) === 'gray';

      if (!isMobileBrowser() && allDevs.length >= 2 && !userExplicitlyPickedGray) {
        const shouldCheckChroma = sel.mode === 'facing' || isDepthOrIrCameraLabel(curLabel);
        if (shouldCheckChroma) {
          const curStats = await this.measureVideoChroma();
          const curIsGray = curStats.maxLuma >= 12 && curStats.avgChroma < 4.0;
          if (curDevId && curStats.maxLuma >= 12) {
            this.probedStreamKinds.set(curDevId, curIsGray ? 'gray' : 'rgb');
          }

          if (curIsGray) {
            this.setStatus({ state: 'loading', message: '检测到黑白深度流，正在自动切换至彩色 RGB 摄像头…' });
            let bestSel: CameraSelection | null = null;
            let bestChroma = curStats.avgChroma;
            let activeMatchesBest = false;

            const otherDevs = allDevs.filter((d) => d.deviceId && d.deviceId !== curDevId);
            // Prioritize devices whose label mentions RGB/Color
            otherDevs.sort((a, b) => {
              const aRgb = /(rgb|color|彩色)/i.test(a.label) ? 1 : 0;
              const bRgb = /(rgb|color|彩色)/i.test(b.label) ? 1 : 0;
              return bRgb - aRgb;
            });

            for (const candidate of otherDevs) {
              try {
                this.stopStream();
                const probeSel: CameraSelection = {
                  mode: 'device',
                  facingMode: candidate.kindHint === 'rear' ? 'environment' : 'user',
                  deviceId: candidate.deviceId,
                };
                const probeStream = await this.openCameraStream(probeSel);
                this.stream = probeStream;
                await this.attachStreamToVideo(probeStream);
                const stats = await this.measureVideoChroma();
                const isRgb = stats.maxLuma >= 12 && stats.avgChroma >= 4.0;
                this.probedStreamKinds.set(candidate.deviceId, isRgb ? 'rgb' : 'gray');

                if (stats.avgChroma > bestChroma) {
                  bestChroma = stats.avgChroma;
                  bestSel = probeSel;
                  activeMatchesBest = true;
                } else {
                  activeMatchesBest = false;
                }
                if (isRgb) {
                  this.currentSelection = probeSel;
                  break;
                }
              } catch {
                activeMatchesBest = false;
              }
            }

            if (bestSel && !activeMatchesBest) {
              try {
                this.stopStream();
                this.stream = await this.openCameraStream(bestSel);
                await this.attachStreamToVideo(this.stream);
                this.currentSelection = bestSel;
              } catch {
                // keep whatever stream is open
              }
            }
            await this.refreshCameras();
          } else {
            await this.refreshCameras();
          }
        }
      }
    }

    const track = this.stream?.getVideoTracks()[0];
    const trackSettings = track?.getSettings?.() ?? {};
    const activeDeviceId = trackSettings.deviceId || sel.deviceId || '';
    const activeLabel =
      track?.label || this.devices.find((d) => d.deviceId === activeDeviceId)?.label || '摄像头';
    const hint = classifyCameraLabel(activeLabel);
    const isRearCamera =
      trackSettings.facingMode === 'environment' ||
      (sel.mode === 'facing' && sel.facingMode === 'environment') ||
      hint === 'rear';
    const fpsLabel = trackSettings.frameRate ? `@${Math.round(trackSettings.frameRate)}fps` : '';
    const resolution =
      trackSettings.width && trackSettings.height
        ? `${trackSettings.width}×${trackSettings.height}${fpsLabel}`
        : this.video.videoWidth > 0
          ? `${this.video.videoWidth}×${this.video.videoHeight}`
          : undefined;

    // 2. Ensure AI Hand Model is loaded
    try {
      const { engineLabel, delegate } = await this.ensureSelectedModelReady();
      this.setStatus({
        state: 'ready',
        message: `${activeLabel} 已就绪 (${engineLabel}${resolution ? ` · ${resolution}` : ''})`,
        delegate,
        activeDeviceId,
        activeLabel,
        isRearCamera,
        resolution,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setStatus({
        state: 'error',
        message: `手部识别模型加载失败：${msg}`,
      });
      return false;
    }

    return true;
  }

  private async attachStreamToVideo(stream: MediaStream): Promise<void> {
    this.primeVideoForIOS();
    this.video.srcObject = stream;

    const tryPlay = () => {
      try {
        const p = this.video.play();
        if (p && typeof p.catch === 'function') {
          p.catch(() => {});
        }
      } catch {
        // ignore
      }
    };

    // Call play() IMMEDIATELY (keeps iOS Safari user-gesture privilege) AND retry on metadata/canplay!
    tryPlay();

    if (this.video.readyState < 1 || this.video.videoWidth === 0) {
      await new Promise<void>((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          window.clearTimeout(timer);
          this.video.removeEventListener('loadedmetadata', onReady);
          this.video.removeEventListener('canplay', onReady);
          resolve();
        };
        const onReady = () => {
          tryPlay();
          if (this.video.videoWidth > 0) done();
        };
        const timer = window.setTimeout(done, 2200);
        this.video.addEventListener('loadedmetadata', onReady);
        this.video.addEventListener('canplay', onReady);
      });
    }

    try {
      await this.video.play();
    } catch {
      // Some iOS WebKit builds auto-start muted playsinline streams even if play() rejects with AbortError
    }

    for (let i = 0; i < 40; i++) {
      if (this.video.paused) tryPlay();
      if (this.video.readyState >= 2 && this.video.videoWidth > 0) break;
      await new Promise((r) => setTimeout(r, 50));
    }
  }

  /**
   * Measures color chroma & luminance on the active video stream to distinguish
   * real RGB color streams (avgChroma typically 15..100+) from B&W Depth/IR streams (avgChroma ~0).
   */
  private async measureVideoChroma(): Promise<{ avgChroma: number; maxChroma: number; maxLuma: number }> {
    if (this.video.readyState < 2 || this.video.videoWidth <= 0) {
      return { avgChroma: 50, maxChroma: 50, maxLuma: 0 };
    }
    // Wait up to ~300ms for a non-black exposed frame
    const probe = document.createElement('canvas');
    probe.width = 64;
    probe.height = 48;
    const ctx = probe.getContext('2d', { willReadFrequently: true });
    if (!ctx) return { avgChroma: 50, maxChroma: 50, maxLuma: 0 };

    let last = { avgChroma: 0, maxChroma: 0, maxLuma: 0 };
    for (let attempt = 0; attempt < 3; attempt++) {
      await new Promise((r) => setTimeout(r, attempt === 0 ? 220 : 120));
      ctx.drawImage(this.video, 0, 0, 64, 48);
      const data = ctx.getImageData(0, 0, 64, 48).data;
      let maxChroma = 0;
      let sumChroma = 0;
      let maxLuma = 0;
      let samples = 0;
      for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        const luma = Math.max(r, g, b);
        if (luma > maxLuma) maxLuma = luma;
        const chroma = luma - Math.min(r, g, b);
        if (chroma > maxChroma) maxChroma = chroma;
        sumChroma += chroma;
        samples++;
      }
      last = {
        avgChroma: samples > 0 ? sumChroma / samples : 0,
        maxChroma,
        maxLuma,
      };
      if (last.maxLuma >= 12) break;
    }
    return last;
  }

  private resetAllFilters(): void {
    for (const slot of this.slots) {
      slot.landmarkFilters.forEach((f) => f.reset());
      slot.pinchRatioFilter.reset();
      slot.state = 'OPEN';
      slot.pinchPulse = 0;
      slot.lastSeenMs = -1000;
      slot.lastHand = null;
    }
    this.lastRawHands = [];
    this.lastRawPoses = [];
    this.poseOffsets = {};
  }

  public resetPinchStates(): void {
    for (const slot of this.slots) {
      slot.state = 'OPEN';
      slot.pinchPulse = 0;
      slot.lastTriggerMs = -1000;
      if (slot.lastHand) {
        slot.lastHand.justPinched = false;
      }
    }
    this.pointerJustPressed = false;
  }

  /**
   * Fuses MediaPipe HandLandmarker (21 exact finger landmarks for crisp OPEN -> PINCH)
   * with MediaPipe PoseLandmarker (arm/wrist/palm landmarks that work regardless of gloves),
   * modeled directly on shadow-pong's calibrated poseOffset fusion!
   */
  private buildFusedMediaPipeDetections(
    videoW: number,
    videoH: number,
    handsFresh: boolean
  ): FusedDetection[] {
    const aspect = videoW / Math.max(1, videoH);
    const hands = this.lastRawHands.map((h) => {
      let cx = 0;
      let cy = 0;
      for (const idx of [0, 5, 9, 13, 17]) {
        cx += h.lms[idx].x;
        cy += h.lms[idx].y;
      }
      return { lms: h.lms, score: h.score, cx: cx / 5, cy: cy / 5 };
    });

    const usedHands = new Set<number>();
    const fused: FusedDetection[] = [];

    // 1. Anchor each visible Pose arm (Left / Right) and fuse with matching HandLandmarker detection
    this.lastRawPoses.forEach((pl, pi) => {
      const arms: Array<[string, number, number, number, number, number]> = [
        ['L', 15, 13, 17, 19, 21],
        ['R', 16, 14, 18, 20, 22],
      ];
      for (const [side, wIdx, eIdx, pinkyIdx, indexIdx, thumbIdx] of arms) {
        const w = pl[wIdx];
        const e = pl[eIdx];
        const pk = pl[pinkyIdx];
        const ix = pl[indexIdx];
        const th = pl[thumbIdx];
        if (!w || !e || !pk || !ix || !th) continue;

        const vis = Math.min(w.visibility ?? 1, pk.visibility ?? 1);
        if (vis < 0.25) continue;

        const rx = (w.x + pk.x + ix.x) / 3;
        const ry = (w.y + pk.y + ix.y) / 3;
        if (rx < -0.02 || rx > 1.02 || ry < -0.02 || ry > 1.02) continue;

        const key = `p${pi}${side}`;
        const forearm = Math.hypot((w.x - e.x) * aspect, w.y - e.y);
        const matchThresh = Math.max(0.08, forearm * 0.95);

        let bestIdx = -1;
        let bestDist = matchThresh;
        for (let hi = 0; hi < hands.length; hi++) {
          if (usedHands.has(hi)) continue;
          const d = Math.hypot((hands[hi].cx - rx) * aspect, hands[hi].cy - ry);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = hi;
          }
        }

        const off = this.poseOffsets[key] || (this.poseOffsets[key] = { du: 0, dv: 0 });
        if (bestIdx >= 0 && handsFresh) {
          const h = hands[bestIdx];
          usedHands.add(bestIdx);
          off.du += (h.cx - rx - off.du) * 0.3;
          off.dv += (h.cy - ry - off.dv) * 0.3;
          fused.push({
            lms: h.lms,
            score: h.score,
            source: 'hand+pose',
            canPinch: true,
          });
        } else if (bestIdx >= 0) {
          // HandLandmarker skipped on slow CPU frame: keep last hand skeleton shifted by pose motion
          const h = hands[bestIdx];
          usedHands.add(bestIdx);
          const dx = rx + off.du - h.cx;
          const dy = ry + off.dv - h.cy;
          const shifted = h.lms.map((p) => ({ x: p.x + dx, y: p.y + dy }));
          off.du *= 0.97;
          off.dv *= 0.97;
          fused.push({
            lms: shifted,
            score: h.score,
            source: 'hand+pose',
            canPinch: false,
          });
        } else {
          // Gloved hand / brief occlusion: Pose keeps tracking smoothly with calibrated offset!
          const shift = (p: RawLandmark): Landmark2D => ({ x: p.x + off.du, y: p.y + off.dv });
          const synth = synthesizeHandFromPose(
            shift(w),
            shift(e),
            shift(pk),
            shift(ix),
            shift(th),
            aspect
          );
          off.du *= 0.97;
          off.dv *= 0.97;
          fused.push({
            lms: synth,
            score: vis,
            source: 'pose',
            canPinch: false,
          });
        }
      }
    });

    // 2. Include any close-up HandLandmarker hands where shoulders/elbows are out of frame
    for (let hi = 0; hi < hands.length; hi++) {
      if (!usedHands.has(hi)) {
        fused.push({
          lms: hands[hi].lms,
          score: hands[hi].score,
          source: 'hand',
          canPinch: true,
        });
      }
    }

    // Prioritize hands with real 21-point finger geometry (hand+pose / hand) first, then highest visibility
    fused.sort((a, b) => {
      const aRank = a.canPinch ? 1 : 0;
      const bRank = b.canPinch ? 1 : 0;
      if (aRank !== bRank) return bRank - aRank;
      return b.score - a.score;
    });

    return fused.slice(0, 2);
  }

  private kickOffRtmDetection(videoW: number, videoH: number): void {
    if (this.rtmBusy || !this.rtmEngine || !this.rtmEngine.isReady()) return;
    this.rtmBusy = true;
    const t0 = performance.now();
    void this.rtmEngine
      .detect(this.video, videoW, videoH)
      .then((dets) => {
        const dt = performance.now() - t0;
        this.inferMs = this.inferMs === 0 ? dt : this.inferMs * 0.8 + dt * 0.2;
        this.pendingRtmResult = { dets, nowMs: performance.now() };
      })
      .catch(() => {
        // Ignore transient frame errors
      })
      .finally(() => {
        this.rtmBusy = false;
      });
  }

  /**
   * Runs one update tick and returns tracked hands in canvas pixel coordinates.
   * Guarantees `justPinched` is true for AT MOST ONE frame per OPEN -> PINCH transition.
   */
  public update(
    nowMs: number,
    canvasW: number,
    canvasH: number,
    options: {
      mirrorCamera: boolean;
      flipVertical: boolean;
      closeThreshold: number;
      openThreshold: number;
    }
  ): TrackedHand[] {
    if (this.mouseFallback) {
      return this.updateMouseHand(nowMs);
    }

    if (!this.stream || !this.stream.active) {
      return [];
    }

    // Self-healing playback watchdog for iOS Safari (if WebKit ever paused the stream)
    if (this.video.paused && nowMs - this.lastPlayRetryMs > 600) {
      this.lastPlayRetryMs = nowMs;
      this.video.play().catch(() => {});
    }

    if (this.video.readyState < 2) {
      return [];
    }

    const videoW = this.video.videoWidth;
    const videoH = this.video.videoHeight;
    if (videoW <= 0 || videoH <= 0) return [];

    // Decay pulses and clear one-shot triggers before checking new frame
    for (const slot of this.slots) {
      slot.pinchPulse = Math.max(0, slot.pinchPulse - 0.085);
      if (slot.lastHand) {
        slot.lastHand.justPinched = false;
        slot.lastHand.pinchPulse = slot.pinchPulse;
      }
    }

    let rawDets: FusedDetection[] | null = null;

    if (this.activeEngine === 'rtmpose' && this.rtmEngine?.isReady()) {
      // Optional legacy CPU fallback if manually selected in Settings
      if (this.pendingRtmResult) {
        rawDets = this.pendingRtmResult.dets.map((d) => ({
          lms: d.landmarks,
          score: d.score,
          source: 'rtmpose' as const,
          canPinch: true,
        }));
        this.pendingRtmResult = null;
      }
      if (this.video.currentTime !== this.lastVideoTime && !this.rtmBusy) {
        this.lastVideoTime = this.video.currentTime;
        this.kickOffRtmDetection(videoW, videoH);
      }
    } else if (this.landmarker) {
      if (this.video.currentTime !== this.lastVideoTime) {
        this.lastVideoTime = this.video.currentTime;
        this.frameNo++;
        const monotonicTs = Math.max(this.lastDetectTs + 1, Math.round(nowMs));
        this.lastDetectTs = monotonicTs;
        const t0 = performance.now();
        try {
          // Adaptive frame-budget throttling (modeled on shadow-pong):
          // On GPU (inferMs ~10-20ms < 42ms), BOTH Hand + Pose run at full 30 FPS!
          // On slow CPU fallback (inferMs >= 42ms):
          //  - If HandLandmarker already tracks hands, run Hand every frame (crisp pinch!) & Pose every 2nd frame.
          //  - If HandLandmarker sees 0 hands (thick gloves), run Pose every frame & Hand every 2nd frame.
          const isFast = this.inferMs < 42;
          const runHands = isFast || this.lastRawHands.length > 0 || this.frameNo % 2 === 0;
          const runPose =
            Boolean(this.poseLandmarker) &&
            (isFast || this.lastRawHands.length < 2 || this.frameNo % 2 === 0);

          if (runHands) {
            const handRes = this.landmarker.detectForVideo(this.video, monotonicTs);
            this.lastRawHands = (handRes.landmarks || []).slice(0, 2).map((lms, idx) => ({
              lms,
              score: handRes.handedness?.[idx]?.[0]?.score ?? 0.9,
            }));
          }

          if (runPose && this.poseLandmarker) {
            const poseRes = this.poseLandmarker.detectForVideo(this.video, monotonicTs);
            this.lastRawPoses = (poseRes.landmarks || []).slice(0, 1);
          }

          const elapsed = performance.now() - t0;
          this.inferMs = this.inferMs === 0 ? elapsed : this.inferMs * 0.8 + elapsed * 0.2;
          this.mpDetectFailCount = 0;

          rawDets = this.poseLandmarker
            ? this.buildFusedMediaPipeDetections(videoW, videoH, runHands)
            : this.lastRawHands.map((h) => ({
                lms: h.lms,
                score: h.score,
                source: 'hand' as const,
                canPinch: true,
              }));
          this.lastTrackSrc = rawDets[0]?.source ?? 'searching';
        } catch {
          this.mpDetectFailCount++;
          // On iOS Safari WebGL hiccup, seamlessly degrade GPU -> CPU delegate without freezing the game!
          if (this.mpDetectFailCount >= 3 && this.activeDelegate === 'GPU' && !this.mpCpuFallbackStarted) {
            this.mpCpuFallbackStarted = true;
            this.landmarker = null;
            this.poseLandmarker = null;
            this.landmarkerPromise = null;
            void this.ensureMediaPipeLandmarker(true).catch(() => {});
          }
        }
      }
    }

    if (rawDets !== null) {
      this.detectCount++;
      if (nowMs - this.fpsWindowStart >= 1000) {
        this.currentFps = Math.round((this.detectCount * 1000) / (nowMs - this.fpsWindowStart));
        this.detectCount = 0;
        this.fpsWindowStart = nowMs;
        if (this.status.state === 'ready') {
          this.status = {
            ...this.status,
            fps: this.currentFps,
            inferMs: Math.round(this.inferMs * 10) / 10,
            trackSrc: this.lastTrackSrc,
          };
        }
      }

      const cover = getVideoCoverRect(videoW, videoH, canvasW, canvasH);
      const tSec = nowMs / 1000;

      const mapped = rawDets.slice(0, 2).map((d) => {
        const wrist = d.lms[0];
        const wx = cover.drawX + (options.mirrorCamera ? 1 - wrist.x : wrist.x) * cover.drawW;
        const wy = cover.drawY + (options.flipVertical ? 1 - wrist.y : wrist.y) * cover.drawH;
        return { lms: d.lms, wx, wy, score: d.score, source: d.source, canPinch: d.canPinch };
      });

      const usedSlots = new Set<number>();
      const assignments: Array<{ slotIdx: number; detIdx: number }> = [];

      for (let d = 0; d < mapped.length; d++) {
        let bestSlot = -1;
        let bestDist = Infinity;
        for (let s = 0; s < this.slots.length; s++) {
          if (usedSlots.has(s)) continue;
          const prev = this.slots[s].lastHand;
          if (!prev || nowMs - this.slots[s].lastSeenMs > 550) continue;
          const dist = Math.hypot(mapped[d].wx - prev.landmarks[0].x, mapped[d].wy - prev.landmarks[0].y);
          if (dist < bestDist) {
            bestDist = dist;
            bestSlot = s;
          }
        }
        if (bestSlot >= 0 && bestDist < Math.max(canvasW, canvasH) * 0.38) {
          usedSlots.add(bestSlot);
          assignments.push({ slotIdx: bestSlot, detIdx: d });
        }
      }

      for (let d = 0; d < mapped.length; d++) {
        if (assignments.some((a) => a.detIdx === d)) continue;
        for (let s = 0; s < this.slots.length; s++) {
          if (!usedSlots.has(s)) {
            usedSlots.add(s);
            assignments.push({ slotIdx: s, detIdx: d });
            break;
          }
        }
      }

      for (const { slotIdx, detIdx } of assignments) {
        const slot = this.slots[slotIdx];
        const det = mapped[detIdx];

        if (nowMs - slot.lastSeenMs > 400) {
          slot.landmarkFilters.forEach((f) => f.reset());
          slot.pinchRatioFilter.reset();
          slot.state = 'OPEN';
        }

        const smoothedLandmarks: Landmark2D[] = new Array(21);
        for (let i = 0; i < 21; i++) {
          const lm = det.lms[i];
          const rawX = cover.drawX + (options.mirrorCamera ? 1 - lm.x : lm.x) * cover.drawW;
          const rawY = cover.drawY + (options.flipVertical ? 1 - lm.y : lm.y) * cover.drawH;
          smoothedLandmarks[i] = slot.landmarkFilters[i].filter(rawX, rawY, tSec);
        }

        // Aspect-ratio-corrected scale-invariant pinch metric (works identically on 9:16 phone & 16:9 PC!)
        const lm0 = det.lms[0];
        const lm4 = det.lms[4];
        const lm5 = det.lms[5];
        const lm8 = det.lms[8];
        const lm9 = det.lms[9];
        const lm17 = det.lms[17];

        const aspect = videoW / videoH;
        const distAspect = (a: { x: number; y: number }, b: { x: number; y: number }) =>
          Math.hypot((a.x - b.x) * aspect, a.y - b.y);

        const palmLen = distAspect(lm0, lm9);
        const palmWidth = distAspect(lm5, lm17);
        const palmScale = Math.max(palmLen, palmWidth, 0.045);
        const rawPinchRatio = distAspect(lm4, lm8) / palmScale;
        const pinchRatio = det.canPinch
          ? slot.pinchRatioFilter.filter(rawPinchRatio, tSec)
          : Math.max(options.openThreshold + 0.15, slot.lastHand?.pinchRatio ?? 0.85);

        // Single-pass zero-double-lag pinch reticle position directly from smoothed thumb & index!
        const thumbPt = smoothedLandmarks[4];
        const indexPt = smoothedLandmarks[8];
        const pinchX = thumbPt.x * 0.45 + indexPt.x * 0.55;
        const pinchY = thumbPt.y * 0.45 + indexPt.y * 0.55;

        let justPinched = false;
        const closeTh = Math.min(options.closeThreshold, options.openThreshold - 0.06);
        const openTh = options.openThreshold;

        if (det.canPinch) {
          if (slot.state === 'OPEN') {
            if (pinchRatio < closeTh && nowMs - slot.lastTriggerMs >= PINCH_DEBOUNCE_MS) {
              slot.state = 'PINCH';
              slot.lastTriggerMs = nowMs;
              slot.pinchPulse = 1;
              justPinched = true;
            }
          } else if (pinchRatio > openTh) {
            slot.state = 'OPEN';
          }
        } else if (slot.state === 'PINCH' && nowMs - slot.lastTriggerMs > 300) {
          slot.state = 'OPEN';
        }

        slot.lastSeenMs = nowMs;
        slot.lastHand = {
          id: slot.id,
          landmarks: smoothedLandmarks,
          pinchX,
          pinchY,
          thumbX: thumbPt.x,
          thumbY: thumbPt.y,
          indexX: indexPt.x,
          indexY: indexPt.y,
          pinchRatio,
          state: slot.state,
          justPinched,
          confidence: det.score,
          lastSeenAt: nowMs,
          pinchPulse: slot.pinchPulse,
          source: det.source,
        };
      }
    }

    const activeHands: TrackedHand[] = [];
    for (const slot of this.slots) {
      if (slot.lastHand && nowMs - slot.lastSeenMs <= HAND_PERSIST_MS) {
        activeHands.push(slot.lastHand);
      }
    }
    return activeHands;
  }

  private updateMouseHand(nowMs: number): TrackedHand[] {
    if (!this.pointerActive) {
      this.pointerJustPressed = false;
      return [];
    }
    const justPinched = this.pointerJustPressed;
    this.pointerJustPressed = false;
    this.pointerPulse = Math.max(0, this.pointerPulse - 0.08);

    const spread = this.pointerDown ? 4 : 26;
    const thumbX = this.pointerX - spread * 0.7;
    const thumbY = this.pointerY + spread * 0.5;
    const indexX = this.pointerX + spread * 0.5;
    const indexY = this.pointerY - spread * 0.6;

    return [
      {
        id: 'mouse-hand',
        landmarks: [],
        pinchX: this.pointerX,
        pinchY: this.pointerY,
        thumbX,
        thumbY,
        indexX,
        indexY,
        pinchRatio: this.pointerDown ? 0.18 : 0.82,
        state: this.pointerDown ? 'PINCH' : 'OPEN',
        justPinched,
        confidence: 1,
        lastSeenAt: nowMs,
        pinchPulse: this.pointerPulse,
        isSimulated: true,
      },
    ];
  }
}
