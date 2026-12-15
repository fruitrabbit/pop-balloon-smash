import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { OneEuroFilter, OneEuroFilter2D } from './filters';
import { RtmPoseHandEngine, type RtmHandDetection } from './rtmposeEngine';
import type {
  CameraDeviceInfo,
  CameraFacingMode,
  CameraSelection,
  CameraStatus,
  HandModelMode,
  Landmark2D,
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
 * Computes object-fit: cover rectangle so video rendering and 2D hand coordinates
 * match 1:1 with zero stretch or offset on any viewport aspect ratio (PC landscape,
 * mobile portrait/landscape, or external 4:3 / 16:9 USB cameras).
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
  const scale = Math.max(canvasW / videoW, canvasH / videoH);
  const drawW = videoW * scale;
  const drawH = videoH * scale;
  const drawX = (canvasW - drawW) * 0.5;
  const drawY = (canvasH - drawH) * 0.5;
  return { drawX, drawY, drawW, drawH };
}

function isMobileBrowser(): boolean {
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
  pinchPointFilter: OneEuroFilter2D;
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
    landmarkFilters.push(new OneEuroFilter2D(1.8, 0.06, 1.0));
  }
  return {
    id,
    landmarkFilters,
    pinchPointFilter: new OneEuroFilter2D(1.6, 0.09, 1.0),
    pinchRatioFilter: new OneEuroFilter(2.5, 0.05, 1.0),
    state: 'OPEN',
    lastTriggerMs: -1000,
    lastSeenMs: -1000,
    pinchPulse: 0,
    lastHand: null,
  };
}

const PINCH_DEBOUNCE_MS = 95;
const HAND_PERSIST_MS = 280; // Smooth glove continuity across brief motion blur frames

export class HandTracker {
  private rtmEngine = new RtmPoseHandEngine();
  private landmarker: HandLandmarker | null = null;
  private landmarkerPromise: Promise<'GPU' | 'CPU'> | null = null;
  private activeDelegate: 'GPU' | 'CPU' = 'GPU';
  private requestedModel: HandModelMode = 'rtmpose';
  private activeEngine: HandModelMode = 'rtmpose';

  // Async non-blocking RTMPose state
  private rtmBusy = false;
  private pendingRtmResult: { dets: RtmHandDetection[]; nowMs: number } | null = null;

  private video: HTMLVideoElement;
  private stream: MediaStream | null = null;
  private initPromise: Promise<boolean> | null = null;
  private lastVideoTime = -1;
  private slots: HandSlot[] = [createHandSlot('hand-0'), createHandSlot('hand-1')];
  private status: CameraStatus = { state: 'idle', message: '等待启动摄像头' };
  private statusListeners: Array<(status: CameraStatus) => void> = [];
  private deviceListeners: Array<(devices: CameraDeviceInfo[]) => void> = [];
  private devices: CameraDeviceInfo[] = [];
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

  constructor(videoElement: HTMLVideoElement, initialModel: HandModelMode = 'rtmpose') {
    this.video = videoElement;
    this.requestedModel = initialModel;
    this.activeEngine = initialModel;

    // Hot-plug detection for external USB cameras / capture devices
    if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === 'function') {
      navigator.mediaDevices.addEventListener('devicechange', () => {
        void this.refreshCameras();
      });
    }
    void this.refreshCameras();
  }

  public isMobile(): boolean {
    return isMobileBrowser();
  }

  public getVideo(): HTMLVideoElement {
    return this.video;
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
   * Silently preloads the selected AI hand model on Desktop Standby.
   * Skipped on mobile so mobile camera permission opens with zero CPU/RAM contention.
   */
  public preloadModel(): void {
    if (isMobileBrowser()) return;
    if (this.requestedModel === 'rtmpose') {
      void this.rtmEngine.init().catch(() => {
        void this.ensureMediaPipeLandmarker().catch(() => {});
      });
    } else {
      void this.ensureMediaPipeLandmarker().catch(() => {});
    }
  }

  public async setModelMode(mode: HandModelMode): Promise<void> {
    this.requestedModel = mode;
    this.pendingRtmResult = null;
    this.rtmEngine.resetTracking();
    this.resetAllFilters();

    if (this.stream && this.stream.active && !this.mouseFallback) {
      await this.ensureSelectedModelReady();
    }
  }

  private getMediaPipeSources(): Array<{ wasmPath: string; modelPath: string }> {
    const baseUrl = new URL('./', window.location.href).href;
    const localSrc = {
      wasmPath: `${baseUrl}mediapipe/wasm`,
      modelPath: `${baseUrl}mediapipe/hand_landmarker.task`,
    };
    const jsdelivrCdn = {
      wasmPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.34/wasm',
      modelPath: 'https://cdn.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/hand_landmarker.task',
    };
    const fastlyCdn = {
      wasmPath: 'https://fastly.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.34/wasm',
      modelPath: 'https://fastly.jsdelivr.net/gh/fruitrabbit/pop-balloon-smash@gh-pages/mediapipe/hand_landmarker.task',
    };

    const isGitHubPages = window.location.hostname.endsWith('.github.io');
    return isGitHubPages ? [jsdelivrCdn, fastlyCdn, localSrc] : [localSrc, jsdelivrCdn];
  }

  private async ensureMediaPipeLandmarker(): Promise<'GPU' | 'CPU'> {
    if (this.landmarker) return this.activeDelegate;
    if (this.landmarkerPromise) return this.landmarkerPromise;

    this.landmarkerPromise = (async () => {
      const sources = this.getMediaPipeSources();
      let lastErr: unknown = null;

      for (const src of sources) {
        try {
          const vision = await FilesetResolver.forVisionTasks(src.wasmPath);
          // Glove-friendly lowered confidence thresholds (0.26 vs old 0.55)
          const opts = {
            runningMode: 'VIDEO' as const,
            numHands: 2,
            minHandDetectionConfidence: 0.26,
            minHandPresenceConfidence: 0.26,
            minTrackingConfidence: 0.24,
          };
          try {
            this.landmarker = await HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: src.modelPath, delegate: 'GPU' },
              ...opts,
            });
            this.activeDelegate = 'GPU';
            return 'GPU' as const;
          } catch {
            this.landmarker = await HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: src.modelPath, delegate: 'CPU' },
              ...opts,
            });
            this.activeDelegate = 'CPU';
            return 'CPU' as const;
          }
        } catch (err) {
          lastErr = err;
        }
      }
      throw lastErr ?? new Error('Unable to load MediaPipe HandLandmarker');
    })().catch((err) => {
      this.landmarkerPromise = null;
      throw err;
    });

    return this.landmarkerPromise;
  }

  private async ensureSelectedModelReady(): Promise<{ engineLabel: string; delegate: 'GPU' | 'CPU' }> {
    if (this.requestedModel === 'rtmpose') {
      if (!this.rtmEngine.isReady()) {
        this.setStatus({
          state: 'loading',
          message: '正在加载 RTMPose-Hand5 手套增强识别模型（首次约 5–15 秒，之后自动缓存）…',
        });
      }
      try {
        await this.rtmEngine.init();
        this.activeEngine = 'rtmpose';
        return { engineLabel: 'RTMPose-Hand5', delegate: 'CPU' };
      } catch {
        // Automatic seamless fallback to glove-tuned MediaPipe if ONNX WASM fails
        this.setStatus({
          state: 'loading',
          message: '正在切换至 MediaPipe 轻量手部识别模型…',
        });
        const delegate = await this.ensureMediaPipeLandmarker();
        this.activeEngine = 'mediapipe';
        return { engineLabel: `MediaPipe ${delegate}`, delegate };
      }
    } else {
      if (!this.landmarker) {
        this.setStatus({
          state: 'loading',
          message: '正在加载 MediaPipe 2D 手部识别模型…',
        });
      }
      const delegate = await this.ensureMediaPipeLandmarker();
      this.activeEngine = 'mediapipe';
      return { engineLabel: `MediaPipe ${delegate}`, delegate };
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
    this.rtmEngine.resetTracking();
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
    const validWithIds = this.devices.filter((d) => Boolean(d.deviceId));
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
      // Mobile-first constraints: NEVER pass inverted portrait 720x1280 or strict frameRate.min
      // which cause OverconstrainedError / black frames / double prompts on iOS Safari & Android Chrome!
      if (sel.mode === 'device' && sel.deviceId) {
        candidates.push({
          video: {
            deviceId: { ideal: sel.deviceId },
            width: { ideal: 640 },
            height: { ideal: 480 },
          },
          audio: false,
        });
      }
      candidates.push({
        video: {
          facingMode: { ideal: sel.facingMode },
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
      candidates.push({
        video: { facingMode: sel.facingMode },
        audio: false,
      });
      candidates.push({ video: true, audio: false });
      return candidates;
    }

    // Desktop / External USB constraints
    const isPortraitViewport = window.innerHeight > window.innerWidth;
    const idealW = isPortraitViewport ? 720 : 1280;
    const idealH = isPortraitViewport ? 1280 : 720;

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
      try {
        this.stream = await this.openCameraStream(sel);
        await this.attachStreamToVideo(this.stream);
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

      // Smart RGB auto-selection ONLY for multi-stream external depth/IR cameras (e.g., Intel RealSense)
      // NEVER run on smartphones where front/rear lenses start with dark auto-exposure warmup frames!
      const curTrack = this.stream.getVideoTracks()[0];
      const curLabel = curTrack?.label || '';
      if (
        !isMobileBrowser() &&
        sel.mode === 'facing' &&
        allDevs.length >= 2 &&
        isDepthOrIrCameraLabel(curLabel)
      ) {
        const isGray = await this.isCurrentVideoGrayscale();
        if (isGray) {
          const curDevId = curTrack?.getSettings?.()?.deviceId || '';
          const otherDevs = allDevs.filter((d) => d.deviceId && d.deviceId !== curDevId);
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
              const stillGray = await this.isCurrentVideoGrayscale();
              if (!stillGray) {
                this.currentSelection = probeSel;
                break;
              }
            } catch {
              // Try next videoinput device
            }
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
    this.video.setAttribute('playsinline', 'true');
    this.video.setAttribute('webkit-playsinline', 'true');
    this.video.setAttribute('muted', 'true');
    this.video.setAttribute('autoplay', 'true');
    this.video.playsInline = true;
    this.video.muted = true;
    this.video.defaultMuted = true;
    this.video.autoplay = true;
    this.video.srcObject = stream;

    // Wait for loadedmetadata (critical on iOS Safari before calling play())
    if (this.video.readyState < 1) {
      await new Promise<void>((resolve) => {
        const timer = window.setTimeout(resolve, 2000);
        const onMeta = () => {
          window.clearTimeout(timer);
          resolve();
        };
        this.video.addEventListener('loadedmetadata', onMeta, { once: true });
      });
    }

    try {
      await this.video.play();
    } catch {
      // Some mobile browsers auto-start muted playsinline streams even if play() throws AbortError
    }

    for (let i = 0; i < 40; i++) {
      if (this.video.readyState >= 2 && this.video.videoWidth > 0) break;
      await new Promise((r) => setTimeout(r, 50));
    }
  }

  /**
   * Detects pure greyscale streams (Depth Z16 / IR GREY from RealSense etc.) by sampling chroma.
   * Ignores dark/black warmup frames so normal cameras are never misclassified.
   */
  private async isCurrentVideoGrayscale(): Promise<boolean> {
    if (this.video.readyState < 2 || this.video.videoWidth <= 0) return false;
    await new Promise((r) => setTimeout(r, 180));
    const probe = document.createElement('canvas');
    probe.width = 32;
    probe.height = 24;
    const ctx = probe.getContext('2d', { willReadFrequently: true });
    if (!ctx) return false;
    ctx.drawImage(this.video, 0, 0, 32, 24);
    const data = ctx.getImageData(0, 0, 32, 24).data;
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
    // Never treat an unexposed/black camera warmup frame as a greyscale Depth stream
    if (maxLuma < 24) return false;
    const avgChroma = samples > 0 ? sumChroma / samples : 0;
    return maxChroma <= 3 && avgChroma <= 1.0;
  }

  private resetAllFilters(): void {
    for (const slot of this.slots) {
      slot.landmarkFilters.forEach((f) => f.reset());
      slot.pinchPointFilter.reset();
      slot.pinchRatioFilter.reset();
      slot.state = 'OPEN';
      slot.pinchPulse = 0;
      slot.lastSeenMs = -1000;
      slot.lastHand = null;
    }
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

  private kickOffRtmDetection(videoW: number, videoH: number): void {
    if (this.rtmBusy || !this.rtmEngine.isReady()) return;
    this.rtmBusy = true;
    void this.rtmEngine
      .detect(this.video, videoW, videoH)
      .then((dets) => {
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

    if (!this.stream || this.video.readyState < 2) {
      return [];
    }

    const videoW = this.video.videoWidth;
    const videoH = this.video.videoHeight;
    if (videoW <= 0 || videoH <= 0) return [];

    // Decay pulses and clear one-shot triggers before checking new frame
    for (const slot of this.slots) {
      slot.pinchPulse = Math.max(0, slot.pinchPulse - 0.075);
      if (slot.lastHand) {
        slot.lastHand.justPinched = false;
        slot.lastHand.pinchPulse = slot.pinchPulse;
      }
    }

    let rawDets: Array<{ lms: Landmark2D[]; score: number }> | null = null;

    if (this.activeEngine === 'rtmpose' && this.rtmEngine.isReady()) {
      // Consume latest completed async RTMPose inference result if available
      if (this.pendingRtmResult) {
        rawDets = this.pendingRtmResult.dets.map((d) => ({ lms: d.landmarks, score: d.score }));
        this.pendingRtmResult = null;
      }
      // Schedule next async RTMPose frame if video advanced & worker isn't busy
      if (this.video.currentTime !== this.lastVideoTime && !this.rtmBusy) {
        this.lastVideoTime = this.video.currentTime;
        this.kickOffRtmDetection(videoW, videoH);
      }
    } else if (this.landmarker) {
      if (this.video.currentTime !== this.lastVideoTime) {
        this.lastVideoTime = this.video.currentTime;
        const result = this.landmarker.detectForVideo(this.video, nowMs);
        rawDets = (result.landmarks || []).slice(0, 2).map((lms, idx) => ({
          lms,
          score: result.handedness?.[idx]?.[0]?.score ?? 0.9,
        }));
      }
    }

    if (rawDets !== null) {
      this.detectCount++;
      if (nowMs - this.fpsWindowStart >= 1000) {
        this.currentFps = Math.round((this.detectCount * 1000) / (nowMs - this.fpsWindowStart));
        this.detectCount = 0;
        this.fpsWindowStart = nowMs;
        if (this.status.state === 'ready') {
          this.status = { ...this.status, fps: this.currentFps };
        }
      }

      const cover = getVideoCoverRect(videoW, videoH, canvasW, canvasH);
      const tSec = nowMs / 1000;

      const mapped = rawDets.slice(0, 2).map((d) => {
        const wrist = d.lms[0];
        const wx = cover.drawX + (options.mirrorCamera ? 1 - wrist.x : wrist.x) * cover.drawW;
        const wy = cover.drawY + (options.flipVertical ? 1 - wrist.y : wrist.y) * cover.drawH;
        return { lms: d.lms, wx, wy, score: d.score };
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

        if (nowMs - slot.lastSeenMs > 450) {
          slot.landmarkFilters.forEach((f) => f.reset());
          slot.pinchPointFilter.reset();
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
        const pinchRatio = slot.pinchRatioFilter.filter(rawPinchRatio, tSec);

        const thumbPt = smoothedLandmarks[4];
        const indexPt = smoothedLandmarks[8];
        const rawMidX = thumbPt.x * 0.45 + indexPt.x * 0.55;
        const rawMidY = thumbPt.y * 0.45 + indexPt.y * 0.55;
        const smoothedPinch = slot.pinchPointFilter.filter(rawMidX, rawMidY, tSec);

        let justPinched = false;
        const closeTh = Math.min(options.closeThreshold, options.openThreshold - 0.06);
        const openTh = options.openThreshold;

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

        slot.lastSeenMs = nowMs;
        slot.lastHand = {
          id: slot.id,
          landmarks: smoothedLandmarks,
          pinchX: smoothedPinch.x,
          pinchY: smoothedPinch.y,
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
