import './styles.css';
import { SoundEngine } from './audio';
import { GameEngine } from './gameEngine';
import { HandTracker } from './handTracker';
import {
  clearLeaderboard,
  formatEntryTime,
  getNextDefaultNickname,
  loadLeaderboard,
  recordRoundScore,
  updateEntryNickname,
} from './leaderboard';
import {
  BALLOON_COLORS,
  DEFAULT_SETTINGS,
  type CameraDeviceInfo,
  type CameraSelection,
  type GamePhase,
  type GameSettings,
  type HandModelMode,
  type LeaderboardEntry,
  type RoundStats,
} from './types';

const SETTINGS_STORAGE_KEY = 'cyber_origin_pop_settings_v5';

function getPlatformDefaultSettings(): GameSettings {
  // Default to ultra-low-latency MediaPipe GPU Hand+Pose Fusion on BOTH Desktop & Mobile!
  // (Modeled on shadow-pong: ~10-18ms GPU inference at 30fps + Pose arm fusion keeps gloved hands locked!)
  return {
    ...DEFAULT_SETTINGS,
    handModel: 'mediapipe',
    cameraSelection: { ...DEFAULT_SETTINGS.cameraSelection },
  };
}

function loadSettings(): GameSettings {
  const defaults = getPlatformDefaultSettings();
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw);
    return {
      ...defaults,
      ...parsed,
      cameraSelection: {
        ...defaults.cameraSelection,
        ...(parsed.cameraSelection || {}),
      },
    };
  } catch {
    return defaults;
  }
}

function saveSettings(settings: GameSettings): void {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // ignore
  }
}

function encodeCameraSelection(sel: CameraSelection): string {
  if (sel.mode === 'device' && sel.deviceId) {
    return `device:${sel.deviceId}`;
  }
  return `facing:${sel.facingMode}`;
}

function decodeCameraSelection(value: string, devices: CameraDeviceInfo[]): CameraSelection {
  if (value.startsWith('device:')) {
    const deviceId = value.slice('device:'.length);
    const dev = devices.find((d) => d.deviceId === deviceId);
    return {
      mode: 'device',
      facingMode: dev?.kindHint === 'rear' ? 'environment' : 'user',
      deviceId,
    };
  }
  const facing = value === 'facing:environment' ? 'environment' : 'user';
  return {
    mode: 'facing',
    facingMode: facing,
    deviceId: '',
  };
}

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing DOM element #${id}`);
  return node as T;
}

// Core DOM refs
const videoEl = el<HTMLVideoElement>('webcam');
const canvasEl = el<HTMLCanvasElement>('game-canvas');

const overlayStandby = el<HTMLElement>('overlay-standby');
const overlayCalibration = el<HTMLElement>('overlay-calibration');
const overlayCountdown = el<HTMLElement>('overlay-countdown');
const overlayPlaying = el<HTMLElement>('overlay-playing');
const overlayResults = el<HTMLElement>('overlay-results');
const modalLeaderboard = el<HTMLElement>('modal-leaderboard');
const modalSettings = el<HTMLElement>('modal-settings');

// Standby controls
const inputNickname = el<HTMLInputElement>('input-nickname');
const selectCameraStandby = el<HTMLSelectElement>('select-camera-standby');
const btnStartCamera = el<HTMLButtonElement>('btn-start-camera');
const btnStartMouse = el<HTMLButtonElement>('btn-start-mouse');
const btnOpenLeaderboard = el<HTMLButtonElement>('btn-open-leaderboard');
const standbyBest = el<HTMLElement>('standby-best');
const standbyModelProgress = el<HTMLElement>('standby-model-progress');
const standbyProgressLabel = el<HTMLElement>('standby-progress-label');
const standbyProgressPct = el<HTMLElement>('standby-progress-pct');
const standbyProgressFill = el<HTMLElement>('standby-progress-fill');
const modelLoadingCard = el<HTMLElement>('model-loading-card');
const modelLoaderTitle = el<HTMLElement>('model-loader-title');
const modelLoaderPct = el<HTMLElement>('model-loader-pct');
const modelLoaderFill = el<HTMLElement>('model-loader-fill');
const modelLoaderSub = el<HTMLElement>('model-loader-sub');

// Calibration controls
const calibCameraStatus = el<HTMLElement>('calib-camera-status');
const calibStatusText = el<HTMLElement>('calib-status-text');
const calibCountdownNum = el<HTMLElement>('calib-countdown-num');
const calibTargetPill = el<HTMLElement>('calib-target-pill');
const calibTargetDot = el<HTMLElement>('calib-target-dot');
const calibTargetText = el<HTMLElement>('calib-target-text');
const calibHandBadge = el<HTMLElement>('calib-hand-badge');
const selectCameraCalib = el<HTMLSelectElement>('select-camera-calib');
const btnCalibSwitchCam = el<HTMLButtonElement>('btn-calib-switch-cam');
const btnCalibFlipV = el<HTMLButtonElement>('btn-calib-flip-v');
const btnSkipCalib = el<HTMLButtonElement>('btn-skip-calib');
const btnCalibMouse = el<HTMLButtonElement>('btn-calib-mouse');
const btnCalibBack = el<HTMLButtonElement>('btn-calib-back');

// Countdown controls
const countdownTargetBanner = el<HTMLElement>('countdown-target-banner');
const countdownTargetDot = el<HTMLElement>('countdown-target-dot');
const countdownTargetText = el<HTMLElement>('countdown-target-text');
const countdownBigText = el<HTMLElement>('countdown-big-text');

// Playing HUD
const hudScore = el<HTMLElement>('hud-score');
const hudCorrect = el<HTMLElement>('hud-correct');
const hudBrown = el<HTMLElement>('hud-brown');
const hudTargetBanner = el<HTMLElement>('hud-target-banner');
const hudTargetSwatch = el<HTMLElement>('hud-target-swatch');
const hudTargetEn = el<HTMLElement>('hud-target-en');
const hudTargetZh = el<HTMLElement>('hud-target-zh');
const hudTimerCard = el<HTMLElement>('hud-timer-card');
const hudTimer = el<HTMLElement>('hud-timer');
const hudTimerBar = el<HTMLElement>('hud-timer-bar');
const btnPlayReset = el<HTMLButtonElement>('btn-play-reset');

// Results controls
const resultsRankBadge = el<HTMLElement>('results-rank-badge');
const resultsScore = el<HTMLElement>('results-score');
const resultsCorrect = el<HTMLElement>('results-correct');
const resultsBrown = el<HTMLElement>('results-brown');
const resultsOther = el<HTMLElement>('results-other');
const inputResultName = el<HTMLInputElement>('input-result-name');
const btnSaveName = el<HTMLButtonElement>('btn-save-name');
const btnPlayAgain = el<HTMLButtonElement>('btn-play-again');
const btnBackStandby = el<HTMLButtonElement>('btn-back-standby');
const resultsAutoReset = el<HTMLElement>('results-auto-reset');
const resultsLeaderboardList = el<HTMLElement>('results-leaderboard-list');

// Modals & corner controls
const modalLeaderboardList = el<HTMLElement>('modal-leaderboard-list');
const btnCloseLeaderboard = el<HTMLButtonElement>('btn-close-leaderboard');
const btnCloseLeaderboard2 = el<HTMLButtonElement>('btn-close-leaderboard-2');
const btnQuickFlipV = el<HTMLButtonElement>('btn-quick-flip-v');
const btnQuickSwitchCam = el<HTMLButtonElement>('btn-quick-switch-cam');
const btnMute = el<HTMLButtonElement>('btn-mute');
const btnFullscreen = el<HTMLButtonElement>('btn-fullscreen');
const btnSettings = el<HTMLButtonElement>('btn-settings');
const btnCloseSettings = el<HTMLButtonElement>('btn-close-settings');
const btnSaveSettings = el<HTMLButtonElement>('btn-save-settings');
const btnClearBoard = el<HTMLButtonElement>('btn-clear-board');
const btnRefreshCams = el<HTMLButtonElement>('btn-refresh-cams');

const setCameraSelect = el<HTMLSelectElement>('set-camera-select');
const setHandModel = el<HTMLSelectElement>('set-hand-model');
const setPinchTh = el<HTMLInputElement>('set-pinch-th');
const valPinchTh = el<HTMLElement>('val-pinch-th');
const setBaseScore = el<HTMLInputElement>('set-base-score');
const setRulesSec = el<HTMLInputElement>('set-rules-sec');
const setGameSec = el<HTMLInputElement>('set-game-sec');
const setMirror = el<HTMLInputElement>('set-mirror');
const setFlipV = el<HTMLInputElement>('set-flip-v');
const setSpeedBonus = el<HTMLInputElement>('set-speed-bonus');

// Hide Fullscreen button on iOS Safari where Fullscreen API is unavailable
if (!document.documentElement.requestFullscreen) {
  btnFullscreen.classList.add('hidden');
}

// App state
let settings = loadSettings();
const sound = new SoundEngine();
sound.setMuted(settings.muted);

const tracker = new HandTracker(videoEl, settings.handModel);
let lastResultEntryId: string | null = null;
let autoResetInterval: number | null = null;
let autoResetRemaining = 15;
let autoResetPaused = false;
let lastDisplayedScore = settings.baseScore;

function updateMuteIcon(): void {
  btnMute.textContent = settings.muted ? '🔇' : '🔊';
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Synchronizes all 3 camera dropdowns (Standby, Calibration, Settings)
 * with live enumerated PC built-in, mobile front/rear, and external USB cameras.
 */
function populateCameraSelects(devices: CameraDeviceInfo[]): void {
  const selects = [selectCameraStandby, selectCameraCalib, setCameraSelect];
  const currentEncoded = encodeCameraSelection(settings.cameraSelection);
  const mobile = tracker.isMobile();

  for (const sel of selects) {
    sel.innerHTML = '';

    if (mobile) {
      const optFront = document.createElement('option');
      optFront.value = 'facing:user';
      optFront.textContent = '🤳 前置摄像头（自拍镜像）';
      sel.appendChild(optFront);

      const optRear = document.createElement('option');
      optRear.value = 'facing:environment';
      optRear.textContent = '📷 后置摄像头（实景非镜像）';
      sel.appendChild(optRear);
    } else {
      const optAuto = document.createElement('option');
      optAuto.value = 'facing:user';
      optAuto.textContent = '🎨 自动选择彩色 RGB 摄像头（推荐）';
      sel.appendChild(optAuto);

      const usableDevices = devices.filter((d) => d.deviceId);
      if (usableDevices.length > 0) {
        const group = document.createElement('optgroup');
        group.label = `已检测到 ${usableDevices.length} 个摄像头设备`;
        for (const dev of usableDevices) {
          const opt = document.createElement('option');
          opt.value = `device:${dev.deviceId}`;
          opt.textContent = dev.label;
          group.appendChild(opt);
        }
        sel.appendChild(group);
      }
    }

    const hasMatch = Array.from(sel.options).some((o) => o.value === currentEncoded);
    sel.value = hasMatch ? currentEncoded : 'facing:user';
  }
}

async function applyCameraSelection(nextSel: CameraSelection, liveSwitchIfActive: boolean): Promise<void> {
  // Smart auto-mirroring: rear camera -> non-mirrored; front/selfie/external -> mirrored
  const isRear = nextSel.facingMode === 'environment';
  settings = {
    ...settings,
    cameraSelection: { ...nextSel },
    mirrorCamera: !isRear,
  };
  saveSettings(settings);
  engine.updateSettings(settings);
  setMirror.checked = settings.mirrorCamera;
  populateCameraSelects(tracker.getDevices());

  if (liveSwitchIfActive && !tracker.isMouseFallback()) {
    await tracker.switchCamera(nextSel);
  }
}

function renderLeaderboardInto(container: HTMLElement, entries: LeaderboardEntry[], highlightId?: string | null): void {
  if (entries.length === 0) {
    container.innerHTML = `<div class="board-empty">还没有成绩记录，快来拿下第一名吧! 🎈</div>`;
    return;
  }

  container.innerHTML = entries
    .map((item, idx) => {
      const rank = idx + 1;
      const rankClass = rank <= 3 ? `rank-${rank}` : '';
      const hlClass = highlightId && item.id === highlightId ? 'is-highlight' : '';
      const medal = rank === 1 ? '🥇' : rank === 2 ? '🥈' : rank === 3 ? '🥉' : String(rank);
      return `
        <div class="board-row ${rankClass} ${hlClass}">
          <span class="board-rank">${medal}</span>
          <span class="board-name">${escapeHtml(item.nickname)}</span>
          <span class="board-meta">✓${item.correctHits} · 💩${item.brownHits} · ${formatEntryTime(item.timestamp)}</span>
          <span class="board-score">${item.score}</span>
        </div>
      `;
    })
    .join('');
}

function refreshStandbyBanner(): void {
  inputNickname.placeholder = `留空自动生成 (如 ${getNextDefaultNickname(true)})`;
  const board = loadLeaderboard();
  if (board.length > 0) {
    const top = board[0];
    standbyBest.textContent = `🏆 当前现场最高分：${top.score} 分（${top.nickname}）`;
  } else {
    standbyBest.textContent = '✨ 准备好刷新 CES 2027 现场第一份最高分了吗？';
  }
}

function applyTargetColorUI(stats: RoundStats): void {
  const spec = BALLOON_COLORS[stats.targetColor];

  calibTargetDot.style.background = spec.base;
  calibTargetPill.style.borderColor = spec.base;
  calibTargetText.textContent = `本轮目标：${spec.promptEn} ${spec.promptZh}`;

  countdownTargetDot.style.background = spec.base;
  countdownTargetBanner.style.borderColor = spec.base;
  countdownTargetText.textContent = `${spec.promptEn} · ${spec.promptZh}`;
  countdownTargetText.style.color = spec.textColor;

  hudTargetBanner.style.borderColor = spec.base;
  hudTargetSwatch.style.background = `radial-gradient(circle at 35% 30%, ${spec.light}, ${spec.base} 52%, ${spec.dark})`;
  hudTargetEn.textContent = spec.promptEn;
  hudTargetEn.style.color = spec.textColor;
  hudTargetZh.textContent = `只捏${spec.zhName}气球 (+10) · 避开棕色 (-10)`;
}

function showOnlyPhase(phase: GamePhase): void {
  overlayStandby.classList.toggle('hidden', phase !== 'standby');
  overlayCalibration.classList.toggle('hidden', phase !== 'calibration');
  overlayCountdown.classList.toggle('hidden', phase !== 'countdown');
  overlayPlaying.classList.toggle('hidden', phase !== 'playing');
  overlayResults.classList.toggle('hidden', phase !== 'results');

  // Show quick camera-switch & vertical-flip pills during calibration/playing when camera mode is active
  const showQuickCam = !tracker.isMouseFallback() && (phase === 'calibration' || phase === 'playing');
  btnQuickSwitchCam.classList.toggle('hidden', !showQuickCam);
  btnQuickFlipV.classList.toggle('hidden', !showQuickCam);

  if (phase !== 'results') {
    stopResultsAutoReset();
  }
  if (phase === 'standby') {
    refreshStandbyBanner();
  }
  updateModelLoadingUI();
}

function stopResultsAutoReset(): void {
  if (autoResetInterval !== null) {
    window.clearInterval(autoResetInterval);
    autoResetInterval = null;
  }
}

function startResultsAutoReset(): void {
  stopResultsAutoReset();
  autoResetRemaining = 15;
  autoResetPaused = false;
  resultsAutoReset.textContent = String(autoResetRemaining);

  autoResetInterval = window.setInterval(() => {
    if (autoResetPaused) return;
    autoResetRemaining--;
    resultsAutoReset.textContent = String(Math.max(0, autoResetRemaining));
    if (autoResetRemaining <= 0) {
      stopResultsAutoReset();
      engine.goToStandby();
    }
  }, 1000);
}

const engine = new GameEngine(canvasEl, tracker, sound, settings, {
  onPhaseChange: (phase) => {
    showOnlyPhase(phase);
    if (phase === 'calibration' || phase === 'countdown' || phase === 'playing') {
      applyTargetColorUI(engine.getStats());
    }
  },

  onStatsChange: (stats) => {
    hudScore.textContent = String(stats.score);
    hudCorrect.textContent = String(stats.correctHits);
    hudBrown.textContent = String(stats.brownHits);
    if (stats.score !== lastDisplayedScore) {
      lastDisplayedScore = stats.score;
      hudScore.classList.remove('bump');
      void hudScore.offsetWidth;
      hudScore.classList.add('bump');
      window.setTimeout(() => hudScore.classList.remove('bump'), 160);
    }
  },

  onTimerTick: (phase, remainingSec, label) => {
    if (phase === 'calibration') {
      calibCountdownNum.textContent = `${Math.ceil(remainingSec)}s`;
    } else if (phase === 'countdown' && label) {
      countdownBigText.textContent = label;
      countdownBigText.style.animation = 'none';
      void countdownBigText.offsetWidth;
      countdownBigText.style.animation = '';
    } else if (phase === 'playing') {
      const ceilSec = Math.ceil(remainingSec);
      hudTimer.textContent = `${ceilSec}s`;
      const pct = Math.max(0, Math.min(100, (remainingSec / settings.gameDurationSec) * 100));
      hudTimerBar.style.width = `${pct}%`;
      hudTimerCard.classList.toggle('is-urgent', ceilSec <= 10);
    }
  },

  onCalibrationHandDetected: (detected, pinchTested, activeHands, stateText) => {
    const isPinch = stateText.startsWith('PINCH');
    calibHandBadge.classList.toggle('is-pinch', isPinch);
    if (tracker.isMouseFallback()) {
      calibHandBadge.textContent = `触屏/鼠标模式 · ${pinchTested ? '已测试捏爆 ✨' : '点气球试一试!'}`;
    } else if (detected) {
      calibHandBadge.textContent = `已识别 ${activeHands} 只手 · ${stateText}${pinchTested ? ' ✨' : ''}`;
    } else {
      calibHandBadge.textContent = `手势状态：${stateText}`;
    }
  },

  onRoundComplete: (stats) => {
    const { entry, rank, board } = recordRoundScore({
      nickname: inputNickname.value,
      score: stats.score,
      correctHits: stats.correctHits,
      brownHits: stats.brownHits,
      otherHits: stats.otherHits,
      targetColor: stats.targetColor,
    });

    lastResultEntryId = entry.id;
    resultsScore.textContent = String(stats.score);
    resultsCorrect.textContent = String(stats.correctHits);
    resultsBrown.textContent = String(stats.brownHits);
    resultsOther.textContent = String(stats.otherHits);
    inputResultName.value = entry.nickname;
    inputNickname.value = '';

    if (rank !== null) {
      resultsRankBadge.textContent = `🏆 进入现场 Top 10 · 第 ${rank} 名!`;
      resultsRankBadge.classList.remove('hidden');
    } else {
      resultsRankBadge.classList.add('hidden');
    }

    renderLeaderboardInto(resultsLeaderboardList, board, entry.id);
    startResultsAutoReset();
  },
});

// Subscribe to camera status & hot-plugged camera devices
tracker.onStatusChange((status) => {
  calibStatusText.textContent = status.message;
  calibCameraStatus.classList.toggle('is-ready', status.state === 'ready' || status.state === 'mouse-fallback');
  calibCameraStatus.classList.toggle('is-error', status.state === 'error');
  if (status.state === 'ready' && typeof status.isRearCamera === 'boolean') {
    const desiredMirror = !status.isRearCamera;
    if (settings.mirrorCamera !== desiredMirror && settings.cameraSelection.mode === 'facing') {
      settings.mirrorCamera = desiredMirror;
      engine.updateSettings(settings);
    }
  }
});

tracker.onDevicesChange((devices) => {
  populateCameraSelects(devices);
});

function updateModelLoadingUI(): void {
  const p = tracker.getModelProgress();
  const phase = engine.getPhase();
  const pct = Math.max(0, Math.min(100, p.pct));

  // 1. Standby preload progress bar
  const isReady = p.state === 'ready';
  standbyModelProgress.classList.toggle('is-ready', isReady);
  standbyProgressFill.style.width = `${Math.max(isReady ? 100 : 4, pct)}%`;
  standbyProgressPct.textContent = isReady ? (p.fromCache ? '已缓存 · 100%' : '100%') : `${pct}%`;
  standbyProgressLabel.textContent = isReady
    ? `✨ ${p.engineName} 2D 手部引擎已就绪 · 点击即玩!`
    : `⚡ ${p.label}`;

  // 2. Floating progress card over live camera (shown only while initializing in camera mode)
  const showFloating =
    !tracker.isMouseFallback() &&
    (phase === 'calibration' || phase === 'countdown' || phase === 'playing') &&
    (p.state === 'downloading' || p.state === 'compiling');

  modelLoadingCard.classList.toggle('hidden', !showFloating);
  if (showFloating) {
    modelLoaderTitle.textContent =
      p.state === 'compiling'
        ? `⚙️ 正在初始化 ${p.engineName} 引擎`
        : `🤖 正在加载 ${p.engineName} 手部识别`;
    modelLoaderPct.textContent = `${pct}%`;
    modelLoaderFill.style.width = `${Math.max(4, pct)}%`;
    modelLoaderSub.textContent = p.fromCache
      ? '已命中本地缓存，正在快速编译引擎…'
      : `${p.label} · 首次加载后自动缓存秒开 ✨`;
  }
}

tracker.onModelProgress(() => {
  updateModelLoadingUI();
});

// Pointer/Touch listeners for Touch/Mouse Fallback Mode
function updatePointerFromEvent(e: PointerEvent, down?: boolean): void {
  const rect = canvasEl.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  tracker.setPointerState(x, y, true, down);
}

canvasEl.addEventListener('pointermove', (e) => updatePointerFromEvent(e));
canvasEl.addEventListener('pointerdown', (e) => {
  sound.unlock();
  updatePointerFromEvent(e, true);
});
window.addEventListener('pointerup', (e) => {
  if (tracker.isMouseFallback()) {
    updatePointerFromEvent(e, false);
  }
});
window.addEventListener('pointercancel', (e) => {
  if (tracker.isMouseFallback()) {
    updatePointerFromEvent(e, false);
  }
});

// Camera dropdown listeners
selectCameraStandby.addEventListener('change', () => {
  const nextSel = decodeCameraSelection(selectCameraStandby.value, tracker.getDevices());
  void applyCameraSelection(nextSel, false);
});

selectCameraCalib.addEventListener('change', () => {
  const nextSel = decodeCameraSelection(selectCameraCalib.value, tracker.getDevices());
  void applyCameraSelection(nextSel, true);
});

async function handleCycleCamera(): Promise<void> {
  sound.unlock();
  const { ok, selection } = await tracker.cycleCamera();
  if (ok) {
    const isRear = selection.facingMode === 'environment' || Boolean(tracker.getStatus().isRearCamera);
    settings = {
      ...settings,
      cameraSelection: selection,
      mirrorCamera: !isRear,
    };
    saveSettings(settings);
    engine.updateSettings(settings);
    populateCameraSelects(tracker.getDevices());
  }
}

btnCalibSwitchCam.addEventListener('click', () => {
  void handleCycleCamera();
});

btnQuickSwitchCam.addEventListener('click', () => {
  void handleCycleCamera();
});

function toggleVerticalFlip(): void {
  settings = {
    ...settings,
    flipVertical: !settings.flipVertical,
  };
  saveSettings(settings);
  engine.updateSettings(settings);
  setFlipV.checked = settings.flipVertical;
  btnCalibFlipV.textContent = settings.flipVertical ? '↕️ 已上下翻转' : '↕️ 上下翻转';
}

btnCalibFlipV.addEventListener('click', toggleVerticalFlip);
btnQuickFlipV.addEventListener('click', toggleVerticalFlip);

// Button handlers
async function launchRoundWithCamera(): Promise<void> {
  sound.unlock();
  tracker.primeVideoForIOS();
  tracker.disableMouseFallback();
  engine.startCalibration();
  const ok = await tracker.start(settings.cameraSelection);
  if (!ok) {
    calibStatusText.textContent = tracker.getStatus().message;
  } else {
    // Sync dropdown if auto-RGB probe switched away from a Depth/IR stream
    const activeSel = tracker.getCurrentSelection();
    settings = { ...settings, cameraSelection: activeSel };
    saveSettings(settings);
    populateCameraSelects(tracker.getDevices());
    btnQuickSwitchCam.classList.remove('hidden');
    btnQuickFlipV.classList.remove('hidden');
  }
}

btnStartCamera.addEventListener('click', () => {
  void launchRoundWithCamera();
});

btnStartMouse.addEventListener('click', () => {
  sound.unlock();
  tracker.enableMouseFallback();
  engine.startCalibration();
});

btnSkipCalib.addEventListener('click', () => {
  sound.unlock();
  engine.skipCalibrationToCountdown();
});

btnCalibMouse.addEventListener('click', () => {
  sound.unlock();
  tracker.enableMouseFallback();
  btnQuickSwitchCam.classList.add('hidden');
  btnQuickFlipV.classList.add('hidden');
  engine.beginRulesCountdownNow();
});

btnCalibBack.addEventListener('click', () => {
  engine.goToStandby();
});

btnPlayReset.addEventListener('click', () => {
  engine.goToStandby();
});

btnPlayAgain.addEventListener('click', () => {
  stopResultsAutoReset();
  if (tracker.isMouseFallback()) {
    engine.startCalibration();
  } else {
    void launchRoundWithCamera();
  }
});

btnBackStandby.addEventListener('click', () => {
  stopResultsAutoReset();
  engine.goToStandby();
});

// Nickname editing pauses auto-reset
inputResultName.addEventListener('focus', () => {
  autoResetPaused = true;
});
inputResultName.addEventListener('blur', () => {
  autoResetPaused = false;
});

function saveResultNickname(): void {
  if (!lastResultEntryId) return;
  const updated = updateEntryNickname(lastResultEntryId, inputResultName.value);
  renderLeaderboardInto(resultsLeaderboardList, updated, lastResultEntryId);
  btnSaveName.textContent = '已保存 ✓';
  window.setTimeout(() => {
    btnSaveName.textContent = '保存';
  }, 1200);
}

btnSaveName.addEventListener('click', saveResultNickname);
inputResultName.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    saveResultNickname();
    inputResultName.blur();
  }
});

// Leaderboard modal
btnOpenLeaderboard.addEventListener('click', () => {
  renderLeaderboardInto(modalLeaderboardList, loadLeaderboard());
  modalLeaderboard.classList.remove('hidden');
});
btnCloseLeaderboard.addEventListener('click', () => modalLeaderboard.classList.add('hidden'));
btnCloseLeaderboard2.addEventListener('click', () => modalLeaderboard.classList.add('hidden'));

// Corner controls
btnMute.addEventListener('click', () => {
  settings.muted = !settings.muted;
  sound.setMuted(settings.muted);
  saveSettings(settings);
  updateMuteIcon();
});

btnFullscreen.addEventListener('click', () => {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
});

// Settings modal
function populateSettingsForm(): void {
  populateCameraSelects(tracker.getDevices());
  setHandModel.value = settings.handModel;
  setPinchTh.value = String(settings.pinchCloseThreshold);
  valPinchTh.textContent = settings.pinchCloseThreshold.toFixed(2);
  setBaseScore.value = String(settings.baseScore);
  setRulesSec.value = String(settings.rulesDurationSec);
  setGameSec.value = String(settings.gameDurationSec);
  setMirror.checked = settings.mirrorCamera;
  setFlipV.checked = settings.flipVertical;
  setSpeedBonus.checked = settings.speedBonus;
}

setPinchTh.addEventListener('input', () => {
  valPinchTh.textContent = Number(setPinchTh.value).toFixed(2);
});

btnRefreshCams.addEventListener('click', async () => {
  btnRefreshCams.textContent = '刷新中…';
  await tracker.refreshCameras();
  btnRefreshCams.textContent = '已刷新 ✓';
  window.setTimeout(() => {
    btnRefreshCams.textContent = '刷新设备';
  }, 1200);
});

btnSettings.addEventListener('click', () => {
  void tracker.refreshCameras().then(() => {
    populateSettingsForm();
    modalSettings.classList.remove('hidden');
  });
});

btnCloseSettings.addEventListener('click', () => {
  modalSettings.classList.add('hidden');
});

btnSaveSettings.addEventListener('click', async () => {
  const prevEncoded = encodeCameraSelection(settings.cameraSelection);
  const prevModel = settings.handModel;
  const nextCameraSel = decodeCameraSelection(setCameraSelect.value, tracker.getDevices());
  const nextEncoded = encodeCameraSelection(nextCameraSel);
  const nextModel: HandModelMode = setHandModel.value === 'mediapipe' ? 'mediapipe' : 'rtmpose';

  const closeTh = Math.max(0.22, Math.min(0.5, Number(setPinchTh.value) || 0.38));
  settings = {
    ...settings,
    cameraSelection: nextCameraSel,
    handModel: nextModel,
    pinchCloseThreshold: closeTh,
    pinchOpenThreshold: Math.min(0.68, closeTh + 0.14),
    baseScore: Math.max(0, Math.min(500, Number(setBaseScore.value) || 100)),
    rulesDurationSec: Math.max(3, Math.min(30, Number(setRulesSec.value) || 15)),
    gameDurationSec: Math.max(10, Math.min(120, Number(setGameSec.value) || 45)),
    mirrorCamera: setMirror.checked,
    flipVertical: setFlipV.checked,
    speedBonus: setSpeedBonus.checked,
  };
  saveSettings(settings);
  engine.updateSettings(settings);
  populateCameraSelects(tracker.getDevices());
  modalSettings.classList.add('hidden');

  if (prevModel !== nextModel) {
    await tracker.setModelMode(nextModel);
  }
  if (prevEncoded !== nextEncoded && !tracker.isMouseFallback() && tracker.getStatus().state === 'ready') {
    await tracker.switchCamera(nextCameraSel);
  }
});

btnClearBoard.addEventListener('click', () => {
  clearLeaderboard();
  renderLeaderboardInto(modalLeaderboardList, []);
  renderLeaderboardInto(resultsLeaderboardList, []);
  refreshStandbyBanner();
  btnClearBoard.textContent = '已清空 ✓';
  window.setTimeout(() => {
    btnClearBoard.textContent = '清空本地排行榜';
  }, 1200);
});

// Staff keyboard shortcuts
window.addEventListener('keydown', (e) => {
  const tag = (e.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    const phase = engine.getPhase();
    if (phase === 'standby') {
      void launchRoundWithCamera();
    } else if (phase === 'calibration') {
      engine.skipCalibrationToCountdown();
    } else if (phase === 'results') {
      btnPlayAgain.click();
    }
  }
});

// Responsive resize & mobile orientation / visualViewport change listeners
const handleViewportResize = () => {
  engine.resize();
};
window.addEventListener('resize', handleViewportResize);
window.addEventListener('orientationchange', () => {
  window.setTimeout(handleViewportResize, 120);
});
window.visualViewport?.addEventListener('resize', handleViewportResize);

// iOS Safari resilience (modeled on shadow-pong): resume camera if WebKit paused it outside a tap or in background
document.addEventListener('pointerdown', () => tracker.resumeVideoIfPaused(), true);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) tracker.resumeVideoIfPaused();
});

// Expose lightweight telemetry handle for live latency / FPS verification
(window as unknown as Record<string, unknown>).__popDebug = {
  getTelemetry: () => ({
    ...tracker.getTelemetry(),
    status: tracker.getStatus(),
    modelProgress: tracker.getModelProgress(),
    phase: engine.getPhase(),
    videoSize: `${videoEl.videoWidth}x${videoEl.videoHeight}`,
  }),
};

// Boot
updateMuteIcon();
refreshStandbyBanner();
showOnlyPhase('standby');
engine.startLoop();

// Immediately prefetch AI model weights into persistent Cache API at page boot
tracker.preloadModel();
