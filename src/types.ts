export type BalloonColorId = 'pink' | 'blue' | 'yellow' | 'green' | 'purple' | 'brown';

export interface BalloonColorSpec {
  id: BalloonColorId;
  enName: string;
  zhName: string;
  promptEn: string;
  promptZh: string;
  base: string;
  light: string;
  dark: string;
  shardTint: string;
  textColor: string;
  isBrownTrap: boolean;
}

export const BALLOON_COLORS: Record<BalloonColorId, BalloonColorSpec> = {
  pink: {
    id: 'pink',
    enName: 'PINK',
    zhName: '粉色',
    promptEn: 'POP THE PINK!',
    promptZh: '捏爆粉色气球！',
    base: '#FF6FA5',
    light: '#FFD6E8',
    dark: '#D63876',
    shardTint: 'rgba(255, 165, 206, 0.82)',
    textColor: '#E11D74',
    isBrownTrap: false,
  },
  blue: {
    id: 'blue',
    enName: 'BLUE',
    zhName: '蓝色',
    promptEn: 'POP THE BLUE!',
    promptZh: '捏爆蓝色气球！',
    base: '#38BDF8',
    light: '#D8F3FF',
    dark: '#0284C7',
    shardTint: 'rgba(147, 224, 255, 0.82)',
    textColor: '#0284C7',
    isBrownTrap: false,
  },
  yellow: {
    id: 'yellow',
    enName: 'YELLOW',
    zhName: '黄色',
    promptEn: 'POP THE YELLOW!',
    promptZh: '捏爆黄色气球！',
    base: '#FACC15',
    light: '#FEF9C3',
    dark: '#CA8A04',
    shardTint: 'rgba(254, 232, 132, 0.84)',
    textColor: '#CA8A04',
    isBrownTrap: false,
  },
  green: {
    id: 'green',
    enName: 'GREEN',
    zhName: '绿色',
    promptEn: 'POP THE GREEN!',
    promptZh: '捏爆绿色气球！',
    base: '#34D399',
    light: '#D1FAE5',
    dark: '#059669',
    shardTint: 'rgba(134, 239, 198, 0.82)',
    textColor: '#059669',
    isBrownTrap: false,
  },
  purple: {
    id: 'purple',
    enName: 'PURPLE',
    zhName: '紫色',
    promptEn: 'POP THE PURPLE!',
    promptZh: '捏爆紫色气球！',
    base: '#A78BFA',
    light: '#EDE9FE',
    dark: '#6D28D9',
    shardTint: 'rgba(205, 188, 255, 0.82)',
    textColor: '#7C3AED',
    isBrownTrap: false,
  },
  brown: {
    id: 'brown',
    enName: 'BROWN',
    zhName: '棕色',
    promptEn: 'AVOID BROWN!',
    promptZh: '小心棕色炸弹！',
    base: '#7A4924',
    light: '#B58152',
    dark: '#47260D',
    shardTint: 'rgba(122, 73, 36, 0.9)',
    textColor: '#7A4924',
    isBrownTrap: true,
  },
};

export const TARGETABLE_COLOR_IDS: BalloonColorId[] = ['pink', 'blue', 'yellow', 'green', 'purple'];

export type BalloonMood = 'happy' | 'cry' | 'mischief';
export type SpeedTier = 'slow' | 'medium' | 'fast';

export interface Balloon {
  id: number;
  color: BalloonColorId;
  mood: BalloonMood;
  faceVariant: number; // 0, 1, 2
  speedTier: SpeedTier;
  x: number;
  y: number;
  vx: number;
  vy: number;
  baseRadius: number;
  radius: number;
  hoverAmount: number; // 0..1 smooth proximity scale/glow
  wobblePhase: number;
  wobbleSpeed: number;
  wanderTimer: number;
  bornAt: number;
  stringPhase: number;
  isPractice?: boolean;
}

export interface GlassShard {
  x: number;
  y: number;
  vx: number;
  vy: number;
  rotation: number;
  vRot: number;
  size: number;
  vertices: Array<{ x: number; y: number }>;
  tint: string;
  highlight: string;
  life: number;
  maxLife: number;
  glintPhase: number;
}

export interface SparkleParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  color: string;
  shape: 'star' | 'heart' | 'circle' | 'tear';
  rotation: number;
  vRot: number;
  life: number;
  maxLife: number;
}

export interface PoopDroplet {
  x: number;
  y: number;
  vx: number;
  vy: number;
  radius: number;
  color: string;
  life: number;
  maxLife: number;
}

export interface PoopSplatStain {
  x: number;
  y: number;
  radius: number;
  seed: number;
  lobes: Array<{ angle: number; dist: number; r: number }>;
  dripOffset: number;
  dripSpeed: number;
  life: number;
  maxLife: number;
}

export interface PopReactionFace {
  x: number;
  y: number;
  vy: number;
  kind: 'maimeng' | 'weiqu' | 'poop'; // 卖萌 | 委屈 | 喷粪
  color: string;
  radius: number;
  life: number;
  maxLife: number;
}

export interface ScorePopup {
  x: number;
  y: number;
  vy: number;
  text: string;
  subText?: string;
  color: string;
  outline: string;
  scale: number;
  life: number;
  maxLife: number;
}

export interface ShockRing {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  color: string;
  lineWidth: number;
  life: number;
  maxLife: number;
}

export interface Landmark2D {
  x: number; // normalized 0..1 in stage coordinates (already mirrored if mirrorCamera)
  y: number; // normalized 0..1 in stage coordinates
}

export type PinchState = 'OPEN' | 'PINCH';

export interface TrackedHand {
  id: string;
  landmarks: Landmark2D[]; // 21 landmarks in canvas pixel coords
  pinchX: number; // canvas pixel coords
  pinchY: number; // canvas pixel coords
  thumbX: number;
  thumbY: number;
  indexX: number;
  indexY: number;
  pinchRatio: number; // normalized distance / palmScale
  state: PinchState;
  justPinched: boolean; // edge trigger OPEN -> PINCH (true for 1 frame only!)
  confidence: number;
  lastSeenAt: number;
  pinchPulse: number; // 0..1 animation pulse on pinch
  isSimulated?: boolean;
  source?: 'hand+pose' | 'hand' | 'pose' | 'rtmpose';
}

export type GamePhase = 'standby' | 'calibration' | 'countdown' | 'playing' | 'results';

export type CameraFacingMode = 'user' | 'environment';
export type HandModelMode = 'rtmpose' | 'mediapipe';

export interface ModelLoadProgress {
  state: 'idle' | 'downloading' | 'compiling' | 'ready' | 'error';
  pct: number; // 0..100
  loadedBytes: number;
  totalBytes: number;
  label: string;
  engineName: string;
  fromCache?: boolean;
}

export interface CameraDeviceInfo {
  deviceId: string;
  label: string;
  kindHint: 'front' | 'rear' | 'external' | 'unknown';
}

export interface CameraSelection {
  mode: 'facing' | 'device';
  facingMode: CameraFacingMode;
  deviceId: string;
}

export interface GameSettings {
  baseScore: number;
  minScore: number;
  rulesDurationSec: number;
  gameDurationSec: number;
  pinchCloseThreshold: number;
  pinchOpenThreshold: number;
  mirrorCamera: boolean;
  flipVertical: boolean;
  muted: boolean;
  speedBonus: boolean; // optional toggle; default false to strictly keep +10 stable per PRD Sec 9
  handModel: HandModelMode; // 'mediapipe' (low-latency GPU Hand+Pose fusion default) | 'rtmpose' (CPU WASM fallback)
  cameraSelection: CameraSelection;
}

export const DEFAULT_SETTINGS: GameSettings = {
  baseScore: 100,
  minScore: 0,
  rulesDurationSec: 15,
  gameDurationSec: 45,
  pinchCloseThreshold: 0.38,
  pinchOpenThreshold: 0.52,
  mirrorCamera: true,
  flipVertical: false,
  muted: false,
  speedBonus: false,
  handModel: 'mediapipe',
  cameraSelection: {
    mode: 'facing',
    facingMode: 'user',
    deviceId: '',
  },
};

export interface RoundStats {
  score: number;
  correctHits: number;
  brownHits: number;
  otherHits: number;
  totalPinches: number;
  targetColor: BalloonColorId;
}

export interface LeaderboardEntry {
  id: string;
  nickname: string;
  score: number;
  correctHits: number;
  brownHits: number;
  otherHits: number;
  targetColor: BalloonColorId;
  timestamp: number;
}

export interface CameraStatus {
  state: 'idle' | 'loading' | 'ready' | 'error' | 'mouse-fallback';
  message: string;
  delegate?: 'GPU' | 'CPU';
  fps?: number;
  inferMs?: number;
  trackSrc?: string;
  activeDeviceId?: string;
  activeLabel?: string;
  isRearCamera?: boolean;
  resolution?: string;
}
