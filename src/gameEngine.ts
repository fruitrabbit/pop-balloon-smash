import { SoundEngine } from './audio';
import { getVideoCoverRect, HandTracker } from './handTracker';
import { GameRenderer } from './renderer';
import {
  BALLOON_COLORS,
  TARGETABLE_COLOR_IDS,
  type Balloon,
  type BalloonColorId,
  type BalloonMood,
  type GamePhase,
  type GameSettings,
  type GlassShard,
  type PoopDroplet,
  type PoopSplatStain,
  type PopReactionFace,
  type RoundStats,
  type ScorePopup,
  type ShockRing,
  type SparkleParticle,
  type SpeedTier,
  type TrackedHand,
} from './types';

export interface EngineCallbacks {
  onPhaseChange: (phase: GamePhase) => void;
  onStatsChange: (stats: RoundStats) => void;
  onTimerTick: (phase: GamePhase, remainingSec: number, label?: string) => void;
  onCalibrationHandDetected: (detected: boolean, pinchTested: boolean, activeHands: number, stateText: string) => void;
  onRoundComplete: (stats: RoundStats) => void;
}

const MAX_SHARDS = 180;
const MAX_SPARKLES = 160;
const MAX_POOP_DROPLETS = 120;
const MAX_POOP_STAINS = 6;

export class GameEngine {
  private canvas: HTMLCanvasElement;
  private renderer: GameRenderer;
  private tracker: HandTracker;
  private sound: SoundEngine;
  private callbacks: EngineCallbacks;
  private settings: GameSettings;

  private width = 1280;
  private height = 720;
  private dpr = 1;
  private rafId: number | null = null;
  private lastFrameMs = performance.now();

  private phase: GamePhase = 'standby';
  private phaseStartMs = performance.now();
  private lastCountdownStep = -1;
  private lastUrgentSec = -1;

  // Calibration sub-state
  private calibrationRulesStarted = false;
  private calibrationRulesStartMs = 0;
  private handHoldMs = 0;
  private practicePinchDone = false;

  // Gameplay state
  private nextBalloonId = 1;
  private spawnAccumMs = 0;
  private shakeAmount = 0;
  private stats: RoundStats = {
    score: 100,
    correctHits: 0,
    brownHits: 0,
    otherHits: 0,
    totalPinches: 0,
    targetColor: 'pink',
  };

  // Entities (all bounded for 2+ hour continuous stability)
  private balloons: Balloon[] = [];
  private shards: GlassShard[] = [];
  private sparkles: SparkleParticle[] = [];
  private poopDroplets: PoopDroplet[] = [];
  private poopStains: PoopSplatStain[] = [];
  private reactions: PopReactionFace[] = [];
  private popups: ScorePopup[] = [];
  private rings: ShockRing[] = [];
  private hands: TrackedHand[] = [];

  constructor(
    canvas: HTMLCanvasElement,
    tracker: HandTracker,
    sound: SoundEngine,
    settings: GameSettings,
    callbacks: EngineCallbacks
  ) {
    this.canvas = canvas;
    this.renderer = new GameRenderer(canvas);
    this.tracker = tracker;
    this.sound = sound;
    this.settings = { ...settings };
    this.callbacks = callbacks;

    this.resize();
    this.spawnStandbyBalloons();
  }

  public getPhase(): GamePhase {
    return this.phase;
  }

  public getStats(): RoundStats {
    return { ...this.stats };
  }

  public updateSettings(next: GameSettings): void {
    this.settings = { ...next };
    this.sound.setMuted(this.settings.muted);
  }

  public resize(): void {
    const rect = this.canvas.getBoundingClientRect();
    this.width = Math.max(320, Math.round(rect.width || window.innerWidth));
    this.height = Math.max(240, Math.round(rect.height || window.innerHeight));
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);

    const ctx = this.canvas.getContext('2d');
    if (ctx) {
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    }
  }

  public startLoop(): void {
    if (this.rafId !== null) return;
    this.lastFrameMs = performance.now();
    const tick = (nowMs: number) => {
      try {
        this.step(nowMs);
      } catch (err) {
        console.error('[POP! GameEngine] Frame error recovered:', err);
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public stopLoop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  public goToStandby(): void {
    this.phase = 'standby';
    this.phaseStartMs = performance.now();
    this.clearEffects();
    this.spawnStandbyBalloons();
    this.callbacks.onPhaseChange('standby');
  }

  public startCalibration(): void {
    this.sound.unlock();
    this.tracker.resetPinchStates();

    // Pick a vibrant random target color for the upcoming round (never brown!)
    const targetColor = this.pickRandomTargetColor(this.stats.targetColor);
    this.stats = {
      score: this.settings.baseScore,
      correctHits: 0,
      brownHits: 0,
      otherHits: 0,
      totalPinches: 0,
      targetColor,
    };

    this.phase = 'calibration';
    this.phaseStartMs = performance.now();
    this.calibrationRulesStarted = false;
    this.calibrationRulesStartMs = 0;
    this.handHoldMs = 0;
    this.practicePinchDone = false;

    this.clearEffects();
    this.balloons = [];
    this.spawnPracticeBalloon();

    this.callbacks.onStatsChange(this.getStats());
    this.callbacks.onPhaseChange('calibration');
    this.callbacks.onTimerTick('calibration', this.settings.rulesDurationSec);
  }

  public beginRulesCountdownNow(): void {
    if (this.phase !== 'calibration' || this.calibrationRulesStarted) return;
    this.calibrationRulesStarted = true;
    this.calibrationRulesStartMs = performance.now();
    this.callbacks.onTimerTick('calibration', this.settings.rulesDurationSec);
  }

  public skipCalibrationToCountdown(): void {
    if (this.phase !== 'calibration') return;
    this.startCountdown();
  }

  public startCountdown(): void {
    this.sound.unlock();
    this.tracker.resetPinchStates();
    this.phase = 'countdown';
    this.phaseStartMs = performance.now();
    this.lastCountdownStep = -1;
    this.balloons = [];
    this.clearEffects();
    this.callbacks.onPhaseChange('countdown');
  }

  private startPlaying(): void {
    this.phase = 'playing';
    this.phaseStartMs = performance.now();
    this.lastUrgentSec = -1;
    this.spawnAccumMs = 0;
    this.balloons = [];
    this.clearEffects();
    this.tracker.resetPinchStates();

    this.stats = {
      ...this.stats,
      score: this.settings.baseScore,
      correctHits: 0,
      brownHits: 0,
      otherHits: 0,
      totalPinches: 0,
    };

    // Seed initial lively batch of balloons scaled to device viewport
    const initialCount = this.isCompactViewport() ? 6 : 9;
    for (let i = 0; i < initialCount; i++) {
      this.spawnGameplayBalloon(true);
    }

    this.callbacks.onStatsChange(this.getStats());
    this.callbacks.onPhaseChange('playing');
    this.callbacks.onTimerTick('playing', this.settings.gameDurationSec);
  }

  private finishRound(): void {
    this.phase = 'results';
    this.phaseStartMs = performance.now();
    this.sound.playRoundEnd();
    this.spawnCelebrationConfetti();
    this.callbacks.onPhaseChange('results');
    this.callbacks.onRoundComplete(this.getStats());
  }

  private pickRandomTargetColor(avoid?: BalloonColorId): BalloonColorId {
    const pool = TARGETABLE_COLOR_IDS.filter((c) => c !== avoid);
    return pool[Math.floor(Math.random() * pool.length)] ?? 'pink';
  }

  private clearEffects(): void {
    this.shards = [];
    this.sparkles = [];
    this.poopDroplets = [];
    this.poopStains = [];
    this.reactions = [];
    this.popups = [];
    this.rings = [];
    this.shakeAmount = 0;
  }

  private spawnStandbyBalloons(): void {
    this.balloons = [];
    const colors: BalloonColorId[] = ['pink', 'blue', 'yellow', 'green', 'purple', 'pink', 'blue', 'brown'];
    for (let i = 0; i < colors.length; i++) {
      const color = colors[i];
      const radius = 38 + Math.random() * 14;
      const mood: BalloonMood = color === 'brown' ? 'mischief' : i % 3 === 0 ? 'cry' : 'happy';
      this.balloons.push({
        id: this.nextBalloonId++,
        color,
        mood,
        faceVariant: i % 3,
        speedTier: 'slow',
        x: 90 + Math.random() * Math.max(200, this.width - 180),
        y: 120 + Math.random() * Math.max(200, this.height - 240),
        vx: (Math.random() - 0.5) * 44,
        vy: (Math.random() - 0.5) * 34,
        baseRadius: radius,
        radius,
        hoverAmount: 0,
        wobblePhase: Math.random() * Math.PI * 2,
        wobbleSpeed: 0.8 + Math.random() * 0.5,
        wanderTimer: 1 + Math.random() * 2,
        bornAt: performance.now(),
        stringPhase: Math.random() * Math.PI * 2,
      });
    }
  }

  private isCompactViewport(): boolean {
    return Math.min(this.width, this.height) < 620;
  }

  private getPlayfieldTopSafe(): number {
    if (this.phase !== 'playing') return 70;
    if (this.width <= 640) return Math.max(146, this.height * 0.19);
    return Math.max(118, this.height * 0.16);
  }

  private spawnPracticeBalloon(): void {
    const minDim = Math.min(this.width, this.height);
    const radius = this.isCompactViewport()
      ? Math.max(32, Math.min(44, minDim * 0.095))
      : Math.max(42, Math.min(54, minDim * 0.068));
    const isPortrait = this.height > this.width;
    const bx = isPortrait ? this.width * (0.3 + Math.random() * 0.4) : this.width * (Math.random() < 0.5 ? 0.22 : 0.78);
    const by = isPortrait ? this.height * 0.34 : this.height * (0.46 + (Math.random() - 0.5) * 0.14);
    this.balloons.push({
      id: this.nextBalloonId++,
      color: this.stats.targetColor,
      mood: Math.random() < 0.65 ? 'happy' : 'cry',
      faceVariant: Math.floor(Math.random() * 3),
      speedTier: 'slow',
      x: bx,
      y: by,
      vx: (Math.random() - 0.5) * 28,
      vy: (Math.random() - 0.5) * 24,
      baseRadius: radius,
      radius,
      hoverAmount: 0,
      wobblePhase: Math.random() * Math.PI * 2,
      wobbleSpeed: 1.0,
      wanderTimer: 2,
      bornAt: performance.now(),
      stringPhase: Math.random() * Math.PI * 2,
      isPractice: true,
    });
  }

  private spawnGameplayBalloon(initialPlacement = false): void {
    // Target color ~38%, Brown trap ~19%, Other distractor colors ~43%
    const roll = Math.random();
    let color: BalloonColorId;
    if (roll < 0.38) {
      color = this.stats.targetColor;
    } else if (roll < 0.57) {
      color = 'brown';
    } else {
      const distractors = TARGETABLE_COLOR_IDS.filter((c) => c !== this.stats.targetColor);
      color = distractors[Math.floor(Math.random() * distractors.length)];
    }

    // Random speed tiers scaled gently to viewport size (mobile portrait vs PC widescreen)
    const minDim = Math.min(this.width, this.height);
    const speedScale = Math.max(0.64, Math.min(1.12, minDim / 720));
    const speedRoll = Math.random();
    let speedTier: SpeedTier;
    let speedMag: number;
    let radiusFactor: number;
    if (speedRoll < 0.34) {
      speedTier = 'slow';
      speedMag = (58 + Math.random() * 32) * speedScale;
      radiusFactor = 1.06;
    } else if (speedRoll < 0.74) {
      speedTier = 'medium';
      speedMag = (108 + Math.random() * 48) * speedScale;
      radiusFactor = 0.98;
    } else {
      speedTier = 'fast';
      speedMag = (175 + Math.random() * 68) * speedScale;
      radiusFactor = 0.9;
    }

    const baseScale = this.isCompactViewport()
      ? Math.max(30, Math.min(44, minDim * 0.092))
      : Math.max(36, Math.min(54, minDim * 0.064));
    const radius = baseScale * radiusFactor;

    const bounds = this.getPlayfieldBounds();
    const minX = bounds.left + radius;
    const maxX = Math.max(minX + 60, bounds.right - radius);
    const minY = bounds.top + radius;
    const maxY = Math.max(minY + 60, bounds.bottom - radius);

    let x: number;
    let y: number;
    let angle: number;

    if (initialPlacement) {
      x = minX + Math.random() * (maxX - minX);
      y = minY + Math.random() * (maxY - minY);
      angle = Math.random() * Math.PI * 2;
    } else {
      // Spawn smoothly from bottom or left/right edges into the reachable camera playfield
      const edge = Math.random();
      if (edge < 0.5) {
        x = minX + Math.random() * (maxX - minX);
        y = bounds.bottom + radius * 0.75;
        angle = -Math.PI / 2 + (Math.random() - 0.5) * 0.85;
      } else if (edge < 0.75) {
        x = bounds.left - radius * 0.6;
        y = minY + Math.random() * (maxY - minY);
        angle = (Math.random() - 0.5) * 0.85;
      } else {
        x = bounds.right + radius * 0.6;
        y = minY + Math.random() * (maxY - minY);
        angle = Math.PI + (Math.random() - 0.5) * 0.85;
      }
    }

    const mood: BalloonMood = color === 'brown' ? 'mischief' : Math.random() < 0.55 ? 'happy' : 'cry';

    this.balloons.push({
      id: this.nextBalloonId++,
      color,
      mood,
      faceVariant: Math.floor(Math.random() * (color === 'brown' ? 2 : 3)),
      speedTier,
      x,
      y,
      vx: Math.cos(angle) * speedMag,
      vy: Math.sin(angle) * speedMag,
      baseRadius: radius,
      radius,
      hoverAmount: 0,
      wobblePhase: Math.random() * Math.PI * 2,
      wobbleSpeed: speedTier === 'fast' ? 1.5 : speedTier === 'medium' ? 1.15 : 0.85,
      wanderTimer: 0.9 + Math.random() * 1.6,
      bornAt: performance.now(),
      stringPhase: Math.random() * Math.PI * 2,
    });
  }

  private step(nowMs: number): void {
    const dt = Math.min(0.05, Math.max(0.001, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;

    // 1. Update 2D hand tracker whenever camera/fallback is active
    this.hands = this.tracker.update(nowMs, this.width, this.height, {
      mirrorCamera: this.settings.mirrorCamera,
      flipVertical: this.settings.flipVertical,
      closeThreshold: this.settings.pinchCloseThreshold,
      openThreshold: this.settings.pinchOpenThreshold,
    });

    // 2. Phase-specific logic
    if (this.phase === 'calibration') {
      this.stepCalibration(nowMs, dt);
    } else if (this.phase === 'countdown') {
      this.stepCountdown(nowMs);
    } else if (this.phase === 'playing') {
      this.stepPlaying(nowMs, dt);
    }

    // 3. Update balloons & hover/pinch interactions
    this.updateBalloons(dt, nowMs);
    if (this.phase === 'playing' || this.phase === 'calibration') {
      this.handleHandInteractions();
    }

    // 4. Update particles, stains, reaction faces, popups
    this.updateEffects(dt);

    // 5. Render frame — display live camera IMMEDIATELY once stream has video dimensions
    // (never hide the iPhone/desktop camera while the AI model is still downloading!)
    const video = this.tracker.getVideo();
    const hasVideo =
      !this.tracker.isMouseFallback() &&
      this.phase !== 'standby' &&
      this.tracker.hasLiveStream();

    this.renderer.render({
      width: this.width,
      height: this.height,
      nowMs,
      phase: this.phase,
      video,
      hasVideo,
      mirrorCamera: this.settings.mirrorCamera,
      flipVertical: this.settings.flipVertical,
      shakeAmount: this.shakeAmount,
      balloons: this.balloons,
      shards: this.shards,
      sparkles: this.sparkles,
      poopDroplets: this.poopDroplets,
      poopStains: this.poopStains,
      reactions: this.reactions,
      popups: this.popups,
      rings: this.rings,
      hands: this.hands,
      pinchCloseThreshold: this.settings.pinchCloseThreshold,
      pinchOpenThreshold: this.settings.pinchOpenThreshold,
    });
  }

  private stepCalibration(nowMs: number, dt: number): void {
    const hasHand = this.hands.length > 0;
    if (hasHand) {
      this.handHoldMs += dt * 1000;
    } else {
      this.handHoldMs = Math.max(0, this.handHoldMs - dt * 600);
    }

    // Auto-start 15-second rules briefing once hand is stably detected (~0.65s) or in mouse mode
    if (!this.calibrationRulesStarted && (this.handHoldMs >= 650 || this.tracker.isMouseFallback())) {
      this.calibrationRulesStarted = true;
      this.calibrationRulesStartMs = nowMs;
    }

    const firstHand = this.hands[0];
    const stateText = firstHand
      ? firstHand.state === 'PINCH'
        ? 'PINCH (捏合)'
        : 'OPEN (张开)'
      : '请将手放入画面';

    this.callbacks.onCalibrationHandDetected(
      this.calibrationRulesStarted || hasHand,
      this.practicePinchDone,
      this.hands.length,
      stateText
    );

    if (this.calibrationRulesStarted) {
      const elapsedSec = (nowMs - this.calibrationRulesStartMs) / 1000;
      const remaining = Math.max(0, this.settings.rulesDurationSec - elapsedSec);
      this.callbacks.onTimerTick('calibration', remaining);

      if (remaining <= 0) {
        this.startCountdown();
      }
    }

    // Keep one practice balloon alive during calibration so player can feel OPEN -> PINCH pop!
    if (this.balloons.length === 0) {
      this.spawnPracticeBalloon();
    }
  }

  private stepCountdown(nowMs: number): void {
    const elapsed = (nowMs - this.phaseStartMs) / 1000;
    let stepIndex: number;
    let label: string;
    if (elapsed < 0.95) {
      stepIndex = 3;
      label = '3';
    } else if (elapsed < 1.9) {
      stepIndex = 2;
      label = '2';
    } else if (elapsed < 2.85) {
      stepIndex = 1;
      label = '1';
    } else if (elapsed < 3.55) {
      stepIndex = 0;
      label = 'GO!';
    } else {
      this.startPlaying();
      return;
    }

    if (stepIndex !== this.lastCountdownStep) {
      this.lastCountdownStep = stepIndex;
      this.sound.playCountdownBeep(stepIndex === 0);
      this.callbacks.onTimerTick('countdown', stepIndex, label);
    }
  }

  private stepPlaying(nowMs: number, dt: number): void {
    const elapsedSec = (nowMs - this.phaseStartMs) / 1000;
    const remaining = Math.max(0, this.settings.gameDurationSec - elapsedSec);
    this.callbacks.onTimerTick('playing', remaining);

    // Gentle urgency tick in final 10 seconds
    const ceilSec = Math.ceil(remaining);
    if (ceilSec <= 10 && ceilSec >= 1 && ceilSec !== this.lastUrgentSec) {
      this.lastUrgentSec = ceilSec;
      this.sound.playUrgentTick();
    }

    if (remaining <= 0) {
      this.finishRound();
      return;
    }

    // Continuous balloon spawning: adaptive density for mobile vs PC
    this.spawnAccumMs += dt * 1000;
    const compact = this.isCompactViewport();
    const desiredCount = compact ? 8 : 11;
    const lowThreshold = compact ? 5 : 7;
    const intervalMs = this.balloons.length < lowThreshold ? 320 : 640;
    if (this.spawnAccumMs >= intervalMs && this.balloons.length < desiredCount) {
      this.spawnAccumMs = 0;
      this.spawnGameplayBalloon(false);
    }

    // Ensure at least 2 target-color balloons exist on screen so players never wait around
    const targetCount = this.balloons.filter((b) => b.color === this.stats.targetColor).length;
    if (targetCount < 2 && this.balloons.length < desiredCount + 1) {
      this.spawnSpecificColorBalloon(this.stats.targetColor);
    }
  }

  private spawnSpecificColorBalloon(color: BalloonColorId): void {
    this.spawnGameplayBalloon(false);
    const last = this.balloons[this.balloons.length - 1];
    if (last) {
      last.color = color;
      last.mood = Math.random() < 0.55 ? 'happy' : 'cry';
    }
  }

  /**
   * Keeps gameplay balloons strictly inside the reachable live camera window (so 100% of
   * balloons can be popped by the player's hand even when the uncropped 4:3 camera has side margins).
   */
  private getPlayfieldBounds(): { left: number; right: number; top: number; bottom: number } {
    const compact = this.isCompactViewport();
    const hudTop = this.getPlayfieldTopSafe();
    const hudBot = this.height - (compact ? 64 : 46);
    const sidePad = compact ? 16 : 32;

    const video = this.tracker.getVideo();
    const hasLiveVideo =
      !this.tracker.isMouseFallback() &&
      this.phase !== 'standby' &&
      this.tracker.hasLiveStream() &&
      video &&
      video.videoWidth > 0 &&
      video.videoHeight > 0;

    if (hasLiveVideo) {
      const rect = getVideoCoverRect(video.videoWidth, video.videoHeight, this.width, this.height);
      return {
        left: Math.max(sidePad, rect.drawX + 14),
        right: Math.min(this.width - sidePad, rect.drawX + rect.drawW - 14),
        top: Math.max(hudTop, rect.drawY + 14),
        bottom: Math.min(hudBot, rect.drawY + rect.drawH - 14),
      };
    }

    return {
      left: sidePad,
      right: this.width - sidePad,
      top: hudTop,
      bottom: hudBot,
    };
  }

  private updateBalloons(dt: number, nowMs: number): void {
    const bounds = this.getPlayfieldBounds();
    const topSafe = bounds.top;
    const botSafe = bounds.bottom;
    const leftSafe = bounds.left;
    const rightSafe = bounds.right;

    for (const b of this.balloons) {
      // Gentle random wandering steering (PRD Sec 5.3)
      b.wanderTimer -= dt;
      if (b.wanderTimer <= 0) {
        b.wanderTimer = 0.8 + Math.random() * 1.5;
        const speed = Math.max(32, Math.hypot(b.vx, b.vy));
        const curAngle = Math.atan2(b.vy, b.vx);
        const turn = (Math.random() - 0.5) * 1.15;
        b.vx = Math.cos(curAngle + turn) * speed;
        b.vy = Math.sin(curAngle + turn) * speed;
      }

      b.x += b.vx * dt;
      b.y += b.vy * dt;

      // Soft buoyant bobbing
      b.y += Math.sin(nowMs * 0.003 + b.wobblePhase) * 14 * dt;

      // Soft playfield containment bounce once entered
      const age = nowMs - b.bornAt;
      if (age > 750 || b.isPractice || this.phase === 'standby') {
        if (b.x < leftSafe + b.radius) {
          b.x = leftSafe + b.radius;
          b.vx = Math.abs(b.vx);
        } else if (b.x > rightSafe - b.radius) {
          b.x = rightSafe - b.radius;
          b.vx = -Math.abs(b.vx);
        }

        if (b.y < topSafe + b.radius) {
          b.y = topSafe + b.radius;
          b.vy = Math.abs(b.vy);
        } else if (b.y > botSafe - b.radius) {
          b.y = botSafe - b.radius;
          b.vy = -Math.abs(b.vy);
        }
      }

      // Compute proximity hover amount against tracked hands (PRD T-0.2s)
      let hovered = false;
      for (const h of this.hands) {
        const d = Math.hypot(h.pinchX - b.x, h.pinchY - b.y);
        if (d <= b.radius * 1.32) {
          hovered = true;
          break;
        }
      }
      const targetHover = hovered ? 1 : 0;
      b.hoverAmount += (targetHover - b.hoverAmount) * Math.min(1, dt * 14);
    }

    // Gentle balloon-to-balloon separation so balloons don't stack on top of each other
    for (let i = 0; i < this.balloons.length; i++) {
      for (let j = i + 1; j < this.balloons.length; j++) {
        const a = this.balloons[i];
        const b = this.balloons[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dist = Math.hypot(dx, dy);
        const minDist = (a.radius + b.radius) * 0.98;
        if (dist > 0.1 && dist < minDist) {
          const push = (minDist - dist) * 0.5 * dt * 5;
          const nx = dx / dist;
          const ny = dy / dist;
          a.x -= nx * push;
          a.y -= ny * push;
          b.x += nx * push;
          b.y += ny * push;
        }
      }
    }
  }

  private handleHandInteractions(): void {
    for (const hand of this.hands) {
      if (!hand.justPinched) continue;

      if (this.phase === 'playing') {
        this.stats.totalPinches++;
      }

      // Find closest colliding balloon (generous 1.24x hit zone for joyful arcade feel!)
      let hitIdx = -1;
      let bestDist = Infinity;
      for (let i = this.balloons.length - 1; i >= 0; i--) {
        const b = this.balloons[i];
        const d = Math.hypot(hand.pinchX - b.x, hand.pinchY - b.y);
        const hitRadius = b.radius * 1.24;
        if (d <= hitRadius && d < bestDist) {
          bestDist = d;
          hitIdx = i;
        }
      }

      if (hitIdx >= 0) {
        const balloon = this.balloons.splice(hitIdx, 1)[0];
        this.popBalloon(balloon);
      } else {
        // Subtle tactile ring + soft click on empty pinch
        this.sound.playPinchClick();
        this.rings.push({
          x: hand.pinchX,
          y: hand.pinchY,
          radius: 10,
          maxRadius: 34,
          color: 'rgba(255, 255, 255, 0.85)',
          lineWidth: 3,
          life: 0.2,
          maxLife: 0.2,
        });
      }
    }
  }

  private popBalloon(b: Balloon): void {
    const spec = BALLOON_COLORS[b.color];

    // Practice balloon during calibration
    if (b.isPractice) {
      this.practicePinchDone = true;
      this.sound.playGlassTargetPop();
      this.spawnGlassShatter(b, true);
      this.spawnReactionFace(b);
      this.popups.push({
        x: b.x,
        y: b.y - 10,
        vy: -75,
        text: 'NICE POP!',
        subText: 'PINCH DETECTED! ✨',
        color: spec.textColor,
        outline: '#FFFFFF',
        scale: 0.9,
        life: 0.95,
        maxLife: 0.95,
      });
      return;
    }

    // Active Gameplay Scoring Rules (PRD Sec 1, 5.1, 5.2, 5.3, 9)
    if (b.color === 'brown') {
      // Brown trap -> -10 + funny poop splatter!
      this.stats.brownHits++;
      this.stats.score = Math.max(this.settings.minScore, this.stats.score - 10);
      this.sound.playPoopSplat();
      this.spawnPoopSplatter(b);
      this.spawnReactionFace(b);
      this.shakeAmount = 1.0;

      this.popups.push({
        x: b.x,
        y: b.y - 12,
        vy: -65,
        text: '-10',
        subText: 'BROWN BOMB! 💩',
        color: '#EF4444',
        outline: '#FFFFFF',
        scale: 1.15,
        life: 0.95,
        maxLife: 0.95,
      });
    } else if (b.color === this.stats.targetColor) {
      // Target color -> +10 (or optional speed bonus if user enabled in settings) + sparkling crystal shatter!
      const delta = this.settings.speedBonus
        ? b.speedTier === 'fast'
          ? 20
          : b.speedTier === 'medium'
            ? 15
            : 10
        : 10;

      this.stats.correctHits++;
      this.stats.score += delta;
      this.sound.playGlassTargetPop();
      this.spawnGlassShatter(b, true);
      this.spawnReactionFace(b);

      this.popups.push({
        x: b.x,
        y: b.y - 14,
        vy: -88,
        text: `+${delta}`,
        subText: this.settings.speedBonus && b.speedTier === 'fast' ? 'SPEED BONUS! ⚡' : undefined,
        color: spec.textColor,
        outline: '#FFFFFF',
        scale: 1.18,
        life: 0.92,
        maxLife: 0.92,
      });
    } else {
      // Non-target non-brown color -> 0 points, still shatters into crisp glass shards + cute reaction!
      this.stats.otherHits++;
      this.sound.playGlassNeutralPop();
      this.spawnGlassShatter(b, false);
      this.spawnReactionFace(b);

      this.popups.push({
        x: b.x,
        y: b.y - 10,
        vy: -68,
        text: '+0',
        subText: 'WRONG COLOR',
        color: '#64748B',
        outline: '#FFFFFF',
        scale: 0.86,
        life: 0.72,
        maxLife: 0.72,
      });
    }

    this.callbacks.onStatsChange(this.getStats());
  }

  private spawnGlassShatter(b: Balloon, isTarget: boolean): void {
    const spec = BALLOON_COLORS[b.color];

    // Expanding crystal shockwave ring
    this.rings.push({
      x: b.x,
      y: b.y,
      radius: b.radius * 0.45,
      maxRadius: b.radius * (isTarget ? 2.6 : 1.9),
      color: isTarget ? spec.base : '#FFFFFF',
      lineWidth: isTarget ? 7 : 4.5,
      life: 0.34,
      maxLife: 0.34,
    });

    // Faceted translucent glass shards (玻璃碴)
    const shardCount = isTarget ? 26 : 19;
    for (let i = 0; i < shardCount; i++) {
      const angle = (Math.PI * 2 * i) / shardCount + (Math.random() - 0.5) * 0.45;
      const speed = 170 + Math.random() * (isTarget ? 340 : 250);
      const size = 8 + Math.random() * 14;

      // Random sharp 3- or 4-vertex glass shard polygon
      const sides = Math.random() < 0.65 ? 3 : 4;
      const vertices: Array<{ x: number; y: number }> = [];
      for (let v = 0; v < sides; v++) {
        const va = (Math.PI * 2 * v) / sides + (Math.random() - 0.5) * 0.55;
        const vr = size * (0.45 + Math.random() * 0.75);
        vertices.push({ x: Math.cos(va) * vr, y: Math.sin(va) * vr });
      }

      this.shards.push({
        x: b.x + Math.cos(angle) * (b.radius * 0.35),
        y: b.y + Math.sin(angle) * (b.radius * 0.35),
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 65,
        rotation: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 14,
        size,
        vertices,
        tint: i % 3 === 0 ? 'rgba(255, 255, 255, 0.78)' : spec.shardTint,
        highlight: spec.light,
        life: 0.55 + Math.random() * 0.35,
        maxLife: 0.9,
        glintPhase: Math.random() * Math.PI * 2,
      });
    }
    if (this.shards.length > MAX_SHARDS) {
      this.shards.splice(0, this.shards.length - MAX_SHARDS);
    }

    // Extra cute star/heart/tear sparkles matching balloon mood & target hit!
    const sparkleCount = isTarget ? 16 : 9;
    for (let i = 0; i < sparkleCount; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = 90 + Math.random() * 220;
      const shape =
        b.mood === 'happy'
          ? i % 2 === 0
            ? 'heart'
            : 'star'
          : i % 2 === 0
            ? 'tear'
            : 'star';

      this.sparkles.push({
        x: b.x,
        y: b.y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 50,
        size: 8 + Math.random() * 9,
        color:
          shape === 'tear'
            ? '#7DD3FC'
            : shape === 'heart'
              ? '#FF6FA5'
              : i % 2 === 0
                ? '#FFFFFF'
                : spec.base,
        shape,
        rotation: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 6,
        life: 0.5 + Math.random() * 0.35,
        maxLife: 0.85,
      });
    }
    if (this.sparkles.length > MAX_SPARKLES) {
      this.sparkles.splice(0, this.sparkles.length - MAX_SPARKLES);
    }
  }

  private spawnPoopSplatter(b: Balloon): void {
    const brownTones = ['#5C3110', '#7A4924', '#8F582C', '#4B260A', '#6D411E'];

    // Expanding comic brown splat ring
    this.rings.push({
      x: b.x,
      y: b.y,
      radius: b.radius * 0.4,
      maxRadius: b.radius * 2.4,
      color: '#7A4924',
      lineWidth: 9,
      life: 0.32,
      maxLife: 0.32,
    });

    // Flying viscous brown droplets
    for (let i = 0; i < 28; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = 110 + Math.random() * 340;
      this.poopDroplets.push({
        x: b.x,
        y: b.y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 70,
        radius: 5 + Math.random() * 11,
        color: brownTones[i % brownTones.length],
        life: 0.65 + Math.random() * 0.4,
        maxLife: 1.05,
      });
    }
    if (this.poopDroplets.length > MAX_POOP_DROPLETS) {
      this.poopDroplets.splice(0, this.poopDroplets.length - MAX_POOP_DROPLETS);
    }

    // Sticky comic splat blotch stuck to the screen glass that slowly drips down!
    const lobes: Array<{ angle: number; dist: number; r: number }> = [];
    const lobeCount = 8;
    const baseR = b.radius * 0.68;
    for (let i = 0; i < lobeCount; i++) {
      const angle = (Math.PI * 2 * i) / lobeCount + (Math.random() - 0.5) * 0.4;
      lobes.push({
        angle,
        dist: baseR * (0.7 + Math.random() * 0.75),
        r: baseR * (0.26 + Math.random() * 0.32),
      });
    }

    this.poopStains.push({
      x: b.x,
      y: b.y,
      radius: baseR,
      seed: Math.random() * 10,
      lobes,
      dripOffset: 0,
      dripSpeed: 28 + Math.random() * 22,
      life: 1.55,
      maxLife: 1.55,
    });
    if (this.poopStains.length > MAX_POOP_STAINS) {
      this.poopStains.shift();
    }
  }

  private spawnReactionFace(b: Balloon): void {
    const spec = BALLOON_COLORS[b.color];
    const kind =
      b.color === 'brown' ? 'poop' : b.mood === 'happy' ? 'maimeng' : 'weiqu';

    this.reactions.push({
      x: b.x,
      y: b.y,
      vy: -28,
      kind,
      color: spec.base,
      radius: b.radius,
      life: 0.56,
      maxLife: 0.56,
    });
  }

  private spawnCelebrationConfetti(): void {
    const colors = ['#FF6FA5', '#38BDF8', '#FACC15', '#34D399', '#A78BFA'];
    for (let i = 0; i < 42; i++) {
      this.sparkles.push({
        x: this.width * (0.2 + Math.random() * 0.6),
        y: this.height * 0.35 + (Math.random() - 0.5) * 80,
        vx: (Math.random() - 0.5) * 420,
        vy: -160 - Math.random() * 240,
        size: 10 + Math.random() * 10,
        color: colors[i % colors.length],
        shape: i % 3 === 0 ? 'heart' : 'star',
        rotation: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 8,
        life: 1.2 + Math.random() * 0.9,
        maxLife: 2.1,
      });
    }
  }

  private updateEffects(dt: number): void {
    this.shakeAmount = Math.max(0, this.shakeAmount - dt * 3.8);

    // Glass shards
    for (let i = this.shards.length - 1; i >= 0; i--) {
      const s = this.shards[i];
      s.life -= dt;
      if (s.life <= 0) {
        this.shards.splice(i, 1);
        continue;
      }
      s.vx *= 0.98;
      s.vy = s.vy * 0.98 + 640 * dt;
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      s.rotation += s.vRot * dt;
    }

    // Sparkles
    for (let i = this.sparkles.length - 1; i >= 0; i--) {
      const sp = this.sparkles[i];
      sp.life -= dt;
      if (sp.life <= 0) {
        this.sparkles.splice(i, 1);
        continue;
      }
      sp.vx *= 0.97;
      sp.vy = sp.vy * 0.97 + 260 * dt;
      sp.x += sp.vx * dt;
      sp.y += sp.vy * dt;
      sp.rotation += sp.vRot * dt;
    }

    // Poop droplets
    for (let i = this.poopDroplets.length - 1; i >= 0; i--) {
      const d = this.poopDroplets[i];
      d.life -= dt;
      if (d.life <= 0) {
        this.poopDroplets.splice(i, 1);
        continue;
      }
      d.vx *= 0.96;
      d.vy = d.vy * 0.96 + 760 * dt;
      d.x += d.vx * dt;
      d.y += d.vy * dt;
    }

    // Sticky poop splat stains
    for (let i = this.poopStains.length - 1; i >= 0; i--) {
      const st = this.poopStains[i];
      st.life -= dt;
      if (st.life <= 0) {
        this.poopStains.splice(i, 1);
        continue;
      }
      st.dripOffset += st.dripSpeed * dt;
    }

    // Pop reaction faces
    for (let i = this.reactions.length - 1; i >= 0; i--) {
      const r = this.reactions[i];
      r.life -= dt;
      if (r.life <= 0) {
        this.reactions.splice(i, 1);
        continue;
      }
      r.y += r.vy * dt;
    }

    // Floating score popups
    for (let i = this.popups.length - 1; i >= 0; i--) {
      const p = this.popups[i];
      p.life -= dt;
      if (p.life <= 0) {
        this.popups.splice(i, 1);
        continue;
      }
      p.y += p.vy * dt;
      p.vy *= 0.94;
    }

    // Shock rings
    for (let i = this.rings.length - 1; i >= 0; i--) {
      const ring = this.rings[i];
      ring.life -= dt;
      if (ring.life <= 0) {
        this.rings.splice(i, 1);
        continue;
      }
      const prog = 1 - ring.life / ring.maxLife;
      ring.radius = ring.maxRadius * (0.2 + 0.8 * (1 - Math.pow(1 - prog, 2)));
    }
  }
}
