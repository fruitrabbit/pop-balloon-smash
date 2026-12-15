import { getVideoCoverRect } from './handTracker';
import {
  BALLOON_COLORS,
  type Balloon,
  type GamePhase,
  type GlassShard,
  type PoopDroplet,
  type PoopSplatStain,
  type PopReactionFace,
  type ScorePopup,
  type ShockRing,
  type SparkleParticle,
  type TrackedHand,
} from './types';

// Hand rendering uses full 21-landmark kawaii cartoon glove geometry

export interface RenderSceneState {
  width: number;
  height: number;
  nowMs: number;
  phase: GamePhase;
  video: HTMLVideoElement | null;
  hasVideo: boolean;
  mirrorCamera: boolean;
  flipVertical: boolean;
  shakeAmount: number;
  balloons: Balloon[];
  shards: GlassShard[];
  sparkles: SparkleParticle[];
  poopDroplets: PoopDroplet[];
  poopStains: PoopSplatStain[];
  reactions: PopReactionFace[];
  popups: ScorePopup[];
  rings: ShockRing[];
  hands: TrackedHand[];
  pinchCloseThreshold: number;
  pinchOpenThreshold: number;
}

export class GameRenderer {
  private ctx: CanvasRenderingContext2D;
  private lastVideoLayoutKey = '';

  constructor(canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext('2d', { alpha: true });
    if (!ctx) throw new Error('Canvas 2D context unavailable');
    this.ctx = ctx;
  }

  /**
   * Positions the real hardware-composited <video> element at the exact getVideoCoverRect()
   * coordinates behind the transparent <canvas>. This guarantees instant 60fps live camera
   * display on iPhone Safari (AVFoundation) with zero WebKit canvas-video-copy black frames,
   * while keeping 2D hand landmarks 1:1 aligned.
   */
  private syncVideoElement(
    video: HTMLVideoElement | null,
    visible: boolean,
    rect: { drawX: number; drawY: number; drawW: number; drawH: number } | null,
    frameRadius: number,
    mirrorCamera: boolean,
    flipVertical: boolean
  ): void {
    if (!video) return;
    if (!visible || !rect) {
      if (this.lastVideoLayoutKey !== 'hidden') {
        this.lastVideoLayoutKey = 'hidden';
        // Never use visibility:hidden or display:none so iOS Safari WebKit never suspends decoding!
        video.style.opacity = '0.001';
        video.style.left = '0px';
        video.style.top = '0px';
        video.style.width = '16px';
        video.style.height = '16px';
        video.style.borderRadius = '0px';
        video.style.boxShadow = 'none';
        video.style.transform = 'none';
      }
      return;
    }

    const sx = mirrorCamera ? -1 : 1;
    const sy = flipVertical ? -1 : 1;
    const key = `${Math.round(rect.drawX)},${Math.round(rect.drawY)},${Math.round(rect.drawW)},${Math.round(rect.drawH)},${Math.round(frameRadius)},${sx},${sy}`;
    if (this.lastVideoLayoutKey === key) return;
    this.lastVideoLayoutKey = key;

    video.style.left = `${rect.drawX.toFixed(1)}px`;
    video.style.top = `${rect.drawY.toFixed(1)}px`;
    video.style.width = `${rect.drawW.toFixed(1)}px`;
    video.style.height = `${rect.drawH.toFixed(1)}px`;
    video.style.borderRadius = `${frameRadius.toFixed(1)}px`;
    video.style.boxShadow = '0 0 0 4px rgba(255, 255, 255, 0.94), 0 14px 32px rgba(255, 110, 178, 0.24)';
    video.style.transform = `scale(${sx}, ${sy}) translateZ(0)`;
    video.style.opacity = '1';
  }

  public render(state: RenderSceneState): void {
    const ctx = this.ctx;
    const { width, height, nowMs } = state;

    ctx.clearRect(0, 0, width, height);
    ctx.save();

    // Subtle screen micro-shake on brown balloon splat
    if (state.shakeAmount > 0.2) {
      const sx = (Math.random() - 0.5) * state.shakeAmount * 14;
      const sy = (Math.random() - 0.5) * state.shakeAmount * 14;
      ctx.translate(sx, sy);
    }

    // 1. Background: Live mirrored webcam feed OR cute pastel candy sky
    this.drawBackground(state);

    // (Cute pastel clouds, rainbow, stars, hearts & bokeh are layered directly in drawBackground)

    // 3. Shockwave rings behind bursts
    for (const ring of state.rings) {
      this.drawShockRing(ring);
    }

    // 4. Balloons
    for (const balloon of state.balloons) {
      this.drawBalloon(balloon, nowMs);
    }

    // 5. Glass shards (crystal shatter!)
    for (const shard of state.shards) {
      this.drawGlassShard(shard, nowMs);
    }

    // 6. Sparkle / heart / tear particles
    for (const sp of state.sparkles) {
      this.drawSparkle(sp);
    }

    // 7. Poop droplets & sticky camera-glass splat stains
    for (const stain of state.poopStains) {
      this.drawPoopStain(stain, nowMs);
    }
    for (const drop of state.poopDroplets) {
      this.drawPoopDroplet(drop);
    }

    // 8. Pop reaction expressions (卖萌 / 委屈 / 喷粪)
    for (const reaction of state.reactions) {
      this.drawPopReactionFace(reaction, nowMs);
    }

    // 9. Cartoon Cute Glove Hand + Pinch Reticle (always clearly visible on top of balloons!)
    const showStateBadge = state.phase === 'calibration';
    for (const hand of state.hands) {
      this.drawHand(
        hand,
        state.balloons,
        state.pinchCloseThreshold,
        state.pinchOpenThreshold,
        showStateBadge,
        nowMs
      );
    }
    if (state.phase === 'playing' && state.hasVideo && state.hands.length === 0) {
      this.drawNoHandHint(width, height, nowMs);
    }

    // 10. Floating Score Popups (+10 / 0 / -10)
    for (const popup of state.popups) {
      this.drawScorePopup(popup);
    }

    ctx.restore();
  }

  private drawBackground(state: RenderSceneState): void {
    const ctx = this.ctx;
    const { width, height, video, hasVideo, mirrorCamera, flipVertical, phase, nowMs } = state;

    if (hasVideo && video) {
      // Fallback aspect ratio only for the brief ~50ms before iOS Safari reports exact videoWidth/videoHeight
      const vw = video.videoWidth > 0 ? video.videoWidth : width < height ? 480 : 640;
      const vh = video.videoHeight > 0 ? video.videoHeight : width < height ? 640 : 480;
      const rect = getVideoCoverRect(vw, vh, width, height);
      const frameRadius = Math.min(26, Math.min(rect.drawW, rect.drawH) * 0.05);

      // Show native hardware-composited <video> directly behind this transparent canvas!
      this.syncVideoElement(video, true, rect, frameRadius, mirrorCamera, flipVertical);

      // Cute crisp white sticker frame around the live camera feed
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.94)';
      ctx.lineWidth = 5;
      this.roundRect(ctx, rect.drawX, rect.drawY, rect.drawW, rect.drawH, frameRadius);
      ctx.stroke();
      ctx.restore();

      // Layer 1: Dreamy kawaii cotton-candy pastel photo-booth veil over real camera
      const veilAlpha = phase === 'standby' ? 0.38 : 0.18;
      const grad = ctx.createLinearGradient(0, 0, width, height);
      grad.addColorStop(0, `rgba(255, 206, 234, ${veilAlpha})`);
      grad.addColorStop(0.5, `rgba(222, 244, 255, ${veilAlpha * 0.72})`);
      grad.addColorStop(1, `rgba(255, 240, 192, ${veilAlpha})`);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, width, height);

      // Layer 2: Soft pastel pink-lavender edge vignette (frames the real video cutely!)
      const vig = ctx.createRadialGradient(
        width * 0.5,
        height * 0.48,
        Math.min(width, height) * 0.3,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.74
      );
      vig.addColorStop(0, 'rgba(255, 255, 255, 0)');
      vig.addColorStop(0.75, 'rgba(255, 210, 236, 0.14)');
      vig.addColorStop(1, 'rgba(255, 168, 216, 0.34)');
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, width, height);

      // Layer 3: Cute cartoon atmosphere overlay (fluffy clouds, pastel rainbow, twinkling stars & hearts!)
      this.drawCuteCameraAtmosphere(width, height, nowMs, false);
    } else {
      this.syncVideoElement(video, false, null, 0, mirrorCamera, flipVertical);

      // Full dreamy pastel candy sky when in Standby or Touch/Mouse mode
      const sky = ctx.createLinearGradient(0, 0, width, height);
      sky.addColorStop(0, '#FFDDF0');
      sky.addColorStop(0.48, '#DFF4FF');
      sky.addColorStop(1, '#FFF3C4');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, width, height);
      this.drawCuteCameraAtmosphere(width, height, nowMs, true);
    }
  }

  /**
   * Layers a dreamy kawaii candy-cloud atmosphere right on top of the real camera background
   * (soft pastel rainbow arc, gently bobbing fluffy bottom clouds, pastel polka-bokeh,
   * twinkling 4-point stars, and tiny floating hearts) while keeping the center playfield clear.
   */
  private drawCuteCameraAtmosphere(
    width: number,
    height: number,
    nowMs: number,
    strongerSky: boolean
  ): void {
    const ctx = this.ctx;
    const t = nowMs * 0.001;
    const alphaScale = strongerSky ? 1.0 : 0.72;

    ctx.save();

    // 1. Subtle dreamy pastel rainbow arcs peeking from top-left & top-right corners
    const rainbowColors = ['#FF8AB8', '#FDE047', '#6EE7B7', '#7DD3FC', '#C4B5FD'];
    const baseR = Math.min(width, height) * 0.28;
    ctx.save();
    ctx.globalAlpha = 0.24 * alphaScale;
    ctx.lineCap = 'round';
    rainbowColors.forEach((col, idx) => {
      ctx.strokeStyle = col;
      ctx.lineWidth = Math.max(8, baseR * 0.065);
      ctx.beginPath();
      ctx.arc(width * 0.04, height * 0.06, baseR - idx * (baseR * 0.075), 0, Math.PI * 0.55);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(width * 0.96, height * 0.06, baseR - idx * (baseR * 0.075), Math.PI * 0.45, Math.PI);
      ctx.stroke();
    });
    ctx.restore();

    // 2. Soft pastel floating bokeh bubbles
    const bokehColors = [
      'rgba(255, 255, 255, 0.42)',
      'rgba(255, 182, 219, 0.32)',
      'rgba(147, 224, 255, 0.30)',
      'rgba(254, 240, 138, 0.32)',
      'rgba(196, 181, 253, 0.28)',
    ];
    for (let i = 0; i < 12; i++) {
      const speed = 12 + (i % 4) * 6;
      const cx = ((i * 173 + t * speed) % (width + 180)) - 90;
      const cy = height * (0.1 + ((i * 29) % 78) / 100) + Math.sin(t * 1.1 + i * 1.7) * 14;
      const r = 24 + (i % 4) * 16;
      const grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, r);
      grad.addColorStop(0, bokehColors[i % bokehColors.length]);
      grad.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.save();
      ctx.globalAlpha = alphaScale;
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // 3. Cute twinkling 4-point stars & tiny pastel hearts around the outer border
    const decoSpots: Array<{ nx: number; ny: number; kind: 'star' | 'heart'; color: string; size: number }> = [
      { nx: 0.07, ny: 0.24, kind: 'star', color: '#FFFFFF', size: 11 },
      { nx: 0.13, ny: 0.38, kind: 'heart', color: '#FF8AB8', size: 9 },
      { nx: 0.06, ny: 0.64, kind: 'star', color: '#FDE047', size: 10 },
      { nx: 0.14, ny: 0.79, kind: 'heart', color: '#FF9EC7', size: 10 },
      { nx: 0.93, ny: 0.26, kind: 'star', color: '#FFFFFF', size: 11 },
      { nx: 0.87, ny: 0.42, kind: 'heart', color: '#7DD3FC', size: 9 },
      { nx: 0.94, ny: 0.66, kind: 'star', color: '#FDE047', size: 10 },
      { nx: 0.86, ny: 0.81, kind: 'heart', color: '#C4B5FD', size: 10 },
      { nx: 0.28, ny: 0.13, kind: 'star', color: '#FFFFFF', size: 9 },
      { nx: 0.72, ny: 0.14, kind: 'star', color: '#FDE047', size: 9 },
    ];

    decoSpots.forEach((d, idx) => {
      const twinkle = 0.45 + 0.55 * Math.sin(t * 2.6 + idx * 1.3);
      const bobY = Math.sin(t * 1.5 + idx) * 5;
      const sx = width * d.nx;
      const sy = height * d.ny + bobY;
      ctx.save();
      ctx.translate(sx, sy);
      ctx.globalAlpha = (0.35 + twinkle * 0.5) * alphaScale;
      ctx.scale(0.8 + twinkle * 0.35, 0.8 + twinkle * 0.35);
      ctx.fillStyle = d.color;
      if (d.kind === 'star') {
        const r = d.size;
        ctx.beginPath();
        for (let k = 0; k < 4; k++) {
          const a = (k * Math.PI) / 2;
          ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
          ctx.lineTo(Math.cos(a + Math.PI / 4) * r * 0.32, Math.sin(a + Math.PI / 4) * r * 0.32);
        }
        ctx.closePath();
        ctx.fill();
      } else {
        const s = d.size * 0.85;
        ctx.beginPath();
        ctx.moveTo(0, s * 0.45);
        ctx.bezierCurveTo(-s * 1.25, -s * 0.45, -s * 0.7, -s * 1.35, 0, -s * 0.45);
        ctx.bezierCurveTo(s * 0.7, -s * 1.35, s * 1.25, -s * 0.45, 0, s * 0.45);
        ctx.fill();
      }
      ctx.restore();
    });

    // 4. Pillowy fluffy cartoon clouds gently bobbing along the bottom edge!
    const cloudCount = Math.max(5, Math.ceil(width / 170) + 2);
    const stepX = width / (cloudCount - 1);
    const baseCloudY = height + 8;

    // Soft pastel pink shadow puffs behind white clouds
    ctx.save();
    ctx.globalAlpha = 0.34 * alphaScale;
    ctx.fillStyle = '#FFC8E3';
    ctx.beginPath();
    for (let i = 0; i < cloudCount; i++) {
      const cx = i * stepX + Math.sin(t * 0.7 + i) * 10;
      const r = 46 + (i % 3) * 16;
      const cy = baseCloudY - r * 0.48 + Math.sin(t * 1.2 + i * 1.4) * 5;
      ctx.moveTo(cx + r, cy);
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
    }
    ctx.fill();

    // Fluffy creamy-white front cloud puffs
    ctx.globalAlpha = 0.76 * alphaScale;
    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath();
    for (let i = 0; i < cloudCount; i++) {
      const cx = i * stepX + stepX * 0.35 + Math.cos(t * 0.6 + i) * 8;
      const r = 38 + ((i + 1) % 3) * 15;
      const cy = baseCloudY - r * 0.36 + Math.cos(t * 1.1 + i * 1.6) * 4;
      ctx.moveTo(cx + r, cy);
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.restore();

    // 5. Delicate pastel inner sticker frame border around the whole stage
    ctx.save();
    ctx.globalAlpha = 0.42 * alphaScale;
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 8;
    this.roundRect(ctx, 8, 8, width - 16, height - 16, 26);
    ctx.stroke();
    ctx.restore();

    ctx.restore();
  }

  private drawBalloon(b: Balloon, nowMs: number): void {
    const ctx = this.ctx;
    const spec = BALLOON_COLORS[b.color];
    const age = Math.max(0, Math.min(1, (nowMs - b.bornAt) / 260));
    // Cute elastic pop-in scale (clamped safe against RAF vsync vs performance.now skew)
    const popInScale = Math.max(
      0.25,
      age < 1 ? 0.3 + 0.7 * (1 - Math.pow(1 - age, 3)) * (1 + Math.sin(age * Math.PI) * 0.14) : 1
    );
    const hoverScale = 1 + b.hoverAmount * 0.14;
    const breath = Math.sin(nowMs * 0.004 * b.wobbleSpeed + b.wobblePhase) * 0.032;

    const rx = Math.max(4, b.radius * popInScale * hoverScale * (1 + breath));
    const ry = Math.max(4, b.radius * 1.1 * popInScale * hoverScale * (1 - breath));

    ctx.save();
    ctx.translate(b.x, b.y);

    // Subtle speed sparkle trail for fast balloons
    if (b.speedTier === 'fast') {
      const speed = Math.hypot(b.vx, b.vy);
      if (speed > 20) {
        const nx = -b.vx / speed;
        const ny = -b.vy / speed;
        for (let i = 1; i <= 3; i++) {
          ctx.save();
          ctx.globalAlpha = 0.34 - i * 0.09;
          ctx.fillStyle = spec.light;
          ctx.beginPath();
          ctx.arc(nx * (rx + i * 13), ny * (ry + i * 13), 5.5 - i * 1.1, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
    }

    // 1. Hover proximity halo (PRD T-0.2s feedback)
    if (b.hoverAmount > 0.02) {
      ctx.save();
      ctx.globalAlpha = b.hoverAmount * 0.65;
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 5 + b.hoverAmount * 4;
      ctx.shadowColor = spec.base;
      ctx.shadowBlur = 22;
      ctx.beginPath();
      ctx.ellipse(0, 0, rx + 7, ry + 7, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // 2. Cute swaying ribbon string
    const sway = Math.sin(nowMs * 0.0045 + b.stringPhase) * 9;
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(0, ry + 5);
    ctx.bezierCurveTo(sway, ry + 22, -sway * 0.9, ry + 38, sway * 0.7, ry + 54);
    ctx.stroke();
    ctx.restore();

    // 3. Cute balloon knot at bottom
    ctx.fillStyle = spec.dark;
    ctx.beginPath();
    ctx.moveTo(-6, ry + 6);
    ctx.lineTo(6, ry + 6);
    ctx.lineTo(0, ry - 2);
    ctx.closePath();
    ctx.fill();

    // 4. Glossy crystal-cute balloon body
    ctx.save();
    ctx.shadowColor = 'rgba(30, 20, 60, 0.18)';
    ctx.shadowBlur = 16;
    ctx.shadowOffsetY = 7;

    const bodyGrad = ctx.createRadialGradient(-rx * 0.34, -ry * 0.36, rx * 0.1, 0, 0, ry * 1.15);
    bodyGrad.addColorStop(0, spec.light);
    bodyGrad.addColorStop(0.42, spec.base);
    bodyGrad.addColorStop(1, spec.dark);

    ctx.fillStyle = bodyGrad;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Soft crystal inner rim stroke
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.58)';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx - 1.5, ry - 1.5, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Plump glossy specular crescent (upper-left)
    ctx.save();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.56)';
    ctx.beginPath();
    ctx.ellipse(-rx * 0.36, -ry * 0.4, rx * 0.24, ry * 0.13, -0.58, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = 'rgba(255, 255, 255, 0.72)';
    ctx.beginPath();
    ctx.arc(-rx * 0.5, -ry * 0.14, rx * 0.065, 0, Math.PI * 2);
    ctx.fill();

    // Subtle crystalline bottom-right bounce reflection
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.32)';
    ctx.lineWidth = 3.2;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.arc(0, 0, rx * 0.78, 0.35, 1.15);
    ctx.stroke();
    ctx.restore();

    // Brown trap gets a tiny playful swirl tuft on top (cute comic poop-hint!)
    if (b.color === 'brown') {
      ctx.save();
      ctx.fillStyle = spec.base;
      ctx.strokeStyle = spec.dark;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(-10, -ry + 3);
      ctx.quadraticCurveTo(-4, -ry - 16, 8, -ry - 10);
      ctx.quadraticCurveTo(3, -ry - 2, 11, -ry + 3);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 5. Cute facial expression (purely visual distractor per PRD Sec 5.2!)
    this.drawBalloonFace(b, rx, ry, nowMs);

    // Practice tag during calibration
    if (b.isPractice) {
      ctx.save();
      ctx.font = '800 13px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillStyle = '#FFFFFF';
      ctx.strokeStyle = spec.dark;
      ctx.lineWidth = 4;
      ctx.strokeText('PINCH ME!', 0, -ry - 14);
      ctx.fillText('PINCH ME!', 0, -ry - 14);
      ctx.restore();
    }

    ctx.restore();
  }

  private drawBalloonFace(b: Balloon, rx: number, ry: number, nowMs: number): void {
    const ctx = this.ctx;
    const s = rx / 44; // scale relative to nominal 44px radius
    const eyeX = 14 * s;
    const eyeY = -3 * s;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const ink = b.color === 'brown' ? '#2A1405' : '#3B234A';

    // Cute rosy cheeks (for non-brown cute balloons)
    if (b.color !== 'brown') {
      ctx.fillStyle = 'rgba(255, 118, 165, 0.42)';
      ctx.beginPath();
      ctx.ellipse(-eyeX - 5 * s, eyeY + 10 * s, 6.5 * s, 4 * s, 0, 0, Math.PI * 2);
      ctx.ellipse(eyeX + 5 * s, eyeY + 10 * s, 6.5 * s, 4 * s, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    if (b.mood === 'happy') {
      ctx.strokeStyle = ink;
      ctx.fillStyle = ink;
      ctx.lineWidth = 3 * s;

      if (b.faceVariant === 0) {
        // Joyful ^ ^ arched eyes + bright open smile
        ctx.beginPath();
        ctx.arc(-eyeX, eyeY + 2 * s, 6 * s, Math.PI * 1.12, Math.PI * 1.88);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(eyeX, eyeY + 2 * s, 6 * s, Math.PI * 1.12, Math.PI * 1.88);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(0, eyeY + 8 * s, 8 * s, 0.15 * Math.PI, 0.85 * Math.PI);
        ctx.stroke();
      } else if (b.faceVariant === 1) {
        // Big glossy sparkle eyes + cute smile
        [-eyeX, eyeX].forEach((ex) => {
          ctx.fillStyle = ink;
          ctx.beginPath();
          ctx.arc(ex, eyeY, 5.4 * s, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#FFFFFF';
          ctx.beginPath();
          ctx.arc(ex - 1.8 * s, eyeY - 1.8 * s, 2.1 * s, 0, Math.PI * 2);
          ctx.arc(ex + 1.8 * s, eyeY + 1.8 * s, 1.0 * s, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.strokeStyle = ink;
        ctx.beginPath();
        ctx.arc(0, eyeY + 7 * s, 6.5 * s, 0.12 * Math.PI, 0.88 * Math.PI);
        ctx.stroke();
      } else {
        // Cute wink + happy eye + little tongue
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.arc(-eyeX, eyeY, 5.2 * s, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#FFFFFF';
        ctx.beginPath();
        ctx.arc(-eyeX - 1.7 * s, eyeY - 1.7 * s, 2 * s, 0, Math.PI * 2);
        ctx.fill();

        // Wink >
        ctx.strokeStyle = ink;
        ctx.beginPath();
        ctx.moveTo(eyeX - 5 * s, eyeY - 3 * s);
        ctx.lineTo(eyeX + 4 * s, eyeY);
        ctx.lineTo(eyeX - 5 * s, eyeY + 3.5 * s);
        ctx.stroke();

        // Smile + pink tongue
        ctx.beginPath();
        ctx.arc(0, eyeY + 8 * s, 7.5 * s, 0.1 * Math.PI, 0.9 * Math.PI);
        ctx.stroke();
        ctx.fillStyle = '#FF7CA8';
        ctx.beginPath();
        ctx.arc(1.5 * s, eyeY + 14.5 * s, 3.6 * s, 0, Math.PI);
        ctx.fill();
      }
    } else if (b.mood === 'cry') {
      const tearBob = Math.sin(nowMs * 0.01 + b.wobblePhase) * 2.2 * s;
      ctx.strokeStyle = ink;
      ctx.fillStyle = ink;
      ctx.lineWidth = 2.8 * s;

      // Droopy sad brows
      ctx.beginPath();
      ctx.moveTo(-eyeX - 6 * s, eyeY - 7 * s);
      ctx.lineTo(-eyeX + 4 * s, eyeY - 11 * s);
      ctx.moveTo(eyeX + 6 * s, eyeY - 7 * s);
      ctx.lineTo(eyeX - 4 * s, eyeY - 11 * s);
      ctx.stroke();

      if (b.faceVariant === 1) {
        // Squeezed > < teary eyes
        ctx.beginPath();
        ctx.moveTo(-eyeX - 5 * s, eyeY - 3 * s);
        ctx.lineTo(-eyeX + 3 * s, eyeY);
        ctx.lineTo(-eyeX - 5 * s, eyeY + 3 * s);
        ctx.moveTo(eyeX + 5 * s, eyeY - 3 * s);
        ctx.lineTo(eyeX - 3 * s, eyeY);
        ctx.lineTo(eyeX + 5 * s, eyeY + 3 * s);
        ctx.stroke();
      } else {
        // Big watery puppy eyes
        [-eyeX, eyeX].forEach((ex) => {
          ctx.fillStyle = ink;
          ctx.beginPath();
          ctx.arc(ex, eyeY, 5.4 * s, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#E0F7FF';
          ctx.beginPath();
          ctx.arc(ex - 1.5 * s, eyeY - 1.6 * s, 2.2 * s, 0, Math.PI * 2);
          ctx.ellipse(ex, eyeY + 3 * s, 3.5 * s, 1.6 * s, 0, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      // Glistening blue teardrops!
      ctx.fillStyle = '#7DD3FC';
      ctx.strokeStyle = 'rgba(255,255,255,0.85)';
      ctx.lineWidth = 1.2 * s;
      [-eyeX - 2 * s, eyeX + 2 * s].forEach((tx, idx) => {
        const ty = eyeY + 9 * s + (idx === 0 ? tearBob : -tearBob);
        ctx.beginPath();
        ctx.moveTo(tx, ty - 4.5 * s);
        ctx.quadraticCurveTo(tx + 4 * s, ty + 2 * s, tx, ty + 5.5 * s);
        ctx.quadraticCurveTo(tx - 4 * s, ty + 2 * s, tx, ty - 4.5 * s);
        ctx.fill();
        ctx.stroke();
      });

      // Wobbly sad frown
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2.8 * s;
      ctx.beginPath();
      ctx.arc(0, eyeY + 17 * s, 6.5 * s, Math.PI * 1.18, Math.PI * 1.82);
      ctx.stroke();
    } else {
      // Mischievous brown trap balloon face
      ctx.fillStyle = '#FFFFFF';
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2.6 * s;

      // White cartoon eyes with sly pupils
      [-eyeX, eyeX].forEach((ex, i) => {
        const er = (b.faceVariant === 1 && i === 1 ? 6.8 : 5.6) * s;
        ctx.fillStyle = '#FFFFFF';
        ctx.beginPath();
        ctx.arc(ex, eyeY, er, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.arc(ex + 1.2 * s, eyeY + 0.8 * s, 2.7 * s, 0, Math.PI * 2);
        ctx.fill();
      });

      // Cheeky slanted brows
      ctx.beginPath();
      ctx.moveTo(-eyeX - 6 * s, eyeY - 9 * s);
      ctx.lineTo(-eyeX + 6 * s, eyeY - 5 * s);
      ctx.moveTo(eyeX + 6 * s, eyeY - 9 * s);
      ctx.lineTo(eyeX - 6 * s, eyeY - 5 * s);
      ctx.stroke();

      // Smug wavy grin
      ctx.beginPath();
      ctx.moveTo(-9 * s, eyeY + 12 * s);
      ctx.quadraticCurveTo(0, eyeY + 18 * s, 10 * s, eyeY + 10 * s);
      ctx.stroke();
    }

    // Silence unused ry warning cleanly
    void ry;
    ctx.restore();
  }

  private drawGlassShard(shard: GlassShard, nowMs: number): void {
    const ctx = this.ctx;
    const t = Math.max(0, shard.life / shard.maxLife);
    const glint = 0.5 + 0.5 * Math.sin(nowMs * 0.025 + shard.glintPhase);

    ctx.save();
    ctx.translate(shard.x, shard.y);
    ctx.rotate(shard.rotation);
    ctx.globalAlpha = Math.min(1, t * 1.4);

    // Translucent tinted glass polygon
    ctx.fillStyle = shard.tint;
    ctx.beginPath();
    shard.vertices.forEach((v, idx) => {
      if (idx === 0) ctx.moveTo(v.x, v.y);
      else ctx.lineTo(v.x, v.y);
    });
    ctx.closePath();
    ctx.fill();

    // Sharp white crystalline facet edge + specular glint
    ctx.strokeStyle = `rgba(255, 255, 255, ${0.55 + glint * 0.45})`;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    if (glint > 0.65) {
      ctx.fillStyle = `rgba(255, 255, 255, ${(glint - 0.65) * 2.2})`;
      ctx.fill();
    }

    ctx.restore();
  }

  private drawSparkle(sp: SparkleParticle): void {
    const ctx = this.ctx;
    const t = Math.max(0, sp.life / sp.maxLife);
    ctx.save();
    ctx.translate(sp.x, sp.y);
    ctx.rotate(sp.rotation);
    ctx.globalAlpha = t;
    ctx.fillStyle = sp.color;

    if (sp.shape === 'star') {
      const r = sp.size;
      ctx.beginPath();
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2;
        ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r);
        ctx.lineTo(Math.cos(a + Math.PI / 4) * r * 0.35, Math.sin(a + Math.PI / 4) * r * 0.35);
      }
      ctx.closePath();
      ctx.fill();
    } else if (sp.shape === 'heart') {
      const s = sp.size * 0.7;
      ctx.beginPath();
      ctx.moveTo(0, s * 0.4);
      ctx.bezierCurveTo(-s * 1.2, -s * 0.5, -s * 0.7, -s * 1.35, 0, -s * 0.5);
      ctx.bezierCurveTo(s * 0.7, -s * 1.35, s * 1.2, -s * 0.5, 0, s * 0.4);
      ctx.fill();
    } else if (sp.shape === 'tear') {
      const s = sp.size * 0.75;
      ctx.beginPath();
      ctx.moveTo(0, -s);
      ctx.quadraticCurveTo(s * 0.85, s * 0.2, 0, s);
      ctx.quadraticCurveTo(-s * 0.85, s * 0.2, 0, -s);
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.arc(0, 0, sp.size * 0.5, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  private drawPoopDroplet(drop: PoopDroplet): void {
    const ctx = this.ctx;
    const t = Math.max(0, drop.life / drop.maxLife);
    const angle = Math.atan2(drop.vy, drop.vx);
    const speed = Math.hypot(drop.vx, drop.vy);
    const stretch = Math.min(2.1, 1 + speed * 0.0022);

    ctx.save();
    ctx.translate(drop.x, drop.y);
    ctx.rotate(angle);
    ctx.globalAlpha = Math.min(1, t * 1.6);

    ctx.fillStyle = drop.color;
    ctx.beginPath();
    ctx.ellipse(0, 0, drop.radius * stretch, drop.radius / Math.sqrt(stretch), 0, 0, Math.PI * 2);
    ctx.fill();

    // Wet glossy specular dot
    ctx.fillStyle = 'rgba(255, 240, 210, 0.35)';
    ctx.beginPath();
    ctx.arc(-drop.radius * 0.2, -drop.radius * 0.25, drop.radius * 0.28, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  private drawPoopStain(stain: PoopSplatStain, nowMs: number): void {
    const ctx = this.ctx;
    const t = Math.max(0, stain.life / stain.maxLife);
    const alpha = Math.min(0.84, t * 1.45);

    ctx.save();
    ctx.translate(stain.x, stain.y);
    ctx.globalAlpha = alpha;

    // Central glossy brown splat body + irregular lobes
    ctx.fillStyle = '#6E3E19';
    ctx.beginPath();
    ctx.arc(0, 0, stain.radius, 0, Math.PI * 2);
    for (const lobe of stain.lobes) {
      const lx = Math.cos(lobe.angle) * lobe.dist;
      const ly = Math.sin(lobe.angle) * lobe.dist;
      ctx.moveTo(lx + lobe.r, ly);
      ctx.arc(lx, ly, lobe.r, 0, Math.PI * 2);
    }
    ctx.fill();

    // Slow viscous drip oozing downward
    const dripLen = Math.min(62, stain.dripOffset);
    ctx.fillStyle = '#5B3112';
    ctx.beginPath();
    ctx.moveTo(-8, stain.radius * 0.5);
    ctx.quadraticCurveTo(-5, stain.radius + dripLen * 0.6, -3, stain.radius + dripLen);
    ctx.arc(0, stain.radius + dripLen, 6.5, Math.PI, 0, true);
    ctx.quadraticCurveTo(5, stain.radius + dripLen * 0.6, 8, stain.radius * 0.5);
    ctx.closePath();
    ctx.fill();

    // Wet sheen highlights
    ctx.fillStyle = 'rgba(214, 165, 114, 0.36)';
    ctx.beginPath();
    ctx.ellipse(-stain.radius * 0.28, -stain.radius * 0.26, stain.radius * 0.28, stain.radius * 0.14, -0.5, 0, Math.PI * 2);
    ctx.fill();

    // Comic green wavy stink lines!
    ctx.strokeStyle = `rgba(132, 204, 22, ${alpha * 0.9})`;
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    const wiggle = Math.sin(nowMs * 0.012 + stain.seed) * 5;
    [-16, 0, 16].forEach((ox, idx) => {
      const topY = -stain.radius - 12 - idx * 4;
      ctx.beginPath();
      ctx.moveTo(ox, topY + 20);
      ctx.quadraticCurveTo(ox + wiggle, topY + 10, ox - wiggle * 0.6, topY);
      ctx.stroke();
    });

    ctx.restore();
  }

  /**
   * PRD Sec 5.2:
   * - Smiling balloon popped -> 卖萌 (super kawaii blush/cat-mouth >ω< + sparkling hearts)
   * - Crying balloon popped -> 委屈 (watery aggrieved puppy-eyes T﹏T + quivering lip)
   * - Brown balloon popped -> 喷粪 comic dizzy face
   */
  private drawPopReactionFace(r: PopReactionFace, nowMs: number): void {
    const ctx = this.ctx;
    const progress = 1 - r.life / r.maxLife;
    const alpha = progress < 0.7 ? 1 : Math.max(0, (1 - progress) / 0.3);
    const scale = progress < 0.22 ? 0.65 + (progress / 0.22) * 0.55 : 1.2 - (progress - 0.22) * 0.15;

    ctx.save();
    ctx.translate(r.x, r.y);
    ctx.scale(scale, scale);
    ctx.globalAlpha = alpha;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // Soft glowing cute sticker backing circle so the reaction expression reads instantly!
    ctx.fillStyle = r.kind === 'poop' ? 'rgba(92, 50, 18, 0.88)' : 'rgba(255, 255, 255, 0.92)';
    ctx.strokeStyle = r.kind === 'poop' ? '#A3E635' : r.color;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.arc(0, 0, r.radius * 0.72, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const s = r.radius / 48;

    if (r.kind === 'maimeng') {
      // 卖萌: big rosy blush + > < eyes + cute cat-mouth ω!
      ctx.fillStyle = 'rgba(255, 111, 165, 0.55)';
      ctx.beginPath();
      ctx.ellipse(-18 * s, 6 * s, 7.5 * s, 4.5 * s, 0, 0, Math.PI * 2);
      ctx.ellipse(18 * s, 6 * s, 7.5 * s, 4.5 * s, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#3B234A';
      ctx.lineWidth = 3.2 * s;
      // > < joyful kawaii eyes
      ctx.beginPath();
      ctx.moveTo(-19 * s, -9 * s);
      ctx.lineTo(-9 * s, -4 * s);
      ctx.lineTo(-19 * s, 1 * s);
      ctx.moveTo(19 * s, -9 * s);
      ctx.lineTo(9 * s, -4 * s);
      ctx.lineTo(19 * s, 1 * s);
      ctx.stroke();

      // Cute cat mouth ω
      ctx.beginPath();
      ctx.arc(-4.5 * s, 7 * s, 4.5 * s, 0, Math.PI);
      ctx.arc(4.5 * s, 7 * s, 4.5 * s, 0, Math.PI);
      ctx.stroke();

      // Cute tag
      ctx.font = `900 ${Math.round(13 * s)}px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillStyle = '#EC4899';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 3.5;
      ctx.strokeText('CUTE! ♡', 0, -r.radius * 0.85);
      ctx.fillText('CUTE! ♡', 0, -r.radius * 0.85);
    } else if (r.kind === 'weiqu') {
      // 委屈: watery T﹏T eyes + quivering lip + sweat drop
      const quiver = Math.sin(nowMs * 0.05) * 1.5 * s;
      ctx.strokeStyle = '#3B234A';
      ctx.lineWidth = 3 * s;

      // T T weeping eyes with bright blue waterfalls
      ctx.fillStyle = 'rgba(125, 211, 252, 0.85)';
      ctx.fillRect(-16 * s, -4 * s, 6 * s, 20 * s);
      ctx.fillRect(10 * s, -4 * s, 6 * s, 20 * s);

      ctx.beginPath();
      ctx.moveTo(-20 * s, -5 * s);
      ctx.lineTo(-6 * s, -5 * s);
      ctx.moveTo(6 * s, -5 * s);
      ctx.lineTo(20 * s, -5 * s);
      ctx.stroke();

      // Quivering aggrieved wavy mouth ﹏
      ctx.beginPath();
      ctx.moveTo(-10 * s, 11 * s + quiver);
      ctx.quadraticCurveTo(-5 * s, 6 * s + quiver, 0, 11 * s + quiver);
      ctx.quadraticCurveTo(5 * s, 6 * s + quiver, 10 * s, 11 * s + quiver);
      ctx.stroke();

      ctx.font = `900 ${Math.round(13 * s)}px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillStyle = '#0284C7';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 3.5;
      ctx.strokeText('AWW! T_T', 0, -r.radius * 0.85);
      ctx.fillText('AWW! T_T', 0, -r.radius * 0.85);
    } else {
      // Poop comic splat badge
      ctx.font = `900 ${Math.round(28 * s)}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('💩', 0, 2 * s);

      ctx.font = `900 ${Math.round(14 * s)}px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif`;
      ctx.fillStyle = '#EF4444';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 4;
      ctx.strokeText('SPLAT!', 0, -r.radius * 0.9);
      ctx.fillText('SPLAT!', 0, -r.radius * 0.9);
    }

    ctx.restore();
  }

  private drawShockRing(ring: ShockRing): void {
    const ctx = this.ctx;
    const t = Math.max(0, ring.life / ring.maxLife);
    ctx.save();
    ctx.globalAlpha = t * 0.85;
    ctx.strokeStyle = ring.color;
    ctx.lineWidth = ring.lineWidth * t;
    ctx.beginPath();
    ctx.arc(ring.x, ring.y, ring.radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  private drawScorePopup(p: ScorePopup): void {
    const ctx = this.ctx;
    const progress = 1 - p.life / p.maxLife;
    const alpha = progress < 0.65 ? 1 : Math.max(0, (1 - progress) / 0.35);
    const bounce = progress < 0.2 ? 0.6 + (progress / 0.2) * 0.62 : 1.22 - (progress - 0.2) * 0.22;

    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.scale(p.scale * bounce, p.scale * bounce);
    ctx.globalAlpha = alpha;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    ctx.font = '900 38px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = p.outline;
    ctx.lineWidth = 7;
    ctx.strokeText(p.text, 0, 0);
    ctx.fillStyle = p.color;
    ctx.fillText(p.text, 0, 0);

    if (p.subText) {
      ctx.font = '800 15px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif';
      ctx.lineWidth = 4;
      ctx.strokeText(p.subText, 0, 27);
      ctx.fillText(p.subText, 0, 27);
    }

    ctx.restore();
  }

  /**
   * Unmistakable Cartoon-Style Cute Glove Hand (卡通可爱手套) driven by 21 live 2D landmarks,
   * plus a cute cartoon pinching hand cursor for Touch/Mouse fallback mode!
   */
  private drawHand(
    hand: TrackedHand,
    balloons: Balloon[],
    closeTh: number,
    openTh: number,
    showStateBadge: boolean,
    nowMs: number
  ): void {
    const ctx = this.ctx;
    const isPinch = hand.state === 'PINCH';

    // Check if pinch reticle is hovering any balloon
    let hoveringColor: string | null = null;
    for (const b of balloons) {
      if (Math.hypot(hand.pinchX - b.x, hand.pinchY - b.y) <= b.radius * 1.28) {
        hoveringColor = BALLOON_COLORS[b.color].base;
        break;
      }
    }

    ctx.save();

    if (hand.landmarks.length === 21) {
      this.drawCartoonHand21(hand, isPinch, hoveringColor);
    } else {
      this.drawCartoonFallbackHand(hand, isPinch);
    }

    // Cartoon Pinch Aim Reticle at midpoint between thumb & index finger
    const normalizedOpen = Math.max(
      0,
      Math.min(1, (hand.pinchRatio - closeTh) / Math.max(0.15, openTh - closeTh + 0.35))
    );
    const ringRadius = 12 + normalizedOpen * 18;
    const accent = isPinch ? '#FF4785' : hoveringColor ?? '#38BDF8';

    ctx.save();
    ctx.translate(hand.pinchX, hand.pinchY);

    // Outer white cartoon sticker halo
    ctx.save();
    ctx.rotate(nowMs * 0.0024);
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 4.5;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    ctx.arc(0, 0, ringRadius + 4, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = '#3B234A';
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();

    // Inner closing pinch gauge ring
    ctx.strokeStyle = accent;
    ctx.lineWidth = isPinch ? 5 : 3.5;
    ctx.fillStyle = isPinch ? 'rgba(255, 71, 133, 0.32)' : 'rgba(255, 255, 255, 0.28)';
    ctx.beginPath();
    ctx.arc(0, 0, ringRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Center cute sparkle dot
    ctx.fillStyle = isPinch ? '#FF4785' : '#FFFFFF';
    ctx.strokeStyle = '#3B234A';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(0, 0, isPinch ? 6 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Comic star-burst rays when OPEN -> PINCH snaps shut!
    if (hand.pinchPulse > 0.02) {
      const p = hand.pinchPulse;
      const innerR = 12 + (1 - p) * 20;
      const outerR = 26 + (1 - p) * 34;
      ctx.save();
      ctx.globalAlpha = p;
      ctx.strokeStyle = '#FF4785';
      ctx.lineWidth = 4.5 * p;
      ctx.lineCap = 'round';
      for (let i = 0; i < 8; i++) {
        const a = (Math.PI * 2 * i) / 8 + 0.2;
        ctx.beginPath();
        ctx.moveTo(Math.cos(a) * innerR, Math.sin(a) * innerR);
        ctx.lineTo(Math.cos(a) * outerR, Math.sin(a) * outerR);
        ctx.stroke();
      }
      ctx.strokeStyle = '#FACC15';
      ctx.lineWidth = 3 * p;
      ctx.beginPath();
      ctx.arc(0, 0, 14 + (1 - p) * 36, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();

    // Live OPEN / PINCH cute cartoon badge during calibration
    if (showStateBadge) {
      const bx = hand.pinchX;
      const by = hand.pinchY - ringRadius - 28;
      const label = isPinch ? 'PINCH!' : 'OPEN';
      ctx.save();
      ctx.font = '900 13px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif';
      const tw = ctx.measureText(label).width;
      const pw = tw + 22;
      const ph = 27;
      ctx.fillStyle = isPinch ? '#FF4785' : '#FFFFFF';
      ctx.strokeStyle = '#3B234A';
      ctx.lineWidth = 3;
      this.roundRect(ctx, bx - pw / 2, by - ph / 2, pw, ph, 13.5);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isPinch ? '#FFFFFF' : '#3B234A';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, bx, by + 0.5);
      ctx.restore();
    }

    ctx.restore();
  }

  /**
   * Renders a plump, unmistakable Kawaii Cartoon Glove Hand directly from 21 2D landmarks.
   */
  private drawCartoonHand21(hand: TrackedHand, isPinch: boolean, hoveringColor: string | null): void {
    const ctx = this.ctx;
    const lm = hand.landmarks;

    // Anatomical palm scale in canvas pixels for responsive chubby cartoon proportions
    const palmLen = Math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y);
    const palmWid = Math.hypot(lm[5].x - lm[17].x, lm[5].y - lm[17].y);
    const palmScale = Math.max(54, Math.min(220, Math.max(palmLen, palmWid)));

    const fingerW = Math.max(15, Math.min(36, palmScale * 0.24));
    const inkW = Math.max(4.5, Math.min(8, fingerW * 0.26));
    const palmPad = fingerW * 0.92;

    const fingerChains: Array<{ pts: number[]; scale: number }> = [
      { pts: [17, 18, 19, 20], scale: 0.84 }, // Pinky
      { pts: [13, 14, 15, 16], scale: 0.94 }, // Ring
      { pts: [9, 10, 11, 12], scale: 1.0 },   // Middle
      { pts: [5, 6, 7, 8], scale: 1.0 },      // Index
      { pts: [1, 2, 3, 4], scale: 1.12 },     // Thumb (extra cute & chubby!)
    ];
    const palmLoop = [0, 1, 2, 5, 9, 13, 17];

    const tracePalm = () => {
      ctx.beginPath();
      palmLoop.forEach((idx, i) => {
        if (i === 0) ctx.moveTo(lm[idx].x, lm[idx].y);
        else ctx.lineTo(lm[idx].x, lm[idx].y);
      });
      ctx.closePath();
    };

    const traceFinger = (pts: number[]) => {
      ctx.beginPath();
      ctx.moveTo(lm[pts[0]].x, lm[pts[0]].y);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(lm[pts[i]].x, lm[pts[i]].y);
      }
    };

    const palmCenterX = (lm[0].x + lm[5].x + lm[9].x + lm[13].x + lm[17].x) / 5;
    const palmCenterY = (lm[0].y + lm[5].y + lm[9].y + lm[13].y + lm[17].y) / 5;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // PASS 1: Die-cut white cartoon sticker halo + soft shadow (guarantees high visibility on ANY camera feed!)
    ctx.save();
    ctx.shadowColor = 'rgba(59, 35, 74, 0.34)';
    ctx.shadowBlur = 18;
    ctx.shadowOffsetY = 6;
    ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)';
    tracePalm();
    ctx.fill();
    ctx.lineWidth = palmPad + inkW * 2 + 8;
    ctx.stroke();
    for (const f of fingerChains) {
      traceFinger(f.pts);
      ctx.lineWidth = fingerW * f.scale + inkW * 2 + 8;
      ctx.stroke();
    }
    ctx.restore();

    // PASS 2: Bold Cartoon Ink Outline (#3B234A) across palm & all 5 fingers
    const inkColor = '#3B234A';
    ctx.fillStyle = inkColor;
    ctx.strokeStyle = inkColor;
    tracePalm();
    ctx.fill();
    ctx.lineWidth = palmPad + inkW * 2;
    ctx.stroke();
    for (const f of fingerChains) {
      traceFinger(f.pts);
      ctx.lineWidth = fingerW * f.scale + inkW * 2;
      ctx.stroke();
    }

    // PASS 3: Soft Plump Cartoon Glove Fill (creamy warm-white, blushes candy-pink on PINCH!)
    const gloveGrad = ctx.createRadialGradient(
      palmCenterX - palmScale * 0.15,
      palmCenterY - palmScale * 0.15,
      palmScale * 0.1,
      palmCenterX,
      palmCenterY,
      palmScale * 1.35
    );
    if (isPinch) {
      gloveGrad.addColorStop(0, '#FFFFFF');
      gloveGrad.addColorStop(0.55, '#FFE4F0');
      gloveGrad.addColorStop(1, '#FFB8D9');
    } else {
      gloveGrad.addColorStop(0, '#FFFFFF');
      gloveGrad.addColorStop(0.62, '#FFF7F2');
      gloveGrad.addColorStop(1, '#FFE2EC');
    }

    ctx.fillStyle = gloveGrad;
    ctx.strokeStyle = gloveGrad;
    tracePalm();
    ctx.fill();
    ctx.lineWidth = palmPad;
    ctx.stroke();

    // Draw each plump finger smoothly fused into the palm (with soft upper-segment separation)
    for (const f of fingerChains) {
      // Soft comic separation along upper joints so overlapping fingers stay readable without knuckle rings
      traceFinger(f.pts.slice(1));
      ctx.strokeStyle = 'rgba(59, 35, 74, 0.18)';
      ctx.lineWidth = fingerW * f.scale + 2.4;
      ctx.stroke();

      traceFinger(f.pts);
      ctx.strokeStyle = gloveGrad;
      ctx.lineWidth = fingerW * f.scale;
      ctx.stroke();

      // Cute glossy highlight stripe along upper segment of each finger
      const tip = lm[f.pts[3]];
      const dip = lm[f.pts[2]];
      ctx.beginPath();
      ctx.moveTo(dip.x, dip.y);
      ctx.lineTo(tip.x, tip.y);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.58)';
      ctx.lineWidth = Math.max(3, fingerW * f.scale * 0.26);
      ctx.stroke();
    }

    // PASS 4: Classic Kawaii Cartoon Glove Details
    // 4a. Three adorable curved glove-back stitch lines on the palm
    ctx.strokeStyle = isPinch ? '#FF6FA5' : '#E7A9C8';
    ctx.lineWidth = Math.max(2.4, fingerW * 0.15);
    for (const knuckleIdx of [5, 9, 13]) {
      const k = lm[knuckleIdx];
      const sx = palmCenterX + (k.x - palmCenterX) * 0.18;
      const sy = palmCenterY + (k.y - palmCenterY) * 0.18;
      const ex = palmCenterX + (k.x - palmCenterX) * 0.68;
      const ey = palmCenterY + (k.y - palmCenterY) * 0.68;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
    }

    // 4b. Cute Pastel Cartoon Glove Wrist Cuff Band (oriented perpendicular to wrist -> middle MCP)
    const wrist = lm[0];
    const midMcp = lm[9];
    const handAngle = Math.atan2(midMcp.y - wrist.y, midMcp.x - wrist.x);
    const cuffW = Math.max(46, Math.min(130, palmScale * 0.78));
    const cuffH = Math.max(16, Math.min(34, fingerW * 0.95));

    ctx.save();
    ctx.translate(wrist.x, wrist.y);
    ctx.rotate(handAngle - Math.PI / 2);

    ctx.fillStyle = isPinch ? '#FF5D9E' : hoveringColor ?? '#38BDF8';
    ctx.strokeStyle = '#3B234A';
    ctx.lineWidth = Math.max(3.5, inkW * 0.72);
    this.roundRect(ctx, -cuffW / 2, -cuffH / 2, cuffW, cuffH, cuffH / 2);
    ctx.fill();
    ctx.stroke();

    // Cute golden button star dot on the wrist cuff!
    ctx.fillStyle = '#FEF08A';
    ctx.strokeStyle = '#3B234A';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(0, 0, Math.max(4.5, cuffH * 0.26), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 4c. Highlighted Glossy Cartoon Fingertip Pads on Thumb (#4) & Index (#8)
    const tipColor = isPinch ? '#FF4785' : hoveringColor ?? '#38BDF8';
    for (const tipIdx of [4, 8]) {
      const tip = lm[tipIdx];
      const padR = Math.max(7, fingerW * 0.42);
      ctx.fillStyle = tipColor;
      ctx.strokeStyle = '#3B234A';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(tip.x, tip.y, padR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Tiny glossy white sparkle dot
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(tip.x - padR * 0.3, tip.y - padR * 0.3, padR * 0.28, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4d. Elastic cartoon dash arc connecting Thumb (#4) & Index (#8) when OPEN
    if (!isPinch) {
      ctx.strokeStyle = 'rgba(255, 111, 165, 0.78)';
      ctx.lineWidth = 3;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(hand.thumbX, hand.thumbY);
      ctx.lineTo(hand.indexX, hand.indexY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.restore();
  }

  /**
   * Cute cartoon pinching glove cursor for Touch / Mouse fallback mode.
   */
  private drawCartoonFallbackHand(hand: TrackedHand, isPinch: boolean): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.translate(hand.pinchX + 18, hand.pinchY + 26);
    ctx.rotate(isPinch ? -0.25 : -0.1);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const drawShape = (strokeWidth: number, strokeStyle: string, fillStyle?: string) => {
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = strokeWidth;
      if (fillStyle) ctx.fillStyle = fillStyle;

      // Plump cartoon palm
      ctx.beginPath();
      ctx.ellipse(6, 10, 17, 15, 0.1, 0, Math.PI * 2);
      if (fillStyle) ctx.fill();
      ctx.stroke();

      // Index finger pointing toward pinch point (-18, -26)
      ctx.beginPath();
      ctx.moveTo(-2, -1);
      ctx.quadraticCurveTo(-9, -15, -17, isPinch ? -23 : -28);
      ctx.stroke();

      // Thumb curling toward pinch point
      ctx.beginPath();
      ctx.moveTo(-8, 12);
      ctx.quadraticCurveTo(-19, 4, -17, isPinch ? -20 : -11);
      ctx.stroke();

      // Curled cute fingers on the right side
      ctx.beginPath();
      ctx.arc(14, -4, 6, -Math.PI * 0.8, Math.PI * 0.4);
      ctx.stroke();
    };

    // White sticker halo + bold comic outline + cream glove fill
    drawShape(19, 'rgba(255,255,255,0.9)', 'rgba(255,255,255,0.9)');
    drawShape(14, '#3B234A', '#3B234A');
    drawShape(8, isPinch ? '#FFD9EA' : '#FFF8F4', isPinch ? '#FFD9EA' : '#FFF8F4');

    // Cute cuff at bottom of fallback glove
    ctx.fillStyle = isPinch ? '#FF5D9E' : '#38BDF8';
    ctx.strokeStyle = '#3B234A';
    ctx.lineWidth = 3;
    this.roundRect(ctx, -8, 19, 30, 11, 5.5);
    ctx.fill();
    ctx.stroke();

    ctx.restore();
  }

  private drawNoHandHint(width: number, height: number, nowMs: number): void {
    const ctx = this.ctx;
    const bob = Math.sin(nowMs * 0.005) * 4;
    const label = '👋 Raise your hand in view (OPEN → PINCH to POP!)';
    ctx.save();
    ctx.font = '800 14px "Nunito", "PingFang SC", "Microsoft YaHei", sans-serif';
    const tw = ctx.measureText(label).width;
    const pw = Math.min(width - 28, tw + 30);
    const ph = 38;
    const x = width * 0.5 - pw * 0.5;
    const y = (width < 720 ? height - 108 : height - 74) + bob;

    ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
    ctx.strokeStyle = '#FF6FA5';
    ctx.lineWidth = 3;
    this.roundRect(ctx, x, y, pw, ph, 19);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#3B234A';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, width * 0.5, y + ph * 0.5 + 0.5, pw - 16);
    ctx.restore();
  }

  private roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
  ): void {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }
}
