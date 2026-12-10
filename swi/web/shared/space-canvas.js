/**
 * Shared Conscious Atmospheric Backdrop Canvas
 * Recreates Conscious's #04070E radial cobalt depth field, pinpoint blue starfield,
 * spatial dust specks, and subtle broken orbital telemetry arcs at minimal GPU/CPU cost.
 */

const STAR_COLORS = ['#93c5fd', '#60a5fa', '#38bdf8', '#dbeafe'];

export function createSpaceBackdrop(canvas, options = {}) {
  if (!canvas) return { update: () => {}, destroy: () => {} };
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return { update: () => {}, destroy: () => {} };

  const mql = window.matchMedia('(prefers-reduced-motion: reduce)');
  let state = {
    mode: options.mode || 'standby',
    motion: options.motion || 'normal',
    paused: Boolean(options.paused),
  };

  let width = 0;
  let height = 0;
  let dpr = 1;
  let rafId = 0;
  let lastTs = performance.now();
  let phase = 0;
  let disposed = false;

  // Deterministic seeded pseudo-random stars so starfield layout stays crisp and stable
  const stars = Array.from({ length: 130 }, (_, i) => {
    const s1 = Math.sin(i * 127.1 + 31.7) * 43758.5453;
    const s2 = Math.sin(i * 269.5 + 183.3) * 43758.5453;
    const s3 = Math.sin(i * 419.2 + 91.1) * 43758.5453;
    const f1 = s1 - Math.floor(s1);
    const f2 = s2 - Math.floor(s2);
    const f3 = s3 - Math.floor(s3);
    return {
      x: f1,
      y: f2,
      r: 0.7 + f3 * 1.45,
      alpha: 0.25 + f3 * 0.55,
      color: STAR_COLORS[i % STAR_COLORS.length],
      speed: 0.002 + f3 * 0.005,
      twinkleOffset: f2 * Math.PI * 2,
    };
  });

  const specks = Array.from({ length: 34 }, (_, i) => {
    const s1 = Math.sin((i + 200) * 197.3) * 19384.2;
    const s2 = Math.sin((i + 200) * 311.7) * 28471.9;
    return {
      angle: (s1 - Math.floor(s1)) * Math.PI * 2,
      radiusFrac: 0.18 + (s2 - Math.floor(s2)) * 0.48,
      size: 1.0 + ((i % 3) * 0.45),
      dir: i % 2 === 0 ? 1 : -1,
    };
  });

  function isMotionActive() {
    if (disposed || document.hidden) return false;
    if (mql.matches || state.motion === 'reduced' || state.paused || state.mode === 'sleep') {
      return false;
    }
    return true;
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    width = canvas.clientWidth || window.innerWidth || 1;
    height = canvas.clientHeight || window.innerHeight || 1;
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    draw(0);
  }

  function draw(dtSec) {
    if (disposed || width <= 0 || height <= 0) return;

    const speedFactor = state.mode === 'analyzing' ? 1.8 : state.mode === 'focused' ? 0.25 : 1.0;
    phase += dtSec * speedFactor;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#04070e';
    ctx.fillRect(0, 0, width, height);

    // Subtle cobalt & sky depth glow matching Conscious nebulaSpecs
    const cx = width * 0.62;
    const cy = height * 0.2;
    const g1 = ctx.createRadialGradient(cx, cy, 10, cx, cy, Math.max(width, height) * 0.55);
    g1.addColorStop(0, 'rgba(37, 99, 235, 0.14)');
    g1.addColorStop(0.45, 'rgba(2, 132, 199, 0.06)');
    g1.addColorStop(1, 'rgba(4, 7, 14, 0)');
    ctx.fillStyle = g1;
    ctx.fillRect(0, 0, width, height);

    const g2 = ctx.createRadialGradient(width * 0.18, height * 0.72, 10, width * 0.18, height * 0.72, width * 0.45);
    g2.addColorStop(0, 'rgba(29, 78, 216, 0.08)');
    g2.addColorStop(1, 'rgba(4, 7, 14, 0)');
    ctx.fillStyle = g2;
    ctx.fillRect(0, 0, width, height);

    // Pinpoint starfield
    for (const star of stars) {
      const x = ((star.x + phase * star.speed) % 1) * width;
      const y = star.y * height;
      const twinkle = 0.75 + 0.25 * Math.sin(phase * 1.4 + star.twinkleOffset);
      ctx.globalAlpha = star.alpha * twinkle;
      ctx.fillStyle = star.color;
      ctx.beginPath();
      ctx.arc(x, y, star.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Drifting sky dust specks
    ctx.fillStyle = '#38bdf8';
    for (const sp of specks) {
      const a = sp.angle + phase * 0.035 * sp.dir;
      const rx = width * 0.5 + Math.cos(a) * Math.min(width, height) * sp.radiusFrac;
      const ry = height * 0.35 + Math.sin(a) * Math.min(width, height) * sp.radiusFrac * 0.65;
      ctx.globalAlpha = 0.22;
      ctx.beginPath();
      ctx.arc(rx, ry, sp.size, 0, Math.PI * 2);
      ctx.fill();
    }

    // Minimalist broken orbital telemetry arcs
    ctx.save();
    ctx.translate(width * 0.65, height * 0.22);
    const baseRadius = Math.min(width, height) * 0.42;
    const arcs = [
      { r: baseRadius * 0.72, start: phase * 0.04, span: Math.PI * 0.65, color: 'rgba(56, 189, 248, 0.12)' },
      { r: baseRadius * 0.96, start: -phase * 0.028 + 2.1, span: Math.PI * 0.52, color: 'rgba(37, 99, 235, 0.15)' },
      { r: baseRadius * 1.18, start: phase * 0.018 + 4.0, span: Math.PI * 0.75, color: 'rgba(96, 165, 250, 0.09)' },
    ];
    for (const arc of arcs) {
      ctx.globalAlpha = 1;
      ctx.strokeStyle = arc.color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(0, 0, arc.r, arc.start, arc.start + arc.span);
      ctx.stroke();
    }
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  function frame(now) {
    rafId = 0;
    if (!isMotionActive()) return;
    const dt = Math.min((now - lastTs) / 1000, 0.08);
    lastTs = now;
    draw(dt);
    rafId = requestAnimationFrame(frame);
  }

  function schedule() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    draw(0);
    if (isMotionActive()) {
      lastTs = performance.now();
      rafId = requestAnimationFrame(frame);
    }
  }

  const onVisibility = () => schedule();
  const onMqlChange = () => schedule();
  window.addEventListener('resize', resize, { passive: true });
  document.addEventListener('visibilitychange', onVisibility);
  mql.addEventListener('change', onMqlChange);

  resize();
  schedule();

  return {
    update(patch) {
      state = { ...state, ...patch };
      schedule();
    },
    destroy() {
      disposed = true;
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      document.removeEventListener('visibilitychange', onVisibility);
      mql.removeEventListener('change', onMqlChange);
    },
  };
}
