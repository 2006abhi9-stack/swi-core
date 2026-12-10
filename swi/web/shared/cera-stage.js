/**
 * Reusable Conscious Companion Agent Rig ("Cera")
 * Vector-lit implementation calibrated to Conscious's obsidian/cobalt armor geometry,
 * cursor-following dual optical irises, eyelid blinking, orbital neural halos,
 * and interactive sternum Control Core button — without WebGL GPU overhead.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

const FINISH_PALETTES = {
  obsidian: { primary: '#0b1220', primaryHi: '#182642', secondary: '#162238', trim: '#4b6587' },
  cobalt: { primary: '#0f254a', primaryHi: '#1f4482', secondary: '#17376b', trim: '#60a5fa' },
  alloy: { primary: '#263244', primaryHi: '#3d4f69', secondary: '#131c2b', trim: '#93c5fd' },
};

const MODE_CONFIGS = {
  standby: { accent: '#2563eb', glow: '#38bdf8', lidOpen: 0.88, pupilScale: 1.0, haloSpeed: 18 },
  analyzing: { accent: '#38bdf8', glow: '#7dd3fc', lidOpen: 0.52, pupilScale: 0.74, haloSpeed: 54 },
  focused: { accent: '#60a5fa', glow: '#bae6fd', lidOpen: 1.0, pupilScale: 1.24, haloSpeed: 12 },
  sleep: { accent: '#1e3a8a', glow: '#1d4ed8', lidOpen: 0.0, pupilScale: 0.9, haloSpeed: 0 },
};

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
}

function damp(current, target, lambda, dt) {
  return current + (target - current) * (1 - Math.exp(-lambda * dt));
}

export function createCeraStage(hostEl, callbacks = {}) {
  if (!hostEl) return { setState: () => {}, pulse: () => {}, destroy: () => {} };

  const mql = window.matchMedia('(prefers-reduced-motion: reduce)');
  let state = {
    mode: 'standby',
    finish: 'obsidian',
    trackCursor: true,
    motion: 'normal',
    paused: false,
    controlsOpen: false,
  };

  hostEl.classList.add('cera-stage');
  hostEl.replaceChildren();

  // Back radial halo glow behind Cera
  const aura = document.createElement('div');
  aura.className = 'cera-aura';
  aura.setAttribute('aria-hidden', 'true');
  hostEl.append(aura);

  // Orbital neural halos behind bust
  const haloWrap = document.createElement('div');
  haloWrap.className = 'cera-halos';
  haloWrap.setAttribute('aria-hidden', 'true');
  const outerHalo = document.createElement('div');
  outerHalo.className = 'cera-halo-outer';
  const innerHalo = document.createElement('div');
  innerHalo.className = 'cera-halo-inner';
  haloWrap.append(outerHalo, innerHalo);
  hostEl.append(haloWrap);

  // SVG Cera rig matching buildAgentModel.ts proportions
  const svg = svgEl('svg', {
    viewBox: '0 0 260 270',
    class: 'cera-svg',
    role: 'img',
    'aria-label': 'Interactive AI companion Cera whose optical irises follow your cursor',
  });

  const defs = svgEl('defs');

  // Dynamic gradients updated on finish/mode switch
  const armorGrad = svgEl('linearGradient', { id: 'cera-armor-grad', x1: '15%', y1: '0%', x2: '85%', y2: '100%' });
  const armorStop1 = svgEl('stop', { offset: '0%', 'stop-color': FINISH_PALETTES.obsidian.primaryHi });
  const armorStop2 = svgEl('stop', { offset: '55%', 'stop-color': FINISH_PALETTES.obsidian.primary });
  const armorStop3 = svgEl('stop', { offset: '100%', 'stop-color': '#050912' });
  armorGrad.append(armorStop1, armorStop2, armorStop3);

  const trimGrad = svgEl('linearGradient', { id: 'cera-trim-grad', x1: '0%', y1: '0%', x2: '100%', y2: '100%' });
  const trimStop1 = svgEl('stop', { offset: '0%', 'stop-color': FINISH_PALETTES.obsidian.trim });
  const trimStop2 = svgEl('stop', { offset: '100%', 'stop-color': '#1e293b' });
  trimGrad.append(trimStop1, trimStop2);

  const irisGrad = svgEl('radialGradient', { id: 'cera-iris-grad', cx: '50%', cy: '50%', r: '50%' });
  irisGrad.append(
    svgEl('stop', { offset: '0%', 'stop-color': '#010308' }),
    svgEl('stop', { offset: '26%', 'stop-color': '#e0f2fe' }),
    svgEl('stop', { offset: '42%', 'stop-color': '#38bdf8' }),
    svgEl('stop', { offset: '70%', 'stop-color': '#2563eb' }),
    svgEl('stop', { offset: '92%', 'stop-color': '#07142e' }),
    svgEl('stop', { offset: '100%', 'stop-color': '#02040a' }),
  );

  const coreGrad = svgEl('radialGradient', { id: 'cera-core-grad', cx: '45%', cy: '40%', r: '55%' });
  const coreStop1 = svgEl('stop', { offset: '0%', 'stop-color': '#e0f2fe' });
  const coreStop2 = svgEl('stop', { offset: '48%', 'stop-color': '#38bdf8' });
  const coreStop3 = svgEl('stop', { offset: '100%', 'stop-color': '#1d4ed8' });
  coreGrad.append(coreStop1, coreStop2, coreStop3);

  const visorGrad = svgEl('linearGradient', { id: 'cera-visor-grad', x1: '0%', y1: '0%', x2: '100%', y2: '100%' });
  visorGrad.append(
    svgEl('stop', { offset: '0%', 'stop-color': 'rgba(186, 230, 253, 0.16)' }),
    svgEl('stop', { offset: '45%', 'stop-color': 'rgba(37, 99, 235, 0.05)' }),
    svgEl('stop', { offset: '100%', 'stop-color': 'rgba(56, 189, 248, 0.12)' }),
  );

  // Clip paths for eyelids masking eyes cleanly
  const leftSocketClip = svgEl('clipPath', { id: 'cera-clip-eye-l' });
  leftSocketClip.append(svgEl('circle', { cx: '107', cy: '94', r: '17' }));
  const rightSocketClip = svgEl('clipPath', { id: 'cera-clip-eye-r' });
  rightSocketClip.append(svgEl('circle', { cx: '153', cy: '94', r: '17' }));

  defs.append(armorGrad, trimGrad, irisGrad, coreGrad, visorGrad, leftSocketClip, rightSocketClip);
  svg.append(defs);

  // Hover repulsor projection & shadow underneath torso
  const shadowGroup = svgEl('g', { transform: 'translate(130, 244)' });
  const shadowEllipse = svgEl('ellipse', { cx: '0', cy: '0', rx: '54', ry: '10', fill: 'rgba(1, 3, 8, 0.85)' });
  const repulsorRingOuter = svgEl('ellipse', {
    cx: '0', cy: '-12', rx: '44', ry: '7', fill: 'none', stroke: 'url(#cera-trim-grad)', 'stroke-width': '1.6', opacity: '0.78',
  });
  const repulsorRingInner = svgEl('ellipse', {
    cx: '0', cy: '-21', rx: '29', ry: '5', fill: 'none', stroke: '#38bdf8', 'stroke-width': '1.4', opacity: '0.68',
  });
  shadowGroup.append(shadowEllipse, repulsorRingOuter, repulsorRingInner);
  svg.append(shadowGroup);

  // Levitating bust group
  const hoverGroup = svgEl('g', { class: 'cera-hover-group' });

  // Torso group
  const torsoGroup = svgEl('g');

  // Shoulder pauldrons
  const leftPauldron = svgEl('path', {
    d: 'M78 156 C58 158 46 172 48 192 C58 197 72 195 82 185 Z',
    fill: 'url(#cera-armor-grad)',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.4',
  });
  const rightPauldron = svgEl('path', {
    d: 'M182 156 C202 158 214 172 212 192 C202 197 188 195 178 185 Z',
    fill: 'url(#cera-armor-grad)',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.4',
  });

  // Tapered anti-gravity chest & underside keel
  const torsoBody = svgEl('path', {
    d: 'M84 152 Q130 142 176 152 L185 176 Q178 210 130 226 Q82 210 75 176 Z',
    fill: 'url(#cera-armor-grad)',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.6',
  });

  // Bottom thruster emitter
  const thrusterGlow = svgEl('ellipse', { cx: '130', cy: '223', rx: '12', ry: '4.5', fill: '#38bdf8', opacity: '0.85' });

  // Collar energy conduit
  const collarArc = svgEl('path', {
    d: 'M98 151 Q130 163 162 151',
    fill: 'none',
    stroke: '#38bdf8',
    'stroke-width': '2.4',
    'stroke-linecap': 'round',
    opacity: '0.85',
  });

  // Neck gimbal rings
  const neckCollar = svgEl('rect', { x: '112', y: '132', width: '36', height: '20', rx: '6', fill: '#070b14' });
  const neckRing1 = svgEl('line', { x1: '110', y1: '138', x2: '150', y2: '138', stroke: 'url(#cera-trim-grad)', 'stroke-width': '2' });
  const neckRing2 = svgEl('line', { x1: '108', y1: '144', x2: '152', y2: '144', stroke: 'url(#cera-trim-grad)', 'stroke-width': '2' });

  // Chest sternum control core assembly
  const chestCoreGroup = svgEl('g', { transform: 'translate(130, 185)', class: 'cera-core-svg' });
  const chestBezel = svgEl('circle', { cx: '0', cy: '0', r: '17', fill: '#0b1220', stroke: 'url(#cera-trim-grad)', 'stroke-width': '2.2' });
  const chestHoverRing = svgEl('circle', { cx: '0', cy: '0', r: '21', fill: 'none', stroke: '#38bdf8', 'stroke-width': '1.2', opacity: '0.55' });
  const chestOrb = svgEl('circle', { cx: '0', cy: '0', r: '11.5', fill: 'url(#cera-core-grad)' });
  chestCoreGroup.append(chestHoverRing, chestBezel, chestOrb);

  torsoGroup.append(leftPauldron, rightPauldron, torsoBody, thrusterGlow, collarArc, neckCollar, neckRing1, neckRing2, chestCoreGroup);

  // Head assembly
  const headGroup = svgEl('g', { class: 'cera-head-group' });

  // Ear sensor pods
  const leftEar = svgEl('g');
  leftEar.append(
    svgEl('rect', { x: '67', y: '80', width: '11', height: '28', rx: '5', fill: 'url(#cera-trim-grad)' }),
    svgEl('circle', { cx: '69', cy: '94', r: '6', fill: 'none', stroke: '#38bdf8', 'stroke-width': '1.6' }),
  );
  const rightEar = svgEl('g');
  rightEar.append(
    svgEl('rect', { x: '182', y: '80', width: '11', height: '28', rx: '5', fill: 'url(#cera-trim-grad)' }),
    svgEl('circle', { cx: '191', cy: '94', r: '6', fill: 'none', stroke: '#38bdf8', 'stroke-width': '1.6' }),
  );

  // Inner dark optical chassis sphere
  const innerSkull = svgEl('ellipse', { cx: '130', cy: '94', rx: '54', ry: '46', fill: '#050914', stroke: '#162238', 'stroke-width': '1.2' });

  // Build single optical eye (recessed titanium socket, iris reticle, scaling pupil, catchlight, shutter lids)
  function buildEyeSvg(cx, cy, clipId) {
    const socket = svgEl('g');
    const bezel = svgEl('circle', { cx, cy, r: '19.5', fill: '#03060d', stroke: 'url(#cera-trim-grad)', 'stroke-width': '2.2' });
    const innerClipped = svgEl('g', { 'clip-path': `url(#${clipId})` });
    const sclera = svgEl('circle', { cx, cy, r: '17', fill: '#040812' });

    const pivot = svgEl('g', { transform: `translate(${cx}, ${cy})` });
    const iris = svgEl('circle', { cx: '0', cy: '0', r: '12.2', fill: 'url(#cera-iris-grad)' });
    const reticleRing = svgEl('circle', {
      cx: '0', cy: '0', r: '8.6', fill: 'none', stroke: 'rgba(186, 230, 253, 0.72)', 'stroke-width': '0.9', 'stroke-dasharray': '3 2.5',
    });
    const innerRing = svgEl('circle', { cx: '0', cy: '0', r: '5.8', fill: 'none', stroke: '#38bdf8', 'stroke-width': '1.1' });
    const pupil = svgEl('circle', { cx: '0', cy: '0', r: '4.4', fill: '#02040a' });
    const catchlight = svgEl('circle', { cx: '-4.2', cy: '-4.2', r: '2.1', fill: 'rgba(255, 255, 255, 0.92)' });
    pivot.append(iris, reticleRing, innerRing, pupil, catchlight);

    const upperLid = svgEl('rect', { x: String(cx - 19), y: String(cy - 19), width: '38', height: '2', fill: '#162238' });
    const lowerLid = svgEl('rect', { x: String(cx - 19), y: String(cy + 17), width: '38', height: '2', fill: '#162238' });
    innerClipped.append(sclera, pivot, upperLid, lowerLid);

    const rimGlint = svgEl('circle', { cx, cy, r: '17', fill: 'none', stroke: 'rgba(219, 234, 254, 0.25)', 'stroke-width': '0.8' });
    socket.append(bezel, innerClipped, rimGlint);
    return { socket, pivot, pupil, upperLid, lowerLid, innerRing, cx, cy };
  }

  const leftEye = buildEyeSvg(107, 94, 'cera-clip-eye-l');
  const rightEye = buildEyeSvg(153, 94, 'cera-clip-eye-r');

  // Curved optical visor sheen over both sockets
  const visorShield = svgEl('path', {
    d: 'M82 78 Q130 68 178 78 L175 110 Q130 118 85 110 Z',
    fill: 'url(#cera-visor-grad)',
    stroke: 'rgba(147, 197, 253, 0.28)',
    'stroke-width': '0.9',
  });

  // Sculpted upper cranial crown helmet & central crest fin
  const crownHelmet = svgEl('path', {
    d: 'M72 86 C70 46 96 28 130 28 C164 28 190 46 188 86 Q158 68 130 70 Q102 68 72 86 Z',
    fill: 'url(#cera-armor-grad)',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.6',
  });
  const crestFin = svgEl('path', {
    d: 'M125 25 L135 25 L133 65 L127 65 Z',
    fill: 'url(#cera-trim-grad)',
  });
  const crestStrip = svgEl('line', {
    x1: '130', y1: '27', x2: '130', y2: '63', stroke: '#38bdf8', 'stroke-width': '2.2', 'stroke-linecap': 'round',
  });

  // Cheek plates & chin mandible
  const leftCheek = svgEl('path', {
    d: 'M74 102 L94 114 L106 132 L82 126 Z',
    fill: 'url(#cera-armor-grad)',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.2',
  });
  const rightCheek = svgEl('path', {
    d: 'M186 102 L166 114 L154 132 L178 126 Z',
    fill: 'url(#cera-armor-grad)',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.2',
  });
  const chinPlate = svgEl('path', {
    d: 'M108 124 Q130 132 152 124 L144 139 Q130 144 116 139 Z',
    fill: '#162238',
    stroke: 'url(#cera-trim-grad)',
    'stroke-width': '1.2',
  });

  headGroup.append(leftEar, rightEar, innerSkull, leftEye.socket, rightEye.socket, visorShield, crownHelmet, crestFin, crestStrip, leftCheek, rightCheek, chinPlate);
  hoverGroup.append(torsoGroup, headGroup);
  svg.append(hoverGroup);
  hostEl.append(svg);

  // Interactive Chest Core button overlay (for crisp keyboard + mouse access, aligned with sternum orb)
  const coreButton = document.createElement('button');
  coreButton.type = 'button';
  coreButton.className = 'cera-core-btn';
  coreButton.setAttribute('aria-label', 'Open Cera Control Centre');
  coreButton.innerHTML = ''; // zero HTML string injection; add pure DOM nodes below
  const hintLine = document.createElement('span');
  hintLine.className = 'cera-core-stem';
  hintLine.setAttribute('aria-hidden', 'true');
  const hintLabel = document.createElement('span');
  hintLabel.className = 'cera-core-hint';
  hintLabel.textContent = 'Click core for Cera controls';
  coreButton.append(hintLine, hintLabel);
  hostEl.append(coreButton);

  // Animation & cursor tracking state
  let pointerClientX = null;
  let pointerClientY = null;
  let eyeOffX = 0;
  let eyeOffY = 0;
  let headOffX = 0;
  let headOffY = 0;
  let headRot = 0;
  let torsoOffX = 0;
  let currentLidOpen = MODE_CONFIGS.standby.lidOpen;
  let currentPupilScale = MODE_CONFIGS.standby.pupilScale;
  let nodImpulse = 0;
  let corePulse = 0;
  let nextBlink = 2.8;
  let blinkTimer = -1;
  let blinkAmount = 0;
  let haloAngle = 0;
  let rafId = 0;
  let lastTs = performance.now();
  let startTs = lastTs;
  let disposed = false;

  function applyFinishAndModeVisuals() {
    const pal = FINISH_PALETTES[state.finish] || FINISH_PALETTES.obsidian;
    const cfg = MODE_CONFIGS[state.mode] || MODE_CONFIGS.standby;
    armorStop1.setAttribute('stop-color', pal.primaryHi);
    armorStop2.setAttribute('stop-color', pal.primary);
    trimStop1.setAttribute('stop-color', pal.trim);

    collarArc.setAttribute('stroke', cfg.glow);
    crestStrip.setAttribute('stroke', cfg.glow);
    thrusterGlow.setAttribute('fill', cfg.glow);
    chestHoverRing.setAttribute('stroke', cfg.glow);
    repulsorRingInner.setAttribute('stroke', cfg.glow);
    leftEye.innerRing.setAttribute('stroke', cfg.glow);
    rightEye.innerRing.setAttribute('stroke', cfg.glow);

    coreStop2.setAttribute('stop-color', cfg.glow);
    coreStop3.setAttribute('stop-color', cfg.accent);
    hostEl.dataset.mode = state.mode;
    coreButton.setAttribute('aria-expanded', String(Boolean(state.controlsOpen)));
  }

  function isMotionReduced() {
    return mql.matches || state.motion === 'reduced' || state.paused;
  }

  function step(now) {
    rafId = 0;
    if (disposed || document.hidden) return;

    const dt = Math.min((now - lastTs) / 1000, 0.08);
    const elapsed = (now - startTs) / 1000;
    lastTs = now;

    const cfg = MODE_CONFIGS[state.mode] || MODE_CONFIGS.standby;
    const isAwake = state.mode !== 'sleep';
    const reduced = isMotionReduced();

    let targetEyeX = 0;
    let targetEyeY = 0;
    let targetHeadX = 0;
    let targetHeadY = 0;
    let targetHeadRot = 0;
    let targetTorsoX = 0;

    if (isAwake && state.trackCursor && pointerClientX !== null && pointerClientY !== null) {
      const rect = svg.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const cx = rect.left + rect.width * 0.5;
        const cy = rect.top + rect.height * 0.35;
        const nx = Math.max(-1, Math.min(1, (pointerClientX - cx) / Math.max(220, window.innerWidth * 0.45)));
        const ny = Math.max(-1, Math.min(1, (pointerClientY - cy) / Math.max(180, window.innerHeight * 0.45)));
        targetEyeX = nx * 5.2;
        targetEyeY = ny * 4.2;
        targetHeadX = nx * 3.6;
        targetHeadY = ny * 2.2;
        targetHeadRot = nx * 3.4;
        targetTorsoX = nx * 1.4;
      }
    } else if (isAwake && !reduced && state.mode !== 'focused') {
      // Gentle autonomous gaze scan matching Conscious AgentStage3D idle scan
      targetEyeX = Math.sin(elapsed * 0.55) * 3.2;
      targetEyeY = Math.cos(elapsed * 0.38) * 1.6;
      targetHeadX = targetEyeX * 0.5;
      targetHeadRot = targetEyeX * 0.45;
    } else if (!isAwake) {
      targetHeadY = 4.5;
    }

    nodImpulse = damp(nodImpulse, 0, 8, dt);
    corePulse = damp(corePulse, 0, 6, dt);

    const lambda = reduced ? 6 : 14;
    eyeOffX = damp(eyeOffX, targetEyeX, lambda, dt);
    eyeOffY = damp(eyeOffY, targetEyeY, lambda, dt);
    headOffX = damp(headOffX, targetHeadX, 8, dt);
    headOffY = damp(headOffY, targetHeadY + nodImpulse, 8, dt);
    headRot = damp(headRot, targetHeadRot, 8, dt);
    torsoOffX = damp(torsoOffX, targetTorsoX, 5, dt);

    // Levitation buoyancy (muted in sleep/reduced motion)
    const levScale = !isAwake ? 0 : reduced ? 0 : state.mode === 'focused' ? 0.25 : 1.0;
    const hoverY = (!isAwake ? 5 : 0) + Math.sin(elapsed * 1.45) * 4.2 * levScale;
    const hoverTilt = Math.sin(elapsed * 0.92) * 1.1 * levScale;

    hoverGroup.setAttribute('transform', `translate(0, ${hoverY.toFixed(2)}) rotate(${hoverTilt.toFixed(2)}, 130, 140)`);
    torsoGroup.setAttribute('transform', `translate(${torsoOffX.toFixed(2)}, 0)`);
    headGroup.setAttribute('transform', `translate(${headOffX.toFixed(2)}, ${headOffY.toFixed(2)}) rotate(${headRot.toFixed(2)}, 130, 100)`);

    // Move eye pivots
    leftEye.pivot.setAttribute('transform', `translate(${(leftEye.cx + eyeOffX).toFixed(2)}, ${(leftEye.cy + eyeOffY).toFixed(2)})`);
    rightEye.pivot.setAttribute('transform', `translate(${(rightEye.cx + eyeOffX).toFixed(2)}, ${(rightEye.cy + eyeOffY).toFixed(2)})`);

    // Shadow inversely scales slightly with hover height
    const shadowScale = Math.max(0.84, Math.min(1.08, 1.0 - hoverY * 0.015));
    shadowEllipse.setAttribute('rx', String((54 * shadowScale).toFixed(1)));

    // Natural blink & eyelid aperture
    if (isAwake && !reduced) {
      if (elapsed > nextBlink && blinkTimer < 0) {
        blinkTimer = 0;
        nextBlink = elapsed + 3.4 + Math.random() * 2.8;
      }
      if (blinkTimer >= 0) {
        blinkTimer += dt;
        const dur = 0.22;
        if (blinkTimer >= dur) {
          blinkAmount = 0;
          blinkTimer = -1;
        } else {
          blinkAmount = Math.sin((blinkTimer / dur) * Math.PI);
        }
      }
    } else {
      blinkAmount = 0;
    }

    currentLidOpen = damp(currentLidOpen, cfg.lidOpen, 9, dt);
    const effectiveOpen = Math.max(0, Math.min(1, currentLidOpen * (1 - blinkAmount)));
    const closedPixels = (1 - effectiveOpen) * 18.5;
    for (const eye of [leftEye, rightEye]) {
      eye.upperLid.setAttribute('height', String((2 + closedPixels).toFixed(2)));
      eye.lowerLid.setAttribute('y', String((eye.cy + 17 - closedPixels).toFixed(2)));
      eye.lowerLid.setAttribute('height', String((2 + closedPixels).toFixed(2)));
    }

    currentPupilScale = damp(currentPupilScale, cfg.pupilScale, 8, dt);
    leftEye.pupil.setAttribute('r', (4.4 * currentPupilScale).toFixed(2));
    rightEye.pupil.setAttribute('r', (4.4 * currentPupilScale).toFixed(2));

    // Halo rotations
    if (isAwake && !reduced) {
      haloAngle = (haloAngle + dt * cfg.haloSpeed) % 360;
      outerHalo.style.transform = `rotateX(68deg) rotateY(-12deg) rotateZ(${haloAngle.toFixed(1)}deg)`;
      innerHalo.style.transform = `rotateX(72deg) rotateY(15deg) rotateZ(${(-haloAngle * 1.45).toFixed(1)}deg)`;
    }

    // Core pulse glow
    const scaleBoost = 1 + corePulse * 0.14;
    chestCoreGroup.setAttribute('transform', `translate(130, 185) scale(${scaleBoost.toFixed(3)})`);

    rafId = requestAnimationFrame(step);
  }

  const onPointerMove = (e) => {
    pointerClientX = e.clientX;
    pointerClientY = e.clientY;
  };
  const onPointerLeave = () => {
    pointerClientX = null;
    pointerClientY = null;
  };
  const onVisibility = () => {
    if (!document.hidden && !rafId) {
      lastTs = performance.now();
      rafId = requestAnimationFrame(step);
    }
  };

  coreButton.addEventListener('click', () => {
    corePulse = 1.0;
    blinkTimer = 0;
    callbacks.onToggleControls?.();
  });

  svg.addEventListener('click', (e) => {
    if (e.target.closest('.cera-core-svg')) {
      corePulse = 1.0;
      blinkTimer = 0;
      callbacks.onToggleControls?.();
      return;
    }
    nodImpulse = 5.5;
    corePulse = 0.85;
    blinkTimer = 0;
    callbacks.onWakeAgent?.();
  });

  window.addEventListener('pointermove', onPointerMove, { passive: true });
  document.addEventListener('mouseleave', onPointerLeave);
  window.addEventListener('blur', onPointerLeave);
  document.addEventListener('visibilitychange', onVisibility);

  applyFinishAndModeVisuals();
  rafId = requestAnimationFrame(step);

  return {
    setState(patch) {
      state = { ...state, ...patch };
      applyFinishAndModeVisuals();
    },
    pulse() {
      nodImpulse = 4.5;
      corePulse = 1.0;
      blinkTimer = 0;
    },
    destroy() {
      disposed = true;
      if (rafId) cancelAnimationFrame(rafId);
      window.removeEventListener('pointermove', onPointerMove);
      document.removeEventListener('mouseleave', onPointerLeave);
      window.removeEventListener('blur', onPointerLeave);
      document.removeEventListener('visibilitychange', onVisibility);
    },
  };
}
