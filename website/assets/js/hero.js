// Decorative three.js hero: a felt table, a 2c 3d 4h flop, an As Kh hand and
// a few chips. Purely visual (canvas is aria-hidden); all text is real HTML.
// Loaded by main.js only when WebGL is available and motion is not reduced.
import * as THREE from '../../vendor/three/three.module.min.js';
import { SUIT_PATHS, isRed } from './suits.js';

// Felt palette shared with the site and the web app.
const PALETTE = {
  bg: 0x0c1c16,
  felt: 0x1d5a40,
  feltLine: 0x8a7434,
  rim: 0x1a1410,
  paper: '#fbfaf6',
  ink: '#1b1f24',
  red: '#c0262d',
  green: '#1d5a40',
  amber: '#e3b448',
  mint: '#2a9d8f',
};

const CARD_W = 0.92;
const CARD_H = 1.29;

export function mountHero(root) {
  const art = root.querySelector('.hero-art');
  const stage = root.querySelector('.hero-stage');
  if (!art || !stage) return;

  const canvas = document.createElement('canvas');
  canvas.className = 'hero-canvas';
  canvas.setAttribute('aria-hidden', 'true');

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'low-power' });
  } catch {
    return;
  }
  renderer.setClearColor(0x000000, 0);
  stage.appendChild(canvas);

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(PALETTE.bg, 11, 23);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 60);
  camera.position.set(0, 7.2, 9.6);
  camera.lookAt(0, 0, 0.4);

  scene.add(new THREE.HemisphereLight(0xf1f4ee, 0x0a1612, 1.1));
  const key = new THREE.DirectionalLight(0xfff1dc, 2.1);
  key.position.set(3, 9, 5);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0x8fd3c4, 0.9);
  rim.position.set(-5, 3, -7);
  scene.add(rim);

  const disposables = [];
  const track = (x) => { disposables.push(x); return x; };

  const world = new THREE.Group();
  scene.add(world);

  // ---- Table -------------------------------------------------------------
  const RX = 4.7;
  const RZ = 2.95;
  const felt = new THREE.Mesh(
    track(new THREE.CylinderGeometry(1, 1, 0.3, 96)),
    track(new THREE.MeshStandardMaterial({ color: PALETTE.felt, roughness: 0.95, metalness: 0 })),
  );
  felt.scale.set(RX, 1, RZ);
  world.add(felt);

  class Ellipse3 extends THREE.Curve {
    constructor(rx, rz, y) { super(); this.rx = rx; this.rz = rz; this.y = y; }
    getPoint(t, target = new THREE.Vector3()) {
      const a = t * Math.PI * 2;
      return target.set(Math.cos(a) * this.rx, this.y, Math.sin(a) * this.rz);
    }
  }
  const rimMesh = new THREE.Mesh(
    track(new THREE.TubeGeometry(new Ellipse3(RX + 0.08, RZ + 0.08, 0.17), 160, 0.2, 12, true)),
    track(new THREE.MeshStandardMaterial({ color: PALETTE.rim, roughness: 0.55, metalness: 0.05 })),
  );
  world.add(rimMesh);
  const line = new THREE.Mesh(
    track(new THREE.TubeGeometry(new Ellipse3(RX - 1.25, RZ - 0.85, 0.152), 128, 0.014, 4, true)),
    track(new THREE.MeshStandardMaterial({ color: PALETTE.feltLine, roughness: 1 })),
  );
  world.add(line);

  // ---- Cards -------------------------------------------------------------
  const cardGeom = track(roundedRectGeometry(CARD_W, CARD_H, 0.08));
  const backTex = track(canvasTexture(drawCardBack()));
  const backMat = track(new THREE.MeshStandardMaterial({ map: backTex, roughness: 0.7 }));

  function makeCard(code) {
    const tex = track(canvasTexture(drawCardFace(code)));
    const front = new THREE.Mesh(cardGeom, track(new THREE.MeshStandardMaterial({ map: tex, roughness: 0.6 })));
    const back = new THREE.Mesh(cardGeom, backMat);
    back.rotation.y = Math.PI;
    back.position.z = -0.002;
    const g = new THREE.Group();
    g.add(front, back);
    return g;
  }

  const floaters = [];
  ['2c', '3d', '4h'].forEach((code, i) => {
    const c = makeCard(code);
    c.rotation.x = -Math.PI / 2;
    c.rotation.z = (i - 1) * -0.04;
    c.position.set((i - 1) * 1.08 - 0.55, 0.16 + i * 0.001, -0.95);
    world.add(c);
  });
  // Two face-down cards for the turn and river that are not dealt yet.
  [0, 1].forEach((i) => {
    const c = makeCard('2c');
    c.rotation.x = Math.PI / 2;
    c.rotation.z = 0.05 * (i ? 1 : -1);
    c.position.set(1.55 + i * 1.0, 0.16, -0.95);
    world.add(c);
  });

  const hand = new THREE.Group();
  hand.position.set(0.35, 0.95, 2.45);
  world.add(hand);
  [['As', -0.36, 0.13], ['Kh', 0.36, -0.13]].forEach(([code, x, rz]) => {
    const c = makeCard(code);
    c.position.set(x, 0, x * 0.05);
    c.rotation.set(-0.55, 0, rz);
    hand.add(c);
  });
  floaters.push({ obj: hand, base: hand.position.clone(), rot: hand.rotation.clone(), amp: 0.09, speed: 0.75, phase: 0 });

  // ---- Chips -------------------------------------------------------------
  const chipGeom = track(new THREE.CylinderGeometry(0.36, 0.36, 0.085, 36));
  const chipMats = {};
  const chipColors = { paper: [PALETTE.paper, PALETTE.green], amber: [PALETTE.amber, PALETTE.paper], ink: [PALETTE.ink, PALETTE.amber], mint: [PALETTE.mint, PALETTE.paper] };
  for (const [name, [base, accent]] of Object.entries(chipColors)) {
    const side = track(canvasTexture(drawChipSide(base, accent)));
    const top = track(canvasTexture(drawChipTop(base, accent)));
    chipMats[name] = [
      track(new THREE.MeshStandardMaterial({ map: side, roughness: 0.45 })),
      track(new THREE.MeshStandardMaterial({ map: top, roughness: 0.45 })),
      track(new THREE.MeshStandardMaterial({ map: top, roughness: 0.45 })),
    ];
  }
  const chip = (color) => new THREE.Mesh(chipGeom, chipMats[color]);

  function stack(colors, x, z) {
    colors.forEach((color, i) => {
      const m = chip(color);
      m.position.set(x + Math.sin(i * 2.1) * 0.02, 0.2 + i * 0.088, z + Math.cos(i * 1.7) * 0.02);
      m.rotation.y = i * 0.7;
      world.add(m);
    });
  }
  stack(['amber', 'amber', 'amber', 'amber', 'amber', 'amber'], -3.0, 0.55);
  stack(['ink', 'ink', 'ink', 'paper', 'paper'], -2.25, 1.15);
  stack(['mint', 'mint', 'mint', 'mint'], 2.75, 1.05);

  [
    ['paper', 1.55, 1.95, 1.2, 0.9],
    ['amber', 2.4, 2.05, 0.2, 1.6],
    ['ink', -1.9, 2.15, 0.6, 2.4],
    ['mint', -2.9, 1.6, -0.4, 3.3],
    ['amber', 0.9, 2.2, -0.9, 4.1],
  ].forEach(([color, x, y, z, phase]) => {
    const m = chip(color);
    m.position.set(x, y, z);
    m.rotation.set(0.9 + phase * 0.1, phase, 0.3);
    world.add(m);
    floaters.push({ obj: m, base: m.position.clone(), rot: m.rotation.clone(), amp: 0.14, speed: 0.6 + phase * 0.05, phase, spin: 0.25 });
  });

  // ---- Layout, input and loop ---------------------------------------------
  let width = 1;
  let height = 1;
  const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  let scrollF = 0;

  function layout() {
    const r = root.getBoundingClientRect();
    const a = art.getBoundingClientRect();
    width = Math.max(1, Math.round(r.width));
    height = Math.max(1, Math.round(r.height));
    const dpr = Math.min(window.devicePixelRatio || 1, width < 640 ? 1.5 : 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    const px = a.left - r.left + a.width / 2;
    const py = a.top - r.top + a.height / 2;
    camera.setViewOffset(width, height, width / 2 - px, height / 2 - py, width, height);
    camera.updateProjectionMatrix();
    // Fit the table into the art box.
    const dist = camera.position.length();
    const pxPerUnit = height / (2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    const s = Math.min((0.88 * a.width) / (10.2 * pxPerUnit), (0.9 * a.height) / (6.6 * pxPerUnit));
    world.scale.setScalar(Math.max(0.3, s));
  }

  let running = false;
  let visible = true;
  let raf = 0;
  const t0 = performance.now();

  function frame() {
    raf = 0;
    const t = (performance.now() - t0) / 1000;
    pointer.x += (pointer.tx - pointer.x) * 0.06;
    pointer.y += (pointer.ty - pointer.y) * 0.06;
    world.rotation.y = pointer.x * 0.14;
    world.rotation.x = pointer.y * 0.05 + scrollF * 0.12;
    world.position.y = -scrollF * 0.9;
    for (const f of floaters) {
      f.obj.position.y = f.base.y + Math.sin(t * f.speed + f.phase) * f.amp;
      f.obj.rotation.x = f.rot.x + Math.sin(t * 0.5 + f.phase) * 0.06;
      f.obj.rotation.z = f.rot.z + Math.cos(t * 0.45 + f.phase) * 0.05;
      if (f.spin) f.obj.rotation.y = f.rot.y + t * f.spin;
    }
    renderer.render(scene, camera);
    if (running) raf = requestAnimationFrame(frame);
  }

  function setRunning(next) {
    const want = next && visible && !document.hidden;
    if (want === running) return;
    running = want;
    if (running) { if (!raf) raf = requestAnimationFrame(frame); }
    else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }

  const onPointer = (e) => {
    const r = root.getBoundingClientRect();
    pointer.tx = Math.max(-1, Math.min(1, ((e.clientX - r.left) / r.width) * 2 - 1));
    pointer.ty = Math.max(-1, Math.min(1, ((e.clientY - r.top) / r.height) * 2 - 1));
  };
  const onLeave = () => { pointer.tx = 0; pointer.ty = 0; };
  const onScroll = () => {
    const h = root.offsetHeight || 1;
    scrollF = Math.max(0, Math.min(1, window.scrollY / h));
  };
  const onVisibility = () => setRunning(true);

  root.addEventListener('pointermove', onPointer, { passive: true });
  root.addEventListener('pointerleave', onLeave, { passive: true });
  window.addEventListener('scroll', onScroll, { passive: true });
  document.addEventListener('visibilitychange', onVisibility);

  const ro = new ResizeObserver(() => { layout(); if (!running) renderer.render(scene, camera); });
  ro.observe(root);
  const io = new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
    setRunning(true);
  });
  io.observe(root);

  layout();
  onScroll();
  frame();
  root.dataset.mode = 'webgl';
  requestAnimationFrame(() => root.classList.add('is-3d'));
  setRunning(true);

  function teardown() {
    setRunning(false);
    ro.disconnect();
    io.disconnect();
    root.removeEventListener('pointermove', onPointer);
    root.removeEventListener('pointerleave', onLeave);
    window.removeEventListener('scroll', onScroll);
    document.removeEventListener('visibilitychange', onVisibility);
    disposables.forEach((d) => d.dispose());
    renderer.dispose();
  }
  window.addEventListener('pagehide', (e) => { if (!e.persisted) teardown(); }, { once: true });
  return teardown;
}

// ---- Geometry and textures ------------------------------------------------

function roundedRectGeometry(w, h, r) {
  const s = new THREE.Shape();
  const x = -w / 2;
  const y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  const g = new THREE.ShapeGeometry(s, 4);
  const pos = g.attributes.position;
  const uv = g.attributes.uv;
  for (let i = 0; i < pos.count; i += 1) {
    uv.setXY(i, (pos.getX(i) - x) / w, (pos.getY(i) - y) / h);
  }
  return g;
}

function canvasTexture(cnv) {
  const t = new THREE.CanvasTexture(cnv);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return [c, c.getContext('2d')];
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawSuit(ctx, suit, cx, cy, size) {
  ctx.save();
  ctx.translate(cx - size / 2, cy - size / 2);
  ctx.scale(size / 100, size / 100);
  ctx.fill(new Path2D(SUIT_PATHS[suit]));
  ctx.restore();
}

function drawCardFace(code) {
  const [c, ctx] = makeCanvas(256, 359);
  const rank = code[0] === 'T' ? '10' : code[0];
  const suit = code[1];
  ctx.fillStyle = PALETTE.paper;
  roundRect(ctx, 0, 0, 256, 359, 22);
  ctx.fill();
  ctx.strokeStyle = '#dedbd2';
  ctx.lineWidth = 4;
  roundRect(ctx, 2, 2, 252, 355, 20);
  ctx.stroke();
  ctx.fillStyle = isRed(suit) ? PALETTE.red : PALETTE.ink;
  ctx.font = '700 64px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(rank, 44, 74);
  drawSuit(ctx, suit, 44, 110, 40);
  drawSuit(ctx, suit, 128, 196, 120);
  ctx.save();
  ctx.translate(256, 359);
  ctx.rotate(Math.PI);
  ctx.fillText(rank, 44, 74);
  drawSuit(ctx, suit, 44, 110, 40);
  ctx.restore();
  return c;
}

function drawCardBack() {
  const [c, ctx] = makeCanvas(256, 359);
  ctx.fillStyle = PALETTE.paper;
  roundRect(ctx, 0, 0, 256, 359, 22);
  ctx.fill();
  ctx.fillStyle = PALETTE.green;
  roundRect(ctx, 14, 14, 228, 331, 12);
  ctx.fill();
  ctx.save();
  roundRect(ctx, 14, 14, 228, 331, 12);
  ctx.clip();
  ctx.strokeStyle = 'rgba(143, 224, 181, 0.32)';
  ctx.lineWidth = 3;
  for (let i = -400; i < 400; i += 26) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + 359, 359); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i + 359, 0); ctx.lineTo(i, 359); ctx.stroke();
  }
  ctx.restore();
  ctx.strokeStyle = PALETTE.amber;
  ctx.lineWidth = 4;
  roundRect(ctx, 24, 24, 208, 311, 8);
  ctx.stroke();
  return c;
}

function drawChipSide(base, accent) {
  const [c, ctx] = makeCanvas(256, 32);
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 256, 32);
  ctx.fillStyle = accent;
  for (let i = 0; i < 8; i += 1) ctx.fillRect(i * 32 + 9, 0, 14, 32);
  return c;
}

function drawChipTop(base, accent) {
  const [c, ctx] = makeCanvas(128, 128);
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 128, 128);
  ctx.fillStyle = accent;
  for (let i = 0; i < 8; i += 1) {
    ctx.save();
    ctx.translate(64, 64);
    ctx.rotate((i / 8) * Math.PI * 2);
    ctx.fillRect(-7, -64, 14, 16);
    ctx.restore();
  }
  ctx.strokeStyle = accent;
  ctx.lineWidth = 3;
  ctx.setLineDash([6, 6]);
  ctx.beginPath(); ctx.arc(64, 64, 34, 0, Math.PI * 2); ctx.stroke();
  return c;
}
