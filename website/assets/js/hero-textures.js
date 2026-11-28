// Procedural canvas textures for the hero scene: felt (colour, normal and
// roughness), the card atlas, the chip mask and the dealer button. Everything
// is drawn at load time, so the scene needs no image downloads.
import * as THREE from '../../vendor/three/three.module.min.js';
import { SUIT_PATHS, isRed } from './suits.js';

// Felt palette shared with the site and the web app (see --gold, --card-* etc.
// in style.css).
export const PALETTE = {
  felt: '#1d5a40',
  feltDeep: '#174a35',
  gold: '#e3b448',
  goldLight: '#f4d27a',
  paper: '#fbfaf6',
  ink: '#1b1f24',
  red: '#c0262d',
  mint: '#2a9d8f',
  rail: '#1a1410',
};

const FONT = '700 {s}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  // CPU-backed: the canvas is uploaded to WebGL once, and a GPU-backed 2D
  // canvas would need a read-back (a pipeline stall) for that upload.
  return [c, c.getContext('2d', { willReadFrequently: true })];
}

function colorTexture(canvas, anisotropy) {
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = anisotropy;
  return t;
}

function dataTexture(canvas, anisotropy, repeat) {
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.NoColorSpace; // normal / roughness / mask data is linear
  t.anisotropy = anisotropy;
  if (repeat) {
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repeat[0], repeat[1]);
  }
  return t;
}

// Small deterministic PRNG so the felt looks the same on every load.
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- Felt -----------------------------------------------------------------

// The felt top is a unit CircleGeometry laid flat and scaled to (rx, rz), so
// world (x, z) maps to canvas pixel ((x / rx + 1) / 2 * W, (z / rz + 1) / 2 * H).
export function feltTextures({ rx, rz, line, anisotropy }) {
  const W = 1024;
  const H = Math.round(W * (rz / rx));
  const rand = rng(7);

  // Colour: flat felt with soft, low-frequency mottling and the printed
  // betting line. Everything printed here lies exactly on the cloth.
  const [c, ctx] = makeCanvas(W, H);
  ctx.fillStyle = PALETTE.felt;
  ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 260; i += 1) {
    const x = rand() * W;
    const y = rand() * H;
    const r = 30 + rand() * 120;
    const light = rand() > 0.5;
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, light ? 'rgba(120, 200, 150, 0.035)' : 'rgba(0, 20, 10, 0.05)');
    g.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = g;
    ctx.fillRect(x - r, y - r, r * 2, r * 2);
  }
  const ellipse = (a, b, width, style) => {
    ctx.beginPath();
    ctx.ellipse(W / 2, H / 2, (a / rx) * (W / 2), (b / rz) * (H / 2), 0, 0, Math.PI * 2);
    ctx.lineWidth = width;
    ctx.strokeStyle = style;
    ctx.stroke();
  };
  ellipse(line.a, line.b, 3.2, 'rgba(227, 180, 72, 0.5)');
  ellipse(line.a - 0.09, line.b - 0.09, 1.2, 'rgba(227, 180, 72, 0.22)');
  const map = colorTexture(c, anisotropy);

  // Detail tile: a fibre height field, turned into a normal map and a
  // roughness map. Tiled many times across the cloth.
  const S = 256;
  const h = new Float32Array(S * S);
  for (let i = 0; i < h.length; i += 1) h[i] = rand();
  // Short horizontal and vertical streaks read as woven fibres.
  for (let k = 0; k < 900; k += 1) {
    const x0 = Math.floor(rand() * S);
    const y0 = Math.floor(rand() * S);
    const len = 3 + Math.floor(rand() * 7);
    const horiz = rand() > 0.5;
    const v = 0.6 + rand() * 0.4;
    for (let j = 0; j < len; j += 1) {
      const x = (x0 + (horiz ? j : 0)) % S;
      const y = (y0 + (horiz ? 0 : j)) % S;
      h[y * S + x] = Math.max(h[y * S + x], v);
    }
  }
  const at = (x, y) => h[((y + S) % S) * S + ((x + S) % S)];
  const [nc, nctx] = makeCanvas(S, S);
  const [rc, rctx] = makeCanvas(S, S);
  const nImg = nctx.createImageData(S, S);
  const rImg = rctx.createImageData(S, S);
  for (let y = 0; y < S; y += 1) {
    for (let x = 0; x < S; x += 1) {
      // Slight blur, then central differences for the slope.
      const dx = (at(x + 1, y) - at(x - 1, y)) * 0.5 + (at(x + 1, y + 1) - at(x - 1, y + 1)) * 0.25;
      const dy = (at(x, y + 1) - at(x, y - 1)) * 0.5 + (at(x + 1, y + 1) - at(x + 1, y - 1)) * 0.25;
      let nx = -dx * 1.4;
      let ny = -dy * 1.4;
      const inv = 1 / Math.hypot(nx, ny, 1);
      nx *= inv; ny *= inv;
      const nz = inv;
      const o = (y * S + x) * 4;
      nImg.data[o] = (nx * 0.5 + 0.5) * 255;
      nImg.data[o + 1] = (ny * 0.5 + 0.5) * 255;
      nImg.data[o + 2] = (nz * 0.5 + 0.5) * 255;
      nImg.data[o + 3] = 255;
      const r = 0.84 + at(x, y) * 0.16; // roughnessMap reads the green channel
      rImg.data[o] = rImg.data[o + 1] = rImg.data[o + 2] = r * 255;
      rImg.data[o + 3] = 255;
    }
  }
  nctx.putImageData(nImg, 0, 0);
  rctx.putImageData(rImg, 0, 0);
  const rep = [Math.round(rx * 3.2), Math.round(rz * 3.2)];
  return {
    map,
    normalMap: dataTexture(nc, anisotropy, rep),
    roughnessMap: dataTexture(rc, anisotropy, rep),
  };
}

// ---- Cards ----------------------------------------------------------------

export const ATLAS = { cols: 4, rows: 2, cellW: 256, cellH: 358 };
export const CARD_CELLS = { '2c': 0, '3d': 1, '4h': 2, As: 3, Kh: 4, back: 5, edge: 6 };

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

function drawFace(ctx, code, w, h) {
  const rank = code[0] === 'T' ? '10' : code[0];
  const suit = code[1];
  ctx.fillStyle = PALETTE.paper;
  roundRect(ctx, 0, 0, w, h, 22);
  ctx.fill();
  ctx.strokeStyle = '#dedbd2';
  ctx.lineWidth = 4;
  roundRect(ctx, 2, 2, w - 4, h - 4, 20);
  ctx.stroke();
  ctx.fillStyle = isRed(suit) ? PALETTE.red : PALETTE.ink;
  ctx.font = FONT.replace('{s}', '64');
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  const corner = () => {
    ctx.fillText(rank, 44, 74);
    drawSuit(ctx, suit, 44, 110, 40);
  };
  corner();
  drawSuit(ctx, suit, w / 2, h / 2 + 16, 118);
  ctx.save();
  ctx.translate(w, h);
  ctx.rotate(Math.PI);
  corner();
  ctx.restore();
}

function drawBack(ctx, w, h) {
  // Paper border, ink field, gold lattice: reads as a card back on green felt.
  ctx.fillStyle = PALETTE.paper;
  roundRect(ctx, 0, 0, w, h, 22);
  ctx.fill();
  ctx.fillStyle = PALETTE.ink;
  roundRect(ctx, 13, 13, w - 26, h - 26, 12);
  ctx.fill();
  ctx.save();
  roundRect(ctx, 13, 13, w - 26, h - 26, 12);
  ctx.clip();
  ctx.strokeStyle = 'rgba(227, 180, 72, 0.42)';
  ctx.lineWidth = 2.5;
  for (let i = -400; i < 400; i += 22) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + h, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i + h, 0); ctx.lineTo(i, h); ctx.stroke();
  }
  ctx.restore();
  ctx.strokeStyle = PALETTE.gold;
  ctx.lineWidth = 4;
  roundRect(ctx, 22, 22, w - 44, h - 44, 8);
  ctx.stroke();
  ctx.fillStyle = PALETTE.ink;
  ctx.beginPath();
  ctx.ellipse(w / 2, h / 2, 34, 34, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = PALETTE.gold;
  drawSuit(ctx, 's', w / 2, h / 2, 40);
}

// The side of the deck: many paper edges.
function drawEdge(ctx, w, h) {
  ctx.fillStyle = '#ece8dd';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = 'rgba(80, 70, 50, 0.18)';
  for (let y = 0; y < h; y += 5) ctx.fillRect(0, y, w, 1.5);
}

export function cardAtlas(anisotropy) {
  const { cols, rows, cellW, cellH } = ATLAS;
  const [c, ctx] = makeCanvas(cols * cellW, rows * cellH);
  // Paper under everything, so mipmaps never bleed dark into card edges.
  ctx.fillStyle = PALETTE.paper;
  ctx.fillRect(0, 0, c.width, c.height);
  for (const [code, i] of Object.entries(CARD_CELLS)) {
    ctx.save();
    ctx.translate((i % cols) * cellW, Math.floor(i / cols) * cellH);
    if (code === 'back') drawBack(ctx, cellW, cellH);
    else if (code === 'edge') drawEdge(ctx, cellW, cellH);
    else drawFace(ctx, code, cellW, cellH);
    ctx.restore();
  }
  return colorTexture(c, anisotropy);
}

// ---- Chips ----------------------------------------------------------------

// Mask atlas for the chip shader: the top 512 x 512 is the face, the bottom
// 512 x 128 strip is the edge band. Red = accent inlay, green = shallow groove.
// Edge inserts and face spots share angles so they line up around the rim.
export const CHIP_SPOTS = 8;
export const CHIP_FACE_V = 0.2; // the face occupies v in [0.2, 1]

export function chipMask(anisotropy) {
  const [c, ctx] = makeCanvas(512, 640);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, 512, 640);
  ctx.globalCompositeOperation = 'lighter';
  const R = 256;
  const cx = 256;
  const cy = 256;
  const red = '#ff0000';
  const green = '#00ff00';
  // Face: rim spots (canvas angle is the negated geometry angle, see hero.js)
  for (let k = 0; k < CHIP_SPOTS; k += 1) {
    const a = -((k + 0.5) / CHIP_SPOTS) * Math.PI * 2;
    const half = (Math.PI / CHIP_SPOTS) * 0.42;
    ctx.beginPath();
    ctx.arc(cx, cy, R, a - half, a + half);
    ctx.arc(cx, cy, R * 0.78, a + half, a - half, true);
    ctx.closePath();
    ctx.fillStyle = red;
    ctx.fill();
  }
  // Groove around the inlay, and the inlay ring itself.
  ctx.lineWidth = 7;
  ctx.strokeStyle = green;
  ctx.beginPath(); ctx.arc(cx, cy, R * 0.74, 0, Math.PI * 2); ctx.stroke();
  ctx.lineWidth = 6;
  ctx.strokeStyle = red;
  ctx.setLineDash([16, 13]);
  ctx.beginPath(); ctx.arc(cx, cy, R * 0.55, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(0, 120, 0, 1)';
  ctx.beginPath(); ctx.arc(cx, cy, R * 0.42, 0, Math.PI * 2); ctx.fill();
  // Edge band: inserts centred on the same angles as the face spots.
  for (let k = 0; k < CHIP_SPOTS; k += 1) {
    const u = (k + 0.5) / CHIP_SPOTS;
    const wpx = (512 / CHIP_SPOTS) * 0.42;
    ctx.fillStyle = red;
    ctx.fillRect(u * 512 - wpx, 512, wpx * 2, 128);
  }
  ctx.fillStyle = 'rgba(0, 90, 0, 1)';
  ctx.fillRect(0, 512, 512, 10);
  ctx.fillRect(0, 630, 512, 10);
  ctx.globalCompositeOperation = 'source-over';
  return dataTexture(c, anisotropy);
}

// ---- Dealer button -----------------------------------------------------------

export function dealerButton(anisotropy) {
  const [c, ctx] = makeCanvas(256, 256);
  ctx.fillStyle = PALETTE.paper;
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 6;
  ctx.beginPath(); ctx.arc(128, 128, 104, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = PALETTE.ink;
  ctx.font = FONT.replace('{s}', '132');
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('D', 128, 136);
  return colorTexture(c, anisotropy);
}
