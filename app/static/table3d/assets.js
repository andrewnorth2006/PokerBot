// Procedural canvas textures for the table: card atlas, chip mask, felt colour and fibre normals.
// Nothing is downloaded; every texture is drawn once and shared.
import * as THREE from 'three';

export const SANS = '"Source Sans Pro", "Source Sans 3", system-ui, -apple-system, "Segoe UI", sans-serif';
export const RANKS = '23456789TJQKA';
export const SUIT_ORDER = 'cdhs';
// Atlas cell index = rank-major, suits c/d/h/s (the same order as app/core.py CARDS); 52 is the back.
export const ATLAS = {cols: 14, rows: 4, back: 52, cellW: 192, cellH: 272};
export const cardIndex = card => RANKS.indexOf(card[0]) * 4 + SUIT_ORDER.indexOf(card[1]);

function canvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return [c, c.getContext('2d')];
}

// Suit shapes as vector paths in a unit box centred on 0,0 (y down), so pips stay crisp at any size.
function suitPath(ctx, suit, x, y, s) {
  ctx.save(); ctx.translate(x, y); ctx.scale(s, s); ctx.beginPath();
  if (suit === 'd') {
    ctx.moveTo(0, -.5); ctx.quadraticCurveTo(.18, -.22, .38, 0); ctx.quadraticCurveTo(.18, .22, 0, .5);
    ctx.quadraticCurveTo(-.18, .22, -.38, 0); ctx.quadraticCurveTo(-.18, -.22, 0, -.5);
  } else if (suit === 'h') {
    ctx.moveTo(0, .46); ctx.bezierCurveTo(-.2, .26, -.5, .06, -.46, -.18); ctx.bezierCurveTo(-.43, -.42, -.12, -.5, 0, -.26);
    ctx.bezierCurveTo(.12, -.5, .43, -.42, .46, -.18); ctx.bezierCurveTo(.5, .06, .2, .26, 0, .46);
  } else if (suit === 's') {
    ctx.moveTo(0, -.5); ctx.bezierCurveTo(.2, -.28, .5, -.1, .46, .12); ctx.bezierCurveTo(.43, .32, .16, .36, .04, .2);
    ctx.quadraticCurveTo(.08, .4, .2, .5); ctx.lineTo(-.2, .5); ctx.quadraticCurveTo(-.08, .4, -.04, .2);
    ctx.bezierCurveTo(-.16, .36, -.43, .32, -.46, .12); ctx.bezierCurveTo(-.5, -.1, -.2, -.28, 0, -.5);
  } else {
    ctx.arc(0, -.24, .2, 0, Math.PI * 2); ctx.moveTo(-.03, .06);
    ctx.arc(-.23, .06, .2, 0, Math.PI * 2); ctx.moveTo(.43, .06);
    ctx.arc(.23, .06, .2, 0, Math.PI * 2);
    ctx.moveTo(-.05, .05); ctx.quadraticCurveTo(-.02, .38, -.18, .5); ctx.lineTo(.18, .5); ctx.quadraticCurveTo(.02, .38, .05, .05);
  }
  ctx.closePath(); ctx.restore(); ctx.fill();
}

function drawFace(ctx, card, w, h) {
  const [rank, suit] = card;
  const ink = 'dh'.includes(suit) ? '#b3262d' : '#1b1f24';
  const label = rank === 'T' ? '10' : rank;
  ctx.fillStyle = '#f7f3e8'; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(27, 31, 36, .14)'; ctx.lineWidth = 3; ctx.strokeRect(10, 10, w - 20, h - 20);
  ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  const index = () => {
    ctx.font = `700 ${label.length > 1 ? 50 : 58}px ${SANS}`;
    ctx.fillText(label, 36, 68);
    suitPath(ctx, suit, 36, 98, 36);
  };
  index();
  ctx.save(); ctx.translate(w, h); ctx.rotate(Math.PI); index(); ctx.restore();
  if ('JQK'.includes(rank)) {         // court cards: a framed panel with the rank set large
    ctx.strokeStyle = ink; ctx.globalAlpha = .55; ctx.lineWidth = 3; ctx.strokeRect(62, 58, w - 124, h - 116); ctx.globalAlpha = 1;
    ctx.font = `700 92px ${SANS}`; ctx.fillText(rank, w / 2, h / 2 + 4);
    suitPath(ctx, suit, w / 2, h / 2 + 52, 52);
  } else {
    suitPath(ctx, suit, w / 2, h / 2, rank === 'A' ? 120 : 92);
  }
}

function drawBack(ctx, w, h) {
  ctx.fillStyle = '#0e231b'; ctx.fillRect(0, 0, w, h);
  ctx.save(); ctx.beginPath(); ctx.rect(22, 22, w - 44, h - 44); ctx.clip();
  ctx.strokeStyle = 'rgba(227, 180, 72, .3)'; ctx.lineWidth = 2;
  for (let i = -h; i < w + h; i += 18) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + h, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i, h); ctx.lineTo(i + h, 0); ctx.stroke();
  }
  ctx.restore();
  ctx.strokeStyle = '#e3b448'; ctx.lineWidth = 6; ctx.strokeRect(20, 20, w - 40, h - 40);
  ctx.fillStyle = '#0e231b'; ctx.beginPath(); ctx.arc(w / 2, h / 2, 40, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#e3b448'; ctx.lineWidth = 3; ctx.stroke();
  ctx.fillStyle = '#e3b448'; suitPath(ctx, 's', w / 2, h / 2, 46);
}

export function cardAtlas(maxAnisotropy) {
  const {cols, rows, cellW, cellH} = ATLAS;
  const [c, ctx] = canvas(cols * cellW, rows * cellH);
  ctx.fillStyle = '#f7f3e8'; ctx.fillRect(0, 0, c.width, c.height);
  for (const rank of RANKS) for (const suit of SUIT_ORDER) {
    const i = cardIndex(rank + suit);
    ctx.save(); ctx.translate((i % cols) * cellW, Math.floor(i / cols) * cellH);
    drawFace(ctx, rank + suit, cellW, cellH); ctx.restore();
  }
  ctx.save(); ctx.translate((ATLAS.back % cols) * cellW, Math.floor(ATLAS.back / cols) * cellH);
  drawBack(ctx, cellW, cellH); ctx.restore();
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = Math.min(8, maxAnisotropy);
  return texture;
}

// Chip mask atlas, linear data: R = denomination colour weight (0 = white inlay), G = shading.
// Top 512x512 is the face, bottom 512x128 is the edge strip (see chipGeometry in table3d.js).
export function chipMask() {
  const [c, ctx] = canvas(512, 640);
  const rgb = (r, g) => `rgb(${r * 255 | 0},${g * 255 | 0},0)`;
  ctx.fillStyle = rgb(1, 1); ctx.fillRect(0, 0, 512, 640);
  const cx = 256, cy = 256;
  ctx.fillStyle = rgb(0, 1);                         // six edge inlays
  for (let i = 0; i < 6; i++) {
    ctx.save(); ctx.translate(cx, cy); ctx.rotate(i * Math.PI / 3);
    ctx.fillRect(-34, -256, 68, 52); ctx.restore();
  }
  ctx.strokeStyle = rgb(0, .96); ctx.lineWidth = 10;   // inlay ring and centre disc
  ctx.beginPath(); ctx.arc(cx, cy, 150, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = rgb(1, .9); ctx.beginPath(); ctx.arc(cx, cy, 128, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = rgb(0, .9); ctx.lineWidth = 4; ctx.setLineDash([14, 12]);
  ctx.beginPath(); ctx.arc(cx, cy, 108, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  const rim = ctx.createRadialGradient(cx, cy, 236, cx, cy, 256);   // soft rounded rim
  rim.addColorStop(0, 'rgba(0,0,0,0)'); rim.addColorStop(1, 'rgba(0,0,0,.5)');
  ctx.globalCompositeOperation = 'multiply'; ctx.fillStyle = rim; ctx.fillRect(0, 0, 512, 512);
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = rgb(1, .92); ctx.fillRect(0, 512, 512, 128);      // edge: colour with six inlay blocks
  ctx.fillStyle = rgb(0, .92);
  for (let i = 0; i < 6; i++) ctx.fillRect((i + .5) * 512 / 6 - 22, 512, 44, 128);
  const edge = ctx.createLinearGradient(0, 512, 0, 640);
  edge.addColorStop(0, 'rgba(0,0,0,.45)'); edge.addColorStop(.25, 'rgba(0,0,0,0)');
  edge.addColorStop(.75, 'rgba(0,0,0,0)'); edge.addColorStop(1, 'rgba(0,0,0,.45)');
  ctx.globalCompositeOperation = 'multiply'; ctx.fillStyle = edge; ctx.fillRect(0, 512, 512, 128);
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.NoColorSpace;
  return texture;
}

export function feltColor(rx, rz) {
  const [c, ctx] = canvas(1024, 1024);
  const w = 1024;
  const g = ctx.createRadialGradient(w / 2, w / 2, 40, w / 2, w / 2, w / 2);
  g.addColorStop(0, '#1d7a4f'); g.addColorStop(.7, '#13633f'); g.addColorStop(1, '#0b4429');
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, w);
  ctx.strokeStyle = 'rgba(227, 180, 72, .32)'; ctx.lineWidth = 3;   // betting line
  ctx.beginPath(); ctx.arc(w / 2, w / 2, w * .37, 0, Math.PI * 2); ctx.stroke();
  ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(w / 2, w / 2, w * .385, 0, Math.PI * 2); ctx.stroke();
  ctx.save(); ctx.translate(w / 2, w * .3); ctx.scale(rz / rx, 1);   // undo the ellipse stretch
  ctx.fillStyle = 'rgba(227, 180, 72, .2)'; ctx.font = `700 64px ${SANS}`; ctx.textAlign = 'center';
  ctx.fillText('PokerBot', 0, 0); ctx.restore();
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

// Tileable fibre height field -> tangent-space normal map (linear) and a roughness map.
export function fibreMaps(size = 256, seed = 7) {
  let s = seed;
  const rand = () => (s = (s * 16807) % 2147483647) / 2147483647;
  const height = new Float32Array(size * size);
  for (let k = 0; k < 2600; k++) {                  // short random fibres
    let x = rand() * size, y = rand() * size;
    const a = rand() * Math.PI * 2, len = 4 + rand() * 10, amp = .4 + rand() * .6;
    for (let t = 0; t < len; t++) {
      const i = ((Math.floor(y) % size + size) % size) * size + ((Math.floor(x) % size + size) % size);
      height[i] += amp;
      x += Math.cos(a); y += Math.sin(a);
    }
  }
  for (let i = 0; i < height.length; i++) height[i] += rand() * .5;
  const [nc, nctx] = canvas(size, size), [rc, rctx] = canvas(size, size);
  const normal = nctx.createImageData(size, size), rough = rctx.createImageData(size, size);
  const at = (x, y) => height[((y + size) % size) * size + ((x + size) % size)];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const dx = (at(x + 1, y) - at(x - 1, y)) * .5, dy = (at(x, y + 1) - at(x, y - 1)) * .5;
    const len = Math.hypot(dx, dy, 1), o = (y * size + x) * 4;
    normal.data[o] = (-dx / len * .5 + .5) * 255; normal.data[o + 1] = (dy / len * .5 + .5) * 255;
    normal.data[o + 2] = (1 / len * .5 + .5) * 255; normal.data[o + 3] = 255;
    const r = Math.min(255, 200 + at(x, y) * 18);
    rough.data[o] = rough.data[o + 1] = rough.data[o + 2] = r; rough.data[o + 3] = 255;
  }
  nctx.putImageData(normal, 0, 0); rctx.putImageData(rough, 0, 0);
  const make = cv => {
    const texture = new THREE.CanvasTexture(cv);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = THREE.NoColorSpace;
    return texture;
  };
  return {normal: make(nc), roughness: make(rc)};
}

export function dealerFace() {
  const [c, ctx] = canvas(256, 256);
  ctx.fillStyle = '#f4f1e8'; ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = '#10201a'; ctx.lineWidth = 6; ctx.beginPath(); ctx.arc(128, 128, 104, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = '#10201a'; ctx.font = `700 120px ${SANS}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText('D', 128, 136);
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

// Screen-space backdrop matching #root's CSS gradient, so every quality tier has the same vignette.
export function backdrop() {
  const [c, ctx] = canvas(512, 512);
  const g = ctx.createRadialGradient(256, 180, 10, 256, 220, 400);
  g.addColorStop(0, '#173a2d'); g.addColorStop(.55, '#0b1813'); g.addColorStop(1, '#070e0b');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 512, 512);
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}
