// three.js poker table. update(table) animates from the previous table JSON (app/table.py) to the next.
import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';

const {esc, num, SUITS, bannerText} = window.pokerTable;
const RX = 5.2, RZ = 3.0;                       // felt ellipse radii
const CARD = {w: 0.62, h: 0.88, t: 0.012};
const DECK = new THREE.Vector3(1.9, 0.02, -1.3);
const POT = new THREE.Vector3(0, 0, 0.85);
const CHIP_COLORS = ['#d23c3c', '#2f6fd6', '#1f9d55', '#2b2f36', '#ece9e1'];
const textures = new Map();

function canvasTexture(key, w, h, draw) {
  if (!textures.has(key)) {
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    draw(canvas.getContext('2d'), w, h);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    textures.set(key, texture);
  }
  return textures.get(key);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.roundRect(x, y, w, h, r);
}

const feltTexture = () => canvasTexture('felt', 1024, 1024, (ctx, w) => {
  const g = ctx.createRadialGradient(w / 2, w / 2, 40, w / 2, w / 2, w / 2);
  g.addColorStop(0, '#1f7d51'); g.addColorStop(.7, '#13633f'); g.addColorStop(1, '#0a4129');
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, w);
  for (let i = 0; i < 26000; i++) {             // felt grain
    ctx.fillStyle = `rgba(${Math.random() < .5 ? '0,0,0' : '255,255,255'},${Math.random() * .05})`;
    ctx.fillRect(Math.random() * w, Math.random() * w, 2, 2);
  }
  ctx.strokeStyle = 'rgba(227,180,72,.28)'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.arc(w / 2, w / 2, w * .37, 0, Math.PI * 2); ctx.stroke();
  ctx.save(); ctx.translate(w / 2, w * .31); ctx.scale(RZ / RX, 1);   // undo the ellipse stretch
  ctx.fillStyle = 'rgba(227,180,72,.22)'; ctx.font = '700 58px Georgia, serif'; ctx.textAlign = 'center';
  ctx.fillText('P O K E R B O T', 0, 0); ctx.restore();
});

const cardFace = card => canvasTexture(card, 256, 364, (ctx, w, h) => {
  const red = 'dh'.includes(card[1]);
  const rank = card[0] === 'T' ? '10' : card[0];
  roundRect(ctx, 0, 0, w, h, 22); ctx.fillStyle = '#fbfaf6'; ctx.fill();
  ctx.lineWidth = 4; ctx.strokeStyle = '#d9d4c7'; ctx.stroke();
  ctx.fillStyle = red ? '#c0262d' : '#1b1f24'; ctx.textAlign = 'center';
  ctx.font = '800 64px Georgia, serif'; ctx.fillText(rank, 44, 74);
  ctx.font = '52px serif'; ctx.fillText(SUITS[card[1]], 44, 128);
  ctx.font = '170px serif'; ctx.fillText(SUITS[card[1]], w / 2, h / 2 + 62);
  ctx.save(); ctx.translate(w, h); ctx.rotate(Math.PI);
  ctx.font = '800 64px Georgia, serif'; ctx.fillText(rank, 44, 74);
  ctx.font = '52px serif'; ctx.fillText(SUITS[card[1]], 44, 128); ctx.restore();
});

const cardBack = () => canvasTexture('back', 256, 364, (ctx, w, h) => {
  roundRect(ctx, 0, 0, w, h, 22); ctx.fillStyle = '#13294b'; ctx.fill();
  ctx.save(); ctx.clip();
  ctx.strokeStyle = 'rgba(227,180,72,.35)'; ctx.lineWidth = 2;
  for (let i = -h; i < w + h; i += 22) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + h, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i, h); ctx.lineTo(i + h, 0); ctx.stroke();
  }
  ctx.restore();
  ctx.lineWidth = 10; ctx.strokeStyle = '#e3b448'; roundRect(ctx, 14, 14, w - 28, h - 28, 16); ctx.stroke();
  ctx.fillStyle = '#e3b448'; ctx.font = '96px serif'; ctx.textAlign = 'center'; ctx.fillText('♠', w / 2, h / 2 + 32);
});

const chipTop = color => canvasTexture(`chip-top-${color}`, 128, 128, (ctx, w) => {
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(w / 2, w / 2, w / 2, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 12;
  for (let i = 0; i < 8; i++) {
    ctx.beginPath(); ctx.arc(w / 2, w / 2, w / 2 - 7, i * Math.PI / 4, i * Math.PI / 4 + .3); ctx.stroke();
  }
  ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(255,255,255,.7)';
  ctx.beginPath(); ctx.arc(w / 2, w / 2, w * .3, 0, Math.PI * 2); ctx.stroke();
});

const chipSide = color => canvasTexture(`chip-side-${color}`, 256, 16, (ctx, w, h) => {
  ctx.fillStyle = color; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#ffffff';
  for (let i = 0; i < 8; i++) ctx.fillRect(i * w / 8, 0, w / 32, h);
});

const materials = new Map();
const material = (key, make) => materials.get(key) || materials.set(key, make()).get(key);
const cardGeometry = new THREE.BoxGeometry(CARD.w, CARD.t, CARD.h);
const chipGeometry = new THREE.CylinderGeometry(.17, .17, .05, 40);

function cardMesh(card) {
  const edge = material('edge', () => new THREE.MeshStandardMaterial({color: '#e9e5da', roughness: .6}));
  const back = material('back', () => new THREE.MeshStandardMaterial({map: cardBack(), roughness: .5}));
  const face = card ? material(card, () => new THREE.MeshStandardMaterial({map: cardFace(card), roughness: .45})) : back;
  const mesh = new THREE.Mesh(cardGeometry, [edge, edge, face, back, edge, edge]);
  mesh.castShadow = true;
  if (!card) mesh.rotation.z = Math.PI;         // show the back
  return mesh;
}

function chipMesh(color) {
  const side = material(`side-${color}`, () => new THREE.MeshStandardMaterial({map: chipSide(color), roughness: .5}));
  const top = material(`top-${color}`, () => new THREE.MeshStandardMaterial({map: chipTop(color), roughness: .4}));
  const mesh = new THREE.Mesh(chipGeometry, [side, top, top]);
  mesh.castShadow = true;
  return mesh;
}

function stackGroup(amount, bigBlind) {
  // Chip count grows with the square root of the amount in big blinds, so stacks stay readable.
  const group = new THREE.Group();
  if (!(amount > 0)) return group;
  const count = Math.max(1, Math.min(36, Math.round(2 * Math.sqrt(amount / bigBlind))));
  const columns = Math.ceil(count / 12);
  for (let i = 0; i < count; i++) {
    const column = i % columns, height = Math.floor(i / columns);
    const chip = chipMesh(CHIP_COLORS[column % CHIP_COLORS.length]);
    chip.position.set((column - (columns - 1) / 2) * .36 + (Math.random() - .5) * .015, .03 + height * .052,
      (column % 2) * .1 + (Math.random() - .5) * .015);
    chip.rotation.y = Math.random() * Math.PI;
    group.add(chip);
  }
  return group;
}

class EllipseCurve3 extends THREE.Curve {
  getPoint(t, target = new THREE.Vector3()) {
    return target.set(RX * Math.cos(t * Math.PI * 2), .08, RZ * Math.sin(t * Math.PI * 2));
  }
}

const easeInOut = k => k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;

export function createTable(root) {
  const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  root.append(renderer.domElement);
  const overlay = Object.assign(document.createElement('div'), {className: 'overlay'});
  const hud = Object.assign(document.createElement('div'), {className: 'hud'});
  root.append(overlay, hud);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 2, .1, 100);
  camera.position.set(0, 7.6, 8.8);
  const controls = new OrbitControls(camera, renderer.domElement);
  Object.assign(controls, {enableDamping: true, enablePan: false, minDistance: 7, maxDistance: 16,
    minPolarAngle: .2, maxPolarAngle: 1.2, rotateSpeed: .6});
  let lastInput = 0;
  controls.addEventListener('start', () => { lastInput = Infinity; });
  controls.addEventListener('end', () => { lastInput = performance.now(); });

  scene.add(new THREE.HemisphereLight('#d8efe2', '#0b1410', 1.1));
  const spot = new THREE.SpotLight('#fff1d6', 140, 30, .75, .55, 1.6);
  spot.position.set(0, 10, 2.5);
  spot.castShadow = true;
  spot.shadow.mapSize.set(1024, 1024);
  spot.shadow.bias = -.0004;
  scene.add(spot, spot.target);
  const rim = new THREE.DirectionalLight('#9bb8ff', .5);
  rim.position.set(-6, 5, -7);
  scene.add(rim);

  const felt = new THREE.Mesh(new THREE.CircleGeometry(1, 128).rotateX(-Math.PI / 2).scale(RX, 1, RZ),
    new THREE.MeshStandardMaterial({map: feltTexture(), roughness: .95}));
  felt.receiveShadow = true;
  const rail = new THREE.Mesh(new THREE.TubeGeometry(new EllipseCurve3(), 256, .3, 24, true),
    new THREE.MeshStandardMaterial({color: '#2a1a12', roughness: .55, metalness: .1}));
  rail.castShadow = true;
  const base = new THREE.Mesh(new THREE.CylinderGeometry(1, .96, .6, 128).scale(RX + .25, 1, RZ + .25),
    new THREE.MeshStandardMaterial({color: '#3b2416', roughness: .7}));
  base.position.y = -.31;
  const floor = new THREE.Mesh(new THREE.CircleGeometry(14, 64).rotateX(-Math.PI / 2), new THREE.ShadowMaterial({opacity: .35}));
  floor.position.y = -1.4;
  floor.receiveShadow = true;
  const deck = new THREE.Group();
  for (let i = 0; i < 6; i++) {
    const card = cardMesh(null);
    card.position.set(DECK.x, .01 + i * CARD.t, DECK.z);
    deck.add(card);
  }
  scene.add(felt, rail, base, floor, deck);

  const glow = new THREE.Mesh(new THREE.RingGeometry(.78, .9, 64).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({color: '#e3b448', transparent: true, opacity: .6, depthWrite: false}));
  glow.position.y = .004;
  scene.add(glow);
  const dealer = new THREE.Mesh(new THREE.CylinderGeometry(.2, .2, .07, 40), [
    new THREE.MeshStandardMaterial({color: '#f4f1e8'}),
    new THREE.MeshStandardMaterial({map: canvasTexture('dealer', 128, 128, (ctx, w) => {
      ctx.fillStyle = '#f4f1e8'; ctx.fillRect(0, 0, w, w);
      ctx.fillStyle = '#10201a'; ctx.font = '800 76px Georgia, serif'; ctx.textAlign = 'center'; ctx.fillText('D', w / 2, w / 2 + 27);
    })}),
    new THREE.MeshStandardMaterial({color: '#f4f1e8'})]);
  dealer.castShadow = true;
  dealer.rotation.y = Math.PI / 2;               // cap UVs run sideways; keep the D readable
  scene.add(dealer);

  const dynamic = new THREE.Group();
  scene.add(dynamic);
  let seats = [], boardCards = [], potStack = null, loose = [], tags = [], current = null, queue = Promise.resolve();

  const tweens = new Set();
  const tween = (duration, step) => new Promise(resolve => tweens.add({start: performance.now(), duration, step, resolve}));
  const wait = ms => tween(ms, () => {});
  function moveTo(object, to, duration, {arc = 0, flip = false, spin = 0} = {}) {
    const from = object.position.clone(), z0 = object.rotation.z, y0 = object.rotation.y;
    return tween(duration, k => {
      object.position.lerpVectors(from, to, k);
      object.position.y += arc * Math.sin(Math.PI * k);
      if (flip) object.rotation.z = z0 * (1 - k);
      if (spin) object.rotation.y = y0 + spin * k;
    });
  }

  const geometry = (t, i) => {
    const a = Math.PI / 2 + i * 2 * Math.PI / t.seats.length;
    const at = (r, side = 0) => new THREE.Vector3(RX * r * Math.cos(a) - Math.sin(a) * side, 0, RZ * r * Math.sin(a) + Math.cos(a) * side);
    return {yaw: Math.PI / 2 - a, cards: at(.8), stack: at(.8, -1.05), bet: at(.52), button: at(.62, .7), tag: at(1.36)};
  };

  function tag(html, anchor, className = 'tag') {
    const el = document.createElement('div');
    el.className = className;
    el.innerHTML = html;
    overlay.append(el);
    tags.push({el, anchor});
    return el;
  }

  function seatTag(t, seat, i) {
    const cls = ['seat', seat.active ? '' : 'out', t.actor === i ? 'acting' : ''].join(' ');
    return `<div class="${cls}"><div class="nm">${esc(seat.name)}<span class="pos">${esc(seat.position)}</span></div>` +
      `<div class="st">${num(seat.stack)} · ${num(seat.stack / t.big_blind)} BB</div>` +
      (seat.last ? `<div class="act">${esc(seat.last)}</div>` : '') + '</div>';
  }

  function build(t) {
    dynamic.clear();
    overlay.innerHTML = '';
    tags = []; loose = [];
    seats = t.seats.map((seat, i) => {
      const g = geometry(t, i);
      const cards = seat.cards.map((card, j) => {
        const mesh = cardMesh(card);
        mesh.position.copy(g.cards).add(new THREE.Vector3(Math.cos(g.yaw) * (j - .5) * .7, .01 + j * .002, -Math.sin(g.yaw) * (j - .5) * .7));
        mesh.rotation.y = g.yaw + (j - .5) * .12;
        dynamic.add(mesh);
        return mesh;
      });
      const stack = stackGroup(seat.stack, t.big_blind);
      stack.position.copy(g.stack);
      const bet = stackGroup(seat.bet, t.big_blind);
      bet.position.copy(g.bet);
      dynamic.add(stack, bet);
      const el = tag(seatTag(t, seat, i), g.tag);
      if (seat.bet) tag(`<div class="pot">${num(seat.bet)}</div>`, g.bet.clone().add(new THREE.Vector3(.55, .1, 0)));
      return {g, cards, stack, bet, el};
    });
    const settled = t.pot - t.seats.reduce((sum, seat) => sum + seat.bet, 0);
    potStack = stackGroup(settled, t.big_blind);
    potStack.position.copy(POT);
    dynamic.add(potStack);
    if (t.pot) tag(`<div class="pot">Pot ${num(t.pot)} · ${num(t.pot / t.big_blind)} BB</div>`, POT.clone().add(new THREE.Vector3(0, 0, .5)));
    boardCards = t.board.map((card, i) => {
      const mesh = cardMesh(card);
      mesh.position.set((i - 2) * .72, .01, -.3);
      dynamic.add(mesh);
      return mesh;
    });
    dealer.position.copy(geometry(t, t.button).button).setY(.04);
    glow.visible = t.actor !== null;
    if (t.actor !== null) {
      glow.position.copy(seats[t.actor].g.cards).setY(.004);
      glow.rotation.y = seats[t.actor].g.yaw;
    }
    hud.innerHTML = `<div class="street">${esc(t.street)}</div><div class="hint">drag to orbit · scroll to zoom</div>` +
      (t.result ? `<div class="banner">${bannerText(t)}</div>` : '');
  }

  async function dealIn() {
    const cards = seats.flatMap(seat => seat.cards).concat(boardCards);
    await Promise.all(cards.map((mesh, i) => {
      const target = mesh.position.clone(), z = mesh.rotation.z;
      mesh.position.copy(DECK).setY(.1);
      mesh.rotation.z = Math.PI;
      return wait(i * 90).then(() => moveTo(mesh, target, 420, {arc: .5})).then(() =>
        z === Math.PI ? null : moveTo(mesh, mesh.position.clone(), 260, {arc: .15, flip: true}));
    }));
  }

  async function playEvent(event) {
    const seat = seats[event.seat];
    seat.el.querySelector('.seat')?.classList.add('pulse');
    const act = seat.el.querySelector('.act') || seat.el.firstChild.appendChild(Object.assign(document.createElement('div'), {className: 'act'}));
    act.textContent = event.text;
    if (event.action === 'f') {
      await Promise.all(seat.cards.map(mesh => moveTo(mesh, DECK.clone().setY(.05), 420, {arc: .4, spin: 1.5})));
      seat.cards.forEach(mesh => dynamic.remove(mesh));
    } else if (event.amount > 0) {
      const chips = stackGroup(event.amount, current.big_blind);
      chips.position.copy(seat.g.stack);
      dynamic.add(chips);
      loose.push(chips);
      await moveTo(chips, seat.g.bet.clone().add(new THREE.Vector3(.12, 0, .12)), 480, {arc: .7});
    } else {
      await wait(380);
    }
    await wait(150);
  }

  const gather = () => [potStack, ...seats.map(seat => seat.bet), ...loose];

  async function transition(prev, next) {
    if (!prev || prev.hand_id !== next.hand_id || next.mode !== 'play') {
      build(next);
      if (!prev || next.mode === 'play') await dealIn();
      return;
    }
    for (const event of next.events.slice(prev.events.length)) await playEvent(event);
    const ended = next.result && !prev.result;
    if (next.board.length > prev.board.length || ended) {
      await Promise.all(gather().slice(1).map(group => moveTo(group, POT, 420, {arc: .3})));
    }
    await Promise.all(next.board.slice(prev.board.length).map((card, k) => {
      const i = prev.board.length + k, mesh = cardMesh(null);
      mesh.material[2] = cardMesh(card).material[2];
      mesh.position.copy(DECK).setY(.1);
      dynamic.add(mesh);
      return wait(k * 160).then(() => moveTo(mesh, new THREE.Vector3((i - 2) * .72, .01, -.3), 420, {arc: .5}))
        .then(() => moveTo(mesh, mesh.position.clone(), 280, {arc: .2, flip: true}));
    }));
    if (ended) {
      await Promise.all(next.seats.map((seat, i) => seat.cards.length && seat.cards[0] && seats[i].cards.length &&
        prev.seats[i].cards[0] === null ? Promise.all(seats[i].cards.map((mesh, j) => {
          mesh.material[2] = cardMesh(seat.cards[j]).material[2];
          return moveTo(mesh, mesh.position.clone(), 360, {arc: .25, flip: true});
        })) : null));
      const winners = next.result.winners;
      const to = winners.length === 1 ? seats[winners[0]].g.stack : POT;
      await wait(300);
      await Promise.all(gather().map(group => moveTo(group, to, 650, {arc: .6})));
    }
    build(next);
  }

  function update(table) {
    queue = queue.then(() => transition(current, table)).catch(err => {
      console.error(err);
      build(table);
    }).then(() => { current = table; });
  }

  let layout = null;
  function resize() {
    const w = root.clientWidth, h = root.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    const narrow = camera.aspect < 1.3;           // narrow panels look more top-down to fit the table
    if (narrow !== layout) {
      layout = narrow;
      camera.fov = narrow ? 50 : 36;
      camera.position.set(0, narrow ? 12 : 7.6, narrow ? 5.2 : 9.1);
      controls.target.set(0, 0, narrow ? .35 : .65);
      controls.maxDistance = narrow ? 18 : 16;
    }
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(root);
  resize();

  const projected = new THREE.Vector3();
  renderer.setAnimationLoop(now => {
    for (const tw of tweens) {
      const k = Math.min(1, (now - tw.start) / tw.duration);
      tw.step(easeInOut(k));
      if (k === 1) { tweens.delete(tw); tw.resolve(); }
    }
    if (now - lastInput > 4000) {                // gentle sway while idle
      const angle = Math.cos(now / 5000) * .0005;
      camera.position.sub(controls.target).applyAxisAngle(THREE.Object3D.DEFAULT_UP, angle).add(controls.target);
    }
    controls.update();
    glow.material.opacity = .35 + .3 * Math.sin(now / 300);
    const w = root.clientWidth, h = root.clientHeight;
    for (const {el, anchor} of tags) {
      projected.copy(anchor).project(camera);
      el.style.transform = `translate(${(projected.x + 1) / 2 * w}px, ${(1 - projected.y) / 2 * h}px) translate(-50%, -50%)`;
    }
    renderer.render(scene, camera);
  });

  return {update};
}
