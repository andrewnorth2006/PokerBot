// Decorative three.js hero: a lit felt table where a hand is dealt. Chips sit
// in stacks on the felt, cards are dealt from the deck and slide to a stop,
// the 2c 3d 4h flop and the As Kh hand turn face up, and the blinds are tossed
// into the pot. After the deal nothing moves except the camera, the light's
// dust and the sparks of a chip landing; click the table (or press the "Toss
// a chip" button) to toss another chip into the pot.
//
// Purely visual: the canvas is aria-hidden and all text is real HTML. main.js
// loads this module only on the Overview page, only with WebGL, without
// reduced motion and without a save-data preference.
import * as THREE from '../../vendor/three/three.module.min.js';
import {
  PALETTE, feltTextures, cardAtlas, ATLAS, CARD_CELLS, chipMask, CHIP_FACE_V, dealerButton,
} from './hero-textures.js';
import {
  makeBackground, makeBlobs, makeDust, makeSparks, makeGlowDisc,
  patchChipMaterial, patchCardMaterial, patchRimGlow,
} from './hero-fx.js';
import { GRAVITY, ChipToss, CardDeal, CardFlip } from './hero-physics.js';

// ---- Dimensions (scene units; the felt top is the plane y = 0) ------------------
const RX = 4.7; // felt half-length
const RZ = 2.95; // felt half-width
const CHIP_R = 0.26;
const CHIP_H = 0.056;
const CARD_W = 0.7;
const CARD_H = 0.98;
const CARD_T = 0.0036;
const CARD_REST = CARD_T / 2 + 0.0008; // card centre height when lying on the felt
const DECK_H = 0.16;
const MAX_CHIPS = 200;
const MAX_CARDS = 16;
const MAX_BLOBS = 72;
const POT = { x: 0, z: 0.74, rx: 1.0, rz: 0.4 }; // where pot piles may start
const DECK = new THREE.Vector3(0, DECK_H / 2, -2.2);
const LIGHT_POS = new THREE.Vector3(0.4, 8.2, 1.7);
const BOARD = { z: -0.5, xs: [-1.56, -0.78, 0, 0.78, 1.56] };

// Quality tiers. The first ~60 frames are timed and the scene steps down a
// tier while frames take longer than FRAME_BUDGET_MS.
const TIERS = [
  { name: 'low', dpr: 1, shadow: 512, bloom: false, msaa: 0, dust: 50 },
  { name: 'medium', dpr: 1.5, shadow: 1024, bloom: true, msaa: 2, dust: 90 },
  { name: 'high', dpr: 2, shadow: 2048, bloom: true, msaa: 4, dust: 130 },
];
const FRAME_BUDGET_MS = 24;

const CHIP_KINDS = {
  paper: [PALETTE.paper, PALETTE.felt],
  amber: [PALETTE.gold, PALETTE.paper],
  ink: [PALETTE.ink, PALETTE.gold],
  mint: [PALETTE.mint, PALETTE.paper],
  red: [PALETTE.red, PALETTE.paper],
};
const fill = (kind, n) => new Array(n).fill(kind);

// Seats by angle around the table (90 degrees is the viewer's seat at the
// front). Stacks list chips bottom first.
const SEATS = [
  { a: 90, hero: true, stacks: [fill('ink', 7), [...fill('amber', 5), 'paper'], fill('red', 4)] },
  { a: 148, stacks: [fill('amber', 7), [...fill('paper', 4), 'mint', 'mint']] },
  { a: 212, stacks: [[...fill('ink', 5), 'paper', 'paper'], fill('mint', 4)] },
  { a: 328, button: true, stacks: [fill('red', 6), [...fill('amber', 3), ...fill('paper', 3)]] },
  { a: 32, stacks: [fill('mint', 6), fill('paper', 5)] },
];

function seatFrame(deg) {
  const r = THREE.MathUtils.degToRad(deg);
  const ex = Math.cos(r) * RX;
  const ez = Math.sin(r) * RZ;
  const len = Math.hypot(ex, ez);
  const inX = -ex / len;
  const inZ = -ez / len;
  return { ex, ez, inX, inZ, tX: -inZ, tZ: inX, at: (d, t) => [ex + inX * d + -inZ * t, ez + inZ * d + inX * t] };
}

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

function pickTier(renderer, width) {
  const forced = new URLSearchParams(window.location.search).get('hero-quality');
  const named = TIERS.findIndex((t) => t.name === forced);
  if (named >= 0) return named;
  let gpu = '';
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    gpu = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  } catch { /* unknown GPU */ }
  if (/swiftshader|llvmpipe|software/i.test(gpu)) return 0;
  const small = width < 640 || (navigator.hardwareConcurrency || 8) <= 4 || (navigator.deviceMemory || 8) < 4;
  return small ? 1 : 2;
}

let rebuilds = 0;

export async function mountHero(root) {
  const art = root.querySelector('.hero-art');
  const stage = root.querySelector('.hero-stage');
  if (!art || !stage || root.dataset.mode === 'webgl') return null;

  const disposables = [];
  const track = (x) => { disposables.push(x); return x; };
  const cleanups = [];
  let renderer = null;
  let canvas = null;
  let controls = null;
  let torn = false;

  function teardown({ keepStatic = true } = {}) {
    if (torn) return;
    torn = true;
    if (renderer) renderer.setAnimationLoop(null);
    cleanups.forEach((fn) => { try { fn(); } catch { /* already gone */ } });
    disposables.forEach((d) => { try { d.dispose(); } catch { /* already gone */ } });
    if (renderer) { renderer.dispose(); }
    if (canvas) canvas.remove();
    if (controls) controls.remove();
    root.classList.remove('is-3d');
    root.style.cursor = '';
    if (keepStatic) root.dataset.mode = 'static';
  }

  try {
    canvas = document.createElement('canvas');
    canvas.className = 'hero-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, stencil: false, powerPreference: 'default' });
  } catch {
    teardown();
    return null;
  }

  try {
    // Addons load in parallel with the scene build. If they fail (for example
    // without the import map) the scene still renders, without bloom or IBL.
    const addons = Promise.all([
      import('../../vendor/three/addons/environments/RoomEnvironment.js'),
      import('../../vendor/three/addons/postprocessing/EffectComposer.js'),
      import('../../vendor/three/addons/postprocessing/RenderPass.js'),
      import('../../vendor/three/addons/postprocessing/UnrealBloomPass.js'),
      import('../../vendor/three/addons/postprocessing/OutputPass.js'),
    ]).catch(() => null);

    const r0 = root.getBoundingClientRect();
    let tierIndex = pickTier(renderer, r0.width);
    let tier = TIERS[tierIndex];
    root.dataset.quality = tier.name;
    const aniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    const rand = rng(20261);

    renderer.toneMapping = THREE.NeutralToneMapping; // keeps the palette's hues, rolls off highlights
    renderer.toneMappingExposure = 1;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.shadowMap.autoUpdate = false; // re-rendered only while something moves
    renderer.shadowMap.needsUpdate = true;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 1, 60);
    const uTime = { value: 0 }; // one shared time uniform for every shader

    // ---- Lights -------------------------------------------------------------------
    const spot = new THREE.SpotLight(0xffe3b8, 230, 0, 0.56, 0.8, 2);
    spot.position.copy(LIGHT_POS);
    spot.target.position.set(0, 0, 0.3);
    spot.castShadow = true;
    spot.shadow.mapSize.set(tier.shadow, tier.shadow);
    spot.shadow.camera.near = 4;
    spot.shadow.camera.far = 13;
    spot.shadow.bias = -0.0004;
    spot.shadow.normalBias = 0.012;
    spot.shadow.radius = 3;
    scene.add(spot, spot.target);
    track(spot);
    scene.add(new THREE.HemisphereLight(0xbfe6d2, 0x0a1612, 0.22));
    const rimLight = new THREE.DirectionalLight(0x8fd3c4, 0.55);
    rimLight.position.set(-5, 3, -7);
    scene.add(rimLight);

    const background = makeBackground();
    track(background.geometry); track(background.material);
    scene.add(background);

    // ---- Table ----------------------------------------------------------------------
    const static3d = (m) => { m.matrixAutoUpdate = false; m.updateMatrix(); scene.add(m); return m; };
    const line = { a: RX - 1.18, b: RZ - 0.78 };
    const feltTex = feltTextures({ rx: RX, rz: RZ, line, anisotropy: aniso });
    Object.values(feltTex).forEach(track);
    const feltMat = track(new THREE.MeshPhysicalMaterial({
      map: feltTex.map,
      normalMap: feltTex.normalMap,
      normalScale: new THREE.Vector2(0.45, 0.45),
      roughnessMap: feltTex.roughnessMap,
      roughness: 1,
      metalness: 0,
      sheen: 0.55,
      sheenRoughness: 0.8,
      sheenColor: new THREE.Color(0x8fe0b5),
    }));
    const felt = new THREE.Mesh(track(new THREE.CircleGeometry(1, 160).rotateX(-Math.PI / 2)), feltMat);
    felt.scale.set(RX, 1, RZ);
    felt.receiveShadow = true;
    static3d(felt);

    class Ellipse3 extends THREE.Curve {
      constructor(rx, rz, y) { super(); this.rx = rx; this.rz = rz; this.y = y; }
      getPoint(t, target = new THREE.Vector3()) {
        const a = t * Math.PI * 2;
        return target.set(Math.cos(a) * this.rx, this.y, Math.sin(a) * this.rz);
      }
    }
    const leatherNormal = track(feltTex.normalMap.clone());
    leatherNormal.repeat.set(90, 3);
    const railMat = track(new THREE.MeshPhysicalMaterial({
      color: 0x241912, roughness: 0.5, metalness: 0, clearcoat: 0.45, clearcoatRoughness: 0.4,
      normalMap: leatherNormal, normalScale: new THREE.Vector2(0.18, 0.18),
    }));
    patchRimGlow(railMat, { color: 0x6b5330, power: 3.5, strength: 0.35, key: 'rail' });
    const rail = new THREE.Mesh(track(new THREE.TubeGeometry(new Ellipse3(RX + 0.12, RZ + 0.12, 0.06), 220, 0.24, 20, true)), railMat);
    rail.castShadow = true;
    rail.receiveShadow = true;
    static3d(rail);

    const trimMat = track(new THREE.MeshStandardMaterial({ color: PALETTE.gold, metalness: 1, roughness: 0.26 }));
    patchRimGlow(trimMat, { color: PALETTE.goldLight, power: 2.5, strength: 0.6, key: 'trim' });
    const trim = new THREE.Mesh(track(new THREE.TubeGeometry(new Ellipse3(RX - 0.135, RZ - 0.135, 0.02), 220, 0.022, 8, true)), trimMat);
    static3d(trim);

    const apronMat = track(new THREE.MeshStandardMaterial({ color: 0x2b1a10, roughness: 0.42, metalness: 0 }));
    const apron = new THREE.Mesh(track(new THREE.CylinderGeometry(1, 0.965, 0.36, 120, 1, true)), apronMat);
    apron.scale.set(RX + 0.32, 1, RZ + 0.32);
    apron.position.y = -0.2;
    static3d(apron);

    // ---- Shared contact shadows ---------------------------------------------------------
    const blobs = makeBlobs(MAX_BLOBS);
    track(blobs.mesh.geometry); track(blobs.mesh.material);
    scene.add(track(blobs.mesh));
    const blobRecs = [];
    const freeBlobs = [];
    const m4 = new THREE.Matrix4();
    const v3 = new THREE.Vector3();
    const q4 = new THREE.Quaternion();
    const s3 = new THREE.Vector3();
    const UP = new THREE.Vector3(0, 1, 0);
    let blobsDirty = true;
    function writeBlob(i) {
      const b = blobRecs[i];
      const lift = b.follow ? Math.max(0, b.follow.y - b.followRest) : 0;
      if (b.follow) { b.x = b.follow.x; b.z = b.follow.z; }
      const grow = 1 + lift * 0.35;
      v3.set(b.x, 0.002, b.z);
      q4.setFromAxisAngle(UP, b.yaw);
      s3.set(b.sx * grow, 1, b.sz * grow);
      m4.compose(v3, q4, s3);
      blobs.mesh.setMatrixAt(i, m4);
      const fade = b.follow ? (1 - Math.min(1, lift / 1.8)) ** 2 : 1;
      blobs.opacity.setX(i, b.op * fade);
      blobsDirty = true;
    }
    function addBlob(rec) {
      const i = freeBlobs.length ? freeBlobs.pop() : blobRecs.length;
      if (i >= MAX_BLOBS) return -1;
      blobRecs[i] = { yaw: 0, follow: null, followRest: 0, ...rec };
      blobs.mesh.count = Math.max(blobs.mesh.count, i + 1);
      writeBlob(i);
      return i;
    }
    function removeBlob(i) {
      if (i < 0) return;
      blobRecs[i].op = 0;
      blobRecs[i].follow = null;
      writeBlob(i);
      freeBlobs.push(i);
    }
    blobs.mesh.count = 0;

    // ---- Chips (one InstancedMesh) ----------------------------------------------------------
    const chipGeo = track(new THREE.CylinderGeometry(CHIP_R, CHIP_R, CHIP_H, 44, 1));
    {
      // UV atlas: side band -> v in [0, 0.2], caps -> the face square above it.
      const uv = chipGeo.attributes.uv;
      const seen = new Uint8Array(uv.count);
      for (const g of chipGeo.groups) {
        for (let k = g.start; k < g.start + g.count; k += 1) {
          const vi = chipGeo.index.getX(k);
          if (seen[vi]) continue;
          seen[vi] = 1;
          const v = uv.getY(vi);
          uv.setY(vi, g.materialIndex === 0 ? v * CHIP_FACE_V : CHIP_FACE_V + v * (1 - CHIP_FACE_V));
        }
      }
    }
    const accent = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CHIPS * 3), 3);
    chipGeo.setAttribute('aAccent', accent);
    const chipMat = track(new THREE.MeshStandardMaterial({ map: track(chipMask(aniso)), roughness: 0.36, metalness: 0 }));
    patchChipMaterial(chipMat);
    const chipMesh = new THREE.InstancedMesh(chipGeo, chipMat, MAX_CHIPS);
    chipMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    chipMesh.castShadow = true;
    chipMesh.receiveShadow = true;
    chipMesh.frustumCulled = false;
    scene.add(track(chipMesh));
    const chips = []; // { pos, quat, kind }
    const colorTmp = new THREE.Color();
    let chipsDirty = true;
    function writeChip(i) {
      const c = chips[i];
      m4.compose(c.pos, c.quat, s3.set(1, 1, 1));
      chipMesh.setMatrixAt(i, m4);
      chipsDirty = true;
    }
    function addChip(kind, x, y, z, yaw) {
      if (chips.length >= MAX_CHIPS) return -1;
      const i = chips.length;
      const c = { kind, pos: new THREE.Vector3(x, y, z), quat: new THREE.Quaternion().setFromAxisAngle(UP, yaw) };
      chips.push(c);
      const [base, acc] = CHIP_KINDS[kind];
      chipMesh.setColorAt(i, colorTmp.set(base));
      colorTmp.set(acc);
      accent.setXYZ(i, colorTmp.r, colorTmp.g, colorTmp.b);
      accent.needsUpdate = true;
      if (chipMesh.instanceColor) chipMesh.instanceColor.needsUpdate = true;
      chipMesh.count = chips.length;
      writeChip(i);
      return i;
    }

    // Piles: chips resting on the felt or on each other, each with one blob.
    const piles = [];
    function addPile(x, z, seat) {
      const p = { x, z, seat, list: [], incoming: 0, readyAt: 0, blob: -1 };
      piles.push(p);
      return p;
    }
    const restY = (slot) => CHIP_H / 2 + slot * CHIP_H;
    function pileBlob(p) {
      if (p.blob < 0) p.blob = addBlob({ x: p.x, z: p.z, sx: CHIP_R * 2.6, sz: CHIP_R * 2.6, op: 0.55 });
    }

    const seats = SEATS.map((s) => ({ ...s, frame: seatFrame(s.a), piles: [] }));
    for (const seat of seats) {
      const f = seat.frame;
      const n = seat.stacks.length;
      seat.stacks.forEach((list, k) => {
        let x;
        let z;
        if (seat.hero) {
          [x, z] = [[-1.36, 2.12], [1.3, 2.1], [1.88, 1.98]][k];
        } else {
          [x, z] = f.at(0.74, (k - (n - 1) / 2) * 0.6);
        }
        const p = addPile(x, z, seat);
        list.forEach((kind, j) => {
          const jx = (rand() - 0.5) * 0.024;
          const jz = (rand() - 0.5) * 0.024;
          p.list.push(addChip(kind, x + jx, restY(j), z + jz, rand() * Math.PI * 2));
        });
        pileBlob(p);
        seat.piles.push(p);
      });
    }

    // ---- Cards (one InstancedMesh, faces from one atlas) ---------------------------------------
    const atlasTex = track(cardAtlas(aniso));
    const cardGeo = track(buildCardGeometry());
    const cellAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CARDS), 1);
    cardGeo.setAttribute('aCell', cellAttr);
    const cardMat = track(new THREE.MeshStandardMaterial({ map: atlasTex, roughness: 0.52, metalness: 0 }));
    patchCardMaterial(cardMat, { cols: ATLAS.cols, rows: ATLAS.rows, backCell: CARD_CELLS.back });
    const cardMesh = new THREE.InstancedMesh(cardGeo, cardMat, MAX_CARDS);
    cardMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    cardMesh.castShadow = true;
    cardMesh.receiveShadow = true;
    cardMesh.frustumCulled = false;
    cardMesh.count = 0;
    scene.add(track(cardMesh));
    const cards = [];
    let cardsDirty = false;
    function writeCard(i) {
      const c = cards[i];
      m4.compose(c.pos, c.quat, s3.set(1, 1, 1));
      cardMesh.setMatrixAt(i, m4);
      cardsDirty = true;
    }
    function addCard(cell) {
      const i = cards.length;
      const c = { pos: new THREE.Vector3(DECK.x, DECK_H + CARD_REST, DECK.z), quat: new THREE.Quaternion() };
      cards.push(c);
      cellAttr.setX(i, cell);
      cellAttr.needsUpdate = true;
      cardMesh.count = cards.length;
      writeCard(i);
      return c;
    }

    // Deck and dealer button: static meshes resting on the felt.
    const deckGeo = track(new THREE.BoxGeometry(CARD_W, DECK_H, CARD_H));
    remapBoxToAtlas(deckGeo);
    const deckMat = track(new THREE.MeshStandardMaterial({ map: atlasTex, roughness: 0.6 }));
    const deck = new THREE.Mesh(deckGeo, deckMat);
    deck.position.copy(DECK);
    deck.rotation.y = 0.04;
    deck.castShadow = true;
    deck.receiveShadow = true;
    static3d(deck);
    addBlob({ x: DECK.x, z: DECK.z, sx: CARD_W * 1.5, sz: CARD_H * 1.3, yaw: 0.04, op: 0.6 });

    const buttonSeat = seats.find((s) => s.button);
    const btnGeo = track(new THREE.CylinderGeometry(0.21, 0.21, 0.05, 40, 1));
    {
      const uv = btnGeo.attributes.uv;
      const sideCount = (40 + 1) * 2;
      for (let i = 0; i < sideCount; i += 1) uv.setXY(i, 0.04, 0.04);
    }
    const btnMat = track(new THREE.MeshStandardMaterial({ map: track(dealerButton(aniso)), roughness: 0.4 }));
    const dealerBtn = new THREE.Mesh(btnGeo, btnMat);
    {
      const [bx, bz] = buttonSeat.frame.at(1.2, 0.72);
      dealerBtn.position.set(bx, 0.025, bz);
      dealerBtn.rotation.y = -Math.PI / 2 + 0.3;
      addBlob({ x: bx, z: bz, sx: 0.62, sz: 0.62, op: 0.5 });
    }
    dealerBtn.castShadow = true;
    static3d(dealerBtn);

    // ---- Particles and hover glow -------------------------------------------------------------
    const dust = makeDust({
      max: TIERS[2].dust, uTime, lightPos: LIGHT_POS, coneTan: Math.tan(0.62) * 0.9, height: 3.6, spread: 2.3, rand,
    });
    track(dust.geometry); track(dust.material);
    dust.geometry.setDrawRange(0, tier.dust);
    scene.add(dust);
    const sparks = makeSparks({ max: 160, uTime, gravity: GRAVITY });
    track(sparks.points.geometry); track(sparks.points.material);
    scene.add(sparks.points);
    const glow = makeGlowDisc(uTime);
    track(glow.geometry); track(glow.material);
    glow.position.y = 0.0012;
    scene.add(glow);

    // ---- Environment and post-processing (vendored addons) -------------------------------------
    const mods = await addons;
    if (torn) return null;
    let composer = null;
    let bloomPass = null;
    let renderTarget = null;
    if (mods) {
      const [{ RoomEnvironment }, { EffectComposer }, { RenderPass }, { UnrealBloomPass }, { OutputPass }] = mods;
      const pmrem = new THREE.PMREMGenerator(renderer);
      const room = new RoomEnvironment();
      const envRT = pmrem.fromScene(room, 0.04);
      room.dispose();
      pmrem.dispose();
      track(envRT);
      scene.environment = envRT.texture;
      scene.environmentIntensity = 0.32; // a dim room: the spotlight is the key light
      scene.environmentRotation.set(0, 0.6, 0);

      renderTarget = new THREE.WebGLRenderTarget(1, 1, {
        type: THREE.HalfFloatType,
        samples: Math.min(tier.msaa, renderer.capabilities.maxSamples || 0),
      });
      composer = new EffectComposer(renderer, renderTarget);
      const renderPass = new RenderPass(scene, camera);
      bloomPass = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.38, 0.4, 1.45);
      bloomPass.enabled = tier.bloom;
      const outputPass = new OutputPass();
      composer.addPass(renderPass);
      composer.addPass(bloomPass);
      composer.addPass(outputPass);
      disposables.push(renderPass, bloomPass, outputPass, composer);
    } else {
      scene.add(new THREE.HemisphereLight(0xfff1dc, 0x0a1612, 0.6));
    }

    // ---- Layout --------------------------------------------------------------------------------
    let width = 1;
    let height = 1;
    let baseDist = 14;
    let artBottomNdc = -1;
    const BASE_EL = 0.84;
    const target = new THREE.Vector3(0, 0, 0.3);

    function layout() {
      const r = root.getBoundingClientRect();
      const a = art.getBoundingClientRect();
      width = Math.max(1, Math.round(r.width));
      height = Math.max(1, Math.round(r.height));
      const dpr = Math.min(window.devicePixelRatio || 1, tier.dpr, width < 640 ? 1.5 : 2);
      renderer.setPixelRatio(dpr);
      renderer.setSize(width, height, false);
      if (composer) { composer.setPixelRatio(dpr); composer.setSize(width, height); }
      camera.aspect = width / height;
      const px = a.left - r.left + a.width / 2;
      const py = a.top - r.top + a.height / 2;
      camera.setViewOffset(width, height, width / 2 - px, height / 2 - py, width, height);
      camera.updateProjectionMatrix();
      artBottomNdc = 1 - (2 * (a.bottom - r.top)) / height;
      const k = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      baseDist = Math.max((10.5 * height) / (k * a.width), (6.6 * height) / (k * a.height));
      const vh = height * dpr;
      dust.material.uniforms.uViewportH.value = vh;
      sparks.points.material.uniforms.uViewportH.value = vh;
    }

    // ---- Motion bookkeeping ----------------------------------------------------------------------
    let simTime = 0;
    const motions = [];
    const events = [];
    const at = (t, fn) => { events.push({ t, fn }); events.sort((x, y) => x.t - y.t); };
    let quietFrames = 0;

    function chooseLanding(now, from) {
      // Prefer a new pile on free felt; otherwise the pile that is ready
      // soonest. A chip may only land once the chip below it has settled.
      const dist = Math.hypot(from.x - POT.x, from.z - POT.z);
      const natural = THREE.MathUtils.clamp(0.48 + dist * 0.06, 0.5, 0.95);
      const pot = piles.filter((p) => !p.seat);
      for (let tries = 0; tries < 24 && pot.length < 9; tries += 1) {
        const a = rand() * Math.PI * 2;
        const r = Math.sqrt(rand());
        const x = POT.x + Math.cos(a) * POT.rx * r;
        const z = POT.z + Math.sin(a) * POT.rz * r;
        if (pot.every((p) => Math.hypot(p.x - x, p.z - z) > CHIP_R * 2 + 0.03)) {
          return { pile: addPile(x, z, null), flight: natural };
        }
      }
      let best = null;
      let soonest = Infinity;
      for (const p of pot) {
        if (p.list.length + p.incoming >= 11) continue;
        const flight = Math.max(natural, p.readyAt - now + 0.02);
        soonest = Math.min(soonest, p.readyAt);
        if (flight > 1.15) continue;
        const score = flight + (p.list.length + p.incoming) * 0.04 + rand() * 0.05;
        if (!best || score < best.score) best = { pile: p, flight, score };
      }
      if (best) return best;
      // Every pile is still settling: try again once the first one is ready.
      return soonest < Infinity ? { wait: Math.max(0.1, soonest - now - 1.0) } : null;
    }

    const fromTmp = new THREE.Vector3();
    let queued = 0;
    // Returns false only when the pot has no room left.
    function tossChip(seatIndex) {
      const now = simTime;
      let idx = -1;
      let from;
      const seat = seatIndex != null ? seats[seatIndex] : null;
      const source = seat && seat.piles.filter((p) => p.list.length > 1).sort((x, y) => y.list.length - x.list.length)[0];
      if (source) {
        from = chips[source.list[source.list.length - 1]].pos.clone();
        from.y += 0.01;
      } else {
        // From the viewer: start below the bottom edge of the view, in front
        // of the near rail, so the chip enters the frame already in the air.
        fromTmp.set(0.25 + (rand() - 0.5) * 0.5, artBottomNdc - 0.12, 0.5).unproject(camera).sub(camera.position).normalize();
        const k = (1.1 - camera.position.y) / fromTmp.y;
        from = camera.position.clone().addScaledVector(fromTmp, k);
      }
      const landing = chooseLanding(now, from);
      if (!landing) return false;
      if (landing.wait) {
        if (queued < 6) {
          queued += 1;
          at(now + landing.wait, () => { queued -= 1; if (!tossChip(seatIndex)) say('The pot is full.'); });
        }
        return true;
      }
      if (source) {
        idx = source.list.pop();
      } else {
        const kinds = Object.keys(CHIP_KINDS);
        idx = addChip(kinds[Math.floor(rand() * kinds.length)], from.x, from.y, from.z, rand() * 6.28);
        if (idx < 0) return false;
      }
      const { pile, flight } = landing;
      const slot = pile.list.length + pile.incoming;
      pile.incoming += 1;
      const to = new THREE.Vector3(pile.x + (rand() - 0.5) * 0.03, restY(slot), pile.z + (rand() - 0.5) * 0.03);
      const body = chips[idx];
      const shadow = addBlob({ x: from.x, z: from.z, sx: CHIP_R * 2.4, sz: CHIP_R * 2.4, op: 0.5, follow: body.pos, followRest: to.y });
      const yaw0 = 2 * Math.atan2(body.quat.y, body.quat.w);
      const motion = new ChipToss({
        body, from, to, start: now, flight, radius: CHIP_R, rand, yaw0,
        onLand: (p) => {
          sparks.burst(p, simTime, 20, rand);
          potPulse = 1;
        },
      });
      motion.write = () => writeChip(idx);
      motion.after = () => {
        pile.incoming -= 1;
        pile.list.push(idx);
        if (pile.blob < 0) { pile.blob = shadow; const b = blobRecs[shadow]; b.follow = null; b.x = pile.x; b.z = pile.z; b.op = 0.55; writeBlob(shadow); } else removeBlob(shadow);
      };
      pile.readyAt = now + flight + motion.settleAt;
      motions.push(motion);
      return true;
    }

    function dealCard(cell, to, yaw, { faceDown = true, start = simTime } = {}) {
      const body = addCard(cell);
      const from = body.pos.clone();
      const blob = addBlob({ x: from.x, z: from.z, sx: CARD_W * 1.3, sz: CARD_H * 1.2, yaw, op: 0.34, follow: body.pos, followRest: to.y });
      const index = cards.length - 1;
      const m = new CardDeal({ body, from, to, yaw, faceDown, start });
      m.write = () => writeCard(index);
      m.after = () => { const b = blobRecs[blob]; b.follow = null; b.x = to.x; b.z = to.z; b.yaw = yaw; writeBlob(blob); };
      motions.push(m);
      return { body, to, yaw, index };
    }

    function flipCard(dealt, start) {
      const m = new CardFlip({ body: dealt.body, start, yaw: dealt.yaw, rest: dealt.to, halfWidth: CARD_W / 2 });
      m.write = () => writeCard(dealt.index);
      motions.push(m);
    }

    // ---- The deal: the page's one authored moment --------------------------------------------------
    function scheduleDeal() {
      const order = [4, 0, 1, 2, 3]; // clockwise from the seat after the button
      let t = 0.55;
      const holes = new Map();
      for (let round = 0; round < 2; round += 1) {
        for (const si of order) {
          const seat = seats[si];
          let x;
          let z;
          let yaw;
          let y = CARD_REST;
          if (seat.hero) {
            x = round ? 0.39 : -0.39;
            z = 2.02 + (round ? 0.02 : 0);
            yaw = round ? 0.05 : -0.06;
          } else {
            const f = seat.frame;
            [x, z] = f.at(1.52, round ? 0.13 : -0.13);
            yaw = Math.atan2(f.inX, f.inZ) + Math.PI + (round ? 0.12 : -0.06);
            y += round ? CARD_T + 0.0006 : 0; // the second card lies on the first
          }
          const cell = seat.hero ? CARD_CELLS[round ? 'Kh' : 'As'] : CARD_CELLS.back;
          const when = t;
          at(when, () => {
            const d = dealCard(cell, new THREE.Vector3(x, y, z), yaw, { start: when });
            if (seat.hero) holes.set(round, d);
          });
          t += 0.11;
        }
      }
      // Blinds and a call go into the pot from the players' own stacks.
      t += 0.35;
      [[4, 0], [0, 0.18], [0, 0.34], [1, 0.7], [1, 0.86]].forEach(([si, dt]) => at(t + dt, () => tossChip(si)));
      // Flop: dealt face down, then turned over one by one; then the turn
      // and river cards, which stay face down.
      t += 1.5;
      const board = [];
      ['2c', '3d', '4h'].forEach((code, k) => {
        const when = t + k * 0.12;
        at(when, () => {
          board[k] = dealCard(CARD_CELLS[code], new THREE.Vector3(BOARD.xs[k], CARD_REST, BOARD.z), (rand() - 0.5) * 0.04, { start: when });
        });
      });
      const flopLanded = t + 0.24 + 0.62;
      [0, 1, 2].forEach((k) => at(flopLanded + k * 0.16, () => flipCard(board[k], flopLanded + k * 0.16)));
      t = flopLanded + 0.8;
      [3, 4].forEach((k, j) => {
        const when = t + j * 0.14;
        at(when, () => dealCard(CARD_CELLS.back, new THREE.Vector3(BOARD.xs[k], CARD_REST, BOARD.z), (rand() - 0.5) * 0.04, { start: when }));
      });
      t += 0.9;
      at(t, () => { flipCard(holes.get(0), t); flipCard(holes.get(1), t + 0.12); });
    }

    // ---- Input: hover highlight and toss on click ------------------------------------------------
    const zones = seats.map((s, i) => {
      if (s.hero) return { seat: i, x: 0.25, z: 2.06, rx: 2.35, rz: 0.72 };
      const [x, z] = s.frame.at(1.12, 0);
      return { seat: i, x, z, rx: 1.0, rz: 0.92 };
    });
    zones.push({ seat: null, pot: true, x: POT.x, z: POT.z, rx: 1.2, rz: 0.62 });
    const potZone = zones[zones.length - 1];
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const hit = new THREE.Vector3();
    let hoverZone = null;
    let shownZone = null;
    let glowStrength = 0;
    let potPulse = 0;
    const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)');

    function zoneAt(clientX, clientY) {
      const r = canvas.getBoundingClientRect();
      ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
      raycaster.setFromCamera(ndc, camera);
      if (!raycaster.ray.intersectPlane(floor, hit)) return { onTable: false, zone: null };
      const onTable = (hit.x / RX) ** 2 + (hit.z / RZ) ** 2 < 1.04;
      const zone = onTable ? zones.find((z) => ((hit.x - z.x) / z.rx) ** 2 + ((hit.z - z.z) / z.rz) ** 2 < 1) || null : null;
      return { onTable, zone };
    }
    const ignore = (e) => e.target.closest('.hero-copy, .hero-play, a, button, input');

    // Pointer parallax moves only the camera, through a spring.
    const spring = { x: 0, y: 0, vx: 0, vy: 0, tx: 0, ty: 0 };
    let scrollTarget = 0;
    let scrollF = 0;
    const onPointerMove = (e) => {
      const r = root.getBoundingClientRect();
      spring.tx = THREE.MathUtils.clamp(((e.clientX - r.left) / r.width) * 2 - 1, -1, 1);
      spring.ty = THREE.MathUtils.clamp(((e.clientY - r.top) / r.height) * 2 - 1, -1, 1);
      if (!finePointer.matches || ignore(e)) { hoverZone = null; root.style.cursor = ''; return; }
      const { onTable, zone } = zoneAt(e.clientX, e.clientY);
      hoverZone = zone;
      root.style.cursor = onTable ? 'pointer' : '';
    };
    const onPointerLeave = () => { spring.tx = 0; spring.ty = 0; hoverZone = null; root.style.cursor = ''; };
    const onClick = (e) => {
      if (ignore(e)) return;
      const { onTable, zone } = zoneAt(e.clientX, e.clientY);
      if (!onTable) return;
      say(tossChip(zone && zone.seat != null ? zone.seat : null) ? hintText : 'The pot is full.');
    };
    const onScroll = () => {
      scrollTarget = THREE.MathUtils.clamp(window.scrollY / (root.offsetHeight || 1), 0, 1);
    };
    root.addEventListener('pointermove', onPointerMove, { passive: true });
    root.addEventListener('pointerleave', onPointerLeave, { passive: true });
    root.addEventListener('click', onClick);
    window.addEventListener('scroll', onScroll, { passive: true });
    cleanups.push(() => {
      root.removeEventListener('pointermove', onPointerMove);
      root.removeEventListener('pointerleave', onPointerLeave);
      root.removeEventListener('click', onClick);
      window.removeEventListener('scroll', onScroll);
    });

    // Keyboard and screen-reader path: a real button next to the art.
    controls = document.createElement('div');
    controls.className = 'hero-play';
    controls.innerHTML = '<button type="button" class="hero-toss">Toss a chip</button><span class="hero-play-hint"></span>';
    const hint = controls.querySelector('.hero-play-hint');
    const hintText = finePointer.matches ? 'or click the table' : 'or tap the table';
    const say = (msg) => { hint.textContent = msg; };
    say(hintText);
    controls.querySelector('button').addEventListener('click', () => {
      say(tossChip(null) ? hintText : 'The pot is full.');
    });

    // ---- Frame loop -------------------------------------------------------------------------------
    const timer = new THREE.Timer();
    timer.connect(document);
    cleanups.push(() => timer.dispose());
    let measure = { skip: 12, frames: 0, sum: 0, last: 0, done: false };

    function applyTier(next) {
      tierIndex = next;
      tier = TIERS[next];
      root.dataset.quality = tier.name;
      if (bloomPass) bloomPass.enabled = tier.bloom;
      if (renderTarget) {
        const samples = Math.min(tier.msaa, renderer.capabilities.maxSamples || 0);
        for (const rt of [composer.renderTarget1, composer.renderTarget2]) {
          if (rt.samples !== samples) { rt.samples = samples; rt.dispose(); }
        }
      }
      spot.shadow.mapSize.set(tier.shadow, tier.shadow);
      if (spot.shadow.map) { spot.shadow.map.dispose(); spot.shadow.map = null; }
      renderer.shadowMap.needsUpdate = true;
      dust.geometry.setDrawRange(0, tier.dust);
      layout();
    }

    function sampleFrameTime() {
      if (measure.done) return;
      const now = performance.now();
      if (measure.last && measure.skip <= 0) { measure.sum += now - measure.last; measure.frames += 1; }
      if (measure.skip > 0) measure.skip -= 1;
      measure.last = now;
      if (measure.frames >= 60) {
        const avg = measure.sum / measure.frames;
        if (avg > FRAME_BUDGET_MS && tierIndex > 0) {
          applyTier(tierIndex - 1);
          measure = { skip: 12, frames: 0, sum: 0, last: 0, done: false };
        } else {
          measure.done = true;
        }
      }
    }

    function frame() {
      timer.update();
      const dt = Math.min(timer.getDelta(), 0.1); // motions are closed-form, so big steps stay exact
      simTime += dt;
      uTime.value = simTime;

      while (events.length && events[0].t <= simTime) events.shift().fn();
      let moving = false;
      for (let i = motions.length - 1; i >= 0; i -= 1) {
        const m = motions[i];
        const finished = m.update(simTime);
        m.write();
        if (finished) { motions.splice(i, 1); if (m.after) m.after(); }
        moving = true;
      }
      for (let i = 0; i < blobRecs.length; i += 1) if (blobRecs[i] && blobRecs[i].follow) writeBlob(i);
      if (moving) quietFrames = 2;
      if (quietFrames > 0) { renderer.shadowMap.needsUpdate = true; quietFrames -= 1; }

      // Camera: pointer spring, gentle drift, scroll-linked dolly.
      const k = 70;
      const c = 2 * Math.sqrt(k) * 0.8; // slightly under-damped: settles with a hint of follow-through
      spring.vx += ((spring.tx - spring.x) * k - spring.vx * c) * dt;
      spring.vy += ((spring.ty - spring.y) * k - spring.vy * c) * dt;
      spring.x += spring.vx * dt;
      spring.y += spring.vy * dt;
      scrollF = THREE.MathUtils.damp(scrollF, scrollTarget, 5, dt);
      const az = spring.x * 0.1 + Math.sin(simTime * 0.13) * 0.035;
      const el = BASE_EL - spring.y * 0.045 + scrollF * 0.12;
      const dist = baseDist * (1 - scrollF * 0.14);
      target.set(0, 0, 0.3 + scrollF * 0.3);
      camera.position.set(
        target.x + dist * Math.cos(el) * Math.sin(az),
        target.y + dist * Math.sin(el),
        target.z + dist * Math.cos(el) * Math.cos(az),
      );
      camera.lookAt(target);

      // Hover glow: fade out, move, fade in; the pot also glows when a chip lands.
      potPulse = Math.max(0, potPulse - dt * 1.6);
      const want = hoverZone || (potPulse > 0.02 ? potZone : null);
      const wantStrength = hoverZone ? 1 : potPulse * 0.8;
      if (want !== shownZone) {
        glowStrength = THREE.MathUtils.damp(glowStrength, 0, 18, dt);
        if (glowStrength < 0.03) {
          shownZone = want;
          if (want) { glow.position.set(want.x, 0.0012, want.z); glow.scale.set(want.rx, 1, want.rz); }
        }
      } else {
        glowStrength = THREE.MathUtils.damp(glowStrength, want ? wantStrength : 0, 10, dt);
      }
      glow.material.uniforms.uStrength.value = glowStrength;
      glow.visible = glowStrength > 0.005;

      if (chipsDirty) { chipMesh.instanceMatrix.needsUpdate = true; chipsDirty = false; }
      if (cardsDirty) { cardMesh.instanceMatrix.needsUpdate = true; cardsDirty = false; }
      if (blobsDirty) { blobs.mesh.instanceMatrix.needsUpdate = true; blobs.opacity.needsUpdate = true; blobsDirty = false; }

      if (composer) composer.render(dt);
      else renderer.render(scene, camera);
      sampleFrameTime();
    }

    // ---- Run state: pause off-screen and in hidden tabs ---------------------------------------------
    let running = false;
    let onScreen = true;
    function setRunning() {
      const want = onScreen && !document.hidden && !torn;
      if (want === running) return;
      running = want;
      renderer.setAnimationLoop(running ? frame : null);
      if (running) { measure.last = 0; measure.skip = Math.max(measure.skip, 3); timer.reset(); }
    }
    // Reduced motion switched on while the page is open: back to the static scene.
    const rm = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onMotionPref = () => { if (rm.matches) teardown(); };
    rm.addEventListener('change', onMotionPref);
    cleanups.push(() => rm.removeEventListener('change', onMotionPref));

    // Context loss: stop and show the static scene; rebuild once it comes back.
    const onLost = (e) => {
      e.preventDefault();
      renderer.setAnimationLoop(null);
      running = false;
      root.classList.remove('is-3d');
    };
    const onRestored = () => {
      teardown();
      if (rebuilds < 2) { rebuilds += 1; mountHero(root); }
    };
    canvas.addEventListener('webglcontextlost', onLost);
    canvas.addEventListener('webglcontextrestored', onRestored);
    cleanups.push(() => {
      canvas.removeEventListener('webglcontextlost', onLost);
      canvas.removeEventListener('webglcontextrestored', onRestored);
    });
    const onPageHide = (e) => { if (!e.persisted) teardown(); };
    window.addEventListener('pagehide', onPageHide);
    cleanups.push(() => window.removeEventListener('pagehide', onPageHide));

    // ---- Start: compile every program once, then show the canvas ---------------------------------------
    stage.appendChild(canvas);
    layout();
    onScroll();
    scrollF = scrollTarget;
    cardMesh.count = 1; // compile the card program before the first card is dealt
    if (composer) renderer.setRenderTarget(composer.renderTarget1);
    if (renderer.extensions.has('KHR_parallel_shader_compile')) await renderer.compileAsync(scene, camera);
    else renderer.compile(scene, camera);
    renderer.setRenderTarget(null);
    cardMesh.count = 0;
    if (torn) return null;
    frame();
    root.dataset.mode = 'webgl';
    root.appendChild(controls);
    requestAnimationFrame(() => root.classList.add('is-3d'));
    scheduleDeal();
    const io = new IntersectionObserver((entries) => {
      onScreen = entries.some((e) => e.isIntersecting);
      setRunning();
    });
    io.observe(root);
    const ro = new ResizeObserver(() => { layout(); if (!running) frame(); });
    ro.observe(root);
    document.addEventListener('visibilitychange', setRunning);
    cleanups.push(() => { io.disconnect(); ro.disconnect(); document.removeEventListener('visibilitychange', setRunning); });

    setRunning();
    return teardown;
  } catch {
    teardown();
    return null;
  }
}

// ---- Geometry helpers ---------------------------------------------------------------------------

function roundedRect(w, h, r) {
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
  return s;
}

// Two faces back to back, lying flat (front facing +y). aSide marks the back
// face so the shader can give it the back design.
function buildCardGeometry() {
  const shape = roundedRect(CARD_W, CARD_H, 0.055);
  const face = (side) => {
    const g = new THREE.ShapeGeometry(shape, 5);
    const pos = g.attributes.position;
    const uv = g.attributes.uv;
    for (let i = 0; i < pos.count; i += 1) {
      uv.setXY(i, (pos.getX(i) + CARD_W / 2) / CARD_W, (pos.getY(i) + CARD_H / 2) / CARD_H);
    }
    g.rotateX(side ? Math.PI / 2 : -Math.PI / 2);
    g.translate(0, side ? -CARD_T / 2 : CARD_T / 2, 0);
    return g;
  };
  const parts = [face(0), face(1)];
  const out = new THREE.BufferGeometry();
  const P = [];
  const N = [];
  const U = [];
  const S = [];
  const I = [];
  let base = 0;
  parts.forEach((g, side) => {
    P.push(...g.attributes.position.array);
    N.push(...g.attributes.normal.array);
    U.push(...g.attributes.uv.array);
    for (let i = 0; i < g.attributes.position.count; i += 1) S.push(side);
    for (let i = 0; i < g.index.count; i += 1) I.push(g.index.getX(i) + base);
    base += g.attributes.position.count;
    g.dispose();
  });
  out.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
  out.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
  out.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2));
  out.setAttribute('aSide', new THREE.Float32BufferAttribute(S, 1));
  out.setIndex(I);
  return out;
}

// Deck box: top and bottom show the card back, the sides the paper edges.
function remapBoxToAtlas(geo) {
  const uv = geo.attributes.uv;
  const cellUv = (cell, u, v) => [
    ((cell % ATLAS.cols) + u) / ATLAS.cols,
    1 - (Math.floor(cell / ATLAS.cols) + 1 - v) / ATLAS.rows,
  ];
  for (let face = 0; face < 6; face += 1) {
    const cell = face === 2 || face === 3 ? CARD_CELLS.back : CARD_CELLS.edge;
    for (let k = 0; k < 4; k += 1) {
      const i = face * 4 + k;
      uv.setXY(i, ...cellUv(cell, uv.getX(i), uv.getY(i)));
    }
  }
}
