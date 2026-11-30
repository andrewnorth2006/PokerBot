// three.js poker table. update(table) animates from the previous table JSON (app/table.py) to the next.
//
// Everything at rest lies on the felt (y = 0): cards at CARD.t / 2, chip k of a column at
// CHIP.h * (k + 1/2). Motion is either physical (chips tossed under gravity that bounce and
// settle, cards pitched along a low arc that land and skid, stacks slid across the felt) or
// ambient (camera sway, dust in the light, shader pulses). Hidden cards arrive as null and are
// drawn with the card back on both faces; nothing here can know them before showdown.
import * as THREE from 'three';
import { OrbitControls } from './OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Timer } from 'three/addons/misc/Timer.js';
import { ATLAS, cardIndex, cardAtlas, chipMask, feltColor, fibreMaps, dealerFace, backdrop } from './assets.js';

const {esc, num, bannerText} = window.pokerTable;
const RX = 5.2, RZ = 3.0;                           // felt ellipse radii
const CARD = {w: .62, h: .88, t: .012, r: .055};
const CHIP = {r: .17, h: .05};
const GRAVITY = 30;                                 // scene units / s^2 (a chip is 0.34 units across)
const DECK = new THREE.Vector3(2.3, 0, -.3), DECK_H = .16, DECK_YAW = .3;   // in line with the board
const MUCK = new THREE.Vector3(-2.3, 0, -.25);                                  // the other end of the board
const POT = new THREE.Vector3(0, 0, .85);
const BOARD_SIZES = {preflop: 0, flop: 3, turn: 4, river: 5};
const DENOMS = [['#e3b448', 100], ['#24272d', 25], ['#1f8a55', 5], ['#2f6fd6', 1], ['#c8343b', .5]];   // value in BB
const COLUMN_MAX = 18, SLOT = CHIP.r * 2 + .014;
const MAX_CHIPS = 900, MAX_CARDS = 72, MAX_SHADOWS = 640;
const QUALITY = {
  high: {ratio: 2, shadow: 2048, effects: true, dust: 260},
  medium: {ratio: 1.5, shadow: 1024, effects: false, dust: 160},
  low: {ratio: 1, shadow: 0, effects: false, dust: 0},
};
const TIERS = Object.keys(QUALITY);
const RANK_NAMES = {T: '10', J: 'Jack', Q: 'Queen', K: 'King', A: 'Ace'};
const SUIT_NAMES = {c: 'clubs', d: 'diamonds', h: 'hearts', s: 'spades'};
const cardName = card => `${RANK_NAMES[card[0]] || card[0]} of ${SUIT_NAMES[card[1]]}`;
const capital = s => s ? s[0].toUpperCase() + s.slice(1) : '';
const Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
const noop = () => {};

// CSS-style cubic-bezier timing curves (the same curves as the page's --ease-* tokens).
function bezier(x1, y1, x2, y2) {
  const sample = (a, b, t) => 3 * a * t * (1 - t) ** 2 + 3 * b * t * t * (1 - t) + t ** 3;
  return x => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let lo = 0, hi = 1, t = x;
    for (let i = 0; i < 22; i++) {
      t = (lo + hi) / 2;
      if (sample(x1, x2, t) < x) lo = t; else hi = t;
    }
    return sample(y1, y2, t);
  };
}
const easeOut = bezier(.23, 1, .32, 1), easeInOut = bezier(.77, 0, .175, 1), friction = bezier(.16, 1, .3, 1);
const lerp = (a, b, k) => a + (b - a) * k;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerpAngle = (a, b, k) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * k;

function hash(a, b = 0) {                           // deterministic jitter, so a re-render never reshuffles
  let h = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x632be5ab, 0xc2b2ae35);
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12;
  return (h >>> 0) / 4294967296;
}

function hashString(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return (h >>> 0).toString(36);
}

// Hex-packed column slots around a stack's anchor: centre, then rings of 6, 12, 18, 24.
const HEX = [[0, 0]];
for (let ring = 1; ring <= 4; ring++) {
  for (let side = 0; side < 6; side++) {
    const a0 = side * Math.PI / 3 + Math.PI / 6, a1 = a0 + Math.PI / 3;
    for (let k = 0; k < ring; k++) {
      const f = k / ring;
      HEX.push([ring * SLOT * lerp(Math.cos(a0), Math.cos(a1), f), ring * SLOT * lerp(Math.sin(a0), Math.sin(a1), f)]);
    }
  }
}

// Greedy split of an amount into chip columns; big single chips are broken down until a stack
// has at least fourteen chips, so 100 BB reads as a stack rather than one gold chip.
function decompose(amount, bigBlind) {
  if (!(amount > 0)) return [];
  let rest = amount / bigBlind;
  const counts = DENOMS.map(([, value]) => {
    const n = Math.floor(rest / value + 1e-6);
    rest -= n * value;
    return n;
  });
  if (counts.every(n => n === 0)) counts[counts.length - 1] = 1;
  for (let guard = 0; guard < 8 && counts.reduce((a, b) => a + b, 0) < 14; guard++) {
    const k = counts.findIndex((n, i) => n > 0 && i < counts.length - 1);
    if (k < 0) break;
    counts[k]--;
    counts[k + 1] += Math.round(DENOMS[k][1] / DENOMS[k + 1][1]);
  }
  return counts;
}

function seatGeometry(n, i) {
  const a = Math.PI / 2 + i * 2 * Math.PI / n;
  const at = (r, side = 0) => new THREE.Vector3(RX * r * Math.cos(a) - Math.sin(a) * side, 0,
    RZ * r * Math.sin(a) + Math.cos(a) * side);
  return {a, yaw: Math.PI / 2 - a, cards: at(.8), stack: at(.8, -1.05), bet: at(.52), button: at(.62, .7), tag: at(Math.sin(a) > .3 ? 1.3 : Math.sin(a) < -.75 ? 1.5 : 1.36)};   // labels clear the rail and stay in frame
}

function roundedRect(shape, x, y, w, h, r) {
  shape.moveTo(x + r, y); shape.lineTo(x + w - r, y); shape.quadraticCurveTo(x + w, y, x + w, y + r);
  shape.lineTo(x + w, y + h - r); shape.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  shape.lineTo(x + r, y + h); shape.quadraticCurveTo(x, y + h, x, y + h - r);
  shape.lineTo(x, y + r); shape.quadraticCurveTo(x, y, x + r, y);
}

// A rounded card lying flat, thickness on y. aPart: 1 face (top), 0 back (bottom), .5 edge.
function cardGeometry() {
  const shape = new THREE.Shape();
  roundedRect(shape, -CARD.w / 2, -CARD.h / 2, CARD.w, CARD.h, CARD.r);
  const g = new THREE.ExtrudeGeometry(shape, {depth: CARD.t, bevelEnabled: false, curveSegments: 4});
  g.rotateX(-Math.PI / 2).translate(0, -CARD.t / 2, 0);
  g.clearGroups();
  const pos = g.attributes.position, nrm = g.attributes.normal, uv = g.attributes.uv;
  const part = new Float32Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const ny = nrm.getY(i);
    part[i] = ny > .5 ? 1 : ny < -.5 ? 0 : .5;
    uv.setXY(i, pos.getX(i) / CARD.w + .5, -pos.getZ(i) / CARD.h + .5);
  }
  g.setAttribute('aPart', new THREE.BufferAttribute(part, 1));
  return g;
}

// One cylinder, one draw call: the side samples the bottom strip of the chip mask, the caps the top square.
function chipGeometry() {
  const g = new THREE.CylinderGeometry(CHIP.r, CHIP.r, CHIP.h, 40, 1);
  const uv = g.attributes.uv, index = g.index, seen = new Set();
  g.groups.forEach((group, k) => {
    for (let j = group.start; j < group.start + group.count; j++) {
      const v = index.getX(j);
      if (seen.has(v)) continue;
      seen.add(v);
      uv.setY(v, k === 0 ? uv.getY(v) * .2 : .2 + uv.getY(v) * .8);
    }
  });
  g.clearGroups();
  return g;
}

function patchCards(material, uniforms) {
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    material.userData.shader = shader;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>
        attribute float aPart;
        attribute float aFace;
        attribute float aGlow;
        varying vec2 vCardUv;
        varying float vPart;
        varying float vFace;
        varying float vGlow;`)
      .replace('#include <uv_vertex>', `#include <uv_vertex>
        vCardUv = uv; vPart = aPart; vFace = aFace; vGlow = aGlow;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform float uTime;
        uniform vec3 uGold;
        varying vec2 vCardUv;
        varying float vPart;
        varying float vFace;
        varying float vGlow;`)
      .replace('#include <map_fragment>', `
        float cell = vPart > .75 ? ( vFace < -.5 ? ${ATLAS.back}. : vFace ) : ( vPart < .25 ? ${ATLAS.back}. : -1. );
        if ( cell > -.5 ) {
          vec2 cellUv = vec2( ( mod( cell, ${ATLAS.cols}. ) + vCardUv.x ) / ${ATLAS.cols}.,
                              1. - ( floor( cell / ${ATLAS.cols}. ) + 1. - vCardUv.y ) / ${ATLAS.rows}. );
          diffuseColor *= texture2D( map, cellUv );
        } else {
          diffuseColor.rgb *= vec3( .86, .84, .78 );
        }`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        float edge = ( vPart > .25 && vPart < .75 ) ? 0. :
          min( min( vCardUv.x, 1. - vCardUv.x ) * ${CARD.w}, min( vCardUv.y, 1. - vCardUv.y ) * ${CARD.h} );
        float pulse = .82 + .18 * sin( uTime * 3. );
        totalEmissiveRadiance += vGlow * pulse * uGold * ( smoothstep( .05, .0, edge ) * 2.4 + .05 );`);
  };
}

function patchChips(material) {
  material.onBeforeCompile = shader => {
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <map_fragment>', 'vec4 chipMask = texture2D( map, vMapUv );')
      .replace('#include <color_fragment>', `
        #ifdef USE_COLOR
          diffuseColor.rgb = mix( vec3( .86, .83, .76 ), vColor.rgb, chipMask.r ) * chipMask.g;
        #endif`);
  };
}

const SHADOW_VERTEX = /* glsl */`
  attribute vec4 aShadow;
  attribute float aRound;
  varying vec2 vP;
  varying vec4 vS;
  varying float vRound;
  void main() {
    vS = aShadow; vRound = aRound;
    vP = ( uv - .5 ) * ( aShadow.zw + 2. * aShadow.y );
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4( position, 1. );
  }`;
const SHADOW_FRAGMENT = /* glsl */`
  varying vec2 vP;
  varying vec4 vS;
  varying float vRound;
  void main() {
    vec2 hs = vS.zw * .5;
    float d;
    if ( vRound > .5 ) {
      d = length( vP ) - hs.x;
    } else {
      vec2 q = abs( vP ) - hs + .04;
      d = length( max( q, 0. ) ) + min( max( q.x, q.y ), 0. ) - .04;
    }
    gl_FragColor = vec4( 0., 0., 0., vS.x * ( 1. - smoothstep( -vS.y * .5, vS.y, d ) ) );
  }`;
const DUST_VERTEX = /* glsl */`
  uniform float uTime;
  uniform float uScale;
  attribute vec3 aSeed;
  varying float vAlpha;
  void main() {
    vec3 p = position;
    float t = uTime * .06;
    p.x += sin( t * 1.7 + aSeed.x * 6.283 ) * .45;
    p.z += cos( t * 1.3 + aSeed.y * 6.283 ) * .45;
    p.y += sin( t * .9 + aSeed.z * 6.283 ) * .3;
    vec4 mv = modelViewMatrix * vec4( p, 1. );
    gl_Position = projectionMatrix * mv;
    float cone = length( p.xz - vec2( .3, .7 ) ) / max( ( 9.5 - p.y ) * .7, .1 );
    vAlpha = ( 1. - smoothstep( .55, 1., cone ) ) * ( .3 + .7 * aSeed.x ) * smoothstep( .2, 1., p.y );
    gl_PointSize = uScale * ( .018 + .03 * aSeed.y ) / -mv.z;
  }`;
const DUST_FRAGMENT = /* glsl */`
  varying float vAlpha;
  void main() {
    float a = smoothstep( .5, .0, length( gl_PointCoord - .5 ) ) * vAlpha * .5;
    gl_FragColor = vec4( vec3( 1., .88, .66 ) * a, a );
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;
const SPARK_VERTEX = /* glsl */`
  uniform float uTime;
  uniform float uStart;
  uniform float uScale;
  uniform vec3 uOrigin;
  attribute vec3 aVel;
  attribute float aSeed;
  varying float vLife;
  varying float vTwinkle;
  void main() {
    float t = uTime - uStart;
    float k = t / ( .8 + aSeed * .7 );
    vec3 p = uOrigin + aVel * t;
    p.y = max( p.y - 4.5 * t * t, .02 );
    vLife = ( t < 0. || k >= 1. ) ? 0. : 1. - k;
    vTwinkle = .55 + .45 * sin( uTime * 38. + aSeed * 60. );
    vec4 mv = modelViewMatrix * vec4( p, 1. );
    gl_Position = projectionMatrix * mv;
    gl_PointSize = vLife > 0. ? uScale * ( .04 + .06 * aSeed ) * ( .4 + .6 * vLife ) / -mv.z : 0.;
  }`;
const SPARK_FRAGMENT = /* glsl */`
  uniform vec3 uGold;
  varying float vLife;
  varying float vTwinkle;
  void main() {
    vec2 c = gl_PointCoord - .5;
    float core = exp( -dot( c, c ) * 70. );
    float glint = exp( -abs( c.x ) * 36. ) * exp( -abs( c.y ) * 7. ) + exp( -abs( c.y ) * 36. ) * exp( -abs( c.x ) * 7. );
    float a = ( core + glint * .45 ) * vLife * vTwinkle;
    gl_FragColor = vec4( uGold * 3. * a, a );
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;
const RING_VERTEX = /* glsl */`
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1. ); }`;
const RING_FRAGMENT = /* glsl */`
  uniform float uTime;
  uniform float uOpacity;
  uniform vec3 uGold;
  varying vec2 vUv;
  void main() {
    float d = length( ( vUv - .5 ) * 2. );
    float ring = exp( -pow( ( d - .8 ) / .045, 2. ) ) + .35 * exp( -pow( ( d - .8 ) / .18, 2. ) );
    float a = ring * ( .72 + .28 * sin( uTime * 2.6 ) ) * uOpacity;
    gl_FragColor = vec4( uGold * .6 * a, a );
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }`;

export function createTable(root, {reducedMotion = false, saveData = false} = {}) {
  const small = Math.min(screen.width, screen.height) < 700;
  let forced = null;
  try { forced = QUALITY[localStorage.getItem('pokerTable.quality')] ? localStorage.getItem('pokerTable.quality') : null; } catch (err) { /* storage blocked */ }
  let tier = forced || (small || saveData || (navigator.hardwareConcurrency || 8) < 4 ? 'medium' : 'high');

  const renderer = new THREE.WebGLRenderer({antialias: true, powerPreference: 'high-performance'});
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;            // redrawn only when something moved
  const canvas = renderer.domElement;
  canvas.setAttribute('role', 'img');
  canvas.tabIndex = -1;
  root.append(canvas);
  const overlay = Object.assign(document.createElement('div'), {className: 'overlay'});
  const hud = Object.assign(document.createElement('div'), {className: 'hud'});
  const tip = Object.assign(document.createElement('div'), {className: 'tip'});
  tip.setAttribute('aria-hidden', 'true');
  const live = Object.assign(document.createElement('div'), {className: 'sr'});
  live.setAttribute('aria-live', 'polite');
  root.append(overlay, hud, tip, live);

  let onScreen = true, lost = false, disposed = false, started = false, loopOn = false, frameRequested = false;
  const owned = [];                                  // disposables
  const own = x => (owned.push(x), x);
  const uTime = {value: 0};
  const uGold = {value: new THREE.Color('#e3b448')};

  const scene = new THREE.Scene();
  scene.background = own(backdrop());
  scene.fog = new THREE.Fog('#070e0b', 16, 34);
  const camera = new THREE.PerspectiveCamera(36, 2, .1, 60);
  camera.position.set(0, 7.6, 9.1);

  function makeEnvironment() {
    const pmrem = new THREE.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const target = pmrem.fromScene(room, .04);
    room.dispose(); pmrem.dispose();
    scene.environment?.dispose();
    scene.environment = target.texture;
  }
  makeEnvironment();
  scene.environmentIntensity = .3;

  // Lights: warm key spot with soft PCF shadows, dim felt-tinted hemisphere, cool rim from behind.
  scene.add(new THREE.HemisphereLight('#cfe8da', '#0a120e', .5));
  const spot = new THREE.SpotLight('#ffe7c7', 70, 26, .66, .7, 1.6);
  spot.position.set(.3, 9.5, .9);
  spot.target.position.set(0, 0, .2);
  spot.shadow.bias = -.0002;
  spot.shadow.normalBias = .015;
  spot.shadow.radius = 4;
  scene.add(spot, spot.target);
  const rim = new THREE.DirectionalLight('#9bb8ff', .45);
  rim.position.set(-6, 5, -7);
  scene.add(rim);

  // Table: physical felt with fibre normals and sheen, padded leather rail, brass trim, lacquered wood.
  const fibres = fibreMaps();
  own(fibres.normal); own(fibres.roughness);
  const feltNormal = fibres.normal, feltRough = fibres.roughness;
  feltNormal.repeat.set(RX * 2 / 1.2, RZ * 2 / 1.2);
  feltRough.repeat.copy(feltNormal.repeat);
  const leatherNormal = own(fibres.normal.clone());
  leatherNormal.repeat.set(90, 1.5);
  const statics = [];
  const add = (mesh, {cast = false, receive = false} = {}) => {
    mesh.castShadow = cast; mesh.receiveShadow = receive;
    mesh.matrixAutoUpdate = false; mesh.updateMatrix();
    scene.add(mesh); statics.push(mesh);
    return mesh;
  };
  const felt = add(new THREE.Mesh(new THREE.CircleGeometry(1, 160).rotateX(-Math.PI / 2).scale(RX, 1, RZ),
    new THREE.MeshPhysicalMaterial({map: own(feltColor(RX, RZ)), normalMap: feltNormal, normalScale: new THREE.Vector2(.35, .35),
      roughnessMap: feltRough, roughness: 1, sheen: .6, sheenRoughness: .85, sheenColor: new THREE.Color('#2a7a52')})), {receive: true});
  const ellipse = (rx, rz, y) => new (class extends THREE.Curve {
    getPoint(t, target = new THREE.Vector3()) { return target.set(rx * Math.cos(t * Math.PI * 2), y, rz * Math.sin(t * Math.PI * 2)); }
  })();
  add(new THREE.Mesh(new THREE.TubeGeometry(ellipse(RX + .2, RZ + .2, .12), 320, .3, 20, true),
    new THREE.MeshPhysicalMaterial({color: '#24150e', roughness: .5, clearcoat: .4, clearcoatRoughness: .45,
      normalMap: leatherNormal, normalScale: new THREE.Vector2(.25, .25)})), {cast: true, receive: true});
  add(new THREE.Mesh(new THREE.TubeGeometry(ellipse(RX - .085, RZ - .085, .026), 320, .026, 10, true),
    new THREE.MeshPhysicalMaterial({color: '#e3b448', metalness: 1, roughness: .28})), {receive: true});
  const apron = add(new THREE.Mesh(new THREE.CylinderGeometry(1, .985, .42, 128, 1, true).scale(RX + .44, 1, RZ + .44),
    new THREE.MeshPhysicalMaterial({color: '#3a2114', roughness: .38, clearcoat: .9, clearcoatRoughness: .2})), {receive: true});
  apron.position.y = -.24; apron.updateMatrix();       // top edge just under the felt and rail
  const pedestal = add(new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.6, 1.2, 48),
    new THREE.MeshStandardMaterial({color: '#140d08', roughness: .6})));
  pedestal.position.y = -.95; pedestal.updateMatrix();
  const floor = add(new THREE.Mesh(new THREE.CircleGeometry(30, 64).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({color: '#0a1410', roughness: .95})), {receive: true});
  floor.position.y = -1.55; floor.updateMatrix();
  felt.userData.kind = 'felt';

  const dealer = new THREE.Mesh(new THREE.CylinderGeometry(.2, .2, .07, 40), [
    new THREE.MeshPhysicalMaterial({color: '#f4f1e8', roughness: .4, clearcoat: .5}),
    new THREE.MeshPhysicalMaterial({map: own(dealerFace()), roughness: .4, clearcoat: .5}),
    new THREE.MeshPhysicalMaterial({color: '#f4f1e8', roughness: .4, clearcoat: .5})]);
  dealer.castShadow = true;
  dealer.position.set(0, .035, 0);
  dealer.rotation.y = Math.PI / 2;
  scene.add(dealer);

  // Cards: one InstancedMesh, one atlas (52 faces + back), the face per instance in aFace.
  const atlas = own(cardAtlas(renderer.capabilities.getMaxAnisotropy()));
  const cardGeo = cardGeometry();
  const aFace = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CARDS).fill(-1), 1);
  const aGlow = new THREE.InstancedBufferAttribute(new Float32Array(MAX_CARDS), 1);
  aFace.setUsage(THREE.DynamicDrawUsage); aGlow.setUsage(THREE.DynamicDrawUsage);
  cardGeo.setAttribute('aFace', aFace);
  cardGeo.setAttribute('aGlow', aGlow);
  const cardMat = new THREE.MeshPhysicalMaterial({map: atlas, roughness: .5, clearcoat: .15, clearcoatRoughness: .5});
  patchCards(cardMat, {uTime, uGold});
  const cardMesh = new THREE.InstancedMesh(cardGeo, cardMat, MAX_CARDS);
  cardMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  cardMesh.castShadow = true; cardMesh.receiveShadow = true; cardMesh.frustumCulled = false;
  cardMesh.layers.enable(1);
  scene.add(cardMesh);

  // Chips: one InstancedMesh; denomination colour per instance through instanceColor.
  const chipMat = new THREE.MeshStandardMaterial({map: own(chipMask()), roughness: .48});
  patchChips(chipMat);
  const chipMesh = new THREE.InstancedMesh(chipGeometry(), chipMat, MAX_CHIPS);
  chipMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  chipMesh.castShadow = true; chipMesh.receiveShadow = true; chipMesh.frustumCulled = false;
  chipMesh.layers.enable(1);
  const denomColors = DENOMS.map(([color]) => new THREE.Color(color));
  for (let i = 0; i < MAX_CHIPS; i++) chipMesh.setColorAt(i, denomColors[0]);   // allocate instanceColor before compiling
  scene.add(chipMesh);

  // Contact shadows: a soft blob or rounded rectangle under everything that touches the felt.
  const shadowGeo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  const aShadow = new THREE.InstancedBufferAttribute(new Float32Array(MAX_SHADOWS * 4), 4);
  const aRound = new THREE.InstancedBufferAttribute(new Float32Array(MAX_SHADOWS), 1);
  aShadow.setUsage(THREE.DynamicDrawUsage); aRound.setUsage(THREE.DynamicDrawUsage);
  shadowGeo.setAttribute('aShadow', aShadow);
  shadowGeo.setAttribute('aRound', aRound);
  const shadowMesh = new THREE.InstancedMesh(shadowGeo, new THREE.ShaderMaterial({
    vertexShader: SHADOW_VERTEX, fragmentShader: SHADOW_FRAGMENT, transparent: true, depthWrite: false}), MAX_SHADOWS);
  shadowMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  shadowMesh.frustumCulled = false;
  shadowMesh.renderOrder = -1;
  scene.add(shadowMesh);

  // Ambient: dust drifting in the spotlight cone (positions animated in the vertex shader).
  const dustCount = QUALITY.high.dust;
  const dustGeo = new THREE.BufferGeometry();
  const dustPos = new Float32Array(dustCount * 3), dustSeed = new Float32Array(dustCount * 3);
  for (let i = 0; i < dustCount; i++) {
    const r = 4.2 * Math.sqrt(hash(i, 1)), a = hash(i, 2) * Math.PI * 2;
    dustPos.set([.3 + r * Math.cos(a), .4 + hash(i, 3) * 5.6, .7 + r * Math.sin(a) * .7], i * 3);
    dustSeed.set([hash(i, 4), hash(i, 5), hash(i, 6)], i * 3);
  }
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  dustGeo.setAttribute('aSeed', new THREE.BufferAttribute(dustSeed, 3));
  const uScale = {value: 400};
  const dust = new THREE.Points(dustGeo, new THREE.ShaderMaterial({uniforms: {uTime, uScale},
    vertexShader: DUST_VERTEX, fragmentShader: DUST_FRAGMENT, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending}));
  dust.frustumCulled = false;
  scene.add(dust);

  // Showdown sparkle burst: GPU points under gravity, restarted by moving uStart/uOrigin.
  const sparkCount = 150;
  const sparkGeo = new THREE.BufferGeometry();
  const sparkVel = new Float32Array(sparkCount * 3), sparkSeed = new Float32Array(sparkCount);
  for (let i = 0; i < sparkCount; i++) {
    const a = hash(i, 7) * Math.PI * 2, up = .45 + .55 * hash(i, 8), speed = 1.1 + 2.1 * hash(i, 9);
    const flat = Math.sqrt(1 - up * up);
    sparkVel.set([Math.cos(a) * flat * speed, up * speed * 1.4, Math.sin(a) * flat * speed], i * 3);
    sparkSeed[i] = hash(i, 10);
  }
  sparkGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(sparkCount * 3), 3));
  sparkGeo.setAttribute('aVel', new THREE.BufferAttribute(sparkVel, 3));
  sparkGeo.setAttribute('aSeed', new THREE.BufferAttribute(sparkSeed, 1));
  const sparkUniforms = {uTime, uScale, uGold, uStart: {value: -10}, uOrigin: {value: new THREE.Vector3()}};
  const sparks = new THREE.Points(sparkGeo, new THREE.ShaderMaterial({uniforms: sparkUniforms,
    vertexShader: SPARK_VERTEX, fragmentShader: SPARK_FRAGMENT, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending}));
  sparks.frustumCulled = false;
  sparks.visible = false;
  scene.add(sparks);

  // Acting seat: a soft gold ring painted on the felt in front of the seat.
  const ringUniforms = {uTime, uGold, uOpacity: {value: 0}};
  const ring = new THREE.Mesh(new THREE.PlaneGeometry(1.75, 1.25).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
    uniforms: ringUniforms, vertexShader: RING_VERTEX, fragmentShader: RING_FRAGMENT,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending}));
  ring.position.y = .002;
  scene.add(ring);

  // Invisible pick proxies (layer 1 only): seat areas and the pot.
  const proxyGeo = new THREE.CircleGeometry(1, 24).rotateX(-Math.PI / 2);
  const proxyMat = new THREE.MeshBasicMaterial();
  let proxies = [];

  // ---------------------------------------------------------------- pools
  const chipRecords = Array.from({length: MAX_CHIPS}, (_, i) => ({i, alive: false, denom: 0, p: new THREE.Vector3(),
    q: new THREE.Quaternion(), yaw: 0, flying: false, hidden: false, stack: null}));
  const cardRecords = Array.from({length: MAX_CARDS}, (_, i) => ({i, alive: false, face: -1, card: null,
    p: new THREE.Vector3(), yaw: 0, roll: 0, sy: 1, glow: 0, hover: 0, hidden: false, owner: null}));
  let chipFree = [], chipTop = 0, cardTop = 0;
  let chipsDirty = true, cardsDirty = true, pickDirty = true;

  function resetPools() {
    chipRecords.forEach(c => { c.alive = false; c.stack = null; });
    cardRecords.forEach(c => { c.alive = false; c.owner = null; });
    chipFree = []; chipTop = 0; cardTop = 0;
    chipsDirty = cardsDirty = true;
  }
  function newChip(denom, stack) {
    const c = chipFree.length ? chipFree.pop() : chipTop < MAX_CHIPS ? chipRecords[chipTop++] : null;
    if (!c) return null;
    Object.assign(c, {alive: true, denom, stack, flying: false, hidden: false});
    chipMesh.setColorAt(c.i, denomColors[denom]);
    chipMesh.instanceColor.needsUpdate = true;
    chipsDirty = true;
    return c;
  }
  function freeChip(c) {
    c.alive = false; c.stack = null;
    chipFree.push(c);
    chipsDirty = true;
  }
  function newCard(face, card, owner) {
    if (cardTop >= MAX_CARDS) return null;
    const c = cardRecords[cardTop++];
    Object.assign(c, {alive: true, face, card, owner, sy: 1, glow: 0, hover: 0, hidden: false, roll: 0, yaw: 0});
    cardsDirty = true;
    return c;
  }

  // ---------------------------------------------------------------- chip stacks
  // A stack is columns of chips around an anchor; each column sits in a hex slot. Slots are tried
  // nearest first, skipping ones that would land on cards, the board or off the felt.
  function makeStack(kind, seat, anchor, avoid = []) {
    const score = ([u, v]) => {
      const x = anchor.x + u, z = anchor.z + v;
      let s = Math.hypot(u, v);
      if ((x / (RX - .35)) ** 2 + (z / (RZ - .35)) ** 2 > 1) s += 6;
      for (const a of avoid) {
        const d = a.w ? Math.max(Math.abs(x - a.x) - a.w, Math.abs(z - a.z) - a.d) : Math.hypot(x - a.x, z - a.z) - a.r;
        if (d < 0) s += 3 - d * 4;
      }
      return s;
    };
    const order = HEX.map((_, k) => k).sort((a, b) => score(HEX[a]) - score(HEX[b]) || a - b);
    return {kind, seat, anchor: anchor.clone(), columns: [], order};
  }
  const BOARD_AREA = {x: 0, z: -.3, w: 1.95, d: .62}, DECK_AREA = {x: DECK.x, z: DECK.z, r: .62}, MUCK_AREA = {x: MUCK.x, z: MUCK.z, r: .62};
  const slotXZ = (stack, slot) => {
    const [u, v] = HEX[Math.min(slot, HEX.length - 1)];
    return [stack.anchor.x + u, stack.anchor.z + v];
  };
  function freeSlot(stack) {
    const used = new Set(stack.columns.map(col => col.slot));
    return stack.order.find(k => !used.has(k)) ?? stack.order[stack.order.length - 1];
  }
  function chipRest(col, level, c) {
    c.p.set(col.x + (hash(c.i, level) - .5) * .012, CHIP.h * (level + .5), col.z + (hash(level, c.i) - .5) * .012);
    c.yaw = hash(c.i, 99) * Math.PI * 2;
    c.q.setFromAxisAngle(Y, c.yaw);
  }
  function addColumn(stack, denom) {
    const slot = freeSlot(stack);
    const [x, z] = slotXZ(stack, slot);
    const col = {slot, x, z, denom, chips: []};
    stack.columns.push(col);
    return col;
  }
  // Instantly lay out `amount` as columns; returns nothing (used by build and stack changes).
  function fillStack(stack, amount, bigBlind) {
    decompose(amount, bigBlind).forEach((count, denom) => {
      for (let start = 0; start < count; start += COLUMN_MAX) {
        const col = addColumn(stack, denom);
        for (let k = start; k < Math.min(count, start + COLUMN_MAX); k++) {
          const c = newChip(denom, stack);
          if (!c) return;
          chipRest(col, col.chips.length, c);
          col.chips.push(c);
        }
      }
    });
  }
  function clearStack(stack) {
    stack.columns.forEach(col => col.chips.forEach(freeChip));
    stack.columns = [];
  }
  const stackTop = stack => stack.columns.reduce((top, col) => Math.max(top, col.chips.length), 0) * CHIP.h;
  // Change a stack's amount: remove chips from the tops of columns when that is enough, else re-lay it.
  function setStackAmount(stack, amount, bigBlind) {
    const want = decompose(amount, bigBlind);
    const have = DENOMS.map((_, d) => stack.columns.filter(col => col.denom === d).reduce((n, col) => n + col.chips.length, 0));
    if (want.every((n, d) => n <= have[d])) {
      want.forEach((n, d) => {
        let extra = have[d] - n;
        while (extra > 0) {
          const col = stack.columns.filter(c => c.denom === d && c.chips.length).sort((a, b) => b.chips.length - a.chips.length)[0];
          freeChip(col.chips.pop());
          extra--;
        }
      });
      stack.columns = stack.columns.filter(col => col.chips.length);
    } else {
      clearStack(stack);
      fillStack(stack, amount, bigBlind);
    }
  }

  // ---------------------------------------------------------------- tweens and physical motion
  const tweens = new Set();
  let speed = 1;
  const tween = (ms, step) => new Promise(resolve => tweens.add({t: 0, ms, step, resolve}));
  const wait = ms => ms > 0 ? tween(ms, noop) : Promise.resolve();
  function stepTweens(dtMs) {
    for (const tw of tweens) {
      tw.t += dtMs * speed;
      const done = tw.t >= tw.ms;
      tw.step(done ? 1 : tw.t / tw.ms, Math.min(tw.t, tw.ms) / 1000);
      if (done) { tweens.delete(tw); tw.resolve(); }
    }
  }

  const qTmp = new THREE.Quaternion(), axisTmp = new THREE.Vector3();
  // Ballistic toss from `from` to the chip's current (rest) pose: one flight under gravity with a
  // whole number of tumbles, a small bounce, then a damped wobble on its edge until it lies flat.
  function tossChip(c, from, delay) {
    const to = c.p.clone(), yaw = c.yaw;
    const T = clamp(.34 + from.distanceTo(to) * .05, .36, .62);
    const vx = (to.x - from.x) / T, vz = (to.z - from.z) / T, vy = (to.y - from.y) / T + .5 * GRAVITY * T;
    const bounceV = (GRAVITY * T - vy) * .2, bounceT = 2 * bounceV / GRAVITY, settle = .34;
    const tumbleAxis = new THREE.Vector3(Math.cos(hash(c.i, 3) * 6.28), 0, Math.sin(hash(c.i, 3) * 6.28));
    const turns = 1 + Math.round(hash(c.i, 4));
    const yawQ = new THREE.Quaternion().setFromAxisAngle(Y, yaw);
    c.hidden = true; c.flying = true; chipsDirty = true;
    return wait(delay).then(() => {
      c.hidden = false;
      return tween((T + bounceT + settle) * 1000, (k, s) => {
        if (s < T) {
          c.p.set(from.x + vx * s, from.y + vy * s - .5 * GRAVITY * s * s, from.z + vz * s);
          c.q.copy(yawQ).multiply(qTmp.setFromAxisAngle(tumbleAxis, turns * Math.PI * 2 * s / T));
        } else {
          const tt = s - T, tilt = .16 * Math.exp(-tt * 10) * Math.sin(tt * 34), phase = tt * 22;
          c.p.copy(to);
          if (tt < bounceT) c.p.y += bounceV * tt - .5 * GRAVITY * tt * tt;
          c.p.y += CHIP.r * Math.abs(Math.sin(tilt));          // the low edge stays on the surface below
          axisTmp.set(Math.cos(phase), 0, Math.sin(phase));
          c.q.copy(yawQ).multiply(qTmp.setFromAxisAngle(axisTmp, tilt));
        }
        if (k === 1) { c.p.copy(to); c.q.copy(yawQ); c.flying = false; }
        chipsDirty = true;
      });
    });
  }
  // Push a whole column across the felt; it decelerates like a stack slid by hand.
  function slideColumn(col, x, z, delay, ms = 560) {
    const starts = col.chips.map(c => [c.p.x, c.p.z]), dx = x - col.x, dz = z - col.z;
    col.x = x; col.z = z;
    return wait(delay).then(() => tween(ms, k => {
      const s = friction(k);
      col.chips.forEach((c, i) => { c.p.x = starts[i][0] + dx * s; c.p.z = starts[i][1] + dz * s; });
      chipsDirty = true;
    }));
  }
  // Pitch a card from the deck: a low arc for 70% of the time, then it skids to rest on the felt.
  function dealCard(c, delay, flip) {
    const to = c.p.clone(), yaw = c.yaw, roll = c.roll;
    const from = new THREE.Vector3(DECK.x, DECK_H + CARD.t / 2, DECK.z);
    const dist = from.distanceTo(to), apex = .16 + dist * .045, spin = (hash(c.i, 5) - .5) * 1.6;
    c.hidden = true; c.roll = Math.PI; cardsDirty = true;
    return wait(delay).then(() => {
      c.hidden = false;
      return tween(360 + dist * 38, k => {
        const air = Math.min(1, k / .7);
        const s = k < .7 ? .85 * air : .85 + .15 * friction((k - .7) / .3);
        c.p.set(lerp(from.x, to.x, s), lerp(from.y, to.y, air) + 4 * apex * air * (1 - air), lerp(from.z, to.z, s));
        c.yaw = lerp(DECK_YAW + spin, yaw, easeOut(k));
        cardsDirty = true;
      });
    }).then(() => flip ? flipCard(c, roll) : null);
  }
  // Turn a card over about its long edge: it lifts by half its width at the vertical point.
  function flipCard(c, toRoll, ms = 360) {
    const from = c.roll, base = c.p.y;
    return tween(ms, k => {
      c.roll = lerp(from, toRoll, easeInOut(k));
      c.p.y = base + (CARD.w / 2) * Math.abs(Math.sin(c.roll)) + .02 * Math.sin(Math.PI * k);
      if (k === 1) c.p.y = base;
      cardsDirty = true;
    });
  }
  function slideCard(c, to, yaw, ms, delay = 0) {
    return wait(delay).then(() => {
      const from = c.p.clone(), yaw0 = c.yaw;
      return tween(ms, k => {
        const s = friction(k);
        c.p.lerpVectors(from, to, s);
        c.p.y = lerp(from.y, to.y, s);
        c.yaw = lerpAngle(yaw0, yaw, s);
        cardsDirty = true;
      });
    });
  }

  // ---------------------------------------------------------------- the view model
  let seats = [], board = [], pot = null, muck = [], t0 = null, liveModel = null;
  let labels = [], seatButtons = [], betLabels = [], potLabel = null;
  const button = {from: new THREE.Vector3(), to: new THREE.Vector3()};

  const muckSpot = k => new THREE.Vector3(MUCK.x + (hash(k, 11) - .5) * .25, CARD.t * (k + .5), MUCK.z + (hash(k, 12) - .5) * .2);
  const muckYaw = k => (hash(k, 13) - .5) * 1.4;

  function placeHoleCards(seat, t, i, cards) {
    const g = seat.g;
    return cards.map((card, j) => {
      const c = newCard(card ? cardIndex(card) : -1, card, {kind: 'seat', seat: i});
      if (!c) return null;
      c.p.set(g.cards.x + Math.cos(g.yaw) * (j - .5) * .7, CARD.t / 2 + j * .0015, g.cards.z - Math.sin(g.yaw) * (j - .5) * .7);
      c.yaw = g.yaw + (j - .5) * .12;
      c.roll = card ? 0 : Math.PI;
      return c;
    }).filter(Boolean);
  }
  function addMuck(face, card) {
    const k = muck.length, c = newCard(face, card, {kind: 'muck'});
    if (!c) return null;
    c.p.copy(muckSpot(k)); c.yaw = muckYaw(k); c.roll = Math.PI;
    muck.push(c);
    return c;
  }
  function boardSpot(i) { return new THREE.Vector3((i - 2) * .72, CARD.t / 2, -.3); }

  function build(t) {
    resetPools();
    t0 = t;
    muck = [];
    const n = t.seats.length;
    const deck = newCard(-1, null, {kind: 'deck'});
    deck.p.set(DECK.x, DECK_H / 2, DECK.z); deck.yaw = DECK_YAW; deck.roll = Math.PI; deck.sy = DECK_H / CARD.t;
    seats = t.seats.map((seat, i) => {
      const g = seatGeometry(n, i);
      const cardsArea = {x: g.cards.x, z: g.cards.z, r: .78};
      const s = {g, cards: [], stack: makeStack('stack', i, g.stack, [cardsArea, {x: g.bet.x, z: g.bet.z, r: .3}, BOARD_AREA, DECK_AREA, MUCK_AREA]),
        bet: makeStack('bet', i, g.bet, [cardsArea, BOARD_AREA, DECK_AREA, MUCK_AREA])};
      if (seat.active) s.cards = placeHoleCards(s, t, i, seat.cards);
      else for (let k = 0; k < 2; k++) addMuck(-1, null);
      fillStack(s.stack, seat.stack, t.big_blind);
      fillStack(s.bet, seat.bet, t.big_blind);
      return s;
    });
    pot = makeStack('pot', null, POT, [BOARD_AREA, DECK_AREA, MUCK_AREA, ...seats.map(s => ({x: s.g.cards.x, z: s.g.cards.z, r: .78}))]);
    fillStack(pot, t.pot - t.seats.reduce((sum, seat) => sum + seat.bet, 0), t.big_blind);
    board = t.board.map((card, i) => {
      const c = newCard(cardIndex(card), card, {kind: 'board', slot: i});
      c.p.copy(boardSpot(i));
      return c;
    });
    dealer.visible = n > 0;
    if (n > 0) button.to.copy(seatGeometry(n, t.button).button).setY(.035);
    if (!n) { /* empty table while the first state loads */ }
    else if (!dealer.userData.placed || reducedMotion) { dealer.position.copy(button.to); dealer.userData.placed = true; }
    else if (dealer.position.distanceTo(button.to) > .01) {
      const from = dealer.position.clone();
      tween(520, k => { dealer.position.lerpVectors(from, button.to, friction(k)); chipsDirty = true; });
    }
    proxies.forEach(p => scene.remove(p));
    proxies = seats.map((s, i) => {
      const mesh = new THREE.Mesh(proxyGeo, proxyMat);
      const mid = s.g.cards.clone().lerp(s.g.stack, .35);
      mesh.position.copy(mid); mesh.scale.set(1.45, 1, 1.05); mesh.rotation.y = s.g.yaw;
      mesh.layers.set(1); mesh.userData = {kind: 'seat', seat: i};
      scene.add(mesh);
      return mesh;
    });
    const potProxy = new THREE.Mesh(proxyGeo, proxyMat);
    potProxy.position.copy(POT); potProxy.scale.set(.75, 1, .65); potProxy.layers.set(1); potProxy.userData = {kind: 'pot'};
    scene.add(potProxy); proxies.push(potProxy);
    proxies.forEach(p => p.updateMatrixWorld());
    liveModel = modelFrom(t);
    buildLabels(t);
    setActor(t.actor);
    pickDirty = true;
  }

  // Live numbers shown in the labels while an animation plays (start: prev table, end: next table).
  function modelFrom(t) {
    return {pot: t.pot, street: t.street, actor: t.actor, result: t.result,
      seats: t.seats.map(seat => ({...seat}))};
  }

  // ---------------------------------------------------------------- labels, HUD and accessibility
  function seatLabel(seat) {
    return `${seat.name}${seat.position ? `, ${seat.position}` : ''}: stack ${num(seat.stack)}` +
      `${seat.bet ? `, bet ${num(seat.bet)}` : ''}${seat.active ? '' : ', folded'}` +
      `${seat.last ? `, last action ${seat.last}` : ''}. Focus the camera on this seat.`;
  }
  function seatHTML(seat, i, model, bb) {
    return `<span class="nm">${esc(seat.name)}<span class="pos">${esc(seat.position)}</span></span>` +
      `<span class="st"><b>${num(seat.stack)}</b> (${num(seat.stack / bb)} BB)</span>` +
      (seat.last ? `<span class="act">${esc(seat.last)}</span>` : '');
  }
  function buildLabels(t) {
    overlay.textContent = '';
    labels = []; seatButtons = []; betLabels = [];
    const tagAt = (el, anchor) => { el.classList.add('tag'); overlay.append(el); labels.push({el, anchor}); return el; };
    seats.forEach((s, i) => {
      const wrap = tagAt(document.createElement('div'), s.g.tag);
      const btn = Object.assign(document.createElement('button'), {type: 'button', className: 'seat'});
      btn.addEventListener('click', () => focusSeat(i));
      wrap.append(btn);
      seatButtons.push(btn);
      betLabels.push(tagAt(Object.assign(document.createElement('div'), {className: 'amount'}),
        s.g.bet.clone().add(new THREE.Vector3(0, .05, 0)).addScaledVector(new THREE.Vector3(Math.cos(s.g.yaw), 0, -Math.sin(s.g.yaw)), .62)));
    });
    potLabel = tagAt(Object.assign(document.createElement('div'), {className: 'pot'}), POT.clone().add(new THREE.Vector3(0, 0, .66)));
    hud.textContent = '';
    const street = Object.assign(document.createElement('div'), {className: 'street'});
    const views = Object.assign(document.createElement('div'), {className: 'views'});
    views.setAttribute('role', 'group');
    views.setAttribute('aria-label', 'Camera view');
    const heroName = t.seats[0]?.name === 'You' ? 'Your seat' : 'Hero seat';
    for (const [key, text] of [['overview', 'Overview'], ['hero', heroName], ['top', 'Top-down']]) {
      const b = Object.assign(document.createElement('button'), {type: 'button', textContent: text});
      b.dataset.view = key;
      b.setAttribute('aria-pressed', String(key === view));
      b.addEventListener('click', () => setView(key));
      views.append(b);
    }
    const hint = Object.assign(document.createElement('div'), {className: 'hint', textContent: 'Drag to orbit, scroll to zoom'});
    hud.append(street, views, hint);
    renderLabels();
  }
  let bannerShown = null;
  function renderLabels() {
    const m = liveModel, bb = t0.big_blind;
    m.seats.forEach((seat, i) => {
      const btn = seatButtons[i];
      if (!btn) return;
      btn.innerHTML = seatHTML(seat, i, m, bb);
      btn.classList.toggle('out', !seat.active);
      btn.classList.toggle('acting', m.actor === i);
      btn.setAttribute('aria-label', seatLabel(seat));
      betLabels[i].textContent = seat.bet ? num(seat.bet) : '';
    });
    potLabel.innerHTML = m.pot ? `Pot ${num(m.pot)}<small>${num(m.pot / bb)} BB</small>` : '';
    hud.querySelector('.street').innerHTML = `${esc(capital(m.street))}`;
    const text = m.result ? bannerText({...t0, result: m.result, seats: m.seats}) : '';
    if (text !== bannerShown) {
      hud.querySelector('.banner')?.remove();
      bannerShown = text;
      if (text) {
        const banner = Object.assign(document.createElement('div'), {className: 'banner enter'});
        banner.setAttribute('role', 'status');
        banner.innerHTML = text;
        hud.append(banner);
        requestAnimationFrame(() => requestAnimationFrame(() => banner.classList.remove('enter')));
      }
    }
    const actor = m.actor !== null && m.actor !== undefined ? m.seats[m.actor] : null;
    const hero = t0.seats[0], heroCards = hero && hero.cards.length && hero.cards.every(Boolean) ? hero.cards : null;
    canvas.setAttribute('aria-label', `3D poker table, ${m.street}: pot ${num(m.pot)}, board ` +
      `${t0.board.length ? t0.board.map(cardName).join(', ') : 'empty'}` +
      `${heroCards ? `, ${hero.name} holding ${heroCards.map(cardName).join(' and ')}` : ''}${actor ? `, ${actor.name} to act` : ''}.`);
  }
  function pulseSeat(i, text) {
    const seat = liveModel.seats[i];
    seat.last = text;
    renderLabels();
    const btn = seatButtons[i];
    if (!btn || reducedMotion) return;
    btn.classList.add('pulse');
    setTimeout(() => btn.classList.remove('pulse'), 170);
  }

  // Actor ring: slides to the acting seat and fades in or out.
  const ringTo = new THREE.Vector3();
  function setActor(actor) {
    const on = actor !== null && actor !== undefined && seats[actor];
    if (on) {
      ringTo.copy(seats[actor].g.cards).setY(.002);
      const from = ring.position.clone(), yaw0 = ring.rotation.y, yaw1 = seats[actor].g.yaw, o0 = ringUniforms.uOpacity.value;
      if (reducedMotion || o0 < .05) { ring.position.copy(ringTo); ring.rotation.y = yaw1; }
      if (reducedMotion) { ringUniforms.uOpacity.value = 1; return; }
      tween(300, k => {
        const e = easeOut(k);
        if (o0 >= .05) { ring.position.lerpVectors(from, ringTo, e); ring.rotation.y = lerpAngle(yaw0, yaw1, e); }
        ringUniforms.uOpacity.value = lerp(o0, 1, e);
      });
    } else {
      const o0 = ringUniforms.uOpacity.value;
      if (reducedMotion) ringUniforms.uOpacity.value = 0;
      else tween(260, k => { ringUniforms.uOpacity.value = lerp(o0, 0, easeOut(k)); });
    }
  }

  // ---------------------------------------------------------------- animated steps
  async function dealIn(t) {
    const jobs = [];
    seats.forEach((s, i) => {                      // blinds / existing bets tossed in from the stacks
      const from = s.stack.anchor.clone().setY(stackTop(s.stack) + CHIP.h);
      s.bet.columns.forEach((col, ci) => col.chips.forEach((c, k) => jobs.push(tossChip(c, from, i * 120 + (ci * 3 + k) * 60))));
    });
    const n = seats.length, order = [];
    for (let round = 0; round < 2; round++) {
      for (let k = 1; k <= n; k++) {
        const s = seats[(t.button + k) % n];
        if (s.cards[round]) order.push(s.cards[round]);
      }
    }
    order.forEach((c, k) => jobs.push(dealCard(c, 380 + k * 85, c.roll === 0)));
    const boardStart = 380 + order.length * 85 + 300;
    board.forEach((c, k) => jobs.push(dealCard(c, boardStart + k * 110, true)));
    await Promise.all(jobs);
  }

  async function bet(i, amount, model) {
    const s = seats[i], bb = t0.big_blind;
    const from = s.stack.anchor.clone().setY(stackTop(s.stack) + CHIP.h * .5);
    setStackAmount(s.stack, model.seats[i].stack, bb);
    const jobs = [];
    let k = 0;
    decompose(amount, bb).forEach((count, denom) => {
      for (let j = 0; j < count; j++) {
        let col = s.bet.columns.find(c => c.denom === denom && c.chips.length < COLUMN_MAX);
        if (!col) col = addColumn(s.bet, denom);
        const c = newChip(denom, s.bet);
        if (!c) return;
        chipRest(col, col.chips.length, c);
        col.chips.push(c);
        jobs.push(tossChip(c, from, k++ * 70));
      }
    });
    await Promise.all(jobs);
  }

  async function fold(i) {
    const s = seats[i];
    await Promise.all(s.cards.filter(c => c.roll === 0).map(c => flipCard(c, Math.PI, 300)));
    await Promise.all(s.cards.map((c, j) => {
      const k = muck.length;
      muck.push(c);
      c.owner = {kind: 'muck'};
      return slideCard(c, muckSpot(k), muckYaw(k), 620, j * 90);
    }));
    s.cards = [];
  }

  async function sweep(model) {
    const jobs = [];
    let k = 0;
    seats.forEach((s, i) => {
      s.bet.columns.forEach(col => {
        const slot = freeSlot(pot);
        const [x, z] = slotXZ(pot, slot);
        col.slot = slot;
        pot.columns.push(col);
        col.chips.forEach(c => { c.stack = pot; });
        jobs.push(slideColumn(col, x, z, k++ * 45));
      });
      s.bet.columns = [];
      model.seats[i].bet = 0;
    });
    if (!jobs.length) return;
    renderLabels();
    await Promise.all(jobs);
  }

  async function dealBoard(cards, start) {
    const jobs = cards.map((card, k) => {
      const c = newCard(cardIndex(card), card, {kind: 'board', slot: start + k});
      c.p.copy(boardSpot(start + k));
      board.push(c);
      return dealCard(c, k * 130, false);
    });
    await Promise.all(jobs);
    await wait(120);
    await Promise.all(board.slice(start).map((c, k) => wait(k * 90).then(() => flipCard(c, 0))));
  }

  async function showdown(prev, next) {
    const reveals = [];
    next.seats.forEach((seat, i) => {
      if (!seats[i] || !seat.cards.length || !seat.cards[0] || (prev.seats[i].cards[0] ?? null) !== null) return;
      seats[i].cards.forEach((c, j) => {
        c.card = seat.cards[j]; c.face = cardIndex(seat.cards[j]);
        cardsDirty = true;
        reveals.push(wait(j * 110).then(() => flipCard(c, 0, 420)));
      });
    });
    await Promise.all(reveals);
    if (reveals.length) await wait(260);
    const winners = next.result.winners.filter(i => seats[i]);
    if (next.result.showdown) {
      winners.forEach(i => seats[i].cards.forEach(c => tween(420, k => { c.glow = easeOut(k); cardsDirty = true; })));
    }
    if (!winners.length) return;
    const columns = [...pot.columns, ...seats.flatMap(s => s.bet.columns)];
    seats.forEach(s => { s.bet.columns = []; });
    pot.columns = [];
    const jobs = columns.map((col, k) => {
      const target = seats[winners[k % winners.length]].stack;
      const slot = freeSlot(target);
      const [x, z] = slotXZ(target, slot);
      col.slot = slot;
      target.columns.push(col);
      col.chips.forEach(c => { c.stack = target; });
      return slideColumn(col, x, z, 260 + k * 40, 720);
    });
    await Promise.all(jobs);
    winners.forEach((i, k) => burst(seats[i].stack.anchor, k * .12));
  }

  function burst(at, delay = 0) {
    if (reducedMotion) return;
    sparkUniforms.uOrigin.value.set(at.x, .15, at.z);
    sparkUniforms.uStart.value = uTime.value + delay;
    sparks.visible = true;
  }

  const continues = (prev, next) => prev.seats.length === next.seats.length && next.events.length >= prev.events.length &&
    prev.board.every((card, i) => next.board[i] === card) && prev.events.every((e, i) => next.events[i]?.seq === e.seq);

  async function playThrough(prev, next) {
    const model = liveModel;
    let street = prev.street, shown = prev.board.length;
    for (const e of next.events.slice(prev.events.length)) {
      if (e.street && e.street !== street) {
        await sweep(model);
        const want = BOARD_SIZES[e.street] ?? shown;
        if (want > shown) {
          model.street = e.street; renderLabels();
          await dealBoard(next.board.slice(shown, want), shown);
          shown = want;
        }
        street = e.street;
      }
      model.actor = e.seat; setActor(e.seat);
      await wait(140);
      pulseSeat(e.seat, e.text);
      live.textContent = `${model.seats[e.seat].name}: ${e.text}`;
      if (e.action === 'f') {
        model.seats[e.seat].active = false;
        renderLabels();
        await fold(e.seat);
      } else if (e.amount > 0) {
        model.seats[e.seat].stack -= e.amount;
        model.seats[e.seat].bet += e.amount;
        model.pot += e.amount;
        renderLabels();
        await bet(e.seat, e.amount, model);
      } else {
        await wait(260);
      }
      await wait(120);
    }
    const ended = next.result && !prev.result;
    if (next.board.length > shown || ended) await sweep(model);
    while (next.board.length > shown) {             // all-in run-out: one street at a time
      const want = shown < 3 ? 3 : shown + 1;
      model.street = Object.keys(BOARD_SIZES).find(k => BOARD_SIZES[k] === want) || model.street; renderLabels();
      await dealBoard(next.board.slice(shown, want), shown);
      shown = want;
      await wait(260);
    }
    if (ended) {
      model.actor = null; setActor(null);
      await showdown(prev, next);
    }
  }

  async function transition(prev, next) {
    const fresh = !prev || prev.mode !== next.mode || prev.hand_id !== next.hand_id;
    if (reducedMotion) { build(next); return; }
    if (fresh) {
      const seen = !prev && remembered(next);
      build(next);
      if (!seen && (next.mode === 'play' || !prev)) await dealIn(next);
      return;
    }
    if (next.mode !== 'play' || !continues(prev, next)) { build(next); return; }
    liveModel = modelFrom(prev);
    await playThrough(prev, next);
    finish(next);
  }

  // After an animated hand step the chips and cards stay where the animation left them; the
  // labels, ring and banner switch to the authoritative next table.
  function finish(next) {
    t0 = next;
    liveModel = modelFrom(next);
    renderLabels();
    setActor(next.actor);
  }

  function remembered(t) {
    try {
      const stored = JSON.parse(sessionStorage.getItem(`pokerTable:${t.mode}`) || 'null');
      return Boolean(stored && stored.hash === hashString(JSON.stringify(t)));
    } catch (err) { return false; }
  }
  function remember(t) {
    try { sessionStorage.setItem(`pokerTable:${t.mode}`, JSON.stringify({hash: hashString(JSON.stringify(t))})); }
    catch (err) { /* storage blocked: animations may replay after a reload, nothing else changes */ }
  }

  let current = null, queue = Promise.resolve(), queued = 0;
  function update(table) {
    queued++;
    speed = queued > 2 ? Infinity : queued > 1 ? 5 : 1;    // a newer state is waiting: finish quickly
    queue = queue.then(() => transition(current, table)).catch(err => {
      console.warn('Table animation skipped:', err);
      tweens.clear();
      build(table);
    }).then(() => {
      current = table;
      queued--;
      speed = queued > 1 ? Infinity : queued ? 5 : 1;
      remember(table);
      invalidate();
    });
    invalidate();
  }

  // ---------------------------------------------------------------- per-frame sync
  const m4 = new THREE.Matrix4(), v3 = new THREE.Vector3(), s3 = new THREE.Vector3(), q4 = new THREE.Quaternion();
  const ZERO = new THREE.Matrix4().makeScale(0, 0, 0);
  let shadowCount = 0;
  function shadow(x, z, yaw, sx, sz, round, opacity, blur) {
    if (shadowCount >= MAX_SHADOWS) return;
    const i = shadowCount++;
    q4.setFromAxisAngle(Y, yaw);
    m4.compose(v3.set(x, .0012, z), q4, s3.set(sx + 2 * blur, 1, sz + 2 * blur));
    shadowMesh.setMatrixAt(i, m4);
    aShadow.setXYZW(i, opacity, blur, sx, sz);
    aRound.setX(i, round ? 1 : 0);
  }
  function syncScene() {
    if (!chipsDirty && !cardsDirty) return false;
    shadowCount = 0;
    const one = s3;
    for (let i = 0; i < chipTop; i++) {
      const c = chipRecords[i];
      if (!c.alive || c.hidden) { chipMesh.setMatrixAt(i, ZERO); continue; }
      chipMesh.setMatrixAt(i, m4.compose(c.p, c.q, one.set(1, 1, 1)));
      if (c.p.y < CHIP.h * .75 || c.flying) {
        const h = Math.max(0, c.p.y - CHIP.h / 2);
        shadow(c.p.x, c.p.z, 0, CHIP.r * 2, CHIP.r * 2, true, .55 * clamp(1 - h * 1.4, .12, 1), .045 + h * .2);
      }
    }
    chipMesh.count = chipTop;
    chipMesh.instanceMatrix.needsUpdate = true;
    for (let i = 0; i < cardTop; i++) {
      const c = cardRecords[i];
      if (!c.alive || c.hidden) { cardMesh.setMatrixAt(i, ZERO); continue; }
      q4.setFromAxisAngle(Y, c.yaw).multiply(qTmp.setFromAxisAngle(Z, c.roll));
      cardMesh.setMatrixAt(i, m4.compose(c.p, q4, one.set(1, c.sy, 1)));
      aFace.setX(i, c.face);
      aGlow.setX(i, Math.max(c.glow, c.hover * .3));
      const h = Math.max(0, c.p.y - CARD.t * c.sy / 2);
      if (c.owner?.kind === 'deck') shadow(c.p.x, c.p.z, c.yaw, CARD.w, CARD.h, false, .65, .06);
      else if (h < .02 || c.p.y < .6) shadow(c.p.x, c.p.z, c.yaw, CARD.w, CARD.h, false, .42 * clamp(1 - h * 1.8, .12, 1), .035 + h * .22);
    }
    cardMesh.count = cardTop;
    cardMesh.instanceMatrix.needsUpdate = true;
    aFace.needsUpdate = true; aGlow.needsUpdate = true;
    if (dealer.visible) shadow(dealer.position.x, dealer.position.z, 0, .4, .4, true, .55, .04);
    shadowMesh.count = shadowCount;
    shadowMesh.instanceMatrix.needsUpdate = true;
    aShadow.needsUpdate = true; aRound.needsUpdate = true;
    chipsDirty = cardsDirty = false;
    pickDirty = true;
    renderer.shadowMap.needsUpdate = true;
    return true;
  }

  // ---------------------------------------------------------------- camera
  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, {enableDamping: !reducedMotion, dampingFactor: .08, enablePan: false, minDistance: 5.5, maxDistance: 17,
    minPolarAngle: .12, maxPolarAngle: 1.25, rotateSpeed: .6, zoomSpeed: .8});
  let view = 'overview', narrow = null, lastInput = -Infinity, camTween = null;
  controls.addEventListener('start', () => { lastInput = Infinity; camTween = null; markView(null); hideTip(); });
  controls.addEventListener('end', () => { lastInput = performance.now(); });
  controls.addEventListener('change', () => invalidate());

  function presets() {
    if (narrow) {                                   // back off until the whole rail fits the width
      const fit = Math.max(1, 13.3 / Math.max(camera.aspect, .3) / 13.1);
      return {
        overview: {pos: [0, 12 * fit, 5.2 * fit], target: [0, 0, .35]},
        hero: {pos: [0, 6.2 * fit, 8.6 * fit], target: [0, 0, .5]},
        top: {pos: [0, 13.4 * fit, 1.8 * fit], target: [0, 0, .2]},
      };
    }
    return {
      overview: {pos: [0, 8.1, 9.7], target: [0, 0, .55]},
      hero: {pos: [0, 3.5, 7.7], target: [0, .1, .35]},
      top: {pos: [0, 13.4, 1.7], target: [0, 0, .2]},
    };
  }
  const sph0 = new THREE.Spherical(), sph1 = new THREE.Spherical();
  function moveCamera(pos, target, ms = 760) {
    const toPos = new THREE.Vector3(...pos), toTarget = new THREE.Vector3(...target);
    if (reducedMotion) {
      controls.target.copy(toTarget); camera.position.copy(toPos); controls.update(); invalidate();
      return;
    }
    const fromTarget = controls.target.clone();
    const a = new THREE.Spherical().setFromVector3(camera.position.clone().sub(fromTarget));
    const b = new THREE.Spherical().setFromVector3(toPos.clone().sub(toTarget));
    camTween = {t: 0, ms, fromTarget, toTarget, a, b};
  }
  function stepCamera(dtMs) {
    if (!camTween) return;
    const tw = camTween;
    tw.t += dtMs;
    const k = Math.min(1, tw.t / tw.ms), e = easeInOut(k);
    controls.target.lerpVectors(tw.fromTarget, tw.toTarget, e);
    sph0.set(lerp(tw.a.radius, tw.b.radius, e), lerp(tw.a.phi, tw.b.phi, e), lerpAngle(tw.a.theta, tw.b.theta, e));
    camera.position.setFromSpherical(sph0).add(controls.target);
    if (k === 1) camTween = null;
  }
  function markView(key) {
    view = key;
    hud.querySelectorAll('.views button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === key)));
  }
  function setView(key) {
    const p = presets()[key];
    markView(key);
    lastInput = performance.now();
    moveCamera(p.pos, p.target);
  }
  function focusSeat(i) {
    const s = seats[i];
    if (!s) return;
    markView(i === 0 ? 'hero' : null);
    const dir = new THREE.Vector3(s.g.cards.x, 0, s.g.cards.z).normalize();
    const target = s.g.cards.clone().multiplyScalar(.5);
    const pos = s.g.cards.clone().addScaledVector(dir, 4.2).setY(narrow ? 6.5 : 4.4);
    lastInput = performance.now();
    moveCamera(pos.toArray(), target.toArray());
  }
  root.addEventListener('keydown', e => { if (e.key === 'Escape') setView('overview'); });

  // ---------------------------------------------------------------- hover and tooltips
  const raycaster = new THREE.Raycaster();
  raycaster.layers.set(1);
  const pointer = new THREE.Vector2();
  let pointerIn = false, pointerMoved = false, hovered = null, tipShown = false, tipTimer = 0, down = null;
  canvas.addEventListener('pointermove', e => {
    const rect = canvas.getBoundingClientRect();
    pointer.set((e.clientX - rect.left) / rect.width * 2 - 1, -(e.clientY - rect.top) / rect.height * 2 + 1);
    pointer.px = e.clientX - rect.left; pointer.py = e.clientY - rect.top;
    pointerIn = true; pointerMoved = true;
    invalidate();
  });
  canvas.addEventListener('pointerleave', () => { pointerIn = false; setHover(null); });
  canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    down = null;
    if (hovered?.seat !== undefined && hovered.seat !== null) focusSeat(hovered.seat);
    else if (hovered?.kind === 'pot') { markView(null); lastInput = performance.now(); moveCamera([0, 6.2, 4.6], [POT.x, 0, POT.z]); }
  });

  function describe(hit) {
    const m = liveModel, bb = t0.big_blind;
    if (hit.kind === 'pot') return {title: 'Pot', lines: [`${num(m.pot)} chips (${num(m.pot / bb)} BB)`]};
    if (hit.kind === 'board') return {title: 'Board', lines: [hit.card ? cardName(hit.card) : 'Hidden card']};
    if (hit.kind === 'muck') return {title: 'Muck', lines: ['Folded card, face down']};
    if (hit.kind === 'deck') return {title: 'Deck', lines: ['Cards are dealt from here']};
    const seat = m.seats[hit.seat];
    if (!seat) return null;
    const lines = [];
    if (hit.kind === 'card') lines.push(hit.card ? cardName(hit.card) : 'Hidden card');
    lines.push(`Stack ${num(seat.stack)} (${num(seat.stack / bb)} BB)`);
    if (seat.bet) lines.push(`Bet ${num(seat.bet)}`);
    lines.push(seat.active ? `Last action: ${seat.last || 'none yet'}` : 'Folded');
    return {title: `${seat.name}${seat.position ? ` (${seat.position})` : ''}`, lines};
  }
  function pick() {
    raycaster.setFromCamera(pointer, camera);
    if (pickDirty) { cardMesh.computeBoundingSphere(); chipMesh.computeBoundingSphere(); pickDirty = false; }
    const hits = raycaster.intersectObjects([cardMesh, chipMesh, ...proxies], false);
    for (const hit of hits) {
      if (hit.object === cardMesh) {
        const c = cardRecords[hit.instanceId];
        if (!c?.alive || c.hidden) continue;
        const o = c.owner || {};
        if (o.kind === 'seat') return {kind: 'card', seat: o.seat, card: c.card, record: c};
        return {kind: o.kind, card: c.card, record: c};
      }
      if (hit.object === chipMesh) {
        const c = chipRecords[hit.instanceId];
        if (!c?.alive || !c.stack) continue;
        return c.stack.kind === 'pot' ? {kind: 'pot'} : {kind: 'seat', seat: c.stack.seat};
      }
      return hit.object.userData.kind === 'pot' ? {kind: 'pot'} : {kind: 'seat', seat: hit.object.userData.seat};
    }
    return null;
  }
  function setHover(hit) {
    if (hovered?.record) { hovered.record.hover = 0; cardsDirty = true; }
    hovered = hit;
    if (hit?.record && hit.kind !== 'deck') { hit.record.hover = 1; cardsDirty = true; }
    canvas.style.cursor = hit && (hit.seat !== undefined || hit.kind === 'pot') ? 'pointer' : '';
    if (!hit) { hideTip(); return; }
    const info = describe(hit);
    if (!info) { hideTip(); return; }
    tip.innerHTML = `<strong>${esc(info.title)}</strong>${info.lines.map(line => `<span>${esc(line)}</span>`).join('')}`;
    placeTip();
    if (!tipShown) {
      clearTimeout(tipTimer);
      tipTimer = setTimeout(() => { tip.classList.remove('instant'); tip.classList.add('show'); tipShown = true; }, 220);
    }
  }
  function placeTip() {
    const w = root.clientWidth, h = root.clientHeight, tw = tip.offsetWidth || 160, th = tip.offsetHeight || 60;
    const right = pointer.px + 16 + tw > w, below = pointer.py + 16 + th <= h;
    const x = right ? pointer.px - 12 - tw : pointer.px + 16, y = below ? pointer.py + 16 : pointer.py - 12 - th;
    tip.style.setProperty('--origin', `${below ? 'top' : 'bottom'} ${right ? 'right' : 'left'}`);
    tip.style.transform = '';
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
    if (tipShown) tip.classList.add('instant');      // once open, moving between targets is instant
  }
  function hideTip() {
    clearTimeout(tipTimer);
    tip.classList.remove('show', 'instant');
    tipShown = false;
  }
  function sameHit(a, b) {
    return a === b || (a && b && a.kind === b.kind && a.seat === b.seat && a.record === b.record);
  }

  // ---------------------------------------------------------------- quality, resize, loop
  let effects = null, effectsLoading = false, ratio = 1;
  function applyTier(name) {
    tier = name;
    root.dataset.quality = name;
    const q = QUALITY[name];
    ratio = Math.min(window.devicePixelRatio || 1, q.ratio, small ? 1.5 : 2);
    renderer.setPixelRatio(ratio);
    const castShadow = q.shadow > 0;
    if (spot.castShadow !== castShadow || spot.shadow.mapSize.x !== q.shadow) {
      spot.castShadow = castShadow;
      if (castShadow) spot.shadow.mapSize.set(q.shadow, q.shadow);
      spot.shadow.map?.dispose();
      spot.shadow.map = null;
    }
    renderer.shadowMap.needsUpdate = true;
    dustGeo.setDrawRange(0, q.dust);
    dust.visible = q.dust > 0;
    if (q.effects && !effects && !effectsLoading) {
      effectsLoading = true;
      import('./effects.js').then(({createEffects}) => {
        effectsLoading = false;
        if (!QUALITY[tier].effects || disposed) return;
        effects = createEffects(renderer, scene, camera, Math.max(1, root.clientWidth), Math.max(1, root.clientHeight));
        invalidate();
      }).catch(err => { effectsLoading = false; console.warn('Post-processing unavailable:', err); });
    } else if (!q.effects && effects) {
      effects.dispose();
      effects = null;
    }
    effects?.setPixelRatio(ratio);
    resize(true);
  }

  function resize(force = false) {
    const w = root.clientWidth, h = root.clientHeight;
    if (!w || !h) return;
    if (!force && w === resize.w && h === resize.h) return;
    resize.w = w; resize.h = h;
    renderer.setSize(w, h);
    effects?.setSize(w, h);
    camera.aspect = w / h;
    const isNarrow = camera.aspect < 1.3;           // narrow panels look more top-down to fit the table
    if (isNarrow !== narrow || (narrow && view === 'overview' && !camTween && lastInput < 0)) {
      narrow = isNarrow;
      camera.fov = narrow ? 50 : 36;
      const p = presets()[view || 'overview'];
      camera.position.set(...p.pos);
      controls.target.set(...p.target);
      controls.maxDistance = narrow ? 26 : 17;
    }
    camera.updateProjectionMatrix();
    uScale.value = h * ratio / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    controls.update();
    invalidate();
  }
  const resizeObserver = new ResizeObserver(() => resize());
  resizeObserver.observe(root);

  const timer = new Timer();                         // r170 Timer: listens to page visibility itself
  let frames = 0;
  let measure = forced || reducedMotion ? null : {frames: 0, sum: 0, drops: 0};
  const projected = new THREE.Vector3();

  function frame(timestamp) {
    try {
      timer.update(timestamp);
      const dt = Math.min(timer.getDelta(), .1);
      if (!reducedMotion) uTime.value += dt;
      stepTweens(dt * 1000);
      stepCamera(dt * 1000);
      if (!reducedMotion && !camTween && performance.now() - lastInput > 5000) {   // slow sway while idle
        const angle = Math.cos(uTime.value / 6) * .012 * dt;
        camera.position.sub(controls.target).applyAxisAngle(Y, angle).add(controls.target);
      }
      controls.update();
      syncScene();
      if (sparks.visible && uTime.value - sparkUniforms.uStart.value > 1.8) sparks.visible = false;
      if (pointerIn && (pointerMoved || tweens.size || camTween)) {
        pointerMoved = false;
        const hit = pick();
        if (!sameHit(hit, hovered)) setHover(hit);
        else if (hit && tipShown) placeTip();
      }
      const w = root.clientWidth, h = root.clientHeight;
      for (const {el, anchor} of labels) {
        projected.copy(anchor).project(camera);
        el.style.transform = `translate3d(${((projected.x + 1) / 2 * w).toFixed(1)}px, ${((1 - projected.y) / 2 * h).toFixed(1)}px, 0) translate(-50%, -50%)`;
      }
      if (effects) effects.render(); else renderer.render(scene, camera);
      if (++frames === 1) { canvas.classList.add('ready'); root.querySelector('.skeleton')?.classList.add('gone'); }
      if (measure && loopOn && frames > 2) {
        measure.frames++;
        if (measure.frames > 30) measure.sum += dt;
        if (measure.frames === 90) {
          const slow = measure.sum / 60 > 1 / 42, i = TIERS.indexOf(tier);
          if (slow && i < TIERS.length - 1 && measure.drops < 2) {
            applyTier(TIERS[i + 1]);
            measure = {frames: 0, sum: 0, drops: measure.drops + 1};
          } else measure = null;
        }
      }
    } catch (err) {
      console.warn('3D table stopped, using the 2D view:', err);
      teardown();
      window.pokerTable.fallback?.('3D stopped after an error');
    }
  }

  function setLoop() {
    const run = started && !disposed && !lost && onScreen && !document.hidden && !reducedMotion;
    if (run === loopOn) return;
    loopOn = run;
    renderer.setAnimationLoop(run ? frame : null);
  }
  function invalidate() {                           // on-demand frame when the loop is off (reduced motion)
    if (loopOn || !started || disposed || lost || frameRequested || !onScreen) return;
    frameRequested = true;
    requestAnimationFrame(t => { frameRequested = false; if (!loopOn && !disposed && !lost) frame(t); });
  }
  const io = new IntersectionObserver(entries => { onScreen = entries[entries.length - 1].isIntersecting; setLoop(); invalidate(); });
  io.observe(root);
  const onVisibility = () => { setLoop(); invalidate(); };
  document.addEventListener('visibilitychange', onVisibility);

  canvas.addEventListener('webglcontextlost', e => {
    e.preventDefault();
    lost = true; setLoop();
    root.querySelector('.notice')?.remove();
    root.append(Object.assign(document.createElement('div'), {className: 'notice', textContent: 'Restoring the 3D table'}));
  });
  canvas.addEventListener('webglcontextrestored', () => {
    try {
      root.querySelector('.notice')?.remove();
      makeEnvironment();                           // the PMREM render target lost its pixels
      effects?.dispose(); effects = null;
      applyTier(tier);
      chipsDirty = cardsDirty = true;
      lost = false; setLoop(); invalidate();
    } catch (err) {
      console.warn('3D table could not be restored, using the 2D view:', err);
      teardown();
      window.pokerTable.fallback?.('3D could not be restored');
    }
  });

  function teardown() {
    if (disposed) return;
    disposed = true;
    renderer.setAnimationLoop(null);
    io.disconnect(); resizeObserver.disconnect(); timer.dispose();
    document.removeEventListener('visibilitychange', onVisibility);
    controls.dispose();
    effects?.dispose();
    scene.traverse(o => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) [].concat(o.material).forEach(mat => mat.dispose());
    });
    proxyGeo.dispose(); proxyMat.dispose();
    owned.forEach(x => x.dispose());
    scene.environment?.dispose();
    spot.shadow.map?.dispose();
    renderer.dispose();
    canvas.remove(); overlay.remove(); hud.remove(); tip.remove(); live.remove();
  }
  window.addEventListener('pagehide', teardown, {once: true});

  // Development numbers (draw calls etc.) and rest-height checks; no card identities.
  window.pokerTable.stats = () => ({
    tier, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles,
    geometries: renderer.info.memory.geometries, textures: renderer.info.memory.textures, programs: renderer.info.programs?.length,
    animating: tweens.size, chips: chipRecords.slice(0, chipTop).filter(c => c.alive).map(c => ({y: +c.p.y.toFixed(4), flying: c.flying,
      level: Math.round(c.p.y / CHIP.h - .5)})),
    cards: cardRecords.slice(0, cardTop).filter(c => c.alive && c.owner?.kind !== 'deck').map(c => ({y: +c.p.y.toFixed(4), roll: +c.roll.toFixed(3)})),
  });

  applyTier(tier);
  resize(true);
  build({mode: 'explorer', hand_id: '', street: 'preflop', board: [], pot: 0, big_blind: 1, button: 0, actor: null,
    seats: [], events: [], result: null});
  syncScene();
  renderer.compileAsync(scene, camera).catch(() => {}).then(() => {
    if (disposed) return;
    started = true;
    setLoop();
    invalidate();
  });

  return {update};
}
