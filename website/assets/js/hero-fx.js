// Small shaders and material patches for the hero scene. Every shader ends
// with the tonemapping and colorspace chunks, so it renders correctly both
// straight to the canvas and inside the EffectComposer (where OutputPass does
// the tone mapping once at the end).
import * as THREE from '../../vendor/three/three.module.min.js';

const OUTPUT = /* glsl */ `
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
`;

// ---- Background ---------------------------------------------------------------

// The page's --felt-gradient drawn behind the scene, so the canvas can be
// opaque (bloom needs that) and still blend into the hero edge to edge.
// CSS: radial-gradient(120% 160% at 0% 0%, #1d5a40 0%, #0f2a20 48%, #0a1612 100%)
export function makeBackground() {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  const mat = new THREE.ShaderMaterial({
    depthTest: false,
    depthWrite: false,
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = position.xy * 0.5 + 0.5;
        gl_Position = vec4(position.xy, 1.0, 1.0); // clip space: ignores the camera
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
      // Undo the PBR Neutral tone map's toe for these dark colours, so the
      // final pixel matches the CSS gradient exactly after tone mapping.
      vec3 inverseNeutralToe(vec3 c) {
        float m = min(c.r, min(c.g, c.b));
        float x = m < 0.04 ? sqrt(m / 6.25) : m + 0.04;
        float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
        return c + offset;
      }
      void main() {
        vec3 c0 = vec3(29.0, 90.0, 64.0) / 255.0;
        vec3 c1 = vec3(15.0, 42.0, 32.0) / 255.0;
        vec3 c2 = vec3(10.0, 22.0, 18.0) / 255.0;
        float t = length(vec2(vUv.x / 1.2, (1.0 - vUv.y) / 1.6));
        vec3 srgb = t < 0.48 ? mix(c0, c1, t / 0.48) : mix(c1, c2, clamp((t - 0.48) / 0.52, 0.0, 1.0));
        srgb += (hash(gl_FragCoord.xy) - 0.5) / 255.0; // dither against banding
        vec3 lin = sRGBTransferEOTF(vec4(srgb, 1.0)).rgb;
        gl_FragColor = vec4(inverseNeutralToe(lin), 1.0);
        ${OUTPUT}
      }
    `,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = -10;
  return mesh;
}

// ---- Contact shadows ------------------------------------------------------------

// Soft dark blobs on the felt under stacks and cards (the cheap contact
// shadow from threejs-lighting), one instanced draw for all of them.
export function makeBlobs(max) {
  const geo = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  const opacity = new THREE.InstancedBufferAttribute(new Float32Array(max), 1);
  opacity.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('aOpacity', opacity);
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: /* glsl */ `
      attribute float aOpacity;
      varying float vOpacity;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vOpacity = aOpacity;
        gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vOpacity;
      varying vec2 vUv;
      void main() {
        float d = length(vUv - 0.5) * 2.0;
        float a = exp(-d * d * 3.0) * (1.0 - smoothstep(0.7, 1.0, d)) * vOpacity;
        gl_FragColor = vec4(0.0, 0.0, 0.0, a);
        ${OUTPUT}
      }
    `,
  });
  const mesh = new THREE.InstancedMesh(geo, mat, max);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  mesh.renderOrder = 1;
  return { mesh, opacity };
}

// ---- Dust motes in the light cone ---------------------------------------------

// GPU-only particles: positions drift and wrap in the vertex shader from one
// shared time uniform; a mote is only visible inside the spotlight's cone.
export function makeDust({ max, uTime, lightPos, coneTan, height, spread, rand }) {
  const pos = new Float32Array(max * 3);
  const seed = new Float32Array(max * 4);
  for (let i = 0; i < max; i += 1) {
    const r = Math.sqrt(rand()) * spread;
    const a = rand() * Math.PI * 2;
    pos[i * 3] = lightPos.x + Math.cos(a) * r * 1.35;
    pos[i * 3 + 1] = 0;
    pos[i * 3 + 2] = lightPos.z + Math.sin(a) * r;
    seed.set([rand(), rand(), rand(), rand()], i * 4);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('aSeed', new THREE.BufferAttribute(seed, 4));
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime,
      uLight: { value: lightPos.clone() },
      uConeTan: { value: coneTan },
      uHeight: { value: height },
      uSize: { value: 0.032 },
      uViewportH: { value: 800 },
      uColor: { value: new THREE.Color(0xffe2b0).multiplyScalar(1.6) },
    },
    vertexShader: /* glsl */ `
      attribute vec4 aSeed;
      uniform float uTime, uConeTan, uHeight, uSize, uViewportH;
      uniform vec3 uLight;
      varying float vAlpha;
      void main() {
        // Slow upward drift with a little sideways sway; wraps over the column.
        float y = mod(aSeed.y * uHeight + uTime * (0.035 + 0.05 * aSeed.w), uHeight) + 0.2;
        vec3 p = position;
        p.x += sin(uTime * 0.13 + aSeed.x * 6.2832) * 0.3;
        p.z += cos(uTime * 0.11 + aSeed.z * 6.2832) * 0.3;
        p.y = y;
        // Lit only inside the cone; fade at the ends of the column.
        vec3 d = p - uLight;
        float coneR = max(-d.y, 0.0) * uConeTan;
        float inCone = 1.0 - smoothstep(coneR * 0.5, coneR, length(d.xz));
        float ends = smoothstep(0.2, 0.9, y) * (1.0 - smoothstep(uHeight - 0.9, uHeight + 0.2, y));
        float twinkle = 0.55 + 0.45 * sin(uTime * (0.7 + aSeed.w) + aSeed.x * 40.0);
        vAlpha = inCone * ends * twinkle;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_PointSize = uSize * (0.5 + aSeed.w) * projectionMatrix[1][1] * uViewportH * 0.5 / -mv.z;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5);
        float a = smoothstep(0.5, 0.0, d);
        gl_FragColor = vec4(uColor, a * a * vAlpha * 0.4);
        ${OUTPUT}
      }
    `,
  });
  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  points.renderOrder = 3;
  return points;
}

// ---- Gold sparks when a chip lands in the pot ------------------------------------

// A ring buffer of particles. Each burst writes origin, velocity and birth
// time once; the vertex shader does the ballistic motion and the fade.
export function makeSparks({ max, uTime, gravity }) {
  const geo = new THREE.BufferGeometry();
  const origin = new THREE.BufferAttribute(new Float32Array(max * 3), 3);
  const velocity = new THREE.BufferAttribute(new Float32Array(max * 3), 3);
  const birth = new THREE.BufferAttribute(new Float32Array(max).fill(-100), 1);
  for (const a of [origin, velocity, birth]) a.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', origin);
  geo.setAttribute('aVelocity', velocity);
  geo.setAttribute('aBirth', birth);
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime,
      uGravity: { value: gravity * 0.35 }, // sparks are light: drag keeps them floaty
      uLife: { value: 0.75 },
      uSize: { value: 0.07 },
      uViewportH: { value: 800 },
      uColor: { value: new THREE.Color(0xf4d27a).multiplyScalar(3.0) },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aVelocity;
      attribute float aBirth;
      uniform float uTime, uGravity, uLife, uSize, uViewportH;
      varying float vAlpha;
      void main() {
        float t = uTime - aBirth;
        float alive = step(0.0, t) * step(t, uLife);
        vec3 p = position + aVelocity * t;
        p.y += 0.5 * uGravity * t * t;
        p.y = max(p.y, 0.01); // sparks settle on the felt rather than sink into it
        float k = clamp(t / uLife, 0.0, 1.0);
        vAlpha = alive * (1.0 - k) * (1.0 - k) * (0.65 + 0.35 * sin(t * 40.0 + position.x * 31.0));
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_PointSize = alive * uSize * (1.0 - 0.6 * k) * projectionMatrix[1][1] * uViewportH * 0.5 / -mv.z;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5);
        float core = smoothstep(0.5, 0.0, d);
        gl_FragColor = vec4(uColor, core * core * vAlpha);
        ${OUTPUT}
      }
    `,
  });
  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  points.renderOrder = 4;
  let next = 0;
  function burst(at, now, count, rand) {
    for (let n = 0; n < count; n += 1) {
      const i = next;
      next = (next + 1) % max;
      const a = rand() * Math.PI * 2;
      const up = 1.6 + rand() * 1.8;
      const out = 0.5 + rand() * 1.1;
      origin.setXYZ(i, at.x + Math.cos(a) * 0.12, at.y + 0.03, at.z + Math.sin(a) * 0.12);
      velocity.setXYZ(i, Math.cos(a) * out, up, Math.sin(a) * out);
      birth.setX(i, now + rand() * 0.05);
    }
    origin.needsUpdate = true;
    velocity.needsUpdate = true;
    birth.needsUpdate = true;
  }
  return { points, burst };
}

// ---- Hover glow ---------------------------------------------------------------------

// A soft gold pool of light on the felt that marks the seat or the pot under
// the pointer. Strength and placement are driven from JS with damping.
export function makeGlowDisc(uTime) {
  const geo = new THREE.CircleGeometry(1, 64).rotateX(-Math.PI / 2);
  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime,
      uStrength: { value: 0 },
      uColor: { value: new THREE.Color(0xe3b448) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vP;
      void main() {
        vP = position.xz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime, uStrength;
      uniform vec3 uColor;
      varying vec2 vP;
      void main() {
        float r = length(vP);
        float ring = smoothstep(0.78, 0.9, r) * (1.0 - smoothstep(0.92, 1.0, r));
        float shimmer = 0.75 + 0.25 * sin(atan(vP.y, vP.x) * 3.0 - uTime * 1.4);
        float pool = (1.0 - smoothstep(0.0, 0.95, r)) * 0.22;
        float a = (ring * shimmer * 0.7 + pool) * uStrength;
        gl_FragColor = vec4(uColor, a);
        ${OUTPUT}
      }
    `,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 2;
  return mesh;
}

// ---- Built-in material patches (onBeforeCompile) ---------------------------------------

// Chips: instanceColor is the base clay colour, a per-instance aAccent the
// inlay colour, and the mask texture says which is which.
export function patchChipMaterial(material) {
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 aAccent;\nvarying vec3 vAccent;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvAccent = aAccent;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vAccent;')
      .replace('#include <map_fragment>', 'vec4 chipMask = texture2D( map, vMapUv );')
      .replace('#include <color_fragment>', /* glsl */ `
        #ifdef USE_COLOR
          diffuseColor.rgb = mix( vColor.rgb, vAccent, chipMask.r );
        #endif
        diffuseColor.rgb *= 1.0 - 0.3 * chipMask.g;
      `);
    material.userData.shader = shader;
  };
  material.customProgramCacheKey = () => 'hero-chip';
}

// Cards: one atlas for every face. Each card instance carries its face cell;
// the back faces of the shared geometry always read the back cell.
export function patchCardMaterial(material, { cols, rows, backCell }) {
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float aSide;\nattribute float aCell;')
      .replace('#include <uv_vertex>', /* glsl */ `
        #include <uv_vertex>
        #ifdef USE_MAP
          float cell = aSide > 0.5 ? ${backCell.toFixed(1)} : aCell;
          float col = mod(cell, ${cols.toFixed(1)});
          float row = floor(cell / ${cols.toFixed(1)});
          vMapUv = vec2((col + uv.x) / ${cols.toFixed(1)}, 1.0 - (row + 1.0 - uv.y) / ${rows.toFixed(1)});
        #endif
      `);
    material.userData.shader = shader;
  };
  material.customProgramCacheKey = () => 'hero-card';
}

// Fresnel rim light (threejs-shaders): a little emissive at grazing angles,
// which the bloom pass then catches on the gold trim and the rail.
export function patchRimGlow(material, { color, power, strength, key }) {
  const uniforms = {
    uRimColor: { value: new THREE.Color(color) },
    uRimPower: { value: power },
    uRimStrength: { value: strength },
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform vec3 uRimColor;\nuniform float uRimPower;\nuniform float uRimStrength;')
      .replace('#include <emissivemap_fragment>', /* glsl */ `
        #include <emissivemap_fragment>
        float rimNdV = clamp( dot( normal, normalize( vViewPosition ) ), 0.0, 1.0 );
        totalEmissiveRadiance += uRimColor * pow( 1.0 - rimNdV, uRimPower ) * uRimStrength;
      `);
    material.userData.shader = shader;
  };
  material.customProgramCacheKey = () => `hero-rim-${key}`;
  return uniforms;
}
