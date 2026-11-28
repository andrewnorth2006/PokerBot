// Post-processing chain, imported only on the high quality tier (vendored three.js r170 addons).
// RenderPass first, OutputPass last (tone mapping + sRGB once); bloom and the vignette run in linear HDR.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { VignetteShader } from 'three/addons/shaders/VignetteShader.js';

export function createEffects(renderer, scene, camera, width, height) {
  // Our own HalfFloat target: HDR values above 1 (sparkles, the winner glow) survive until bloom,
  // and samples gives the scene render MSAA, which the composer's default buffers lack.
  const target = new THREE.WebGLRenderTarget(width, height, {type: THREE.HalfFloatType, samples: 4});
  const composer = new EffectComposer(renderer, target);
  const bloom = new UnrealBloomPass(new THREE.Vector2(width, height), .35, .45, 1.02);
  const vignette = new ShaderPass(VignetteShader);
  vignette.uniforms.offset.value = .95;
  vignette.uniforms.darkness.value = 1;
  const output = new OutputPass();
  composer.addPass(new RenderPass(scene, camera));
  composer.addPass(bloom);
  composer.addPass(vignette);
  composer.addPass(output);
  composer.setSize(width, height);
  return {
    render: () => composer.render(),
    setSize: (w, h) => composer.setSize(w, h),
    setPixelRatio: ratio => composer.setPixelRatio(ratio),
    dispose() {
      bloom.dispose(); vignette.dispose(); output.dispose();
      composer.dispose();                    // both ping-pong targets (the second is a clone of ours)
    },
  };
}
