# Vendored third-party code

## three.js 0.185.1

| | |
|---|---|
| Package | [`three`](https://www.npmjs.com/package/three) version **0.185.1** (published 2026-07-01) |
| Source | npm registry tarball `three-0.185.1.tgz` (sha512 integrity `5aojFCXKwnjBRZvUnt3WFfEcvUJgkN5LlijRFN95hMy8WVkG4I0QNcJE+OuWvuJ0bOdStrbfXn0pkd6/QyiAlg==`), files copied unmodified from `package/build/` and `package/examples/jsm/` |
| License | MIT, see [`three/LICENSE`](three/LICENSE) (copied from the package; it covers the addons too) |
| Core files | `three/three.module.min.js` (365,552 bytes), `three/three.core.min.js` (385,386 bytes), `three/LICENSE` |
| Addon files | 11 files under `three/addons/`, listed below (52,882 bytes, about 11 KB gzipped) |
| Total | 804,901 bytes on disk (about 198 KB gzipped) |

`three.module.min.js` imports `./three.core.min.js`; nothing else. Only the hero modules (`assets/js/hero.js` and the `hero-*.js` files it imports) use three.js, and `assets/js/main.js` loads `hero.js` with a dynamic `import()` only on the Overview page, only when WebGL is available, motion is not reduced and the browser has not asked to save data. No other page downloads these files.

### Addons

Copied byte for byte from `package/examples/jsm/` of the same tarball (the path below `addons/` is the path below `examples/jsm/`):

| File | Bytes | Used for |
|---|---:|---|
| `addons/postprocessing/EffectComposer.js` | 8,501 | Post-processing chain |
| `addons/postprocessing/RenderPass.js` | 4,280 | First pass: renders the scene |
| `addons/postprocessing/UnrealBloomPass.js` | 14,921 | Subtle bloom on the gold trim, highlights and sparks |
| `addons/postprocessing/OutputPass.js` | 4,184 | Last pass: tone mapping and sRGB output |
| `addons/postprocessing/ShaderPass.js` | 3,228 | Imported by `EffectComposer.js` |
| `addons/postprocessing/MaskPass.js` | 4,694 | Imported by `EffectComposer.js` |
| `addons/postprocessing/Pass.js` | 4,218 | Base class and full-screen quad for the passes |
| `addons/shaders/CopyShader.js` | 729 | Imported by `EffectComposer.js` and `UnrealBloomPass.js` |
| `addons/shaders/LuminosityHighPassShader.js` | 1,291 | Imported by `UnrealBloomPass.js` |
| `addons/shaders/OutputShader.js` | 1,876 | Imported by `OutputPass.js` |
| `addons/environments/RoomEnvironment.js` | 4,960 | Image-based lighting (prefiltered with `PMREMGenerator`) |

The addons import the bare specifier `three`. `index.html` (the only page that uses them) maps it with an import map to `./vendor/three/three.module.min.js`, the same URL `hero.js` imports, so the page loads a single copy of three.js. `hero.js` loads the addons with dynamic `import()`; if they fail to load, the scene still renders, without bloom and image-based lighting.

This site is pinned to 0.185.1 and uses its prebuilt `*.min.js` modules. These
instructions describe the checked-in package, not a recommendation of the latest
release. If a replacement package omits those filenames, update the import map
and module references along with the vendored files.

### Updating

```sh
cd /tmp && npm pack three@<version>
tar xzf three-<version>.tgz
cp package/build/three.module.min.js package/build/three.core.min.js package/LICENSE <repo>/website/vendor/three/
cd package/examples/jsm && for f in postprocessing/{EffectComposer,RenderPass,UnrealBloomPass,OutputPass,ShaderPass,MaskPass,Pass}.js \
  shaders/{CopyShader,LuminosityHighPassShader,OutputShader}.js environments/RoomEnvironment.js; do
  cp "$f" "<repo>/website/vendor/three/addons/$f"; done
```

Then check that `three.module.min.js` still imports only `./three.core.min.js`, that the addons import only `three` and each other, update this file, and re-run the site checks described in [the website guide](../README.md).
