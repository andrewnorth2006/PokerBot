# Vendored third-party code

## three.js 0.185.1

| | |
|---|---|
| Package | [`three`](https://www.npmjs.com/package/three) version **0.185.1** (published 2026-07-01) |
| Source | npm registry tarball `three-0.185.1.tgz` (sha512 integrity `5aojFCXKwnjBRZvUnt3WFfEcvUJgkN5LlijRFN95hMy8WVkG4I0QNcJE+OuWvuJ0bOdStrbfXn0pkd6/QyiAlg==`), files copied unmodified from `package/build/` |
| License | MIT, see [`three/LICENSE`](three/LICENSE) (copied from the package) |
| Files | `three/three.module.min.js` (365,552 bytes), `three/three.core.min.js` (385,386 bytes), `three/LICENSE` |
| Total | 752,019 bytes on disk (about 187 KB gzipped) |

`three.module.min.js` imports `./three.core.min.js`; nothing else. Only `assets/js/hero.js` imports three.js, and `assets/js/main.js` loads `hero.js` with a dynamic `import()` only on the Overview page, only when WebGL is available, motion is not reduced and the browser has not asked to save data. No other page downloads these files.

0.185.1 is the newest release that still ships prebuilt `*.min.js` module files; 0.186 and later publish only unminified builds.

### Updating

```sh
cd /tmp && npm pack three@<version>
tar xzf three-<version>.tgz
cp package/build/three.module.min.js package/build/three.core.min.js package/LICENSE <repo>/website/vendor/three/
```

Then check that `three.module.min.js` still imports only `./three.core.min.js`, update this file, and re-run the site checks described in `website/README.md`.
