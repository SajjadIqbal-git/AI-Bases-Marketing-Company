# Licensed 3D Asset Drop-In Guide (`assets/3d/models/`)

This directory holds optional, commercially usable `.glb` assets loaded by `assets/3d/scene.js` through Three.js `GLTFLoader` and `AnimationMixer` on **Windows Server 2022 CPU (SwiftShader WebGL)**.

When a `.glb` file listed in `MANIFEST.json` is not yet installed, the pipeline automatically uses the built-in procedural fallback and reports `"procedural_fallback_active"` honestly.

## 1. Licensing Policy (Mandatory)

- Only install **CC0**, **MIT**, or **royalty-free commercial** assets whose license explicitly permits bundling and redistribution.
- **Do not** install non-commercial (`CC-BY-NC`), editorial-only, or paid-redistribution-restricted models.
- Place the original license text alongside the model (e.g. `THREEJS_LICENSE.txt` for `characters/xbot_rigged.glb`).
- Record exact `source`, `license`, `license_file`, and `bytes` in `MANIFEST.json`.

## 2. CPU Optimization Budgets

| Asset Type | Max Triangles | Max Texture | Format | Recommended Clips |
| :--- | ---: | ---: | :--- | :--- |
| Character | `30,000` | `1024×1024` | glTF Binary (`.glb`) | `idle`, `walk`, `talk`, `point`, `present`, `wave` |
| Environment | `60,000` | `1024×1024` | glTF Binary (`.glb`) | static (optional subtle props) |

## 3. Drop-In Procedure

1. Verify license and commercial redistribution permission.
2. Optimize mesh/textures to fit the budgets above (no uncompressed 4K PNGs).
3. Save the file to the exact path listed in `MANIFEST.json`:
   - Characters: `assets/3d/models/characters/<id>.glb`
   - Environments: `assets/3d/models/environments/<id>.glb`
4. Update the corresponding entry in `MANIFEST.json`:
   - Set `"license"` to the verified license (e.g., `"CC0-1.0"`, `"MIT"`).
   - Set `"source"` to the verified origin URL.
   - Remove `"procedural_fallback_active"` and add `"bytes"`.
5. Run verification:
   ```powershell
   C:\Sajjad\venv\Scripts\python.exe -m pytest tests\test_phase2_director_and_3d.py tests\test_phase2_glb_and_fixes.py -v
   ```
6. Render one 8–12s smoke video and inspect character proportions, materials, shadows, and peak RAM (~1.0–1.2 GB target).

## 4. Currently Installed Verified Assets

- `characters/xbot_rigged.glb` — **MIT License** (`THREEJS_LICENSE.txt`), `2,930,032` bytes, source: `mrdoob/three.js`.
