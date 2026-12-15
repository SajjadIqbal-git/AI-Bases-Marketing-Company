// Postroom stylized 3D scenes (Three.js, rendered in headless Chromium on the CPU via SwiftShader).
// Every frame is a pure function of (scene index, time): video_engine/renderers/render_3d.py asks for each frame.
// Procedural low-poly sets + a faceless low-poly character; optional GLB models in ./models/.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

let renderer, scene, camera, cfg, toonMap;
const envs = {};          // name -> { group, update(t) }
let character = null;     // active procedural or GLB rig: { root, pose(perf, t, talk) }
let characterMap = {};    // presetKey -> faceless Saudi character rig (no lip-sync)
const TAU = Math.PI * 2;

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const smooth = (x) => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
const lerp = (a, b, k) => a + (b - a) * k;
// Deterministic pseudo-random (so every render of a frame is identical).
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

function toon(color, extra = {}) {
  // Upgraded PBR material (matte fabrics by default; callers can override roughness/metalness).
  const { gradientMap, ...rest } = extra;
  return new THREE.MeshStandardMaterial({ color, roughness: 0.72, metalness: 0.04, ...rest });
}
function pbr(color, roughness = 0.45, metalness = 0.15, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness, ...extra });
}
function box(w, h, d, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  m.position.set(x, y, z); return m;
}
function cyl(rt, rb, h, mat, seg = 12) { return new THREE.Mesh(new THREE.CylinderGeometry(rt, rb, h, seg), mat); }
function sph(r, mat, ws = 16, hs = 12, ...arc) { return new THREE.Mesh(new THREE.SphereGeometry(r, ws, hs, ...arc), mat); }
function shadowAll(obj, cast = true, receive = false) {
  obj.traverse((o) => { if (o.isMesh) { o.castShadow = cast; o.receiveShadow = receive; } });
  return obj;
}
function canvasTex(w, h, draw, repeat = false) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; }
  t.anisotropy = 4; return t;
}
function hexMix(a, b, k) { return new THREE.Color(a).lerp(new THREE.Color(b), k); }

// ------------------------------------------------------------------------------------------ textures
function skylineTexture(brand, sun = true) {
  return canvasTex(2048, 512, (g, w, h) => {
    const grd = g.createLinearGradient(0, 0, 0, h);
    grd.addColorStop(0, "#7fb4e8"); grd.addColorStop(0.7, "#dbeaf5"); grd.addColorStop(1, "#f3e6d2");
    g.fillStyle = grd; g.fillRect(0, 0, w, h);
    if (sun) { g.fillStyle = "rgba(255,240,200,0.9)"; g.beginPath(); g.arc(w * 0.72, h * 0.28, 38, 0, TAU); g.fill(); }
    const r = rng(7);
    for (let layer = 0; layer < 2; layer++) {
      g.fillStyle = layer ? hexMix(brand.navy, "#9fb3c8", 0.55).getStyle() : hexMix(brand.navy, "#c9d6e2", 0.75).getStyle();
      let x = 0;
      while (x < w) {
        const bw = 30 + r() * 70, bh = (layer ? 90 : 140) + r() * (layer ? 170 : 120);
        g.fillRect(x, h - bh, bw, bh); x += bw + r() * 6;
      }
    }
    // Kingdom-Centre-like tower
    g.fillStyle = hexMix(brand.navy, "#7d93ab", 0.45).getStyle();
    const cx = w * 0.38, top = h * 0.12, base = h;
    g.beginPath(); g.moveTo(cx - 60, base); g.lineTo(cx - 34, top); g.quadraticCurveTo(cx, top + 120, cx + 34, top);
    g.lineTo(cx + 60, base); g.closePath(); g.fill();
    g.fillStyle = "#dbeaf5"; g.beginPath(); g.moveTo(cx - 30, top + 30); g.quadraticCurveTo(cx, top + 118, cx + 30, top + 30);
    g.quadraticCurveTo(cx, top + 80, cx - 30, top + 30); g.fill();
  }, true);
}
function windowGridTexture(base, lit) {
  return canvasTex(256, 512, (g, w, h) => {
    g.fillStyle = base; g.fillRect(0, 0, w, h);
    const r = rng(3);
    for (let y = 18; y < h - 10; y += 34) for (let x = 14; x < w - 10; x += 30) {
      g.fillStyle = r() < 0.35 ? lit : "rgba(30,45,70,0.55)"; g.fillRect(x, y, 18, 22);
    }
  });
}
function chartTexture(brand) {
  return canvasTex(512, 320, (g, w, h) => {
    g.fillStyle = "#0f1d33"; g.fillRect(0, 0, w, h);
    g.fillStyle = brand.accent; const r = rng(11);
    for (let i = 0; i < 9; i++) { const bh = 40 + r() * 200; g.fillRect(30 + i * 52, h - 30 - bh, 32, bh); }
    g.strokeStyle = "#ffffff"; g.lineWidth = 5; g.beginPath();
    for (let i = 0; i < 9; i++) g.lineTo(46 + i * 52, 70 + Math.sin(i * 0.9) * 40 + i * 4);
    g.stroke();
  });
}
function checkTexture(a, b) {
  return canvasTex(64, 64, (g) => {
    g.fillStyle = a; g.fillRect(0, 0, 64, 64); g.fillStyle = b;
    for (let i = 0; i < 64; i += 16) { g.fillRect(i, 0, 3, 64); g.fillRect(0, i, 64, 3); }
  }, true);
}
function boardTexture(brand) {
  return canvasTex(1024, 512, (g, w, h) => {
    g.fillStyle = "#0d1626"; g.fillRect(0, 0, w, h);
    g.fillStyle = brand.accent; g.fillRect(0, 0, w, 86);
    g.fillStyle = "#ffffff"; g.font = "bold 58px Segoe UI, Arial"; g.fillText("DEPARTURES", 30, 62);
    const rows = [["RUH â†’ JED", "08:40", "ON TIME"], ["RUH â†’ DXB", "09:15", "BOARDING"], ["RUH â†’ CAI", "10:05", "ON TIME"],
                  ["RUH â†’ LHR", "11:30", "DELAYED"]];
    g.font = "bold 46px Consolas, monospace";
    rows.forEach((r, i) => {
      g.fillStyle = "#ffd76a"; g.fillText(r[0], 30, 160 + i * 92);
      g.fillStyle = "#ffffff"; g.fillText(r[1], 470, 160 + i * 92);
      g.fillStyle = r[2] === "DELAYED" ? "#ff7a6a" : "#7fe0a5"; g.fillText(r[2], 690, 160 + i * 92);
    });
  });
}

// ------------------------------------------------------------------------------------------ character
const CHARACTER_PRESETS = {
  male_thobe_shemagh:       { kind: "male",   outfit: "thobe",    robe: "#f5f5f2", skin: "#c99a74", head: "shemagh" },
  saudi_male_thobe_shemagh: { kind: "male",   outfit: "thobe",    robe: "#f5f5f2", skin: "#c99a74", head: "shemagh" },
  male_thobe_ghutra:        { kind: "male",   outfit: "thobe",    robe: "#ede9df", skin: "#b88660", head: "ghutra" },
  saudi_male_thobe_ghutra:  { kind: "male",   outfit: "thobe",    robe: "#ede9df", skin: "#b88660", head: "ghutra" },
  male_suit:                { kind: "male",   outfit: "suit",     robe: "#1b2e4b", skin: "#c5946d", head: "none" },
  intl_male_suit:           { kind: "male",   outfit: "suit",     robe: "#24303e", skin: "#e0b899", head: "none" },
  male_bisht:               { kind: "male",   outfit: "bisht",    robe: "#263244", skin: "#b37f59", head: "ghutra" },
  saudi_male_bisht:         { kind: "male",   outfit: "bisht",    robe: "#263244", skin: "#b37f59", head: "ghutra" },
  mechanic_coverall:        { kind: "male",   outfit: "coverall", robe: "#1e4b7a", skin: "#b9865f", head: "cap" },
  female_abaya_navy:        { kind: "female", outfit: "abaya",    robe: "#172540", hijab: "#1d2f52", skin: "#c89b78" },
  saudi_female_abaya_navy:  { kind: "female", outfit: "abaya",    robe: "#172540", hijab: "#1d2f52", skin: "#c89b78" },
  female_abaya_slate:       { kind: "female", outfit: "abaya",    robe: "#1d1d24", hijab: "#2a2f3d", skin: "#bc8b67" },
  saudi_female_abaya_slate: { kind: "female", outfit: "abaya",    robe: "#1d1d24", hijab: "#2a2f3d", skin: "#bc8b67" },
  intl_female_blazer:       { kind: "female", outfit: "blazer",   robe: "#2c3d55", skin: "#e2bda0" },
};

function makeCharacter(kind, brand, opts = {}) {
  const male = kind === "male";
  const outfit = opts.outfit || (male ? "thobe" : "abaya");
  const robeCol = opts.robe || (male ? "#f3f3f0" : "#1d1d24");
  const skin = opts.skin || "#c99a74";
  const robe = toon(robeCol), skinM = toon(skin), dark = toon("#22252b"), accentM = toon(brand.accent);
  const root = new THREE.Group(), body = new THREE.Group(), head = new THREE.Group();
  root.add(body);
  if (outfit === "suit" || outfit === "blazer" || outfit === "coverall") {
    // Formal corporate business suit / blazer / technician coverall with trousers.
    const legCol = outfit === "coverall" ? robeCol : (outfit === "blazer" ? "#1e2736" : "#162338");
    const trousers = toon(legCol), shirt = toon(outfit === "coverall" ? "#e58c2a" : "#f6f7fa");
    for (const sx of [-0.11, 0.11]) {
      const leg = cyl(0.088, 0.072, 0.88, trousers, 16); leg.position.set(sx, 0.48, 0); body.add(leg);
    }
    const jacket = cyl(0.22, 0.21, 0.72, robe, 20); jacket.position.y = 1.24; jacket.scale.z = 0.72; body.add(jacket);
    const shoulders = sph(0.245, robe, 20, 12); shoulders.position.y = 1.58; shoulders.scale.set(1.16, 0.44, 0.74); body.add(shoulders);
    const shirtV = box(0.11, 0.3, 0.03, shirt, 0, 1.48, 0.155); body.add(shirtV);
    if (outfit === "suit") {
      const tie = box(0.036, 0.26, 0.035, accentM, 0, 1.45, 0.165); body.add(tie);
    } else if (outfit === "coverall") {
      const belt = box(0.46, 0.06, 0.32, toon("#1b1f26"), 0, 0.92, 0); body.add(belt);
    }
  } else {
    // Robe (thobe / bisht / abaya) from shoulders to the ankles.
    const gown = cyl(0.2, 0.34, 1.28, robe, 20); gown.position.y = 0.74; body.add(gown);
    const chest = cyl(0.23, 0.21, 0.3, robe, 20); chest.position.y = 1.5; chest.scale.z = 0.72; body.add(chest);
    const shoulders = sph(0.235, robe, 20, 12); shoulders.position.y = 1.58; shoulders.scale.set(1.12, 0.45, 0.72); body.add(shoulders);
    if (outfit === "bisht") {
      // Subtle Saudi executive gold bisht trim along the front.
      const gold = toon("#c8a24d");
      for (const sx of [-0.07, 0.07]) {
        const trim = box(0.028, 1.22, 0.03, gold, sx, 0.98, 0.21); body.add(trim);
      }
    } else if (!male) { // brand-coloured trim on the abaya
      const trim = cyl(0.342, 0.342, 0.05, accentM, 20); trim.position.y = 0.13; body.add(trim);
    }
  }
  for (const sx of [-0.1, 0.1]) { const shoe = box(0.12, 0.07, 0.24, dark, sx, 0.035, 0.05); body.add(shoe); }
  const neck = cyl(0.06, 0.07, 0.1, skinM); neck.position.y = 1.68; body.add(neck);
  head.position.y = 1.83; body.add(head);
  const skull = sph(0.14, skinM, 20, 16); skull.scale.set(0.95, 1.12, 1.0); head.add(skull);
  if (male) {
    const face = sph(0.13, skinM, 18, 14); face.scale.set(0.92, 1.08, 0.75); face.position.set(0, -0.02, 0.05); head.add(face);
    if (opts.head === "none" || opts.head === "cap") {
      const hair = sph(0.15, toon(opts.head === "cap" ? "#e58c2a" : "#23201e"), 20, 12, 0, TAU, 0, Math.PI * 0.56);
      hair.position.set(0, 0.02, -0.015); hair.scale.set(0.98, 1.05, 1.04); head.add(hair);
      if (opts.head === "cap") {
        const brim = box(0.18, 0.025, 0.13, toon("#c97319"), 0, 0.04, 0.14); head.add(brim);
      }
    } else {
      const cloth = opts.head === "ghutra"
        ? toon("#f7f7f5", { side: THREE.DoubleSide })
        : toon("#ffffff", { map: (() => { const t = checkTexture("#ffffff", "#d24a50"); t.repeat.set(3, 2); return t; })(), side: THREE.DoubleSide });
      const cap = sph(0.166, cloth, 24, 12, 0, TAU, 0, Math.PI * 0.5);
      cap.position.set(0, 0.03, -0.005); cap.scale.set(1.0, 0.95, 1.06); head.add(cap);
      const drape = new THREE.Mesh(new THREE.CylinderGeometry(0.167, 0.25, 0.31, 24, 1, true, Math.PI * 0.3, Math.PI * 1.4), cloth);
      drape.position.set(0, -0.125, -0.01); head.add(drape);
      const agal = new THREE.Mesh(new THREE.TorusGeometry(0.152, 0.017, 8, 28), dark);
      agal.rotation.x = Math.PI / 2; agal.position.y = 0.075; head.add(agal);
    }
  } else if (outfit === "blazer") {
    const hair = sph(0.156, toon("#3a2a20"), 20, 12, 0, TAU, 0, Math.PI * 0.68);
    hair.position.set(0, 0.01, -0.02); hair.scale.set(0.99, 1.08, 1.05); head.add(hair);
    const face = sph(0.122, skinM, 18, 14); face.scale.set(0.9, 1.08, 0.72); face.position.set(0, -0.01, 0.07); head.add(face);
  } else {
    const hij = toon(opts.hijab || "#2a2f3d", { side: THREE.DoubleSide });
    const face = sph(0.122, skinM, 18, 14); face.scale.set(0.9, 1.08, 0.72); face.position.set(0, -0.01, 0.07); head.add(face);
    const wrap = sph(0.172, hij, 24, 14, Math.PI * 0.78, Math.PI * 1.44); wrap.scale.set(1.0, 1.06, 1.02);
    wrap.position.set(0, 0.01, -0.015); head.add(wrap);
    const crown = sph(0.172, hij, 24, 8, 0, TAU, 0, Math.PI * 0.3); crown.scale.set(1.0, 1.06, 1.02); crown.position.set(0, 0.01, -0.015); head.add(crown);
    const drape = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.245, 0.27, 24, 1, true, Math.PI * 0.22, Math.PI * 1.56), hij);
    drape.position.y = -0.155; head.add(drape);
  }
  // Arms: shoulder -> upper arm -> elbow -> forearm -> hand (+ a pointing finger).
  const arms = {};
  for (const [name, sx] of [["L", -1], ["R", 1]]) { // L = screen-left, R = screen-right
    const sh = new THREE.Group(); sh.position.set(0.25 * sx, 1.56, 0); body.add(sh);
    const up = cyl(0.062, 0.055, 0.3, robe); up.position.y = -0.15; sh.add(up);
    const el = new THREE.Group(); el.position.y = -0.3; sh.add(el);
    const fo = cyl(0.055, 0.05, 0.27, robe); fo.position.y = -0.135; el.add(fo);
    const hand = sph(0.052, skinM); hand.position.y = -0.3; hand.scale.set(0.9, 1.15, 0.7); el.add(hand);
    const fingers = [];
    for (let k = 0; k < 3; k++) {
      const f = cyl(0.012, 0.012, 0.075, skinM, 6); f.position.set((k - 1) * 0.022, -0.365, 0.01); f.visible = false;
      el.add(f); fingers.push(f);
    }
    arms[name] = { sh, el, fingers, side: sx };
  }
  shadowAll(root, true, false);
  return { root, body, head, arms, kind, topY: 2.04 }; // topY: top of the headwear, in world units
}

// Gesture targets: [abduct, flex, bend, twist] in radians (abduct = sideways raise, flex = forward raise).
function gesturePose(kind, t, count, facing) {
  const s1 = Math.sin(TAU * 0.95 * t), s2 = Math.sin(TAU * 0.7 * t);
  switch (kind) {
    case "wave": return [2.3, 0.42, 0.55, 0.42 * Math.sin(TAU * 2.1 * t)]; // a little forward: clears the headwear
    case "point": return facing === "up" ? [0.55, 2.35 + 0.03 * s1, 0.08, 0] : [1.3 + 0.03 * s1, 0.4, 0.06, 0];
    case "explain": return [0.32, 0.55 + 0.1 * s1, 1.35 + 0.22 * s1, 0];
    case "present": return [0.8 + 0.05 * s2, 0.5, 0.85, 0];
    case "count": return [0.22, 0.65, 1.95, 0];
    case "thumbs_up": return [0.2, 0.7, 1.6 + 0.05 * Math.sin(TAU * 1.4 * t), 0];
    case "welcome": return [0.85 + 0.06 * s2, 0.45, 0.45, 0];
    default: return null;
  }
}
function idlePose(t, side, talk) {
  const b = Math.sin(TAU * 0.22 * t + (side > 0 ? 0 : 1.3));
  return [0.12 + 0.02 * b, 0.06 + 0.12 * talk * Math.max(0, Math.sin(TAU * 1.7 * t + side)), 0.22 + 0.25 * talk, 0];
}
function armPose(perf, which, t, talk) {
  // which: "near" | "far" -> blended [abduct, flex, bend, twist] + active kind
  const base = idlePose(t, which === "near" ? 1 : -1, talk);
  for (const g of perf.gestures) {
    const arms = g.arm === "both" ? ["near", "far"] : [g.arm];
    if (!arms.includes(which) || t < g.start || t > g.end) continue;
    const w = Math.min(smooth((t - g.start) / 0.32), smooth((g.end - t) / 0.3));
    let n = g.count || 0;
    if (g.steps && g.steps.length) n = g.steps.filter((s) => t >= s).length;
    const tgt = gesturePose(g.kind, t, n, which === "near" ? perf.facing : "center");
    if (!tgt) continue;
    return { pose: base.map((v, k) => lerp(v, tgt[k], w)), kind: g.kind, count: n, w };
  }
  return { pose: base, kind: null, count: 0, w: 0 };
}
function poseCharacter(ch, perf, t, talk) {
  const nearName = perf.facing === "left" ? "L" : "R";
  const farName = nearName === "L" ? "R" : "L";
  const breath = Math.sin(TAU * 0.25 * t);
  ch.body.position.y = 0.006 * breath;
  ch.body.rotation.z = 0.025 * Math.sin(TAU * 0.13 * t) + 0.02 * talk * Math.sin(TAU * 0.9 * t);
  ch.head.rotation.x = 0.07 * talk * Math.sin(TAU * 2.6 * t) - 0.04;
  ch.head.rotation.y = 0.06 * Math.sin(TAU * 0.17 * t);
  const face = perf.facing === "left" ? -0.42 : perf.facing === "right" ? 0.42 : 0;
  ch.root.rotation.y = face * 0.6;
  ch.head.rotation.y += face * 0.5;
  if (perf.facing === "up") ch.head.rotation.x -= 0.12;
  for (const [name, which] of [[nearName, "near"], [farName, "far"]]) {
    const a = ch.arms[name];
    const { pose, kind, count, w } = armPose(perf, which, t, talk);
    const [ab, fl, be, tw] = pose;
    a.sh.rotation.set(-fl, 0, a.side * ab);
    a.el.rotation.set(-be, 0, a.side * tw);
    const show = w > 0.5 && (kind === "point" || kind === "count") ? (kind === "point" ? 1 : Math.max(1, Math.min(3, count))) : 0;
    a.fingers.forEach((f, k) => { f.visible = k < show; });
  }
}

// GLB character: animation clips matched by name; time set explicitly per frame (deterministic).
async function loadGlbCharacter(url) {
  const gltf = await new GLTFLoader().loadAsync(url);
  const root = new THREE.Group(); const model = gltf.scene; root.add(model);
  const bb = new THREE.Box3().setFromObject(model); const h = bb.max.y - bb.min.y || 1;
  model.scale.setScalar(1.75 / h); model.position.y = -bb.min.y * (1.75 / h);
  shadowAll(model, true, false);
  const mixer = new THREE.AnimationMixer(model);
  const clips = gltf.animations || [];
  const find = (re) => clips.find((c) => re.test(c.name));
  const map = {
    idle: find(/idle|stand/i), talk: find(/talk|speak|idle/i), wave: find(/wave|hello|greet/i),
    point: find(/point/i), explain: find(/talk|explain|gesture|idle/i), present: find(/gesture|present|talk/i),
    count: find(/count|gesture|talk/i), thumbs_up: find(/thumb|yes|gesture/i), welcome: find(/welcome|cheer|wave|gesture/i),
  };
  const actions = new Map();
  for (const c of clips) actions.set(c, mixer.clipAction(c));
  return {
    root, glb: true, topY: 1.75, clips: clips.map((c) => c.name),
    pose(perf, t) {
      let kind = null;
      for (const g of perf.gestures) if (t >= g.start && t <= g.end) { kind = g.kind; break; }
      const clip = (kind && map[kind]) || map.idle || clips[0];
      for (const [c, a] of actions) { a.enabled = c === clip; a.setEffectiveWeight(c === clip ? 1 : 0); if (c === clip) { a.play(); a.time = t % Math.max(0.01, c.duration); } }
      mixer.update(0);
      const face = perf.facing === "left" ? -0.42 : perf.facing === "right" ? 0.42 : 0;
      root.rotation.y = face * 0.6;
    },
  };
}

// ------------------------------------------------------------------------------------------ sets
function floor(color, size = 40) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size), toon(color));
  m.rotation.x = -Math.PI / 2; m.receiveShadow = true; return m;
}
function plant(x, z, s = 1) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.scale.setScalar(s);
  const pot = cyl(0.22, 0.17, 0.42, toon("#e9e4da")); pot.position.y = 0.21; g.add(pot);
  const leaves = new THREE.Group(); leaves.position.y = 0.45; g.add(leaves);
  const lm = toon("#3f8f5a"), lm2 = toon("#2f7449"); const r = rng(5);
  for (let i = 0; i < 9; i++) {
    const l = new THREE.Mesh(new THREE.IcosahedronGeometry(0.16 + r() * 0.08, 0), i % 2 ? lm : lm2);
    l.position.set((r() - 0.5) * 0.45, r() * 0.7, (r() - 0.5) * 0.4); leaves.add(l);
  }
  shadowAll(g, true, false);
  return { g, leaves };
}
function car(color, rngf) {
  const g = new THREE.Group(); const paint = toon(color), glass = toon("#26364d"), tyre = toon("#1b1b1f"), rim = toon("#c9ced6");
  g.add(box(1.9, 0.42, 0.9, paint, 0, 0.42, 0));
  g.add(box(1.05, 0.34, 0.82, glass, -0.08, 0.8, 0));
  g.add(box(0.06, 0.1, 0.7, toon("#ffe9a8"), 0.96, 0.46, 0));
  const wheels = [];
  for (const [x, z] of [[0.6, 0.46], [-0.6, 0.46], [0.6, -0.46], [-0.6, -0.46]]) {
    const w = new THREE.Group(); w.position.set(x, 0.2, z);
    const t = cyl(0.2, 0.2, 0.14, tyre, 14); t.rotation.x = Math.PI / 2; w.add(t);
    const r = cyl(0.1, 0.1, 0.15, rim, 8); r.rotation.x = Math.PI / 2; w.add(r);
    g.add(w); wheels.push(w);
  }
  shadowAll(g, true, false);
  return { g, wheels };
}
function palm(x, z, h = 3.2) {
  const g = new THREE.Group(); g.position.set(x, 0, z);
  const trunkM = toon("#9a7a55"); const segs = 6;
  for (let i = 0; i < segs; i++) {
    const s = cyl(0.09 - i * 0.008, 0.11 - i * 0.008, h / segs, trunkM, 8);
    s.position.set(Math.sin(i * 0.25) * 0.05, (i + 0.5) * h / segs, 0); g.add(s);
  }
  const crown = new THREE.Group(); crown.position.y = h; g.add(crown);
  const fm = toon("#3b8a4f");
  for (let i = 0; i < 8; i++) {
    const f = new THREE.Mesh(new THREE.ConeGeometry(0.16, 1.5, 4), fm);
    f.rotation.z = Math.PI / 2.6; f.position.x = 0.62; const holder = new THREE.Group();
    holder.rotation.y = (i / 8) * TAU; holder.add(f); crown.add(holder);
  }
  shadowAll(g, true, false);
  return { g, crown };
}

function buildOffice(brand) {
  const g = new THREE.Group();
  g.add(floor("#d8c2a2"));
  const wall = box(24, 7, 0.2, toon("#eef1f5"), 0, 3.5, -4.2); wall.receiveShadow = true; g.add(wall);
  const sky = skylineTexture(brand); sky.repeat.set(0.45, 1);
  const win = new THREE.Mesh(new THREE.PlaneGeometry(9, 3.4), new THREE.MeshBasicMaterial({ map: sky }));
  win.position.set(0.4, 2.45, -4.08); g.add(win);
  const frameM = toon("#2b3442");
  for (let i = 0; i <= 4; i++) g.add(box(0.07, 3.5, 0.08, frameM, -4.1 + i * 2.25, 2.45, -4.05));
  g.add(box(9.1, 0.08, 0.1, frameM, 0.4, 0.74, -4.05)); g.add(box(9.1, 0.08, 0.1, frameM, 0.4, 4.16, -4.05));
  // Desk with laptop + monitor (screen shows a brand chart).
  const deskM = toon("#f6f3ee"), legM = toon("#39414d");
  const desk = new THREE.Group(); desk.position.set(-1.75, 0, -1.6);
  desk.add(box(1.9, 0.07, 0.85, deskM, 0, 0.76, 0));
  for (const [x, z] of [[-0.85, -0.35], [0.85, -0.35], [-0.85, 0.35], [0.85, 0.35]]) desk.add(box(0.05, 0.76, 0.05, legM, x, 0.38, z));
  const scr = new THREE.MeshBasicMaterial({ map: chartTexture(brand) });
  const mon = box(0.95, 0.58, 0.04, legM, 0.15, 1.2, -0.25); desk.add(mon);
  const monScr = new THREE.Mesh(new THREE.PlaneGeometry(0.88, 0.51), scr); monScr.position.set(0.15, 1.2, -0.228); desk.add(monScr);
  desk.add(box(0.06, 0.32, 0.06, legM, 0.15, 0.93, -0.25));
  desk.add(box(0.55, 0.02, 0.38, toon("#b8bec7"), -0.45, 0.8, 0.1));
  const lid = box(0.55, 0.36, 0.02, toon("#b8bec7"), -0.45, 0.98, -0.09); lid.rotation.x = -0.2; desk.add(lid);
  desk.add(box(0.12, 0.1, 0.12, toon(brand.accent), 0.7, 0.84, 0.15));
  shadowAll(desk, true, true); g.add(desk);
  // Bookshelf + plants (no unrequested duplicate background coworker).
  const shelf = new THREE.Group(); shelf.position.set(3.1, 0, -3.6);
  shelf.add(box(1.6, 2.2, 0.4, toon("#e2dccf"), 0, 1.1, 0));
  const r = rng(9); const cols = [brand.accent, brand.navy, "#d9a441", "#c4553f", "#6c8aa8"];
  for (let row = 0; row < 3; row++) for (let i = 0; i < 7; i++) {
    const h = 0.3 + r() * 0.15; shelf.add(box(0.13, h, 0.28, toon(cols[(i + row) % cols.length]), -0.6 + i * 0.19, 0.3 + row * 0.68 + h / 2, 0.08));
  }
  shadowAll(shelf, true, true); g.add(shelf);
  const p1 = plant(1.9, -2.2, 1.25); g.add(p1.g);
  const p2 = plant(-3.4, -3.3, 1.5); g.add(p2.g);
  return {
    group: g,
    update(t) {
      sky.offset.x = 0.2 + t * 0.004;
      p1.leaves.rotation.z = 0.04 * Math.sin(t * 1.3); p2.leaves.rotation.z = 0.04 * Math.sin(t * 1.1 + 1);
    },
  };
}

function buildStreet(brand) {
  const g = new THREE.Group();
  const ground = floor("#cbbfa8", 80); g.add(ground);
  const road = new THREE.Mesh(new THREE.PlaneGeometry(80, 5.2), toon("#3a3d44"));
  road.rotation.x = -Math.PI / 2; road.position.set(0, 0.01, -4.6); road.receiveShadow = true; g.add(road);
  const walk = box(80, 0.14, 3.4, toon("#d9d4ca"), 0, 0.07, -0.6); walk.receiveShadow = true; g.add(walk);
  g.add(box(80, 0.18, 0.18, toon("#b9b2a5"), 0, 0.09, -2.25));
  const dashes = new THREE.Group(); g.add(dashes); const dm = toon("#f2f2ee");
  for (let i = 0; i < 26; i++) dashes.add(box(1.4, 0.02, 0.12, dm, -40 + i * 3.2, 0.02, -4.6));
  // Buildings across the road.
  const r = rng(21); const facade = ["#efe3cc", "#e7d6b9", "#dfe7ef", "#cfd9e4", "#f4efe6"];
  for (let i = 0; i < 18; i++) {
    const w = 2.4 + r() * 2.6, h = 4 + r() * 11, d = 3;
    const tex = windowGridTexture(facade[i % facade.length], "rgba(255,226,160,0.85)"); tex.repeat.set(Math.max(1, w / 2.5), Math.max(1, h / 5));
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    const b = box(w, h, d, toon("#ffffff", { map: tex }), -32 + i * 3.9 + r(), h / 2, -10.5 - r() * 2.5);
    b.receiveShadow = true; g.add(b);
  }
  const tower = new THREE.Group(); tower.position.set(6.5, 0, -22);
  const tm = toon(hexMix(brand.navy, "#9fb3c8", 0.5).getStyle());
  tower.add(box(1.4, 24, 1.4, tm, -1.0, 12, 0)); tower.add(box(1.4, 24, 1.4, tm, 1.0, 12, 0)); tower.add(box(3.4, 1.0, 1.4, tm, 0, 18, 0));
  g.add(tower);
  const palms = [];
  for (let i = 0; i < 6; i++) { const p = palm(-12 + i * 4.8, -1.9, 3.0 + (i % 2) * 0.5); g.add(p.g); palms.push(p); }
  const lampM = toon("#4a5260");
  for (let i = 0; i < 5; i++) { const x = -10 + i * 5; g.add(box(0.08, 3.6, 0.08, lampM, x + 2.4, 1.8, -2.0)); g.add(box(0.7, 0.08, 0.12, lampM, x + 2.1, 3.6, -2.0)); }
  const cars = []; const colours = ["#f5f5f2", "#c0c5cc", brand.navy, "#b3262e", "#20242c", brand.accent];
  for (let i = 0; i < 6; i++) {
    const c = car(colours[i % colours.length]); const lane = i % 2;
    c.g.position.set(0, 0, lane ? -3.6 : -5.6); c.g.rotation.y = lane ? 0 : Math.PI; g.add(c.g);
    cars.push({ c, lane, x0: i * 7.3, speed: lane ? 6.5 : 5.2 });
  }
  return {
    group: g,
    update(t) {
      for (const k of cars) {
        const span = 48; let x = ((k.x0 + k.speed * t) % span + span) % span - span / 2;
        k.c.g.position.x = k.lane ? x : -x;
        for (const w of k.c.wheels) w.rotation.z = -(k.speed * t) / 0.2;
      }
      palms.forEach((p, i) => { p.crown.rotation.z = 0.05 * Math.sin(t * 0.9 + i); });
    },
  };
}

function buildShop(brand) {
  const g = new THREE.Group();
  const tiles = canvasTex(256, 256, (c, w, h) => { c.fillStyle = "#ece7de"; c.fillRect(0, 0, w, h); c.strokeStyle = "#d4cdbf"; c.lineWidth = 4; c.strokeRect(0, 0, w, h); }, true);
  tiles.repeat.set(20, 20);
  const fl = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), toon("#ffffff", { map: tiles }));
  fl.rotation.x = -Math.PI / 2; fl.receiveShadow = true; g.add(fl);
  g.add(box(24, 7, 0.2, toon("#f6efe4"), 0, 3.5, -4.4));
  const r = rng(31); const cols = [brand.accent, "#e0a43b", "#d1493f", "#5b8fc7", "#7bb36a", "#efe3c4"];
  for (const sx of [-3.2, 0.2, 3.6]) {
    const shelf = new THREE.Group(); shelf.position.set(sx, 0, -3.9);
    shelf.add(box(3.0, 2.4, 0.5, toon("#ffffff"), 0, 1.2, 0));
    for (let row = 0; row < 4; row++) for (let i = 0; i < 9; i++) {
      const h = 0.22 + r() * 0.18; shelf.add(box(0.26, h, 0.3, toon(cols[Math.floor(r() * cols.length)]), -1.2 + i * 0.3, 0.25 + row * 0.55 + h / 2, 0.15));
    }
    shadowAll(shelf, true, true); g.add(shelf);
  }
  const sign = box(4.2, 0.7, 0.08, toon(brand.navy), 0, 4.2, -4.25); g.add(sign);
  // Counter with POS terminal and receipt printer.
  const counter = new THREE.Group(); counter.position.set(-1.6, 0, -1.2);
  counter.add(box(2.2, 1.0, 0.8, toon("#ffffff"), 0, 0.5, 0));
  counter.add(box(2.3, 0.06, 0.9, toon(brand.navy), 0, 1.03, 0));
  counter.add(box(2.2, 0.16, 0.02, toon(brand.accent), 0, 0.8, 0.41));
  counter.add(box(0.3, 0.05, 0.25, toon("#2b2f36"), 0.4, 1.09, 0));
  const pos = box(0.42, 0.3, 0.04, toon("#2b2f36"), 0.4, 1.3, -0.05); pos.rotation.x = -0.25; counter.add(pos);
  const posScr = new THREE.Mesh(new THREE.PlaneGeometry(0.36, 0.24), new THREE.MeshBasicMaterial({ map: chartTexture(brand) }));
  posScr.position.set(0.4, 1.305, -0.025); posScr.rotation.x = -0.25; counter.add(posScr);
  counter.add(box(0.22, 0.14, 0.2, toon("#e8e8e8"), -0.35, 1.13, 0));
  const paper = box(0.12, 0.2, 0.005, toon("#ffffff"), -0.35, 1.28, 0.05); counter.add(paper);
  shadowAll(counter, true, true); g.add(counter);
  const customer = makeCharacter(cfg.character.kind === "male" ? "female" : "male", brand, {});
  customer.root.position.set(-2.9, 0, -0.5); customer.root.rotation.y = 1.1; customer.root.scale.setScalar(0.98); g.add(customer.root);
  const custPerf = { facing: "center", gestures: [] };
  const p = plant(2.6, -2.4, 1.3); g.add(p.g);
  return {
    group: g,
    update(t) {
      paper.scale.y = 1 + 0.6 * (0.5 + 0.5 * Math.sin(t * 0.8));
      p.leaves.rotation.z = 0.04 * Math.sin(t * 1.2);
      poseCharacter(customer, custPerf, t + 1.7, 0.3);
    },
  };
}

function buildAirport(brand) {
  const g = new THREE.Group();
  g.add(floor("#e3e6ea", 60));
  const glassWall = new THREE.Mesh(new THREE.PlaneGeometry(40, 6), new THREE.MeshBasicMaterial({ color: "#bfe0f5", transparent: true, opacity: 0.25 }));
  glassWall.position.set(0, 3, -6); g.add(glassWall);
  const mull = toon("#3a4352");
  for (let i = 0; i < 14; i++) g.add(box(0.12, 6, 0.12, mull, -19 + i * 3, 3, -6));
  g.add(box(40, 0.15, 0.2, mull, 0, 6, -6)); g.add(box(40, 0.3, 0.3, mull, 0, 0.15, -6));
  const tarmac = new THREE.Mesh(new THREE.PlaneGeometry(120, 60), toon("#8d9097"));
  tarmac.rotation.x = -Math.PI / 2; tarmac.position.set(0, -0.02, -36); g.add(tarmac);
  const sky = new THREE.Mesh(new THREE.PlaneGeometry(160, 50), new THREE.MeshBasicMaterial({ map: skylineTexture(brand) }));
  sky.position.set(0, 18, -60); g.add(sky);
  function plane(col) {
    const p = new THREE.Group(); const body = toon("#f7f8fa"), tail = toon(col);
    const fus = new THREE.Mesh(new THREE.CapsuleGeometry(0.75, 9, 6, 14), body); fus.rotation.z = Math.PI / 2; fus.position.y = 2; p.add(fus);
    p.add(box(2.4, 0.12, 9.5, body, 0.3, 1.7, 0));
    const fin = box(1.6, 2.2, 0.12, tail, -4.6, 3.2, 0); fin.rotation.z = -0.35; p.add(fin);
    p.add(box(1.2, 0.1, 3.2, body, -4.6, 2.2, 0));
    for (const z of [-2.2, 2.2]) { const e = cyl(0.38, 0.38, 1.3, toon("#c9ced6"), 12); e.rotation.z = Math.PI / 2; e.position.set(0.8, 1.35, z); p.add(e); }
    p.add(box(9.5, 0.25, 1.52, tail, 0.2, 2.0, 0)); // livery stripe
    shadowAll(p, true, false); return p;
  }
  const taxi = plane(brand.accent); taxi.position.set(0, 0, -22); g.add(taxi);
  const parked = plane(brand.navy); parked.position.set(14, 0, -30); parked.rotation.y = 0.5; g.add(parked);
  const board = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 1.7), new THREE.MeshBasicMaterial({ map: boardTexture(brand) }));
  board.position.set(-2.6, 3.0, -3.0); g.add(board); g.add(box(3.6, 1.9, 0.1, mull, -2.6, 3.0, -3.06));
  const seatM = toon(brand.navy);
  for (let row = 0; row < 2; row++) for (let i = 0; i < 5; i++) {
    const x = 1.2 + i * 0.62, z = -2.6 - row * 1.1; g.add(box(0.52, 0.08, 0.5, seatM, x, 0.45, z)); g.add(box(0.52, 0.5, 0.08, seatM, x, 0.72, z - 0.24));
  }
  const bag = new THREE.Group(); bag.position.set(0.75, 0, 0.25);
  bag.add(box(0.42, 0.6, 0.24, toon(brand.accent), 0, 0.36, 0)); bag.add(box(0.04, 0.4, 0.04, toon("#555"), 0, 0.86, 0));
  shadowAll(bag, true, false); g.add(bag);
  const walkers = [];
  for (let i = 0; i < 2; i++) {
    const w = makeCharacter(i ? "female" : "male", brand, {}); w.root.scale.setScalar(0.95); g.add(w.root);
    walkers.push({ w, z: -4.3 - i * 0.6, x0: i * 9, speed: i ? -0.9 : 0.8 });
  }
  return {
    group: g,
    update(t) {
      taxi.position.x = -26 + ((t * 2.2) % 52);
      for (const k of walkers) {
        const span = 20; const x = ((k.x0 + k.speed * t) % span + span) % span - span / 2;
        k.w.root.position.set(x, 0, k.z); k.w.root.rotation.y = k.speed > 0 ? Math.PI / 2 : -Math.PI / 2;
        k.w.body.position.y = 0.02 * Math.abs(Math.sin(t * 5 + k.x0));
      }
    },
  };
}

function buildAutomotiveWorkshop(brand) {
  const g = new THREE.Group();
  // Tiled epoxy garage floor with crisp yellow safety bay markings
  const epoxyTex = canvasTex(512, 512, (ctx, w, h) => {
    ctx.fillStyle = "#5b6775"; ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,255,255,0.14)"; ctx.lineWidth = 3;
    for (let i = 0; i <= w; i += 64) { ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, h); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(w, i); ctx.stroke(); }
  }, true);
  epoxyTex.repeat.set(4, 4);
  const floor = box(16, 0.1, 14, pbr("#667382", 0.72, 0.04, { map: epoxyTex }), 0, -0.05, 0); floor.receiveShadow = true; g.add(floor);
  for (const sx of [-2.45, 2.45]) g.add(box(0.14, 0.02, 8.2, pbr("#f0b429", 0.4, 0.05), sx, 0.01, -0.2));
  // Back wall + dark baseboard + service bay door + signage
  g.add(box(16, 6.2, 0.25, pbr("#c7d0da", 0.85, 0.02), 0, 3.1, -4.5));
  g.add(box(16, 0.28, 0.28, pbr("#242b33", 0.5, 0.2), 0, 0.14, -4.48));
  g.add(box(4.8, 3.8, 0.12, pbr("#525e6c", 0.45, 0.35), 0, 1.9, -4.32));
  for (let y = 0.48; y < 3.6; y += 0.52) g.add(box(4.7, 0.06, 0.16, pbr("#2e3742", 0.4, 0.4), 0, y, -4.29));
  const signTex = canvasTex(512, 128, (ctx, w, h) => {
    ctx.fillStyle = "#16293d"; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#f0b429"; ctx.fillRect(0, 0, 16, h);
    ctx.fillStyle = "#ffffff"; ctx.font = "bold 52px Segoe UI, Arial"; ctx.fillText("SERVICE BAY 01", 38, 82);
  });
  g.add(box(2.8, 0.65, 0.08, new THREE.MeshBasicMaterial({ map: signTex }), 0, 4.35, -4.28));
  // Two-post hydraulic lift with top crossbar & lifting arms
  const postMat = pbr("#df6516", 0.35, 0.45), steelMat = pbr("#232931", 0.35, 0.65);
  for (const sx of [-1.9, 1.9]) { g.add(box(0.24, 3.6, 0.24, postMat, sx, 1.8, -1.7)); g.add(box(0.58, 0.1, 0.58, steelMat, sx, 0.05, -1.7)); }
  g.add(box(4.04, 0.18, 0.22, steelMat, 0, 3.65, -1.7));
  // Detailed metallic SUV on service bay
  const car = new THREE.Group(); car.position.set(0, 0.42, -1.7);
  const paint = pbr("#246096", 0.28, 0.35), glass = pbr("#6c9dc4", 0.18, 0.22), tire = pbr("#1e2228", 0.85, 0.05), chrome = pbr("#d9e0e7", 0.22, 0.65);
  car.add(box(2.95, 0.66, 1.62, paint, 0, 0.48, 0));
  car.add(box(1.62, 0.56, 1.44, paint, -0.1, 1.02, 0));
  car.add(box(1.48, 0.42, 1.47, glass, -0.1, 1.03, 0));
  // Front grille + glowing LED headlights
  car.add(box(0.08, 0.26, 0.9, steelMat, 1.48, 0.44, 0));
  for (const hz of [-0.56, 0.56]) car.add(box(0.08, 0.14, 0.26, new THREE.MeshBasicMaterial({ color: "#eaf6ff" }), 1.48, 0.54, hz));
  for (const wx of [-0.96, 0.96]) for (const wz of [-0.82, 0.82]) {
    const wh = cyl(0.34, 0.34, 0.22, tire, 20); wh.rotation.x = Math.PI / 2; wh.position.set(wx, 0.24, wz); car.add(wh);
    const rim = cyl(0.18, 0.18, 0.24, chrome, 16); rim.rotation.x = Math.PI / 2; rim.position.set(wx, 0.24, wz); car.add(rim);
  }
  g.add(car);
  // Red diagnostic rolling tool cabinet + stacked spare tires
  const cab = box(1.35, 1.2, 0.68, pbr("#bc2b26", 0.32, 0.42), -3.55, 0.6, -3.5); g.add(cab);
  for (let i = 0; i < 4; i++) g.add(box(1.16, 0.15, 0.05, pbr("#8e1f1b", 0.35, 0.4), -3.55, 0.28 + i * 0.25, -3.14));
  for (let i = 0; i < 3; i++) {
    const st = cyl(0.34, 0.34, 0.22, tire, 20); st.position.set(3.45, 0.11 + i * 0.22, -3.45); g.add(st);
  }
  // Dual overhead linear LED light fixtures
  for (const lx of [-2.2, 2.2]) g.add(box(3.4, 0.08, 0.24, new THREE.MeshBasicMaterial({ color: "#f6fbff" }), lx, 4.7, -1.2));
  shadowAll(g, true, true);
  return { group: g, update(t) { car.position.y = 0.40 + 0.03 * Math.sin(t * 0.7); } };
}

function buildInternationalHQ(brand) {
  const g = new THREE.Group();
  // Polished light terrazzo/stone floor
  const floor = box(16, 0.1, 14, pbr("#cfd6de", 0.28, 0.12), 0, -0.05, 0); floor.receiveShadow = true; g.add(floor);
  // Neutral twilight global glass skyline (NO Saudi landmarks)
  const sky = canvasTex(1024, 512, (ctx, w, h) => {
    const grd = ctx.createLinearGradient(0, 0, 0, h);
    grd.addColorStop(0, "#243b55"); grd.addColorStop(0.55, "#4f7296"); grd.addColorStop(1, "#c8d9e8");
    ctx.fillStyle = grd; ctx.fillRect(0, 0, w, h);
    const r = rng(42);
    for (let x = 0; x < w; x += 62) {
      const bw = 42 + r() * 32, bh = 150 + r() * 240;
      ctx.fillStyle = `rgba(22,36,54,${0.55 + r() * 0.28})`;
      ctx.fillRect(x, h - bh, bw, bh);
      // Warm distant office window lights
      ctx.fillStyle = "rgba(255,232,185,0.42)";
      for (let wy = h - bh + 18; wy < h - 20; wy += 22) {
        if (r() < 0.45) ctx.fillRect(x + 8, wy, bw - 16, 6);
      }
    }
  });
  g.add(box(14.5, 4.9, 0.1, new THREE.MeshBasicMaterial({ map: sky }), 0, 2.65, -4.4));
  for (const sx of [-4.6, -1.55, 1.55, 4.6]) g.add(box(0.14, 5.1, 0.22, pbr("#202936", 0.35, 0.5), sx, 2.55, -4.28));
  // Architectural wood acoustic slat accent wall on left
  g.add(box(0.2, 5.0, 6.0, pbr("#2d221c", 0.8, 0.05), -5.6, 2.5, -1.5));
  for (let wz = -4.2; wz < 1.2; wz += 0.32) g.add(box(0.26, 4.8, 0.12, pbr("#7b553b", 0.65, 0.05), -5.52, 2.4, wz));
  // Glossy walnut boardroom table + tablets & coffee cups
  g.add(box(4.2, 0.14, 1.55, pbr("#4b3224", 0.26, 0.12), 0, 0.78, -1.45));
  for (const sx of [-1.55, 1.55]) g.add(box(0.18, 0.76, 1.15, pbr("#1e2530", 0.4, 0.55), sx, 0.38, -1.45));
  for (const tx of [-0.95, 0.85]) g.add(box(0.55, 0.03, 0.38, pbr("#1b2634", 0.15, 0.7), tx, 0.865, -1.3));
  for (const px of [-0.2, 0.2]) g.add(box(0.42, 0.015, 0.55, pbr("#f3f6fa", 0.9, 0.0), px, 0.858, -1.5));
  // Pendant linear light above table
  g.add(box(3.2, 0.07, 0.18, new THREE.MeshBasicMaterial({ color: "#fff7ea" }), 0, 3.65, -1.45));
  for (const lx of [-1.1, 1.1]) {
    const rod = cyl(0.012, 0.012, 1.6, pbr("#20262e", 0.4, 0.6), 8);
    rod.position.set(lx, 4.45, -1.45);
    g.add(rod);
  }
  // Large frameless wall KPI monitor
  g.add(box(2.8, 1.58, 0.08, pbr("#141920", 0.25, 0.6), 3.9, 2.2, -3.55));
  g.add(box(2.6, 1.38, 0.09, new THREE.MeshBasicMaterial({ map: chartTexture(brand) }), 3.9, 2.2, -3.52));
  shadowAll(g, true, true);
  return { group: g, update() {} };
}

function buildHospital(brand) {
  const g = new THREE.Group();
  const floor = box(16, 0.1, 14, toon("#eef4f6"), 0, -0.05, 0); floor.receiveShadow = true; g.add(floor);
  g.add(box(16, 5.5, 0.2, toon("#d8e8ec"), 0, 2.75, -4.4));
  // Clean clinical reception counter
  g.add(box(4.8, 1.05, 0.9, toon("#f8fbfc"), 0, 0.52, -2.6));
  g.add(box(4.85, 0.12, 0.95, toon("#20a3a8"), 0, 1.08, -2.6));
  // Medical cross sign
  g.add(box(0.85, 0.26, 0.08, toon("#199499"), 0, 3.3, -4.25));
  g.add(box(0.26, 0.85, 0.08, toon("#199499"), 0, 3.3, -4.25));
  shadowAll(g, true, true);
  return { group: g, update() {} };
}

const BUILDERS = {
  office: buildOffice,
  boardroom: buildOffice,
  financial_institution: buildOffice,
  riyadh_skyline: buildOffice,
  street: buildStreet,
  shop: buildShop,
  retail_store: buildShop,
  airport: buildAirport,
  automotive_workshop: buildAutomotiveWorkshop,
  international_hq: buildInternationalHQ,
  hospital: buildHospital,
};

async function buildEnv(name) {
  const url = (cfg.envModels || {})[name];
  if (url) {
    const gltf = await new GLTFLoader().loadAsync(url);
    shadowAll(gltf.scene, true, true);
    const group = new THREE.Group(); group.add(gltf.scene);
    const mixer = gltf.animations.length ? new THREE.AnimationMixer(gltf.scene) : null;
    const acts = mixer ? gltf.animations.map((c) => { const a = mixer.clipAction(c); a.play(); return [c, a]; }) : [];
    return { group, glb: true, update(t) { for (const [c, a] of acts) a.time = t % Math.max(0.01, c.duration); if (mixer) mixer.update(0); } };
  }
  return (BUILDERS[name] || buildOffice)(cfg.brand);
}

// ------------------------------------------------------------------------------------------ camera
const SHOTS = {
  wide: { dist: 5.2, camY: 1.55, tgtY: 1.2, sweep: 0.12 },
  medium: { dist: 3.3, camY: 1.55, tgtY: 1.38, sweep: 0.09 },
  close: { dist: 2.35, camY: 1.68, tgtY: 1.55, sweep: 0.06 },
  low: { dist: 3.6, camY: 0.7, tgtY: 1.45, sweep: 0.1 },
};
const ANGLES = [0, 0.22, -0.2, 0.12, -0.12];

function placeCamera(perf, t) {
  const sh = SHOTS[perf.shot] || SHOTS.medium;
  const dur = Math.max(0.5, perf.end - perf.start);
  const p = smooth((t - perf.start) / dur);
  const portrait = cfg.portrait;
  // Key-moment camera moves on top of the slow push-in: the opening shot settles in from further back, the
  // camera punches in as the invoice prints, and the call to action opens with a pull-back reveal.
  let punch = 1.0;
  if (perf.index === 0) punch *= lerp(1.14, 1.0, smooth((t - perf.start) / 1.1));
  if (perf.prop === "invoice" && perf.propT > 0) punch *= lerp(1.0, 0.9, smooth((t - perf.propT) / 0.8));
  if (perf.kind === "cta") punch *= lerp(0.9, 1.0, smooth((t - perf.start) / 1.2));
  const multiChar = Array.isArray(perf.characters) && perf.characters.length > 1;
  const aspect = camera ? camera.aspect : (cfg.width / cfg.height);
  // Keep existing 16:9 framing unchanged (0.82); pull back on 1:1 square and 9:16 portrait so characters stay inside frame.
  let aspectScale = 0.82;
  if (aspect < 0.9) {
    aspectScale = multiChar ? 1.65 : 1.15;
  } else if (aspect < 1.45) {
    aspectScale = multiChar ? 1.25 : 1.02;
  }
  const dist = sh.dist * aspectScale * lerp(1.0, 0.9, p) * punch;
  const ang = ANGLES[perf.index % ANGLES.length] + (p - 0.5) * sh.sweep * 2;
  // Portrait: the title sits on top and captions at the bottom, so aim slightly above the subject.
  const tgtY = sh.tgtY + (portrait ? 0.12 : 0.0);
  camera.position.set(Math.sin(ang) * dist, sh.camY + (portrait ? 0.1 : 0), Math.cos(ang) * dist);
  // Put the character at charX across the frame: shift camera + target along the camera's right vector.
  const halfW = dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
  const right = new THREE.Vector3(Math.cos(ang), 0, -Math.sin(ang));
  camera.position.addScaledVector(right, -perf.charX * halfW);
  const target = new THREE.Vector3(0, tgtY, 0).addScaledVector(right, -perf.charX * halfW);
  camera.lookAt(target);
  if (perf.kind === "cta" && perf.textBottom > 0) keepHeadBelow(perf.textBottom + 0.02, target);
}

// Call to action: the end card and chips cover the top of the frame. Raise the camera and its aim point
// together (a pure pan, no tilt) until the top of the character's head sits below `limit` (0 = top edge).
function keepHeadBelow(limit, target) {
  const head = new THREE.Vector3(character.root.position.x, character.topY, character.root.position.z);
  for (let k = 0; k < 2; k++) {
    camera.updateMatrixWorld();
    const y = (1 - head.clone().project(camera).y) / 2;
    if (y >= limit) return;
    const depth = head.clone().sub(camera.position).dot(camera.getWorldDirection(new THREE.Vector3()));
    const visibleH = 2 * depth * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const d = (limit - y) * visibleH;
    camera.position.y += d; target.y += d;
    camera.lookAt(target);
  }
}

// ------------------------------------------------------------------------------------------ API
window.initScene = async function (config) {
  try {
    cfg = config;
    toonMap = new THREE.DataTexture(new Uint8Array([90, 160, 225, 255]), 4, 1, THREE.RedFormat);
    toonMap.minFilter = toonMap.magFilter = THREE.NearestFilter; toonMap.needsUpdate = true;
    renderer = new THREE.WebGLRenderer({ antialias: cfg.antialias !== false, preserveDrawingBuffer: true });
    renderer.setPixelRatio(1); renderer.setSize(cfg.width, cfg.height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    document.body.appendChild(renderer.domElement);
    scene = new THREE.Scene();
    scene.background = new THREE.Color("#cfe3f3");
    scene.fog = new THREE.Fog("#dfeaf3", 18, 70);
    camera = new THREE.PerspectiveCamera(cfg.portrait ? 46 : 38, cfg.width / cfg.height, 0.1, 200);
    // 3-point studio lighting: hemisphere fill + warm key sun + cool rear rim light
    scene.add(new THREE.HemisphereLight("#eaf4ff", "#9a8f82", 1.35));
    const sun = new THREE.DirectionalLight("#fff1d8", 2.5);
    sun.position.set(4.5, 9, 6); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7, near: 1, far: 30 });
    sun.shadow.bias = -0.0005; scene.add(sun);
    const rim = new THREE.DirectionalLight("#bfe6ff", 1.15);
    rim.position.set(-5, 4.5, -5.5); scene.add(rim);
    const needed = [...new Set(cfg.scenes.map((s) => s.env))];
    for (const name of needed) { envs[name] = await buildEnv(name); envs[name].group.visible = false; scene.add(envs[name].group); }
    if (cfg.character.glb) {
      character = await loadGlbCharacter(cfg.character.glb);
      character.root.position.set(0, 0, 0.2);
      scene.add(character.root);
      characterMap = {};
    } else {
      // Build all Saudi-context faceless outfits (no lip-sync); renderFrame picks per storyboard scene.
      characterMap = {};
      for (const [key, p] of Object.entries(CHARACTER_PRESETS)) {
        const ch = makeCharacter(p.kind, cfg.brand, p);
        ch.root.position.set(0, 0, 0.2);
        ch.root.visible = false;
        scene.add(ch.root);
        characterMap[key] = ch;
      }
      const defKey = cfg.character.kind === "female" ? "female_abaya_navy" : "male_thobe_shemagh";
      character = characterMap[defKey] || Object.values(characterMap)[0];
      character.root.visible = true;
    }
    return null;
  } catch (e) {
    return String((e && e.stack) || e);
  }
};

window.sceneInfo = function () {
  const gl = renderer.getContext(); const ext = gl.getExtension("WEBGL_debug_renderer_info");
  return { gpu: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "unknown", envs: Object.keys(envs),
           character: character.glb ? "glb" : cfg.character.kind };
};

let _lastActiveEnv = null;
const _reusableLocalPerf = { facing: "right", gestures: [{ kind: "explain", arm: "near", start: 0, end: 999 }] };

window.renderFrame = function (index, t, talk) {
  const perf = cfg.scenes[index];
  if (_lastActiveEnv !== perf.env) {
    for (const [name, e] of Object.entries(envs)) e.group.visible = name === perf.env;
    _lastActiveEnv = perf.env;
  }
  envs[perf.env].update(t);
  const mapKeys = Object.keys(characterMap);
  if (Array.isArray(perf.characters) && perf.characters.length > 0 && mapKeys.length > 0) {
    // Multi-character interaction mode: position each cast member, orient toward target, animate gestures.
    for (const c of Object.values(characterMap)) c.root.visible = false;
    perf.characters.forEach((slot, si) => {
      const ch = characterMap[slot.preset] || characterMap[mapKeys[0]];
      if (!ch) return;
      ch.root.visible = true;
      ch.root.position.set(slot.x || 0, 0, slot.z || 0.2);
      _reusableLocalPerf.facing = (slot.face_x || 0) < (slot.x || 0) ? "left" : "right";
      _reusableLocalPerf.gestures[0].kind = slot.gesture || "explain";
      _reusableLocalPerf.gestures[0].arm = si % 2 === 0 ? "near" : "far";
      poseCharacter(ch, _reusableLocalPerf, t + si * 0.45, Math.max(0.25, talk || 0.4));
      // Blend facing slightly toward the interacting partner (never full back-to-camera)
      const dx = (slot.face_x || 0) - (slot.x || 0);
      const dz = Math.max(0.6, Math.abs((slot.face_z || 0) - (slot.z || 0)) + 1.1);
      ch.root.rotation.y = Math.atan2(dx, dz) * 0.72;
      if (si === 0) character = ch;
    });
  } else {
    if (mapKeys.length > 0) {
      const defKey = cfg.character.kind === "female" ? "female_abaya_navy" : "male_thobe_shemagh";
      const key = (perf.character && characterMap[perf.character]) ? perf.character : defKey;
      const active = characterMap[key] || characterMap[mapKeys[0]];
      for (const c of Object.values(characterMap)) c.root.visible = c === active;
      active.root.position.set(0, 0, 0.2);
      character = active;
    }
    if (character.glb) character.pose(perf, t, talk); else poseCharacter(character, perf, t, talk);
  }
  placeCamera(perf, t);
  renderer.render(scene, camera);
  return renderer.domElement.toDataURL("image/jpeg", 0.9);
};

