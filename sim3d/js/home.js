import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { createFly } from "./fly.js?v=home1";

const $ = (id) => document.getElementById(id);
const host = $("scene");
const act = (body) =>
  fetch("/api/home/act", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// Scene units are millimetres. Physics is x, y, z-up; three.js is y-up, so (x, y, z) -> (x, z, -y).
const at = (x, y, z = 0) => new THREE.Vector3(x, z, -y);
const DAY = new THREE.Color(0xcfe0d8);
const NIGHT = new THREE.Color(0x0f2a25);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping;
host.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = DAY.clone();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(32, 1, 0.2, 600);
const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, { enableDamping: true, enablePan: false, minDistance: 5, maxDistance: 160, maxPolarAngle: 1.5 });
const sun = new THREE.DirectionalLight(0xfff4de, 2.4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { near: 1, far: 120, left: -14, right: 14, top: 14, bottom: -14 });
sun.shadow.bias = -0.0008;
scene.add(sun, sun.target);

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  if (w < 560) camera.setViewOffset(w, h, 0, h * 0.22, w, h); // keep the fly above the text and buttons
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

let food = null, floor = null, fly = null, daylight = 1, placing = false, firstFrame = true;
const thorax = new THREE.Vector3();

function buildHome(w) {
  const mat = (color, roughness, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness, ...extra });
  const add = (geometry, material, position, shadow = true) => {
    const m = new THREE.Mesh(geometry, material);
    m.position.copy(position);
    m.receiveShadow = true;
    m.castShadow = shadow;
    scene.add(m);
    return m;
  };
  floor = add(new THREE.BoxGeometry(w.width, 5, w.depth), mat(0xd9b062, 0.42), at(w.width / 2, w.depth / 2, -2.5), false);
  const glass = new THREE.MeshPhysicalMaterial({ color: 0xbfe0d4, transparent: true, opacity: 0.16, roughness: 0.05, depthWrite: false });
  const t = 0.8, W = w.width, D = w.depth, H = w.wall;
  for (const [sx, sz, x, y] of [[t, D + 2 * t, -t / 2, D / 2], [t, D + 2 * t, W + t / 2, D / 2], [W, t, W / 2, -t / 2], [W, t, W / 2, D + t / 2]])
    add(new THREE.BoxGeometry(sx, H + 5, sz), glass, at(x, y, H / 2 - 2.5), false);
  for (const s of w.stones) {
    const m = add(new THREE.SphereGeometry(1, 40, 24), mat(0x6d736c, 0.9), at(s.xy[0], s.xy[1], 0));
    m.scale.set(s.r[0], s.r[2], s.r[1]);
  }
  const a = at(...w.twig.a), b = at(...w.twig.b);
  const twig = add(new THREE.CapsuleGeometry(w.twig.r, a.distanceTo(b), 6, 14), mat(0x6a4a2c, 0.95), a.clone().lerp(b, 0.5));
  twig.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
  food = add(new THREE.CylinderGeometry(w.food[2], w.food[2], 0.05, 64), mat(0xc4482b, 0.3), at(w.food[0], w.food[1], 0.03), false);
  add(new THREE.CylinderGeometry(w.water[2], w.water[2], 0.05, 64),
    new THREE.MeshPhysicalMaterial({ color: 0x9cc7d6, roughness: 0.04, transparent: true, opacity: 0.7 }), at(w.water[0], w.water[1], 0.03), false);
}

// ---- brain map: every dot is a real cell body position; lit dots fired in the last window
const brain = $("brain"), ink = brain.getContext("2d");
let dots = null, heat = null, base = null;
function buildBrain(b) {
  const span = (v) => Math.max(...v) - Math.min(...v);
  const [u, v] = [b.x, b.y, b.z].sort((p, q) => span(q) - span(p)); // two longest axes
  const dpr = Math.min(2, devicePixelRatio || 1), W = (brain.width = brain.clientWidth * dpr), H = (brain.height = brain.clientHeight * dpr);
  const pad = 10 * dpr, k = Math.min((H - 2 * pad) / span(u), (W - 2 * pad) / span(v));
  const u0 = Math.min(...u) + span(u) / 2, v0 = Math.min(...v) + span(v) / 2;
  dots = u.map((_, i) => [W / 2 + (v[i] - v0) * k, H / 2 + (u[i] - u0) * k]); // brain at the top, nerve cord below
  heat = new Float32Array(dots.length);
  base = document.createElement("canvas");
  base.width = W; base.height = H;
  const c = base.getContext("2d");
  c.fillStyle = "#3b7466";
  for (const [x, y] of dots) c.fillRect(x, y, 1.3 * dpr, 1.3 * dpr);
  $("count").dataset.n = b.neurons;
}
function drawBrain() {
  if (!dots) return;
  ink.clearRect(0, 0, brain.width, brain.height);
  ink.drawImage(base, 0, 0);
  const r = 1.5 * Math.min(2, devicePixelRatio || 1);
  for (let i = 0; i < heat.length; i++) {
    if (heat[i] < 0.05) continue;
    ink.globalAlpha = heat[i];
    ink.fillStyle = "#ffd27a";
    ink.fillRect(dots[i][0] - r / 2, dots[i][1] - r / 2, r * 1.6, r * 1.6);
    heat[i] *= 0.93;
  }
  ink.globalAlpha = 1;
}

// ---- words and numbers
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
function sentence(s) {
  if (s.paused) return "Paused. The fly's time has stopped.";
  const doing = { walk: "Walking", reverse: "Backing up", groom: "Grooming" }[s.mode] || "Standing still";
  const taste = Math.max(...s.senses.taste) > 0, smell = Math.max(...s.senses.smell);
  if (s.touched) return `${doing}. It feels a touch on its legs.`;
  if (s.neural.eating) return "Eating.";
  if (taste) return `${doing} in its food, tasting it with its feet.`;
  if (smell > 0.25) return `${doing}, smelling food${s.daylight < 0.5 ? " in the dark" : " nearby"}.`;
  return s.daylight < 0.5 ? `${doing} in the dark.` : `${doing} in the light.`;
}
const hz = (v) => (v === undefined ? "waiting" : v === null ? "not found" : `${Math.round(v)} Hz`);
function fill(dl, rows) {
  dl.replaceChildren(...rows.flatMap(([name, value, on]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = name; dd.textContent = value; dd.className = on ? "on" : "";
    return [dt, dd];
  }));
}
const span = (s) => (s < 120 ? `${s.toFixed(1)} seconds` : s < 7200 ? `${(s / 60).toFixed(1)} minutes` : `${(s / 3600).toFixed(1)} hours`);
function show(s) {
  const text = sentence(s);
  if ($("now").textContent !== text) $("now").textContent = text;
  const q = s.senses, pair = (a) => [mean(a.slice(0, 3)), mean(a.slice(3))];
  const vals = [...q.light, ...q.smell, ...pair(q.taste), ...pair(q.touch), ...pair(q.stretch)];
  document.querySelectorAll("#senses i").forEach((el, i) => el.style.setProperty("--v", vals[i]));
  const r = s.neural.rates;
  fill($("commands"), [["Walk", hz(r.walk), r.walk > 1], ["Turn left", hz(r["turn left"]), r["turn left"] > 1], ["Turn right", hz(r["turn right"]), r["turn right"] > 1],
    ["Back up", hz(r["back up"]), r["back up"] > 1], ["Escape", hz(r.escape), r.escape > 1], ["Extend its mouth", hz(r["extend mouth"]), r["extend mouth"] > 1]]);
  fill($("state"), [["Age", span(s.age_s)], ["Hunger", `${Math.round(s.hunger * 100)}%`], ["Tiredness", `${Math.round(s.fatigue * 100)}%`],
    ["Speed of its time", `${Math.round(s.speed * 100)}% of ours`]]);
  $("count").textContent = `${s.neural.active.toLocaleString()} of ${Number($("count").dataset.n || 0).toLocaleString()} neurons fired in the last 40 ms`;
  $("stim").setAttribute("aria-pressed", s.stimulated);
  $("pause").setAttribute("aria-pressed", s.paused);
  $("pause").textContent = s.paused ? "Resume" : "Pause";
  $("light").setAttribute("aria-pressed", s.daylight < 0.5);
  $("light").textContent = s.daylight < 0.5 ? "Turn the light on" : "Turn the light off";
  document.body.classList.toggle("night", s.daylight < 0.5);
  daylight = s.daylight;
  food?.position.set(s.food[0], 0.03, -s.food[1]);
}

let last = -1, state = null;
async function poll() {
  try {
    const s = await fetch("/api/home", { cache: "no-store" }).then((r) => r.json());
    if (s.ok && fly) {
      state = s;
      fly.applyBodies(s.bodies, { mode: s.mode });
      const c = s.bodies.find((b) => b.s.endsWith("c_thorax"));
      if (c) thorax.copy(at(...c.p));
      if (firstFrame) {
        controls.target.copy(thorax);
        camera.position.copy(thorax).add(new THREE.Vector3(-7, 6.5, 13));
        firstFrame = false;
      }
      if (s.window !== last) { last = s.window; for (const i of s.neural.fired) heat[i] = 1; }
      show(s);
    } else if (s.error) $("now").textContent = `The fly could not wake: ${s.error}`;
  } catch {
    $("now").textContent = "The fly's program is not running. Start it again to continue.";
  }
  setTimeout(poll, 33);
}

const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
function frame() {
  const step = thorax.clone().sub(controls.target).multiplyScalar(still ? 1 : 0.08);
  controls.target.add(step);
  camera.position.add(step);
  controls.update();
  sun.target.position.copy(thorax);
  sun.position.copy(thorax).add(new THREE.Vector3(14, 34, 12));
  sun.intensity += ((daylight < 0.5 ? 0.12 : 2.4) - sun.intensity) * 0.08;
  scene.environmentIntensity += ((daylight < 0.5 ? 0.1 : 0.75) - scene.environmentIntensity) * 0.08;
  scene.background.lerp(daylight < 0.5 ? NIGHT : DAY, 0.08);
  drawBrain();
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}

$("light").onclick = () => act({ action: "light", level: daylight < 0.5 ? 1 : 0.02 });
$("touch").onclick = () => act({ action: "touch" });
$("stim").onclick = () => act({ action: "stimulate" });
$("pause").onclick = () => act({ action: "pause", paused: !state?.paused });
function setPlacing(on) {
  placing = on;
  host.classList.toggle("placing", on);
  $("food").setAttribute("aria-pressed", on);
  $("food").textContent = on ? "Click the floor to place it" : "Move the food";
}
$("food").onclick = () => setPlacing(!placing);
renderer.domElement.addEventListener("click", (ev) => {
  if (!placing || !floor) return;
  const r = renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, 1 - ((ev.clientY - r.top) / r.height) * 2), camera);
  const hit = ray.intersectObject(floor)[0];
  if (hit) { act({ action: "food", x: hit.point.x, y: -hit.point.z }); setPlacing(false); }
});

(async () => {
  let layout;
  for (;;) {
    try {
      const r = await fetch("/api/home/layout");
      const e = await r.json();
      if (e.ok) { layout = e; break; }
      if (e.error) $("now").textContent = `The fly could not wake: ${e.error}`;
    } catch { /* server still starting */ }
    await new Promise((r) => setTimeout(r, 500));
  }
  buildHome(layout.world);
  buildBrain(layout.brain);
  fly = await createFly({ faithful: true });
  const holder = new THREE.Group();
  holder.scale.set(1000, 1000, -1000); // metres to mm, and undo the y/z mirror used by fly.js
  holder.add(fly.root);
  scene.add(holder);
  controls.target.set(45, 0, -32);
  camera.position.set(38, 6.5, -19);
  frame();
  poll();
})();
