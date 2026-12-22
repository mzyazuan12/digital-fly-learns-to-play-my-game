import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { createFly } from "./fly.js?v=home1";
import { createBrain, createFlow, createRecord } from "./home_diagrams.js";

const $ = (id) => document.getElementById(id);
const host = $("scene");
const act = (body) =>
  fetch("/api/home/act", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Scene units are millimetres. Physics is x, y, z-up; three.js is y-up, so (x, y, z) -> (x, z, -y).
const at = (x, y, z = 0) => new THREE.Vector3(x, z, -y);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping;
host.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
scene.fog = new THREE.Fog(0x000000, 40, 120);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(30, 1, 0.2, 600);
const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, { enableDamping: true, enablePan: false, minDistance: 4, maxDistance: 160, maxPolarAngle: 1.5 });
const sun = new THREE.DirectionalLight(0xffffff, 1.7);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { near: 1, far: 120, left: -14, right: 14, top: 14, bottom: -14 });
sun.shadow.bias = -0.0008;
const rim = new THREE.DirectionalLight(0xffffff, 0.9); // keeps the fly readable in the dark
scene.add(sun, sun.target, rim, rim.target);

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.setViewOffset(w, h, w > 700 ? w * -0.12 : 0, h * (w > 700 ? 0.08 : 0.14), w, h); // clear of the words and buttons
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);

let food = null, drop = null, floor = null, fly = null, daylight = 1, placing = false, firstFrame = true;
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
  floor = add(new THREE.BoxGeometry(w.width, 5, w.depth), mat(0x0c0c0c, 0.95), at(w.width / 2, w.depth / 2, -2.5), false);
  // One line every 5 mm.
  const lines = [];
  for (let x = 0; x <= w.width; x += 5) lines.push(at(x, 0, 0.012), at(x, w.depth, 0.012));
  for (let y = 0; y <= w.depth; y += 5) lines.push(at(0, y, 0.012), at(w.width, y, 0.012));
  scene.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(lines), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.16 })));
  const W = w.width, D = w.depth, H = w.wall;
  const glass = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(W, H, D)), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
  glass.position.copy(at(W / 2, D / 2, H / 2));
  scene.add(glass);
  for (const s of w.stones) {
    const m = add(new THREE.SphereGeometry(1, 48, 28), mat(0x262626, 0.85), at(s.xy[0], s.xy[1], 0));
    m.scale.set(s.r[0], s.r[2], s.r[1]);
  }
  const a = at(...w.twig.a), b = at(...w.twig.b);
  const twig = add(new THREE.CapsuleGeometry(w.twig.r, a.distanceTo(b), 6, 18), mat(0x2a2a2a, 0.8), a.clone().lerp(b, 0.5));
  twig.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
  food = add(new THREE.CylinderGeometry(w.food[2], w.food[2], 0.05, 96), mat(0x2c2c2c, 0.5), at(w.food[0], w.food[1], 0.03), false);
  const edge = new THREE.Mesh(new THREE.TorusGeometry(w.food[2], 0.05, 8, 128), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  edge.rotation.x = Math.PI / 2;
  food.add(edge);
  add(new THREE.CylinderGeometry(w.water[2], w.water[2], 0.05, 96), mat(0x050505, 0.02, { metalness: 0.6 }), at(w.water[0], w.water[1], 0.03), false);
  drop = add(new THREE.SphereGeometry(w.drop_radius, 40, 28), new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.02, clearcoat: 1, transparent: true, opacity: 0.55 }), at(0, 0, -5));
  drop.visible = false;
}

/** The same body in black and white, by the part names of the model: pale body, black eyes, clear wings. */
function monochrome(root) {
  const grey = (l, roughness, extra = {}) => new THREE.MeshPhysicalMaterial({ color: new THREE.Color(l, l, l), roughness, ...extra });
  const eye = grey(0.004, 0.06, { clearcoat: 1, side: THREE.DoubleSide }), hair = grey(0.01, 0.6), limb = grey(0.1, 0.45), pale = grey(0.6, 0.4);
  const shell = grey(0.42, 0.36, { clearcoat: 0.5, clearcoatRoughness: 0.3 });
  const wing = grey(0.9, 0.12, { transparent: true, opacity: 0.2, depthWrite: false, side: THREE.DoubleSide });
  root.traverse((o) => {
    if (!o.isMesh) return;
    const n = o.name.toLowerCase();
    o.material = n.includes("membrane") ? wing : n.includes("_red") ? eye : /bristle|_black|ocelli/.test(n) ? hair
      : /brown|tarsus5/.test(n) ? limb : n.includes("_lower") ? pale : shell;
    o.receiveShadow = !n.includes("membrane");
  });
}

// ---- words and numbers
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
function sentence(s) {
  if (s.paused) return "Paused";
  if (s.on_its_back) return "On its back";
  const doing = { walk: "Walking", reverse: "Backing up" }[s.mode] || "Standing";
  if (s.touched) return "Feeling a touch";
  if (s.senses.mouth[0] > 0) return (s.neural.rates["extend mouth"] ?? 0) > 1 ? "Tasting sugar, mouth neurons firing" : "Tasting sugar";
  if (Math.max(...s.senses.taste) > 0) return `${doing} in its food`;
  return s.daylight < 0.5 ? `${doing} in the dark` : doing;
}
const hz = (v) => (v == null ? "No data" : `${Math.round(v)} Hz`);
const span = (s) => (s < 120 ? `${s.toFixed(1)} s` : s < 7200 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`);
function fill(dl, rows) {
  while (dl.children.length < rows.length) {
    const row = document.createElement("div");
    row.append(document.createElement("dt"), document.createElement("dd"));
    dl.append(row);
  }
  rows.forEach(([name, value], i) => {
    const [dt, dd] = dl.children[i].children;
    if (dt.textContent !== name) dt.textContent = name;
    if (dd.textContent !== value) dd.textContent = value;
  });
}
const toggle = (id, on, text) => {
  $(id).setAttribute("aria-pressed", on);
  if (text && $(id).textContent !== text) $(id).textContent = text;
};
function show(s) {
  const text = sentence(s);
  if ($("now").textContent !== text) $("now").textContent = text;
  fill($("life"), [["Age", span(s.age_s)], ["Hunger", `${Math.round(s.hunger * 100)}%`], ["Tiredness", `${Math.round(s.fatigue * 100)}%`], ["Of real time", `${Math.round(s.speed * 100)}%`]]);
  const q = s.senses, r = s.neural.rates;
  const senses = [["Light", mean(q.light)], ["Smell", mean(q.smell)], ["Mouth", q.mouth[0]], ["Feet", mean(q.taste)], ["Touch", mean(q.touch)], ["Joints", mean(q.stretch)]];
  const commands = [["Walk", r.walk], ["Turn left", r["turn left"]], ["Turn right", r["turn right"]], ["Back up", r["back up"]], ["Escape", r.escape], ["Extend mouth", r["extend mouth"]]];
  flow.set(senses, commands.map(([n, v]) => [n, (v ?? 0) / 100, hz(v)]));
  fill($("signals"), [...senses.map(([n, v]) => [`Sense: ${n}`, `${Math.round(v * 100)}%`]), ...commands.map(([n, v]) => [`Command: ${n}`, hz(v)])]);
  active.target = s.neural.active;
  toggle("sugar", Boolean(s.drop), s.drop ? "Remove sugar" : "Offer sugar");
  $("turn").hidden = !s.on_its_back;
  $("sugar").hidden = s.on_its_back; // one main action at a time
  toggle("stim", s.stimulated);
  toggle("pause", s.paused, s.paused ? "Resume" : "Pause");
  toggle("light", s.daylight < 0.5, s.daylight < 0.5 ? "Light on" : "Light off");
  daylight = s.daylight;
  food?.position.set(s.food[0], 0.03, -s.food[1]);
  if (drop) { drop.visible = Boolean(s.drop); if (s.drop) drop.position.copy(at(...s.drop)); }
}

const brain = createBrain($("brain")), flow = createFlow($("flow")), record = createRecord($("record"));
const active = { target: 0, shown: 0 };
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
        camera.position.copy(thorax).add(new THREE.Vector3(6.4, 3.4, 6.4));
        firstFrame = false;
      }
      if (s.window !== last) {
        last = s.window;
        const wall = 40 / Math.max(s.speed, 0.01), r = s.neural.rates;
        brain.fire(s.neural.fired, wall);
        record.push(s.neural.fired, [["Sugar", s.senses.mouth[0], "", 1], ["Extend mouth", r["extend mouth"], "Hz", 60], ["Walk", r.walk, "Hz", 60]], wall);
      }
      show(s);
    } else if (s.error) $("now").textContent = `It could not wake: ${s.error}`;
  } catch {
    $("now").textContent = "The fly's program is not running";
    flow.quiet(); // no fly, no signals
    active.target = 0;
  }
  setTimeout(poll, 33);
}

let before = performance.now();
function frame() {
  // Motion follows the clock, not the frame rate, so a slow or hidden page catches up.
  const time = performance.now(), dt = Math.min(1, (time - before) / 1000), ease = still ? 1 : 1 - Math.exp(-5 * dt);
  before = time;
  const step = thorax.clone().sub(controls.target).multiplyScalar(ease);
  controls.target.add(step);
  camera.position.add(step);
  controls.update();
  const dark = daylight < 0.5;
  sun.target.position.copy(thorax);
  sun.position.copy(thorax).add(new THREE.Vector3(14, 34, 12));
  sun.intensity += ((dark ? 0 : 1.7) - sun.intensity) * ease;
  rim.target.position.copy(thorax);
  rim.position.copy(thorax).add(new THREE.Vector3(-16, 9, -14));
  scene.environmentIntensity += ((dark ? 0.02 : 0.28) - scene.environmentIntensity) * ease;
  renderer.render(scene, camera);
  active.shown += (active.target - active.shown) * ease;
  const count = Math.round(active.shown).toLocaleString("en-US");
  if ($("count").textContent !== count) $("count").textContent = count;
  brain.draw(dt);
  flow.draw(time, ease);
  record.draw();
  requestAnimationFrame(frame);
}

$("turn").onclick = () => act({ action: "turn over" });
$("sugar").onclick = () => act({ action: "sugar" });
$("light").onclick = () => act({ action: "light", level: daylight < 0.5 ? 1 : 0.02 });
$("touch").onclick = () => act({ action: "touch" });
$("stim").onclick = () => act({ action: "stimulate" });
$("pause").onclick = () => act({ action: "pause", paused: !state?.paused });
$("about").onclick = () => $("real").showModal();
function setPlacing(on) {
  placing = on;
  host.classList.toggle("placing", on);
  toggle("food", on, on ? "Click the floor" : "Move food");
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
      if (e.error) $("now").textContent = `It could not wake: ${e.error}`;
    } catch { /* server still starting */ }
    await new Promise((r) => setTimeout(r, 500));
  }
  buildHome(layout.world);
  record.order(brain.build(layout.brain));
  $("total").textContent = `of ${layout.brain.neurons.toLocaleString("en-US")} neurons firing`;
  fly = await createFly({ faithful: true });
  monochrome(fly.root);
  const holder = new THREE.Group();
  holder.scale.set(1000, 1000, -1000); // metres to mm, and undo the y/z mirror used by fly.js
  holder.add(fly.root);
  scene.add(holder);
  controls.target.set(45, 0, -32);
  camera.position.set(52, 4, -24);
  frame();
  poll();
})();
