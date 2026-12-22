// Live diagrams for the fly's home. Everything drawn here is a value the simulation published.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, "Helvetica Neue", sans-serif';
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const dpr = () => Math.min(2, devicePixelRatio || 1);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));

function surface(canvas) {
  const c = canvas.getContext("2d"), s = { c, w: 0, h: 0 };
  new ResizeObserver(() => {
    const box = canvas.parentElement, css = getComputedStyle(box);
    s.w = box.clientWidth - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight);
    s.h = box.clientHeight - parseFloat(css.paddingTop) - parseFloat(css.paddingBottom);
    canvas.width = s.w * dpr(); canvas.height = s.h * dpr();
  }).observe(canvas.parentElement);
  return s;
}

/** The nervous system: cell bodies at their measured positions, brain on top, nerve cord below. */
export function createBrain(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enableZoom: false, enablePan: false, enableDamping: true, autoRotate: !still, autoRotateSpeed: 0.7 });
  let heat = null, attribute = null, due = [], height = 1, width = 1;
  const fit = () => {
    const w = canvas.parentElement.clientWidth, h = canvas.parentElement.clientHeight;
    renderer.setPixelRatio(dpr());
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    const half = Math.tan((15 * Math.PI) / 180);
    camera.position.setLength(Math.max(height / 2 / half, width / 2 / half / camera.aspect) * 1.12 || 5);
    if (w > 420) camera.setViewOffset(w, h, w * 0.15, 0, w, h); // leaves the corner to the count
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
  };
  camera.position.set(0, 0, 5);
  new ResizeObserver(fit).observe(canvas.parentElement);
  return {
    build(b) {
      const range = (v) => { let a = Infinity, z = -Infinity; for (const x of v) { a = Math.min(a, x); z = Math.max(z, x); } return [a, z]; };
      const axes = [b.x, b.y, b.z].map((v) => ({ v, r: range(v) })).sort((p, q) => q.r[1] - q.r[0] - (p.r[1] - p.r[0]));
      const n = b.x.length, k = 2 / (axes[0].r[1] - axes[0].r[0]), mid = (a) => (a.r[0] + a.r[1]) / 2;
      const position = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        position[3 * i] = (axes[1].v[i] - mid(axes[1])) * k;
        position[3 * i + 1] = -(axes[0].v[i] - mid(axes[0])) * k;
        position[3 * i + 2] = (axes[2].v[i] - mid(axes[2])) * k;
      }
      height = 2; width = (axes[1].r[1] - axes[1].r[0]) * k;
      heat = new Float32Array(n);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(position, 3));
      g.setAttribute("heat", (attribute = new THREE.BufferAttribute(heat, 1)));
      scene.add(new THREE.Points(g, new THREE.ShaderMaterial({
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { px: { value: dpr() } },
        vertexShader: "attribute float heat; uniform float px; varying float h; void main(){ h=heat; vec4 p=modelViewMatrix*vec4(position,1.); gl_Position=projectionMatrix*p; gl_PointSize=px*(1.5+3.6*heat)*4.2/-p.z; }",
        fragmentShader: "varying float h; void main(){ float d=length(gl_PointCoord-.5)*2.; if(d>1.) discard; gl_FragColor=vec4(vec3(1.),(1.-d*d)*mix(.3,1.,h)); }",
      })));
      fit();
      // Order from brain to nerve cord, for the spike record.
      return Array.from({ length: n }, (_, i) => i).sort((p, q) => axes[0].v[p] - axes[0].v[q]);
    },
    /** A window says which cells fired, not when, so their flashes are spread evenly over it. */
    fire(ids, spreadMs) {
      const now = performance.now();
      due = due.concat(ids.map((i) => [now + Math.random() * spreadMs, i]));
    },
    draw(dt) {
      if (!heat) return;
      const now = performance.now(), fade = Math.exp(-5 * dt);
      for (let i = 0; i < heat.length; i++) heat[i] *= fade;
      due = due.filter(([t, i]) => (t > now ? true : ((heat[i] = 1), false)));
      attribute.needsUpdate = true;
      controls.update(dt);
      renderer.render(scene, camera);
    },
  };
}

/** Senses flow into the brain, commands flow out. Brightness and traffic follow the published values. */
export function createFlow(canvas) {
  const s = surface(canvas);
  let ins = [], outs = [];
  const shown = new Map(); // eased values, so a change of one window is not a jump
  const curve = (c, x0, y0, x1, y1) => { const m = (x0 + x1) / 2; c.beginPath(); c.moveTo(x0, y0); c.bezierCurveTo(m, y0, m, y1, x1, y1); };
  const point = (t, x0, y0, x1, y1) => { const u = 1 - t, m = (x0 + x1) / 2;
    return [u * u * u * x0 + 3 * u * u * t * m + 3 * u * t * t * m + t * t * t * x1, u * u * u * y0 + 3 * u * u * t * y0 + 3 * u * t * t * y1 + t * t * t * y1]; };
  function side(rows, xa, xb, centre, inward, time, ease) {
    const { c, h } = s, step = h / rows.length;
    rows.forEach(([name, value, text], i) => {
      const v = shown.get(name) ?? 0, now = v + (clamp(value) - v) * ease;
      shown.set(name, now);
      const y = step * (i + 0.5), end = centre + (i - (rows.length - 1) / 2) * 5;
      const from = inward ? [xa, y, xb, end] : [xb, end, xa, y];
      c.lineWidth = 1 + 1.5 * now;
      c.strokeStyle = `rgba(255,255,255,${0.16 + 0.5 * now})`;
      curve(c, ...from); c.stroke();
      const count = now < 0.02 ? 0 : Math.ceil(now * 9);
      c.fillStyle = "#fff";
      for (let k = 0; k < count; k++) {
        const t = still ? (k + 0.5) / count : (time * 0.00022 + k / count + i * 0.137) % 1;
        const [px, py] = point(t, ...from);
        c.globalAlpha = Math.sin(Math.PI * t);
        c.beginPath(); c.arc(px, py, 1.4 + 1.3 * now, 0, 7); c.fill();
      }
      c.globalAlpha = 1;
      c.fillStyle = now > 0.02 ? "#fff" : "#a3a3a3";
      c.font = `500 15px ${FONT}`;
      c.textAlign = inward ? "left" : "right";
      c.fillText(name, inward ? 0 : s.w, y - (text ? 8 : 0));
      if (text) { c.fillStyle = "#a3a3a3"; c.font = `400 13px ${FONT}`; c.fillText(text, inward ? 0 : s.w, y + 10); }
    });
  }
  return {
    set(a, b) { ins = a; outs = b; },
    quiet() { ins = ins.map(([n]) => [n, 0]); outs = outs.map(([n]) => [n, 0, "No data"]); },
    draw(time, ease) {
      const { c, w, h } = s;
      if (!w || !ins.length) return;
      c.setTransform(dpr(), 0, 0, dpr(), 0, 0);
      c.clearRect(0, 0, w, h);
      c.textBaseline = "middle";
      const label = Math.min(118, w * 0.31), mid = w / 2, y = h / 2;
      side(ins, label, mid - 26, y, true, time, ease);
      side(outs, w - label, mid + 26, y, false, time, ease);
      const g = c.createLinearGradient(0, y - 30, 0, y + 30);
      g.addColorStop(0, "#fff0"); g.addColorStop(0.5, "#fff"); g.addColorStop(1, "#fff0");
      c.fillStyle = g;
      c.fillRect(mid - 26, y - 30, 1.5, 60); c.fillRect(mid + 24.5, y - 30, 1.5, 60);
      c.fillStyle = "#fff"; c.textAlign = "center"; c.font = `600 13px ${FONT}`;
      c.fillText("Brain", mid, y);
    },
  };
}

/** Spikes of the displayed cells over the last windows, with chosen signals on the same time axis. */
export function createRecord(canvas, seconds = 8, windowMs = 40) {
  const s = surface(canvas), cols = Math.round((seconds * 1000) / windowMs), ROWS = 96;
  const image = document.createElement("canvas"); image.width = cols; image.height = ROWS;
  const ic = image.getContext("2d", { willReadFrequently: true });
  let rowOf = null, perRow = 1, lines = [], since = 0, wall = 360;
  return {
    order(sorted) {
      rowOf = new Uint8Array(sorted.length);
      perRow = sorted.length / ROWS;
      sorted.forEach((cell, rank) => (rowOf[cell] = Math.min(ROWS - 1, Math.floor(rank / perRow))));
    },
    push(fired, signals, wallMs) {
      if (!rowOf) return;
      const n = new Float32Array(ROWS), col = ic.createImageData(1, ROWS);
      for (const i of fired) n[rowOf[i]]++;
      for (let r = 0; r < ROWS; r++) { const v = 255 * Math.sqrt(clamp((n[r] / perRow) * 1.6)); col.data.set([v, v, v, 255], 4 * r); }
      ic.drawImage(image, -1, 0);
      ic.putImageData(col, cols - 1, 0);
      signals.forEach(([name, value, unit, full], i) => {
        const line = (lines[i] ??= { name, unit, full, values: [] });
        line.values.push(value ?? 0);
        if (line.values.length > cols) line.values.shift();
      });
      since = performance.now(); wall = wallMs;
    },
    draw() {
      const { c, w, h } = s;
      if (!w) return;
      c.setTransform(dpr(), 0, 0, dpr(), 0, 0);
      c.clearRect(0, 0, w, h);
      const label = Math.min(104, w * 0.31), value = 58, x0 = label, x1 = w - value, dx = (x1 - x0) / cols;
      const slide = still ? 0 : clamp((performance.now() - since) / wall) * dx; // moves on smoothly until the next window
      const top = h * 0.46, gap = 14, rowH = lines.length ? (h - top - gap) / lines.length : 0;
      c.save();
      c.beginPath(); c.rect(x0, 0, x1 - x0, h); c.clip();
      c.imageSmoothingEnabled = false;
      c.drawImage(image, x0 - slide, 0, x1 - x0, top);
      lines.forEach((l, i) => {
        const base = top + gap + rowH * (i + 1) - 5, tall = rowH - 12, full = Math.max(l.full, ...l.values);
        const X = (k) => x1 - slide - (l.values.length - 1 - k) * dx, Y = (v) => base - (v / full) * tall;
        c.strokeStyle = "#2b2b2b"; c.lineWidth = 1;
        c.beginPath(); c.moveTo(x0, base + 0.5); c.lineTo(x1, base + 0.5); c.stroke();
        if (!l.values.length) return;
        c.beginPath();
        l.values.forEach((v, k) => (k ? c.lineTo(X(k), Y(v)) : c.moveTo(X(k), Y(v))));
        c.strokeStyle = "#fff"; c.lineWidth = 1.75; c.lineJoin = "round"; c.stroke();
        c.lineTo(X(l.values.length - 1), base); c.lineTo(X(0), base); c.closePath();
        c.fillStyle = "rgba(255,255,255,.14)"; c.fill();
      });
      c.restore();
      c.textBaseline = "middle"; c.textAlign = "left"; c.font = `500 15px ${FONT}`; c.fillStyle = "#a3a3a3";
      c.fillText("Brain", 0, 9); c.fillText("Nerve cord", 0, top - 9);
      lines.forEach((l, i) => {
        const y = top + gap + rowH * (i + 0.5) + 2, v = l.values.at(-1) ?? 0;
        c.font = `500 15px ${FONT}`; c.textAlign = "left"; c.fillStyle = v > 0 ? "#fff" : "#a3a3a3";
        c.fillText(l.name, 0, y);
        c.textAlign = "right";
        c.fillText(l.unit ? `${Math.round(v)} ${l.unit}` : v > 0 ? "Yes" : "No", w, y);
      });
    },
  };
}
