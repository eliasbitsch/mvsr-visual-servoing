import { PanelExtensionContext } from "@foxglove/extension";

// Remote control for the arm: hold a triangle and tool0 moves in that direction (base_link axes,
// orientation kept). ibvs_node turns the velocity into joint velocities with the same
// differential inverse kinematics it servos with (Jacobian, joint limits, safety guard) and stops
// the arm as soon as the messages stop. The house in the middle drives to the start pose.
const JOG_TOPIC = "/vs/jog";
const HOME_SERVICE = "/ibvs_node/home";
const STATUS_TOPIC = "/ibvs_node/status";
const SEND_HZ = 10;

type Dir = { x: number; y: number; z: number };
const DIRS: Record<string, Dir> = {
  forward: { x: 1, y: 0, z: 0 },
  back: { x: -1, y: 0, z: 0 },
  left: { x: 0, y: 1, z: 0 },
  right: { x: 0, y: -1, z: 0 },
  up: { x: 0, y: 0, z: 1 },
  down: { x: 0, y: 0, z: -1 },
};
const KEYS: Record<string, string> = {
  ArrowUp: "forward", ArrowDown: "back", ArrowLeft: "left", ArrowRight: "right",
  w: "forward", s: "back", a: "left", d: "right", PageUp: "up", e: "up", PageDown: "down", q: "down",
};

const CSS = `
.rc { font: 13px/1.4 system-ui, sans-serif; height: 100%; display: flex; flex-direction: column;
      align-items: center; justify-content: center; gap: 14px; padding: 10px; box-sizing: border-box;
      outline: none; user-select: none; }
.rc-pads { display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 12px 28px; }
.rc-ring { position: relative; width: 196px; height: 196px; border-radius: 50%;
           background: radial-gradient(circle, rgba(128,128,128,.10) 0 58%, rgba(128,128,128,.18) 58% 100%);
           border: 1px solid rgba(128,128,128,.35); }
.rc-btn { position: absolute; border: 0; padding: 0; background: none; cursor: pointer; }
.rc-btn svg { display: block; }
.rc-btn path { fill: rgba(128,128,128,.55); transition: fill .08s; }
.rc-btn:hover path { fill: rgba(128,128,128,.8); }
.rc-btn.on path { fill: #c2410c; }
.rc-n { left: 74px; top: 10px; } .rc-s { left: 74px; bottom: 10px; }
.rc-w { top: 74px; left: 10px; } .rc-e { top: 74px; right: 10px; }
.rc-home { position: absolute; left: 68px; top: 68px; width: 60px; height: 60px; border-radius: 50%;
           border: 1px solid rgba(128,128,128,.45); background: rgba(128,128,128,.14); cursor: pointer;
           display: flex; align-items: center; justify-content: center; }
.rc-home:hover { background: rgba(128,128,128,.28); }
.rc-home path { fill: none; stroke: currentColor; stroke-width: 2; stroke-linejoin: round; }
.rc-col { display: flex; flex-direction: column; align-items: center; gap: 6px; }
.rc-z { position: static; width: 64px; height: 56px; border-radius: 12px;
        border: 1px solid rgba(128,128,128,.35); background: rgba(128,128,128,.10);
        display: flex; align-items: center; justify-content: center; }
.rc-label { opacity: .65; font-size: 12px; }
.rc-row { display: flex; align-items: center; gap: 8px; }
.rc-status { opacity: .75; min-height: 18px; text-align: center; }
`;

const tri = (rot: number) =>
  `<svg width="48" height="48" viewBox="0 0 48 48"><path transform="rotate(${rot} 24 24)"
    d="M24 6 L42 38 Q24 32 6 38 Z"/></svg>`;
const HOUSE = `<svg width="28" height="28" viewBox="0 0 28 28"><path d="M4 13 L14 4 L24 13 M7 11 V24 H21 V11"/>
  <path d="M12 24 V17 H16 V24"/></svg>`;

export function initRemotePanel(context: PanelExtensionContext): () => void {
  const style = document.createElement("style");
  style.textContent = CSS;
  const root = document.createElement("div");
  root.className = "rc";
  root.tabIndex = 0; // keyboard: arrows / WASD move, PageUp/PageDown or E/Q up and down
  root.innerHTML = `
    <div class="rc-pads">
      <div class="rc-ring">
        <button class="rc-btn rc-n" data-dir="forward" title="forward (+x)">${tri(0)}</button>
        <button class="rc-btn rc-e" data-dir="right" title="right (-y)">${tri(90)}</button>
        <button class="rc-btn rc-s" data-dir="back" title="back (-x)">${tri(180)}</button>
        <button class="rc-btn rc-w" data-dir="left" title="left (+y)">${tri(270)}</button>
        <button class="rc-home" title="home: drive to the start pose">${HOUSE}</button>
      </div>
      <div class="rc-col">
        <button class="rc-btn rc-z" data-dir="up" title="up (+z)">${tri(0)}</button>
        <span class="rc-label">height</span>
        <button class="rc-btn rc-z" data-dir="down" title="down (-z)">${tri(180)}</button>
      </div>
    </div>
    <div class="rc-row"><span class="rc-label">speed</span>
      <input type="range" min="1" max="10" value="5"><span class="rc-speed">5 cm/s</span></div>
    <div class="rc-status">hold a triangle to move the tool, the house drives home</div>`;
  context.panelElement.appendChild(style);
  context.panelElement.appendChild(root);

  const status = root.querySelector<HTMLDivElement>(".rc-status")!;
  const slider = root.querySelector<HTMLInputElement>("input")!;
  const speedText = root.querySelector<HTMLSpanElement>(".rc-speed")!;
  slider.oninput = () => (speedText.textContent = `${slider.value} cm/s`);

  if (context.advertise && context.publish) {
    context.advertise(JOG_TOPIC, "geometry_msgs/msg/TwistStamped");
  } else {
    status.textContent = "this connection cannot publish (live ROS connection needed)";
  }

  let held: string | undefined;
  let timer: ReturnType<typeof setInterval> | undefined;

  const send = (d: Dir) => {
    const v = Number(slider.value) / 100;
    const now = Date.now();
    context.publish?.(JOG_TOPIC, {
      header: { stamp: { sec: Math.floor(now / 1000), nanosec: (now % 1000) * 1e6 }, frame_id: "base_link" },
      twist: { linear: { x: d.x * v, y: d.y * v, z: d.z * v }, angular: { x: 0, y: 0, z: 0 } },
    });
  };

  const press = (dir: string) => {
    if (held === dir) {
      return;
    }
    release();
    held = dir;
    root.querySelectorAll(`[data-dir="${dir}"]`).forEach((b) => b.classList.add("on"));
    send(DIRS[dir]!);
    timer = setInterval(() => send(DIRS[dir]!), 1000 / SEND_HZ);
    status.textContent = `moving ${dir}`;
  };

  function release() {
    if (held === undefined) {
      return;
    }
    clearInterval(timer);
    root.querySelectorAll(".on").forEach((b) => b.classList.remove("on"));
    send({ x: 0, y: 0, z: 0 }); // stop now; ibvs_node also stops on its own after 0.3 s
    held = undefined;
    status.textContent = "stopped";
  }

  root.querySelectorAll<HTMLButtonElement>("[data-dir]").forEach((b) => {
    b.onpointerdown = (ev) => {
      b.setPointerCapture(ev.pointerId);
      press(b.dataset.dir!);
    };
    b.onpointerup = release;
    b.onpointercancel = release;
    b.onlostpointercapture = release;
  });
  root.onkeydown = (ev) => {
    const dir = KEYS[ev.key];
    if (dir) {
      ev.preventDefault();
      press(dir);
    }
  };
  root.onkeyup = (ev) => {
    if (KEYS[ev.key] === held) {
      release();
    }
  };
  root.onblur = release;

  root.querySelector<HTMLButtonElement>(".rc-home")!.onclick = async () => {
    release();
    if (!context.callService) {
      status.textContent = "this connection cannot call services";
      return;
    }
    try {
      const res = (await context.callService(HOME_SERVICE, {})) as { message?: string };
      status.textContent = res.message ?? "driving home";
    } catch (err) {
      status.textContent = `home failed: ${String(err)}`;
    }
  };

  // Why the arm holds (safety guard, joint limit, servoing active): ibvs_node says so
  context.onRender = (renderState, done) => {
    for (const event of renderState.currentFrame ?? []) {
      if (event.topic === STATUS_TOPIC && held !== undefined) {
        status.textContent = `holding: ${(event.message as { data: string }).data}`;
      }
    }
    done();
  };
  context.watch("currentFrame");
  context.subscribe([{ topic: STATUS_TOPIC }]);

  return () => {
    release();
    context.unadvertise?.(JOG_TOPIC);
  };
}
