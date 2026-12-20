import { PanelExtensionContext } from "@foxglove/extension";

// Published by vs_perception/perception_node.py (publish_status) with every processed frame
type Status = {
  prompt: string;
  model: string;
  tracker: string;
  valid: boolean;
  source: string;
  score: number;
  latency_s: number;
  age_s: number;
  state: string; // lost | tracked | far | near | on target
  color: string; // the colour of the target mask in the camera image
  servo_error: number | null;
};

const TOPIC = "/vs/track_status";

const CSS = `
.ts { font: 13px/1.35 system-ui, sans-serif; padding: 8px 10px; box-sizing: border-box;
      height: 100%; overflow: auto; display: flex; flex-direction: column; gap: 8px; }
.ts-head { display: flex; align-items: center; gap: 10px; }
.ts-chip { width: 14px; height: 14px; border-radius: 4px; flex: none; }
.ts-state { font-weight: 700; font-size: 18px; }
.ts-cards { display: flex; flex-wrap: wrap; gap: 6px; }
.ts-card { background: rgba(128,128,128,.12); border-radius: 6px; padding: 4px 10px; min-width: 70px; }
.ts-label { font-size: 11px; opacity: .6; }
.ts-value { font-size: 15px; font-weight: 600; white-space: nowrap; }
.ts-empty { opacity: .7; font-style: italic; }
`;

const STATE_TEXT: Record<string, string> = {
  lost: "no target in view",
  tracked: "target tracked",
  far: "servoing: still far from the reference",
  near: "servoing: almost there",
  "on target": "on target: converged",
};

function esc(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

function card(label: string, value: string): string {
  return `<div class="ts-card"><div class="ts-label">${label}</div><div class="ts-value">${value}</div></div>`;
}

// One headline (the state, in the colour of the target mask), then the numbers as small cards
function render(s: Status): string {
  const cards = [
    card("prompt", `"${esc(s.prompt)}"`),
    card("model + tracker", `${esc(s.model)} + ${esc(s.tracker)}`),
  ];
  if (s.servo_error !== null) {
    cards.push(card("image feature error", s.servo_error.toFixed(3)));
  }
  if (s.valid) {
    cards.push(card(`${esc(s.source)} score`, s.score.toFixed(2)));
    cards.push(card("last model call", `${s.age_s.toFixed(0)} s ago · took ${s.latency_s.toFixed(2)} s`));
  }
  return `<div class="ts-head"><span class="ts-chip" style="background:${esc(s.color)}"></span>
      <span class="ts-state">${esc(STATE_TEXT[s.state] ?? s.state)}</span></div>
    <div class="ts-cards">${cards.join("")}</div>`;
}

// Text for the camera view: what is tracked and how close the servoing is, as HTML instead of
// text drawn into the image (pixelated, hard to read on a grey background)
export function initTrackStatusPanel(context: PanelExtensionContext): () => void {
  const style = document.createElement("style");
  style.textContent = CSS;
  const root = document.createElement("div");
  root.className = "ts";
  root.innerHTML = `<div class="ts-empty">waiting for ${TOPIC}</div>`;
  context.panelElement.appendChild(style);
  context.panelElement.appendChild(root);

  let last = "";
  context.onRender = (renderState, done) => {
    const frame = renderState.currentFrame ?? [];
    const event = frame[frame.length - 1];
    if (event?.topic === TOPIC) {
      try {
        const html = render(JSON.parse((event.message as { data: string }).data) as Status);
        if (html !== last) {
          root.innerHTML = html;
          last = html;
        }
      } catch {
        // not a status message
      }
    }
    done();
  };
  context.watch("currentFrame");
  context.subscribe([{ topic: TOPIC }]);
  return () => {};
}
