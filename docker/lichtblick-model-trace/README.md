# VS model trace (Lichtblick panels)

Three panels for the visual servoing pipeline:

- **Model trace** (titled "Foundation model: camera, chat, prompt"): on top the live camera image
  with the pipeline's mask and box (`/vs/debug_image/compressed`), replaced in place. Below it the
  chat, text only: the prompts, and per model call the reasoning (VLMs) or the scored candidates
  (detectors), the raw answer and what the pipeline does with it. Calls in a row with the same
  answer raise a counter on one bubble, so a detector called every second does not flood the chat.
  At the bottom the live-demo controls: model list (`/vs/model_menu` from `viz_relay.py`: name,
  parameters, time per call on our RTX 3080 Ti; VLMs only while their server runs) and one of
  two modes: *lab object* (object and kind of prompt: plain, description, trap) or *free text*
  (no object, the model searches all objects for the typed text); *Run*, *Above objects*
  (camera over all six objects) and sliders for occlusion and light. They send requests to the
  demo server
  (`vs_evaluation/demo_server.py`, `/vs/demo_request`) and show its state (`/vs/demo_status`);
  *Run* finds the target, captures the reference, moves to a start pose and servos back. The
  notebook's live demo drives the same server. Reads `/vs/detector_trace` (std_msgs/String,
  JSON, one per model call) from `vs_perception/perception_node.py`.
- **Tracking status**: one line above the camera image (`/vs/track_status`).
- **Robot remote** (not in the default layout, add it through the panel menu): hold a triangle
  and the tool moves forward/back/left/right (base x/y) or up/down
  (z) at the chosen speed, orientation kept; the house in the middle drives to the start pose.
  Keyboard with the panel focused: arrows or WASD, PageUp/PageDown or E/Q. Publishes
  `/vs/jog` (geometry_msgs/TwistStamped, 10 Hz while held) and calls `/ibvs_node/home`;
  `ibvs_node` turns the velocity into joint velocities with the same differential inverse
  kinematics it servos with (Jacobian, joint limits, safety guard), ignores it while servoing and
  stops the arm 0.3 s after the last message.

Install once per browser: drag `vs.model-trace-1.4.0.foxe` into the Lichtblick window (the
lichtblick container installs it by itself). The default layout (`docker/lichtblick-layout.json`)
already places the panels. Lichtblick names a panel after the extension's `displayName`
(`VS model trace.Model trace`), so a renamed `displayName` needs the layout changed too.

Rebuild after changes:

```bash
npm install
npm run package      # writes vs.model-trace-<version>.foxe
```
