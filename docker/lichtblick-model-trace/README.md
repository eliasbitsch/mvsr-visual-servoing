# VS model trace (Lichtblick panel)

Chat view of every foundation-model call of the visual servoing pipeline: the image and prompt the
pipeline sends, the model's reasoning (Gemma 4 thinking; Grounding DINO's scored candidates), its
raw answer, and what the pipeline does with it (SAM 2 tracks the box, or the robot stays).

Reads `/vs/detector_trace` (std_msgs/String, JSON) and `/vs/detector_input/compressed`, both
published by `vs_perception/perception_node.py`.

Install once per browser: drag `vs.model-trace-1.0.0.foxe` into the Lichtblick window. The default
layout (`docker/lichtblick-layout.json`) already places the panel in the right column. Lichtblick
names the panel after the extension's `displayName` (`VS model trace.Model trace`), so a renamed
`displayName` needs the layout changed too.

Rebuild after changes:

```bash
npm install
npm run package      # writes vs.model-trace-<version>.foxe
```
