// Writes the extension record Lichtblick keeps for an installed local extension, so that
// docker/lichtblick-preload.js can install the .foxe without the drag-and-drop dialog.
import { readFileSync, statSync, writeFileSync } from "node:fs";

const pkg = JSON.parse(readFileSync("package.json", "utf8"));
const foxe = `${pkg.publisher}.${pkg.name}-${pkg.version}.foxe`;
const meta = {
  ...pkg,
  id: `${pkg.publisher}.${pkg.name}`,
  namespace: "local",
  qualifiedName: pkg.displayName, // also the prefix of the panel id in the layout
  readme: readFileSync("README.md", "utf8"),
  changelog: readFileSync("CHANGELOG.md", "utf8"),
  size: statSync(foxe).size,
};
writeFileSync("model-trace.meta.json", JSON.stringify(meta, null, 2) + "\n");
console.log(`model-trace.meta.json for ${foxe} (${meta.size} bytes)`);
