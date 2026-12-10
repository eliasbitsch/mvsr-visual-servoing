import { ExtensionContext } from "@foxglove/extension";

import { initModelTracePanel } from "./ModelTracePanel";

export function activate(extensionContext: ExtensionContext): void {
  extensionContext.registerPanel({ name: "Model trace", initPanel: initModelTracePanel });
}
