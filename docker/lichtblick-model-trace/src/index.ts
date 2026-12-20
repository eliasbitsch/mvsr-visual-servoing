import { ExtensionContext } from "@foxglove/extension";

import { initModelTracePanel } from "./ModelTracePanel";
import { initRemotePanel } from "./RemotePanel";
import { initTrackStatusPanel } from "./TrackStatusPanel";

export function activate(extensionContext: ExtensionContext): void {
  extensionContext.registerPanel({ name: "Model trace", initPanel: initModelTracePanel });
  extensionContext.registerPanel({ name: "Tracking status", initPanel: initTrackStatusPanel });
  extensionContext.registerPanel({ name: "Robot remote", initPanel: initRemotePanel });
}
