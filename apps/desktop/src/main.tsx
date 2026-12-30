import { lazy, StrictMode, Suspense } from "react";
import { createRoot } from "react-dom/client";

import "./index.css";
import { TrayPopoverSkeleton } from "./features/tray/TrayPopoverSkeleton";

const isTrayPopover =
  typeof window !== "undefined" &&
  new URLSearchParams(window.location.search).get("window") === "tray";

const MainApp = lazy(() => import("./App"));
const TrayPopoverApp = lazy(() => import("./features/tray/TrayPopoverApp"));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Suspense fallback={isTrayPopover ? <TrayPopoverSkeleton /> : null}>
      {isTrayPopover ? <TrayPopoverApp /> : <MainApp />}
    </Suspense>
  </StrictMode>,
);
