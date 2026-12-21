import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import App from "./App.tsx";
import { tryReloadStalePage } from "./lib/lazyWithRetry";
import "./index.css";

// Auto-recover from dynamic module preload errors caused by new deployments
window.addEventListener("vite:preloadError", tryReloadStalePage);

createRoot(document.getElementById("root")!).render(<App />);
