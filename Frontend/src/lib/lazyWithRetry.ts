import { lazy, type ComponentType } from "react";

const reloadKey = "getreport-chunk-reload";
const retryWindow = 60_000;
let reloadRequested = false;

export function isChunkLoadError(error: unknown): boolean {
  const message = (error instanceof Error ? error.message : String(error)).toLowerCase();
  return /dynamically imported module|failed to fetch|importing a module script failed|unable to preload css/.test(message);
}

export function tryReloadStalePage(): boolean {
  if (reloadRequested) return true;
  try {
    const now = Date.now();
    const previous = sessionStorage.getItem(reloadKey);
    if (previous !== null && now - Number(previous) < retryWindow) return false;

    const marker = String(now);
    sessionStorage.setItem(reloadKey, marker);
    // Automatic reload needs a marker that will survive the navigation.
    if (sessionStorage.getItem(reloadKey) !== marker) return false;
  } catch {
    return false;
  }

  reloadRequested = true;
  window.location.reload();
  return true;
}

/**
 * Enhanced React.lazy wrapper that automatically catches chunk loading errors
 * (e.g., when a new deployment on Vercel invalidates old asset hashes)
 * and forces a one-time clean page reload to fetch the latest assets.
 */
export function lazyWithRetry<T extends ComponentType<any>, E extends string = "default">(
  factory: () => Promise<{ default: T } | (Partial<Record<E, T>> & object)>,
  exportName?: E
) {
  return lazy(async () => {
    try {
      const module = await factory();

      if (exportName && exportName !== "default" && exportName in module) {
        // SAFETY: caller supplied exportName verified to exist on the resolved module object.
        return { default: (module as Record<string, T>)[exportName] };
      }
      if ("default" in module) {
        // SAFETY: default export exists on the loaded React component module.
        return { default: module.default as T };
      }
      // SAFETY: fallback treats module object as default-export container when named keys matched.
      return module as { default: T };
    } catch (error: unknown) {
      if (isChunkLoadError(error) && tryReloadStalePage()) {
        // Return a pending promise to avoid unmounting error state before reload occurs
        return new Promise<{ default: T }>(() => {});
      }

      throw error;
    }
  });
}
