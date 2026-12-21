import { useLayoutEffect, useRef } from "react";
import { useLocation } from "react-router-dom";
import { focusContent } from "@/lib/focus-content";

export function ScrollToTop() {
  const { pathname, hash } = useLocation();
  const previousPath = useRef(pathname);

  useLayoutEffect(() => {
    const changedPage = previousPath.current !== pathname;
    previousPath.current = pathname;
    if (!hash) {
      window.scrollTo({ top: 0, left: 0, behavior: "instant" });
      if (changedPage) focusContent(document.getElementById("main-content"), false);
      return;
    }

    let target = hash.slice(1);
    try {
      target = decodeURIComponent(target);
    } catch {
      // An incomplete URL escape can still be a literal element ID.
    }
    const anchor = document.getElementById(target);
    if (anchor) focusContent(anchor);
    else if (changedPage) focusContent(document.getElementById("main-content"));
  }, [pathname, hash]);

  return null;
}
