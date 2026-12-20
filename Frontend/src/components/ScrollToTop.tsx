import { useLayoutEffect } from "react";
import { useLocation } from "react-router-dom";

export function ScrollToTop() {
  const { pathname, hash } = useLocation();

  useLayoutEffect(() => {
    if (!hash) {
      window.scrollTo(0, 0);
      return;
    }

    let target = hash.slice(1);
    try {
      target = decodeURIComponent(target);
    } catch {
      // An incomplete URL escape can still be a literal element ID.
    }
    document.getElementById(target)?.scrollIntoView();
  }, [pathname, hash]);

  return null;
}
