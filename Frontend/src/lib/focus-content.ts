export function focusContent(element: HTMLElement | null, scroll = true) {
  if (!element) return;
  if (element.tabIndex < 0 && !element.hasAttribute("tabindex")) {
    element.tabIndex = -1;
  }
  element.focus({ preventScroll: true });
  if (scroll) element.scrollIntoView?.({ block: "start", behavior: "instant" });
}
