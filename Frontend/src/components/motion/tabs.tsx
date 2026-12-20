"use client";
// beui.dev/components/motion/tabs

import { ChevronLeft, ChevronRight } from "lucide-react";
import { motion, MotionConfig, useReducedMotion, type Transition } from "motion/react";
import {
  createContext,
  useCallback,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useMemo,
  useState,
  type ButtonHTMLAttributes,
  type HTMLAttributes,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { EASE_OUT, SPRING_SWAP } from "@/lib/ease";
import { useMessages } from "@/lib/i18n";
import { useSound } from "@/lib/sound";
import { selectSound } from "@/lib/sounds/select";
import { cn } from "@/lib/utils";

/** English defaults. Override per instance with `labels`, or app-wide with `LocaleProvider`. */
export const tabsMessages = {
  scrollLeft: "Scroll tabs left",
  scrollRight: "Scroll tabs right",
};

export type TabsMessages = typeof tabsMessages;

type Variant = "pill" | "underline" | "segment";
/** Whether trigger icons show on every tab or only on the selected one. */
type IconDisplay = "always" | "selected";

type Ctx = {
  value: string;
  setValue: (v: string) => void;
  variant: Variant;
  icons: IconDisplay;
  /** Optional active trigger indicator class registered via `<TabsTrigger indicatorClassName=...>`. */
  indicatorClasses: ReadonlyMap<string, string>;
  /**
   * The one tab Tab reaches: the selected tab, or the first enabled one when
   * nothing enabled is selected. `null` until the triggers have registered,
   * when every enabled tab stays reachable.
   */
  tabStop: string | null;
  registerTab: (value: string, disabled: boolean, indicatorClassName?: string) => void;
  unregisterTab: (value: string) => void;
  /** Values with a mounted panel, so triggers only point at panels that exist. */
  panels: ReadonlySet<string>;
  registerPanel: (value: string) => void;
  unregisterPanel: (value: string) => void;
  tabId: (value: string) => string;
  panelId: (value: string) => string;
  t: (key: keyof TabsMessages) => string;
};

const TabsCtx = createContext<Ctx | null>(null);

function useTabs() {
  const ctx = useContext(TabsCtx);
  if (!ctx) throw new Error("Tabs.* must be used inside <Tabs>");
  return ctx;
}

// Settle without overshoot: a scrollable tab list would turn even a small
// overshoot into a transient scrollbar and layout shift.
// Scale stiffness and damping together for a quicker glide with the same feel.
const transition: Transition = {
  type: "spring",
  stiffness: 245,
  damping: 36,
  mass: 1.2,
};

/**
 * Pass a union of tab values as `T` (or let `value` infer it) and
 * `onValueChange` receives that union. Every trigger's `value` must be one of
 * them.
 */
export function Tabs<T extends string = string>({
  defaultValue,
  value,
  onValueChange,
  variant = "pill",
  icons = "always",
  labels,
  sound = false,
  children,
  className,
}: {
  /** The tab selected at first when uncontrolled. */
  defaultValue?: T;
  /** The selected tab's value, for controlled use. */
  value?: T;
  /** Called with the tab's value when a tab is picked. */
  onValueChange?: (v: T) => void;
  /** Selection style: "pill", "underline" or "segment". Default: "pill" */
  variant?: Variant;
  /**
   * With "selected", a trigger's icon springs open only on the selected tab
   * and folds away when another is chosen. Defaults to "always".
   */
  icons?: IconDisplay;
  /** Override any built-in string. */
  labels?: Partial<TabsMessages>;
  /** Play a soft tick when the user picks another tab. Off by default; a `SoundProvider` can mute it app-wide. */
  sound?: boolean;
  children: ReactNode;
  className?: string;
}) {
  const t = useMessages("tabs", tabsMessages, labels);
  const [internal, setInternal] = useState<string>(defaultValue ?? "");
  const reduce = useReducedMotion();
  const controlled = value !== undefined;
  const current = controlled ? value : internal;
  const play = useSound(selectSound, { enabled: sound });
  const setValue = useCallback(
    (v: string) => {
      if (v !== current) play();
      if (!controlled) setInternal(v);
      // SAFETY: Triggers only carry values from T, so the string is one of them.
      onValueChange?.(v as T);
    },
    [controlled, onValueChange, current, play],
  );
  const [tabs, setTabs] = useState<Map<string, boolean>>(new Map());
  const [indicatorClasses, setIndicatorClasses] = useState<Map<string, string>>(new Map());
  const registerTab = useCallback((tab: string, disabled: boolean, indicatorClassName?: string) => {
    setTabs((map) => (map.get(tab) === disabled ? map : new Map(map).set(tab, disabled)));
    setIndicatorClasses((map) => {
      const existing = map.get(tab);
      if (indicatorClassName) {
        return existing === indicatorClassName ? map : new Map(map).set(tab, indicatorClassName);
      }
      if (!map.has(tab)) return map;
      const next = new Map(map);
      next.delete(tab);
      return next;
    });
  }, []);
  const unregisterTab = useCallback((tab: string) => {
    setTabs((map) => {
      if (!map.has(tab)) return map;
      const next = new Map(map);
      next.delete(tab);
      return next;
    });
    setIndicatorClasses((map) => {
      if (!map.has(tab)) return map;
      const next = new Map(map);
      next.delete(tab);
      return next;
    });
  }, []);
  const [panels, setPanels] = useState<ReadonlySet<string>>(new Set());
  const registerPanel = useCallback((panel: string) => {
    setPanels((set) => (set.has(panel) ? set : new Set(set).add(panel)));
  }, []);
  const unregisterPanel = useCallback((panel: string) => {
    setPanels((set) => {
      if (!set.has(panel)) return set;
      const next = new Set(set);
      next.delete(panel);
      return next;
    });
  }, []);
  // Resolved during render so the list has exactly one tab stop in the same
  // commit that changes the selection or the tabs.
  let tabStop: string | null = null;
  if (tabs.size > 0) {
    const enabled = Array.from(tabs).filter(([, disabled]) => !disabled);
    tabStop = enabled.some(([tab]) => tab === current) ? current : (enabled[0]?.[0] ?? "");
  }
  const baseId = useId();
  const tabId = useCallback((tab: string) => `${baseId}-tab-${tab.replace(/[^\w-]/g, "_")}`, [baseId]);
  const panelId = useCallback((tab: string) => `${baseId}-panel-${tab.replace(/[^\w-]/g, "_")}`, [baseId]);
  const contextValue = useMemo(
    () => ({
      value: current,
      setValue,
      variant,
      icons,
      indicatorClasses,
      tabStop,
      registerTab,
      unregisterTab,
      panels,
      registerPanel,
      unregisterPanel,
      tabId,
      panelId,
      t,
    }),
    [current, icons, setValue, variant, indicatorClasses, tabStop, registerTab, unregisterTab, panels, registerPanel, unregisterPanel, tabId, panelId, t],
  );
  return (
    <MotionConfig transition={reduce ? { duration: 0 } : transition}>
      <TabsCtx.Provider value={contextValue}>
        <div className={className}>
          {children}
        </div>
      </TabsCtx.Provider>
    </MotionConfig>
  );
}

const listClasses = {
  pill: "inline-flex items-center gap-1 rounded-full bg-card p-1",
  underline: "inline-flex items-center gap-1 border-b border-border",
  segment: "inline-flex items-center gap-0.5 rounded-md border border-border bg-card p-1",
} satisfies Record<Variant, string>;

export function TabsList({
  children,
  className,
  wrapperClassName,
  indicatorClassName,
  onKeyDown,
  ...props
}: {
  wrapperClassName?: string;
  indicatorClassName?: string;
} & HTMLAttributes<HTMLDivElement>) {
  const { variant, value, icons, indicatorClasses, t } = useTabs();
  const reduce = useReducedMotion();
  const rootRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const indicatorRef = useRef<HTMLSpanElement>(null);
  const hasPlacedRef = useRef(false);
  const prevValueRef = useRef(value);
  const lastBoxRef = useRef<{ x: number; y: number; width: number; height: number } | null>(null);
  const rafIdRef = useRef(0);
  const viewportId = useId();
  const [edges, setEdges] = useState({ overflow: false, left: false, right: false });

  const measure = useCallback(() => {
    const root = rootRef.current;
    const viewport = viewportRef.current;
    if (!root || !viewport) return;
    // Overlay controls do not reduce the viewport or change its scroll range.
    const overflow = viewport.scrollWidth > root.clientWidth + 1;
    const max = Math.max(0, viewport.scrollWidth - viewport.clientWidth);
    const rtl = getComputedStyle(viewport).direction === "rtl";
    // Modern browsers expose negative scrollLeft in RTL. Clamp rubber-banding.
    const fromLeft = Math.max(0, Math.min(max, rtl ? max + viewport.scrollLeft : viewport.scrollLeft));
    const next = { overflow, left: fromLeft > 1, right: fromLeft < max - 1 };
    setEdges((previous) => previous.overflow === next.overflow && previous.left === next.left && previous.right === next.right ? previous : next);
  }, []);

  const reveal = useCallback((tab: HTMLElement | null) => {
    const viewport = viewportRef.current;
    if (!viewport || !tab) return;
    const frame = viewport.getBoundingClientRect();
    const item = tab.getBoundingClientRect();
    const max = Math.max(0, viewport.scrollWidth - viewport.clientWidth);
    const rtl = getComputedStyle(viewport).direction === "rtl";
    const fromLeft = Math.max(0, Math.min(max, rtl ? max + viewport.scrollLeft : viewport.scrollLeft));
    // Keep the selected/focused label clear of the arrows over the faded edges.
    const left = frame.left + (fromLeft > 1 ? 36 : 0);
    const right = frame.right - (fromLeft < max - 1 ? 36 : 0);
    const delta = item.left < left ? item.left - left : item.right > right ? item.right - right : 0;
    // Scroll only this viewport; scrollIntoView can also move the whole page.
    if (delta) viewport.scrollBy({ left: delta, behavior: reduce ? "instant" : "smooth" });
  }, [reduce]);

  useLayoutEffect(() => {
    const root = rootRef.current;
    const viewport = viewportRef.current;
    const list = listRef.current;
    if (!root || !viewport || !list) return;
    const update = () => {
      measure();
      reveal(list.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]'));
    };
    const observer = new ResizeObserver(update);
    observer.observe(root);
    observer.observe(viewport);
    observer.observe(list);
    viewport.addEventListener("scroll", measure, { passive: true });
    update();
    return () => {
      observer.disconnect();
      viewport.removeEventListener("scroll", measure);
    };
  }, [measure, reveal]);

  useLayoutEffect(() => {
    // Children may change without a resize; controlled selection must also reveal.
    void children;
    void value;
    void edges.overflow;
    measure();
    reveal(listRef.current?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]') ?? null);
  }, [children, value, edges.overflow, measure, reveal]);

  const cancelSync = useCallback(() => {
    if (rafIdRef.current !== 0) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = 0;
    }
  }, []);

  const syncIndicator = useCallback(
    (animate: boolean) => {
      const list = listRef.current;
      const indicator = indicatorRef.current;
      if (!list || !indicator) return;

      const tabs = Array.from(list.querySelectorAll<HTMLElement>('[role="tab"]'));
      const targetBtn = tabs.find((tab) => tab.dataset.tabsValue === value);
      const targetItem = targetBtn?.parentElement;
      if (!targetBtn || !targetItem) {
        cancelSync();
        indicator.style.opacity = "0";
        lastBoxRef.current = null;
        if (variant !== "underline") {
          for (const label of list.querySelectorAll<HTMLElement>("[data-tabs-label]")) {
            label.style.clipPath = "inset(0 100% 0 0)";
          }
        }
        return;
      }

      let width = targetBtn.getBoundingClientRect().width;
      if (icons === "selected") {
        const iconEls = Array.from(list.querySelectorAll<HTMLElement>('[role="tab"] > [data-tabs-icon]'));
        const saved = iconEls.map((icon) => [icon.style.width, icon.style.marginRight]);
        for (const icon of iconEls) {
          const open = icon.parentElement?.parentElement === targetItem;
          icon.style.width = open ? "auto" : "0px";
          icon.style.marginRight = open ? `${ICON_GAP}px` : "0px";
        }
        width = targetBtn.getBoundingClientRect().width;
        iconEls.forEach((icon, index) => {
          [icon.style.width, icon.style.marginRight] = saved[index];
        });
      }

      const box = {
        x: targetItem.offsetLeft,
        y: targetItem.offsetTop,
        width,
        height: targetItem.offsetHeight,
      };

      if (box.width <= 0) {
        cancelSync();
        indicator.style.opacity = "0";
        lastBoxRef.current = null;
        if (variant !== "underline") {
          for (const label of list.querySelectorAll<HTMLElement>("[data-tabs-label]")) {
            label.style.clipPath = "inset(0 100% 0 0)";
          }
        }
        return;
      }

      const syncClipsFrame = (useTargetBounds: boolean) => {
        if (variant === "underline") return;
        const labels = Array.from(list.querySelectorAll<HTMLElement>("[data-tabs-label]"));
        const pill = (useTargetBounds ? targetBtn : indicator).getBoundingClientRect();
        if (pill.width <= 0) {
          for (const label of labels) label.style.clipPath = "inset(0 100% 0 0)";
          return;
        }
        const clips = labels.map((label) => {
          const bounds = label.getBoundingClientRect();
          if (bounds.width <= 0) return "inset(0 100% 0 0)";
          const left = Math.max(0, Math.min(bounds.width, pill.left - bounds.left));
          const right = Math.max(0, Math.min(bounds.width, bounds.right - pill.right));
          return left + right >= bounds.width - 0.5 ? "inset(0 100% 0 0)" : `inset(0 ${right}px 0 ${left}px)`;
        });
        labels.forEach((label, index) => {
          if (label.style.clipPath !== clips[index]) label.style.clipPath = clips[index];
        });
      };

      const applyGeometry = () => {
        indicator.style.transform =
          variant === "underline"
            ? `translate3d(${box.x}px, 0px, 0px)`
            : `translate3d(${box.x}px, ${box.y}px, 0px)`;
        indicator.style.width = `${box.width}px`;
        if (variant !== "underline") {
          indicator.style.height = `${box.height}px`;
        }
        indicator.style.opacity = "1";
      };

      const prevBox = lastBoxRef.current;
      const unchanged =
        prevBox !== null &&
        Math.abs(box.x - prevBox.x) < 0.5 &&
        Math.abs(box.y - prevBox.y) < 0.5 &&
        Math.abs(box.width - prevBox.width) < 0.5 &&
        Math.abs(box.height - prevBox.height) < 0.5;

      if (!animate && hasPlacedRef.current && unchanged) {
        return;
      }

      cancelSync();
      lastBoxRef.current = box;

      if (!animate || !hasPlacedRef.current || reduce) {
        // Snap on initial paint, resize, or reduced motion so the thumb never flies in from 0.
        indicator.style.transition = "none";
        applyGeometry();
        void indicator.offsetWidth;
        indicator.style.transition = "";
        syncClipsFrame(true);
        hasPlacedRef.current = true;
        return;
      }

      applyGeometry();
      hasPlacedRef.current = true;

      if (variant !== "underline") {
        const startMs = performance.now();
        let stillFrames = 0;
        let previous: { left: number; right: number } | undefined;
        const tick = () => {
          syncClipsFrame(false);
          const pill = indicator.getBoundingClientRect();
          stillFrames =
            previous &&
            Math.abs(pill.left - previous.left) < 0.05 &&
            Math.abs(pill.right - previous.right) < 0.05
              ? stillFrames + 1
              : 0;
          previous = { left: pill.left, right: pill.right };
          const elapsed = performance.now() - startMs;
          if (elapsed < 340 && !(elapsed >= 260 && stillFrames >= 2)) {
            rafIdRef.current = requestAnimationFrame(tick);
          } else {
            syncClipsFrame(true);
            rafIdRef.current = 0;
          }
        };
        syncClipsFrame(false);
        rafIdRef.current = requestAnimationFrame(tick);
      }
    },
    [value, variant, icons, reduce, cancelSync],
  );

  useLayoutEffect(() => {
    void children;
    const valueChanged = prevValueRef.current !== value;
    prevValueRef.current = value;
    syncIndicator(valueChanged);
  }, [value, children, syncIndicator]);

  useLayoutEffect(() => {
    const list = listRef.current;
    if (!list) return;
    const observer = new ResizeObserver(() => {
      syncIndicator(false);
    });
    observer.observe(list);
    for (const tab of list.querySelectorAll('[role="tab"]')) {
      if (tab.parentElement) observer.observe(tab.parentElement);
    }
    return () => {
      observer.disconnect();
    };
  }, [syncIndicator]);

  useLayoutEffect(() => cancelSync, [cancelSync]);

  // Arrow keys move along the list and select as focus arrives, wrapping at
  // the ends; Home and End jump to the first and last enabled tab.
  const onListKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    onKeyDown?.(event);
    if (event.defaultPrevented) return;
    const list = listRef.current;
    if (!list || !(event.target instanceof HTMLButtonElement)) return;
    const tabs = Array.from(list.querySelectorAll<HTMLButtonElement>('[role="tab"]')).filter(
      (tab) => !tab.disabled && tab.closest('[role="tablist"]') === list,
    );
    const at = tabs.indexOf(event.target);
    if (at < 0) return;
    const rtl = getComputedStyle(list).direction === "rtl";
    const forward = rtl ? "ArrowLeft" : "ArrowRight";
    const back = rtl ? "ArrowRight" : "ArrowLeft";
    const next =
      event.key === forward
        ? tabs[(at + 1) % tabs.length]
        : event.key === back
          ? tabs[(at - 1 + tabs.length) % tabs.length]
          : event.key === "Home"
            ? tabs[0]
            : event.key === "End"
              ? tabs[tabs.length - 1]
              : null;
    if (!next) return;
    event.preventDefault();
    next.focus();
    next.click();
  };

  const scroll = (direction: number) => {
    const viewport = viewportRef.current;
    if (viewport) viewport.scrollBy({ left: direction * viewport.clientWidth * 0.8, behavior: reduce ? "instant" : "smooth" });
  };
  const controlClass = "absolute inset-y-0 z-20 inline-flex w-9 items-center justify-center text-foreground transition-opacity hover:opacity-70 focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-ring disabled:pointer-events-none disabled:opacity-0";
  const surfaceClass = variant === "pill" ? "rounded-full bg-card" : variant === "segment" ? "rounded-md bg-card" : "";

  return (
    <div ref={rootRef} className={cn("relative isolate flex w-full max-w-full min-w-0 items-center", edges.overflow && surfaceClass, wrapperClassName)}>
      {edges.overflow && (
        <button type="button" aria-label={t("scrollLeft")} aria-controls={viewportId} disabled={!edges.left} onClick={() => scroll(-1)} className={cn(controlClass, variant === "segment" ? "left-0 rounded-l-md" : "left-0 rounded-l-full")}>
          <ChevronLeft size={20} aria-hidden="true" />
        </button>
      )}
      <motion.div
        ref={viewportRef}
        id={viewportId}
        layoutScroll
        className={cn("w-full min-w-0 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden", edges.overflow && "[border-radius:inherit]")}
        style={edges.overflow ? {
          maskImage: `linear-gradient(to right, ${edges.left ? "transparent, black 40px" : "black, black 0px"}, ${edges.right ? "black calc(100% - 40px), transparent" : "black 100%"})`,
        } : undefined}
        onFocusCapture={(event) => {
          if (event.target instanceof HTMLElement && event.target.getAttribute("role") === "tab") reveal(event.target);
        }}
      >
        <div {...props} ref={listRef} role="tablist" onKeyDown={onListKeyDown} className={cn(listClasses[variant], "relative w-max", className)}>
          <span
            ref={indicatorRef}
            data-tabs-indicator=""
            aria-hidden="true"
            className={cn(
              "pointer-events-none absolute left-0 z-0 bg-primary opacity-0",
              reduce ? "transition-none" : "t-tabs-indicator",
              variant === "underline"
                ? "bottom-0 h-[2px]"
                : variant === "segment"
                  ? "top-0 rounded-[4px]"
                  : "top-0 rounded-full",
              indicatorClasses.get(value),
              indicatorClassName,
            )}
          />
          {children}
        </div>
      </motion.div>
      {edges.overflow && edges.left && (
        <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 left-0 z-10 w-10 rounded-l-[inherit] backdrop-blur-[2px] [mask-image:linear-gradient(to_right,black,transparent)]" />
      )}
      {edges.overflow && edges.right && (
        <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-0 z-10 w-10 rounded-r-[inherit] backdrop-blur-[2px] [mask-image:linear-gradient(to_left,black,transparent)]" />
      )}
      {edges.overflow && (
        <button type="button" aria-label={t("scrollRight")} aria-controls={viewportId} disabled={!edges.right} onClick={() => scroll(1)} className={cn(controlClass, variant === "segment" ? "right-0 rounded-r-md" : "right-0 rounded-r-full")}>
          <ChevronRight size={20} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

/** Space between a selected-only icon and its label, in pixels. */
const ICON_GAP = 6;

/**
 * A trigger's icon before its label. Shown on every tab, or with
 * `icons="selected"` springing open on the selected tab only.
 */
function TriggerIcon({ icon, active }: { icon: ReactNode; active: boolean }) {
  const { icons } = useTabs();
  const reduce = useReducedMotion();
  if (icons === "always") {
    return (
      <span aria-hidden="true" className="mr-1.5 inline-flex shrink-0 items-center">
        {icon}
      </span>
    );
  }
  return (
    <motion.span
      aria-hidden="true"
      data-tabs-icon=""
      initial={false}
      animate={{
        width: active ? "auto" : 0,
        marginRight: active ? ICON_GAP : 0,
        opacity: active ? 1 : 0,
        scale: active ? 1 : 0.6,
      }}
      transition={reduce ? { duration: 0 } : SPRING_SWAP}
      className="inline-flex shrink-0 items-center justify-center overflow-hidden"
    >
      {icon}
    </motion.span>
  );
}

export function TabsTrigger({
  value,
  icon,
  children,
  className,
  indicatorClassName,
  onClick,
  ...props
}: {
  value: string;
  /** An icon before the label, such as a Lucide icon element. */
  icon?: ReactNode;
  indicatorClassName?: string;
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "value">) {
  const {
    value: current,
    setValue,
    variant,
    tabStop,
    registerTab,
    unregisterTab,
    panels,
    tabId,
    panelId,
  } = useTabs();
  const active = current === value;
  const disabled = Boolean(props.disabled);
  useLayoutEffect(() => {
    registerTab(value, disabled, indicatorClassName);
  }, [registerTab, value, disabled, indicatorClassName]);
  useLayoutEffect(() => () => unregisterTab(value), [unregisterTab, value]);
  const a11y = {
    id: tabId(value),
    "aria-controls": panels.has(value) ? panelId(value) : undefined,
    tabIndex: !disabled && (tabStop === null || tabStop === value) ? 0 : -1,
  };
  const content = icon ? (
    <>
      <TriggerIcon icon={icon} active={active} />
      {children}
    </>
  ) : (
    children
  );
  // React owns the initial mask only; TabsList synchronizes subsequent masks.
  const [initialClip] = useState(() => active ? "inset(0)" : "inset(0 100% 0 0)");

  if (variant === "underline") {
    return (
      <div className="shrink-0">
        <button
          // Consumer ids and wiring win, e.g. several tabs sharing one panel.
          {...a11y}
          {...props}
          type="button"
          role="tab"
          aria-selected={active}
          data-tabs-value={value}
          onClick={(event) => {
            onClick?.(event);
            if (!event.defaultPrevented) setValue(value);
          }}
          className={cn(
            "relative z-10 isolate px-3 pb-2.5 pt-1 -mb-px text-sm font-medium min-h-[44px] inline-flex items-center whitespace-nowrap shrink-0 t-tabs-trigger",
            // Drawn inside the tab, so the scrolling tab list cannot clip it.
            "rounded-lg outline-none focus-visible:outline-solid focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-muted-foreground",
            active ? "text-foreground" : "text-muted-foreground hover:text-foreground",
            className,
          )}
        >
          {content}
        </button>
      </div>
    );
  }

  return (
    <div className="shrink-0">
      <button
        // Consumer ids and wiring win, e.g. several tabs sharing one panel.
        {...a11y}
        {...props}
        type="button"
        role="tab"
        aria-selected={active}
        data-tabs-value={value}
        onClick={(event) => {
          onClick?.(event);
          if (!event.defaultPrevented) setValue(value);
        }}
        className={cn(
          "relative z-10 inline-flex items-center justify-center whitespace-nowrap bg-transparent px-3.5 py-1.5 text-sm font-medium outline-none t-tabs-trigger",
          // The selection thumb shows which tab is chosen, not which has focus,
          // so keyboard focus gets its own mark, drawn inside the tab so the
          // scrolling tab list cannot clip it. A mid gray reads on the page
          // and on the selected thumb's fill in both themes.
          "focus-visible:outline-solid focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-muted-foreground",
          "text-muted-foreground hover:text-foreground",
          variant === "segment" ? "rounded-[4px]" : "rounded-full",
          className,
        )}
      >
        {content}
        <span
          data-tabs-label=""
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 inline-flex items-center justify-center text-primary-foreground [gap:inherit] [padding:inherit]"
          style={{ clipPath: initialClip }}
        >
          {content}
        </span>
      </button>
    </div>
  );
}

export function TabsContent({
  value,
  children,
  className,
}: {
  /** The trigger value that shows this panel. */
  value: string;
  children: ReactNode;
  className?: string;
}) {
  const { value: current, registerPanel, unregisterPanel, tabId, panelId } = useTabs();
  const reduce = useReducedMotion();
  const active = current === value;
  useLayoutEffect(() => {
    registerPanel(value);
    return () => unregisterPanel(value);
  }, [registerPanel, unregisterPanel, value]);
  const a11y = {
    id: panelId(value),
    role: "tabpanel",
    "aria-labelledby": tabId(value),
  } as const;
  // Inactive panels stay mounted but hidden, so their content (e.g. source
  // code) is present in the server-rendered HTML for crawlers and assistive
  // tech, instead of being dropped from the DOM.
  if (!active) {
    return (
      <div {...a11y} hidden className={className}>
        {children}
      </div>
    );
  }
  return (
    <motion.div
      {...a11y}
      // Reachable with Tab so a panel without controls can still be read.
      tabIndex={0}
      key={value}
      initial={{ opacity: 0, y: reduce ? 0 : 4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.18, ease: EASE_OUT }}
      className={cn("mt-4 outline-none focus-visible:ring-2 focus-visible:ring-ring/40 rounded-md", className)}
    >
      {children}
    </motion.div>
  );
}
