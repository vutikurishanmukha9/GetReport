import * as React from "react";
import { m, AnimatePresence, useReducedMotion } from "framer-motion";
import {
  CheckCheck,
  Check,
  X,
  Bookmark,
  BookmarkCheck,
  Loader2,
  ChevronRight,
  AlertTriangle
} from "lucide-react";
import { cn } from "@/lib/utils";

// ─────────────────────────────────────────────────────────────────────────────
// 1. SAVE ALL / APPROVE ALL BUTTON
// Inspired by: 21st.dev + Magic UI Shimmer + Linear Enterprise Standard
// ─────────────────────────────────────────────────────────────────────────────

export interface SaveAllButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  count?: number;
  label?: string;
  loading?: boolean;
  completed?: boolean;
  size?: "sm" | "default" | "lg";
}

const SAVE_ALL_SIZE_CLASSES = {
  sm: "h-8 px-3 text-xs rounded-md gap-2",
  default: "h-9 px-3.5 text-xs sm:text-[13px] rounded-md gap-2",
  lg: "h-10.5 px-4.5 text-sm rounded-md gap-3 font-semibold",
} as const;

const SAVE_ALL_ICON_SIZES = {
  sm: "w-3.5 h-3.5",
  default: "w-4 h-4",
  lg: "w-4.5 h-4.5",
} as const;

function SaveAllStateIcon({
  loading,
  completed,
  iconClass,
}: {
  loading: boolean;
  completed: boolean;
  iconClass: string;
}) {
  if (loading) return <Loader2 className={cn("animate-spin", iconClass)} />;
  if (completed) return <Check className={cn("stroke-[2.5]", iconClass)} />;
  return <CheckCheck className={cn("stroke-[2.4] transition-transform duration-200 group-hover:scale-110", iconClass)} />;
}

export const SaveAllButton = React.forwardRef<HTMLButtonElement, SaveAllButtonProps>(
  (
    {
      count,
      label = "Approve All",
      loading = false,
      completed = false,
      disabled = false,
      className,
      size = "default",
      onClick,
      ...props
    },
    ref
  ) => {
    const reduceMotion = useReducedMotion();
    const isDisabled = disabled || loading;
    const isInteractive = !isDisabled && !reduceMotion;
    const displayLabel = loading ? "Processing..." : completed ? "All Approved" : label;

    return (
      <m.button
        ref={ref}
        type="button"
        disabled={isDisabled}
        onClick={onClick}
        whileHover={isInteractive ? { scale: 1.02 } : undefined}
        whileTap={isInteractive ? { scale: 0.97 } : undefined}
        transition={{ type: "spring", stiffness: 400, damping: 25 }}
        className={cn(
          "save-all-btn group relative inline-flex items-center justify-center font-medium select-none cursor-pointer overflow-hidden isolate focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand dark:focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background transition-all duration-200",
          SAVE_ALL_SIZE_CLASSES[size],
          isDisabled
            ? "bg-secondary text-muted-foreground border border-border cursor-not-allowed"
            : "bg-primary hover:bg-primary/90 text-primary-foreground border border-primary",
          className
        )}
        // SAFETY: motion.button props forwarding from HTMLButtonElement props
        {...(props as any)}
      >
        <span className="flex shrink-0 items-center justify-center" aria-hidden="true">
          <SaveAllStateIcon loading={loading} completed={completed} iconClass={SAVE_ALL_ICON_SIZES[size]} />
        </span>

        <span className="save-all-label font-sans font-semibold">
          {displayLabel}
        </span>

        {!isDisabled && Boolean(count) && count! > 0 && (
          <span className="rounded-sm bg-primary-foreground/15 px-1.5 py-0.5 font-mono text-xs font-semibold tabular-nums">
            {count}
          </span>
        )}
      </m.button>
    );
  }
);

SaveAllButton.displayName = "SaveAllButton";

// ─────────────────────────────────────────────────────────────────────────────
// 2. ANIMATED DELETE BUTTON (WITH TRASH-LID MICRO-ANIMATION & TWO-STEP CONFIRM)
// Inspired by: Uiverse + 21st.dev + Mobbin Linear Standard
// ─────────────────────────────────────────────────────────────────────────────

export interface AnimatedDeleteButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  onDelete?: () => void | Promise<void>;
  label?: string;
  confirmLabel?: string;
  confirmRequired?: boolean;
  size?: "xs" | "sm" | "default" | "lg" | "icon";
  variant?: "danger" | "ghost" | "outline" | "solid";
  count?: number;
  loading?: boolean;
}

const DELETE_SIZE_CLASSES = {
  xs: "h-7 px-2.5 text-[11px] rounded-full gap-1.5",
  sm: "h-8 px-3 text-xs rounded-full gap-2",
  default: "h-9 px-3.5 text-xs sm:text-[13px] rounded-full gap-2",
  lg: "h-10.5 px-4.5 text-sm rounded-full gap-2.5 font-semibold",
  icon: "h-9 w-9 p-0 rounded-full justify-center",
} as const;

const DELETE_VARIANT_STYLES = {
  danger: {
    confirming:
      "bg-destructive text-destructive-foreground border-destructive/40",
    idle:
      "bg-secondary hover:bg-accent text-foreground hover:text-foreground border-border hover:border-border",
  },
  ghost: {
    confirming: "bg-destructive text-destructive-foreground border border-destructive/40",
    idle:
      "bg-transparent hover:bg-destructive/10 text-muted-foreground hover:text-destructive border-transparent",
  },
  outline: {
    confirming: "bg-destructive text-destructive-foreground border-destructive/40",
    idle:
      "border border-border bg-muted hover:bg-destructive/10 text-foreground hover:text-destructive dark:hover:bg-destructive/10",
  },
  solid: {
    confirming: "bg-destructive text-destructive-foreground border-destructive/40",
    idle:
      "bg-destructive hover:bg-destructive text-destructive hover:text-foreground border border-destructive/40 dark:bg-destructive/15",
  },
} as const;

function DeleteButtonInner({
  isConfirming,
  confirmLabel,
  loading,
  size,
  label,
  count,
}: {
  isConfirming: boolean;
  confirmLabel: string;
  loading: boolean;
  size: keyof typeof DELETE_SIZE_CLASSES;
  label: string;
  count?: number;
}) {
  if (isConfirming) {
    return (
      <m.span
        key="confirm-state"
        initial={{ opacity: 0, y: 3 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -3 }}
        transition={{ duration: 0.15 }}
        className="inline-flex items-center gap-1.5 font-semibold tracking-tight"
      >
        <AlertTriangle className="w-3.5 h-3.5 motion-safe:animate-bounce shrink-0" />
        <span>{confirmLabel}</span>
      </m.span>
    );
  }

  return (
    <m.span
      key="normal-state"
      initial={{ opacity: 0, y: -3 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 3 }}
      transition={{ duration: 0.15 }}
      className="inline-flex items-center gap-2"
    >
      <span
        className={cn(
          "relative flex items-center justify-center shrink-0 transition-colors",
          size !== "icon" &&
            "w-6 h-6 rounded-full bg-secondary border border-border text-foreground group-hover:text-foreground"
        )}
      >
        {loading ? (
          <Loader2 className="w-3.5 h-3.5 animate-spin text-destructive" />
        ) : (
          <div className="relative w-3.5 h-3.5 flex flex-col items-center justify-center">
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="w-3.5 h-3.5 overflow-visible"
            >
              <path
                d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"
                className="transition-transform duration-200 ease-out origin-bottom-left group-hover:-translate-y-0.5 group-hover:-rotate-[28deg]"
              />
              <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
              <line x1="10" y1="11" x2="10" y2="17" />
              <line x1="14" y1="11" x2="14" y2="17" />
            </svg>
          </div>
        )}
      </span>

      {size !== "icon" && <span className="font-sans tracking-tight font-semibold">{label}</span>}

      {Boolean(count) && count! > 0 && (
        <span className="inline-flex items-center justify-center px-1.5 py-0.5 rounded-md text-[11px] font-mono font-bold bg-secondary text-foreground group-hover:bg-destructive/10 group-hover:text-destructive dark:group-hover:bg-destructive/20 transition-colors">
          {count}
        </span>
      )}
    </m.span>
  );
}

export const AnimatedDeleteButton = React.forwardRef<HTMLButtonElement, AnimatedDeleteButtonProps>(
  (
    {
      onDelete,
      label = "Delete",
      confirmLabel = "Confirm Delete?",
      confirmRequired = false,
      size = "default",
      variant = "danger",
      count,
      loading = false,
      disabled = false,
      className,
      onClick,
      ...props
    },
    ref
  ) => {
    const [isConfirming, setIsConfirming] = React.useState(false);
    const timeoutRef = React.useRef<NodeJS.Timeout | null>(null);
    const reduceMotion = useReducedMotion();
    const isDisabled = disabled || loading;
    const isInteractive = !isDisabled && !reduceMotion;

    const startConfirmTimeout = React.useCallback(() => {
      if (timeoutRef.current) clearTimeout(timeoutRef.current);
      timeoutRef.current = setTimeout(() => {
        setIsConfirming(false);
      }, 3500);
    }, []);

    React.useEffect(() => {
      return () => {
        if (timeoutRef.current) clearTimeout(timeoutRef.current);
      };
    }, []);

    const handleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
      if (confirmRequired && !isConfirming) {
        e.preventDefault();
        e.stopPropagation();
        setIsConfirming(true);
        startConfirmTimeout();
        return;
      }

      setIsConfirming(false);
      if (timeoutRef.current) clearTimeout(timeoutRef.current);
      if (onDelete) {
        onDelete();
      } else if (onClick) {
        onClick(e);
      }
    };

    const variantClass = DELETE_VARIANT_STYLES[variant][isConfirming ? "confirming" : "idle"];

    return (
      <m.button
        ref={ref}
        type="button"
        disabled={isDisabled}
        onClick={handleClick}
        whileHover={isInteractive ? { scale: 1.02 } : undefined}
        whileTap={isInteractive ? { scale: 0.97 } : undefined}
        transition={{ type: "spring", stiffness: 400, damping: 25 }}
        className={cn(
          "group relative inline-flex items-center justify-center font-medium select-none cursor-pointer overflow-hidden isolate border transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
          DELETE_SIZE_CLASSES[size],
          variantClass,
          isDisabled && "opacity-50 cursor-not-allowed pointer-events-none",
          className
        )}
        // SAFETY: motion.button props forwarding from HTMLButtonElement props
        {...(props as any)}
      >
        <AnimatePresence mode="wait">
          <DeleteButtonInner
            isConfirming={isConfirming}
            confirmLabel={confirmLabel}
            loading={loading}
            size={size}
            label={label}
            count={count}
          />
        </AnimatePresence>
      </m.button>
    );
  }
);

AnimatedDeleteButton.displayName = "AnimatedDeleteButton";

// ─────────────────────────────────────────────────────────────────────────────
// 3. TACTILE ROW MICRO-ACTION BUTTONS (APPROVE & REJECT)
// Inspired by: Mobbin (Linear / Raycast issue triaging)
// ─────────────────────────────────────────────────────────────────────────────

export interface TactileRowActionProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  actionType: "approve" | "reject";
  label?: string;
  isBusy?: boolean;
}

export const TactileRowAction = React.forwardRef<HTMLButtonElement, TactileRowActionProps>(
  ({ actionType, label, isBusy = false, disabled = false, className, onClick, ...props }, ref) => {
    const isApprove = actionType === "approve";
    const defaultLabel = isApprove ? "Approve" : "Reject";
    const displayLabel = label || defaultLabel;

    return (
      <m.button
        ref={ref}
        type="button"
        disabled={disabled || isBusy}
        onClick={onClick}
        whileHover={!disabled && !isBusy ? { scale: 1.04 } : undefined}
        whileTap={!disabled && !isBusy ? { scale: 0.95 } : undefined}
        transition={{ type: "spring", stiffness: 450, damping: 25 }}
        className={cn(
          "inline-flex min-h-8 items-center justify-center gap-1.5 rounded-md border px-2.5 text-xs font-semibold transition-colors duration-150 cursor-pointer select-none",
          isApprove
            ? "border-success/40 bg-success/10 text-success hover:bg-success/20"
            : "border-border bg-card text-foreground hover:bg-destructive/10 hover:text-destructive",
          (disabled || isBusy) && "opacity-50 pointer-events-none cursor-not-allowed",
          className
        )}
        // SAFETY: motion.button props forwarding from HTMLButtonElement props
        {...(props as any)}
      >
        <span className="grid size-4 shrink-0 place-items-center" aria-hidden="true">
          {isBusy ? (
            <Loader2 className="w-3 h-3 animate-spin" />
          ) : isApprove ? (
            <Check className="w-3 h-3 stroke-[2.6]" />
          ) : (
            <X className="w-3 h-3 stroke-[2.6]" />
          )}
        </span>
        <span className="font-sans font-semibold">{displayLabel}</span>
      </m.button>
    );
  }
);

TactileRowAction.displayName = "TactileRowAction";

// ─────────────────────────────────────────────────────────────────────────────
// 4. SHIMMER ACTION BUTTON (PRIMARY HERO / LAUNCH / EXPORT)
// Inspired by: Magic UI + 21st.dev Shimmer Button
// ─────────────────────────────────────────────────────────────────────────────

export interface ShimmerActionButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  shimmerColor?: string;
  icon?: React.ReactNode;
  trailingIcon?: React.ReactNode;
  loading?: boolean;
}

export const ShimmerActionButton = React.forwardRef<HTMLButtonElement, ShimmerActionButtonProps>(
  (
    {
      children,
      icon,
      trailingIcon,
      loading = false,
      disabled = false,
      className,
      onClick,
      ...props
    },
    ref
  ) => {
    const reduceMotion = useReducedMotion();
    const isDisabled = disabled || loading;

    return (
      <m.button
        ref={ref}
        type="button"
        disabled={isDisabled}
        onClick={onClick}
        whileHover={!isDisabled && !reduceMotion ? { scale: 1.02 } : undefined}
        whileTap={!isDisabled && !reduceMotion ? { scale: 0.98 } : undefined}
        transition={{ type: "spring", stiffness: 400, damping: 25 }}
        className={cn(
          "group relative inline-flex items-center justify-center gap-2.5 px-5 py-2.5 rounded-xl text-sm font-bold text-primary-foreground select-none cursor-pointer overflow-hidden isolate bg-primary hover:bg-primary/90 active:bg-primary border border-primary transition-all duration-200",
          isDisabled && "opacity-50 cursor-not-allowed pointer-events-none",
          className
        )}
        // SAFETY: motion.button props forwarding from HTMLButtonElement props
        {...(props as any)}
      >
        {/* Leading Icon Pod */}
        {loading ? (
          <Loader2 className="w-4 h-4 animate-spin text-foreground shrink-0" />
        ) : icon ? (
          <span className="shrink-0">{icon}</span>
        ) : null}

        {/* Text Children */}
        <span className="relative z-10 font-sans tracking-tight">{children}</span>

        {/* Trailing Icon Pod (Clean Inline Icon) */}
        {trailingIcon ? (
          <span className="relative z-10 shrink-0 transition-transform group-hover:translate-x-1">
            {trailingIcon}
          </span>
        ) : (
          <span className="relative z-10 shrink-0 transition-transform group-hover:translate-x-1">
            <ChevronRight className="w-4 h-4 text-foreground stroke-[2.5]" />
          </span>
        )}
      </m.button>
    );
  }
);

ShimmerActionButton.displayName = "ShimmerActionButton";

// ─────────────────────────────────────────────────────────────────────────────
// 5. SAVE / BOOKMARK KPI BUTTON
// Inspired by: 21st.dev + Mobbin (Verified KPI / Bookmark patterns)
// ─────────────────────────────────────────────────────────────────────────────

export interface SaveKpiButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  isSaved?: boolean;
  onToggleSave?: () => void;
  savedLabel?: string;
  defaultLabel?: string;
}

export const SaveKpiButton = React.forwardRef<HTMLButtonElement, SaveKpiButtonProps>(
  (
    {
      isSaved = false,
      onToggleSave,
      savedLabel = "Saved as KPI",
      defaultLabel = "Save as Golden KPI",
      disabled = false,
      className,
      ...props
    },
    ref
  ) => {
    return (
      <m.button
        ref={ref}
        type="button"
        disabled={disabled}
        onClick={onToggleSave}
        whileHover={!disabled ? { scale: 1.02 } : undefined}
        whileTap={!disabled ? { scale: 0.96 } : undefined}
        transition={{ type: "spring", stiffness: 400, damping: 25 }}
        className={cn(
          "group inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold tracking-tight transition-all duration-200 cursor-pointer select-none border",
          isSaved
            ? "bg-success/10 text-success border-success/40 dark:bg-success/20"
            : "bg-secondary hover:bg-success/10 text-foreground hover:text-success border-border hover:border-success/40 dark:hover:bg-success/15",
          disabled && "opacity-50 cursor-not-allowed pointer-events-none",
          className
        )}
        // SAFETY: motion.button props forwarding from HTMLButtonElement props
        {...(props as any)}
      >
        <span
          className={cn(
            "w-4.5 h-4.5 rounded-md flex items-center justify-center transition-colors shrink-0",
            isSaved 
              ? "bg-success/10 text-success"
              : "bg-secondary text-foreground group-hover:bg-success/10 group-hover:text-success dark:text-success dark:group-hover:bg-success/20"
          )}
        >
          {isSaved ? <BookmarkCheck className="w-3.5 h-3.5 stroke-[2.5]" /> : <Bookmark className="w-3.5 h-3.5 stroke-[2.2]" />}
        </span>
        <span className="font-sans font-semibold">{isSaved ? savedLabel : defaultLabel}</span>
      </m.button>
    );
  }
);

SaveKpiButton.displayName = "SaveKpiButton";
