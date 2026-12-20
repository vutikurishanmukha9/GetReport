import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

const primary = "border border-transparent bg-primary font-semibold text-primary-foreground hover:bg-primary/90 active:bg-primary/80";
const outline = "border border-input bg-card text-foreground hover:bg-muted active:bg-secondary";

const buttonVariants = cva(
  "inline-flex cursor-pointer items-center justify-center gap-2 whitespace-nowrap rounded-md text-sm font-medium transition-colors duration-150 disabled:pointer-events-none disabled:opacity-50 aria-disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default: primary,
        primary,
        launch: primary,
        hero: primary,
        outline,
        glow: outline,
        secondary: "border border-border bg-secondary text-secondary-foreground hover:bg-accent",
        ghost: "text-muted-foreground hover:bg-muted hover:text-foreground",
        link: "px-0 text-brand underline-offset-4 hover:underline",
        destructive: "border border-transparent bg-destructive font-semibold text-destructive-foreground hover:bg-destructive/90",
        save: "border border-success/40 bg-success/10 font-semibold text-success hover:bg-success/20",
        saveAll: "border border-success/40 bg-success/10 font-semibold text-success hover:bg-success/20",
        delete: "border border-destructive/40 text-destructive hover:bg-destructive/10",
        deleteAll: "border border-destructive/40 bg-destructive/10 text-destructive hover:bg-destructive/20",
      },
      size: {
        default: "h-10 px-4",
        xs: "h-7 px-2.5 text-xs",
        sm: "h-9 px-3 text-xs",
        lg: "h-11 px-5",
        xl: "h-12 px-6 text-base",
        icon: "size-10 p-0",
        "icon-sm": "size-8 p-0",
        "icon-lg": "size-11 p-0",
      },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {
  asChild?: boolean;
  loading?: boolean;
  isLoading?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild, loading, isLoading, disabled, children, onClickCapture, type, ...props }, ref) => {
    const busy = loading || isLoading;
    const isDisabled = disabled || busy;
    const classes = cn(buttonVariants({ variant, size, className }));

    if (asChild) {
      const slotProps = { ...props, type };
      return (
        <Slot ref={ref} className={classes} aria-busy={busy || undefined} {...slotProps}
          aria-disabled={isDisabled || undefined} onClickCapture={(event) => {
            if (isDisabled) {
              event.preventDefault();
              event.stopPropagation();
              return;
            }
            (onClickCapture as React.MouseEventHandler<HTMLElement> | undefined)?.(event);
          }}>
          {children}
        </Slot>
      );
    }

    return (
      <button ref={ref} type={type ?? "button"} className={classes} disabled={isDisabled}
        aria-busy={busy || undefined} onClickCapture={onClickCapture} {...props}>
        {busy && <Loader2 className="animate-spin" aria-hidden="true" />}
        {children}
      </button>
    );
  },
);
Button.displayName = "Button";

export { Button, buttonVariants };
export * from "./action-buttons";
