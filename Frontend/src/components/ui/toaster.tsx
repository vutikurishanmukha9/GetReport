import { useToast } from "@/hooks/use-toast";
import { Toast, ToastClose, ToastDescription, ToastProvider, ToastTitle, ToastViewport } from "@/components/ui/toast";
import { Check, Info, Loader2, TriangleAlert } from "lucide-react";
import { cn } from "@/lib/utils";

export function Toaster() {
  const { toasts } = useToast();

  return (
    <ToastProvider>
      {toasts.map(function ({ id, title, description, action, variant, ...props }) {
        const titleStr = typeof title === "string" ? title.toLowerCase() : "";
        const descStr = typeof description === "string" ? description.toLowerCase() : "";

        const isDestructive =
          variant === "destructive" ||
          titleStr.includes("fail") ||
          titleStr.includes("error") ||
          descStr.includes("fail") ||
          descStr.includes("error");

        const isSuccess =
          !isDestructive &&
          (variant === "success" ||
            titleStr.includes("complete") ||
            titleStr.includes("ready") ||
            titleStr.includes("success") ||
            titleStr.includes("downloaded") ||
            titleStr.includes("copied"));

        const isLoading =
          !isDestructive &&
          !isSuccess &&
          (titleStr.includes("upload") ||
            titleStr.includes("loading") ||
            titleStr.includes("preparing") ||
            titleStr.includes("joining") ||
            titleStr.includes("analyzing") ||
            descStr.includes("sending") ||
            descStr.includes("merging") ||
            descStr.includes("packaging"));

        const resolvedVariant = isDestructive
          ? "destructive"
          : isSuccess
          ? "success"
          : (variant || "default");

        const Icon = isDestructive ? TriangleAlert : isSuccess ? Check : isLoading ? Loader2 : Info;
        const iconColors = isDestructive ? "bg-destructive/10 text-destructive"
          : isSuccess ? "bg-success/10 text-success" : "bg-muted text-muted-foreground";

        return (
          <Toast key={id} variant={resolvedVariant} {...props}>
            <div className="grid min-w-0 grid-cols-[auto_minmax(0,1fr)] items-start gap-3">
              <span className={cn("grid size-8 place-items-center rounded-md", iconColors)} aria-hidden="true">
                <Icon className={cn("size-[1.125rem]", isLoading && "motion-safe:animate-spin")} />
              </span>
              <div className="grid min-w-0 gap-1 pt-1">
                {title && <ToastTitle>{title}</ToastTitle>}
                {description && <ToastDescription>{description}</ToastDescription>}
                {action && <div className="mt-1.5">{action}</div>}
              </div>
            </div>
            <ToastClose />
          </Toast>
        );
      })}
      <ToastViewport />
    </ToastProvider>
  );
}
