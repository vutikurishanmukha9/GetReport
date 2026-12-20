import { FileSpreadsheet } from "lucide-react";
import { Card } from "@/components/ui/card";

export interface PageLoaderProps {
  title?: string;
  description?: string;
  fullscreen?: boolean;
}

export function PageLoader({
  title = "GetReport",
  description = "Loading page…",
  fullscreen = true,
}: PageLoaderProps) {
  return (
    <div
      data-testid="page-loader"
      className={
        fullscreen
          ? "flex min-h-[100dvh] w-full items-center justify-center bg-background px-4 py-12"
          : "flex min-h-[20rem] w-full items-center justify-center rounded-[6px] border border-border bg-card px-4 py-12"
      }
    >
      <div className="flex flex-col items-center text-center">
        <Card className="flex items-center gap-3 px-4 py-3">
          <span
            className="grid size-8 place-items-center rounded-[4px] bg-[#285943] text-white dark:bg-[#2E6B4F]"
            aria-hidden="true"
          >
            <FileSpreadsheet className="size-4" />
          </span>
          <span className="loading-cell-grid" role="status" aria-label={description}>
            <span className="sr-only">{description}</span>
            {Array.from({ length: 9 }, (_, cell) => (
              <span key={cell} data-loading-cell aria-hidden="true" />
            ))}
          </span>
        </Card>
        <p className="mt-3.5 text-sm font-semibold tracking-tight text-foreground" aria-hidden="true">
          {title}
        </p>
        <p className="mt-1 text-xs text-muted-foreground" aria-hidden="true">
          {description}
        </p>
      </div>
    </div>
  );
}
