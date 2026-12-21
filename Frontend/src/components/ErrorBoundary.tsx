import React, { Component, ErrorInfo, ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { isChunkLoadError } from "@/lib/lazyWithRetry";

interface Props {
  children: ReactNode;
  fallbackTitle?: string;
  onReset?: () => void;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("Uncaught error caught by ErrorBoundary:", error, errorInfo);
  }

  public handleReset = () => {
    this.setState({ hasError: false, error: null });
    if (this.props.onReset) {
      this.props.onReset();
    }
  };

  public render() {
    if (this.state.hasError) {
      const isChunkError = isChunkLoadError(this.state.error);

      return (
        <div className="my-4 w-full space-y-4 rounded-lg border border-destructive/40 bg-card p-5 sm:p-6" role="alert">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-destructive/10 text-destructive flex items-center justify-center border border-destructive/20 shrink-0">
              <AlertTriangle className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-base font-bold text-foreground">
                {isChunkError ? "Page assets could not load" : (this.props.fallbackTitle ? `${this.props.fallbackTitle} could not load` : "This section could not load")}
              </h3>
              <p className="text-xs text-muted-foreground mt-0.5">
                {isChunkError
                  ? "Check your connection and reload to try again."
                  : "An unexpected interface error occurred. You can safely retry or switch to another tab."}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 pt-1">
            {isChunkError ? (
              <Button
                size="sm"
                onClick={() => window.location.reload()}
                className="gap-1.5 text-xs h-8 cursor-pointer bg-primary text-primary-foreground font-semibold"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Reload Page</span>
              </Button>
            ) : (
              <Button
                size="sm"
                variant="outline"
                onClick={this.handleReset}
                className="gap-1.5 text-xs h-8 cursor-pointer"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Retry Module</span>
              </Button>
            )}
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

