import { Component, type ErrorInfo, type ReactNode } from "react";
import { Bug, RotateCw } from "lucide-react";

import { translate } from "../app/i18n";
import { recordClientError, reportIssueToGitHub } from "../lib/bugReport";

interface AppErrorBoundaryProps {
  children: ReactNode;
}

interface AppErrorBoundaryState {
  hasError: boolean;
  message: string;
  stack: string;
}

export class AppErrorBoundary extends Component<AppErrorBoundaryProps, AppErrorBoundaryState> {
  state: AppErrorBoundaryState = {
    hasError: false,
    message: "",
    stack: "",
  };

  static getDerivedStateFromError(error: Error): AppErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || "Unexpected rendering error",
      stack: error?.stack || "",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    const combinedStack = [error?.stack || "", info?.componentStack || ""]
      .filter(Boolean)
      .join("\n");
    this.setState({ stack: combinedStack });
    recordClientError({
      source: "react",
      title: "React ErrorBoundary",
      message: error?.message || "Unexpected rendering error",
      stack: combinedStack,
    });
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }
    return (
      <div className="flex min-h-screen items-center justify-center bg-background p-6 text-foreground">
        <div className="w-full max-w-lg space-y-4 rounded-2xl border border-separator bg-surface p-6 shadow-sm">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-danger/10 text-danger">
              <Bug className="h-5 w-5" />
            </div>
            <div className="min-w-0 space-y-1">
              <h1 className="text-base font-semibold">{translate("errorBoundaryTitle")}</h1>
              <p className="text-xs leading-relaxed text-muted">
                {translate("errorBoundaryDesc")}
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-separator bg-surface-secondary/60 p-3 font-mono text-xs text-foreground break-words">
            {this.state.message}
          </div>

          {this.state.stack && (
            <details className="rounded-xl border border-separator bg-surface-secondary/40 p-3 text-xs">
              <summary className="cursor-pointer font-medium text-muted">Stack trace</summary>
              <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap break-all font-mono text-[11px] text-muted">
                {this.state.stack}
              </pre>
            </details>
          )}

          <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-separator bg-surface-secondary px-3.5 text-xs font-medium text-foreground transition-colors hover:bg-surface-secondary/80"
            >
              <RotateCw className="h-3.5 w-3.5" />
              {translate("errorBoundaryReload")}
            </button>
            <button
              type="button"
              onClick={() => {
                void reportIssueToGitHub({
                  source: "react",
                  title: "UI Crash",
                  message: this.state.message,
                  stack: this.state.stack,
                });
              }}
              className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-danger px-3.5 text-xs font-medium text-white transition-opacity hover:opacity-90"
            >
              <Bug className="h-3.5 w-3.5" />
              {translate("navBarReportBug")}
            </button>
          </div>
        </div>
      </div>
    );
  }
}
