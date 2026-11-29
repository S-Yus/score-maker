"use client";

import { AlertCircle, RotateCcw } from "lucide-react";
import type { AppError } from "@/lib/types";

interface ErrorBannerProps {
  error: AppError;
  onReset: () => void;
  resetLabel?: string;
}

export function ErrorBanner({
  error,
  onReset,
  resetLabel = "Reset & Try Again",
}: ErrorBannerProps) {
  return (
    <div
      role="alert"
      data-testid="error-banner"
      className="rounded-xl border border-rose-200 bg-rose-50/90 p-4 text-rose-950 shadow-xs"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex items-start gap-3">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-sm font-semibold text-rose-950">
                {error.message}
              </p>
              <span className="rounded bg-rose-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-rose-700">
                {error.code}
              </span>
            </div>
            {error.hint ? (
              <p className="text-sm text-rose-800">{error.hint}</p>
            ) : null}
            {error.detail ? (
              <p className="font-mono text-xs text-rose-700/90">
                {error.detail}
              </p>
            ) : null}
          </div>
        </div>
        <button
          type="button"
          onClick={onReset}
          data-testid="error-reset-button"
          className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 transition hover:bg-rose-100/70 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-rose-600"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          {resetLabel}
        </button>
      </div>
    </div>
  );
}
