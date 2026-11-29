"use client";

import { Check, Loader2, XCircle } from "lucide-react";
import { PIPELINE_STAGES, type JobState } from "@/lib/types";
import { formatDuration } from "@/lib/validation";

interface ProgressTrackerProps {
  job: JobState;
}

const STAGE_ORDER: Record<string, number> = {
  queued: 0,
  separating: 1,
  transcribing: 2,
  engraving: 3,
  done: 4,
};

export function ProgressTracker({ job }: ProgressTrackerProps) {
  const currentIdx = STAGE_ORDER[job.status] ?? 0;
  const isFailed = job.status === "failed";
  const isDone = job.status === "done";
  const clampedPct = Math.max(0, Math.min(100, Math.round(job.progress_pct)));

  return (
    <section
      aria-label="Transcription progress"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <span
              data-testid="progress-status"
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold capitalize ${
                isFailed
                  ? "bg-rose-100 text-rose-800"
                  : isDone
                    ? "bg-emerald-100 text-emerald-800"
                    : "bg-indigo-100 text-indigo-800"
              }`}
            >
              {!isDone && !isFailed ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : null}
              {job.status}
            </span>
            {job.filename ? (
              <span className="truncate text-sm font-medium text-slate-800">
                {job.filename}
              </span>
            ) : null}
            {job.duration_sec != null ? (
              <span className="font-mono text-xs text-slate-500">
                {formatDuration(job.duration_sec)}
              </span>
            ) : null}
          </div>
          <p
            data-testid="stage-message"
            className="mt-1.5 text-sm text-slate-600"
          >
            {job.stage_message || "Processing audio..."}
          </p>
        </div>

        <div className="flex items-baseline gap-1 self-end sm:self-center">
          <span
            data-testid="progress-percentage"
            className="font-mono text-2xl font-semibold tabular-nums text-slate-900"
          >
            {clampedPct}%
          </span>
        </div>
      </div>

      {/* Progress bar */}
      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={clampedPct}
        data-testid="progress-bar"
        className="mt-4 h-2 w-full overflow-hidden rounded-full bg-slate-100"
      >
        <div
          className={`h-full rounded-full transition-all duration-300 ${
            isFailed
              ? "bg-rose-500"
              : isDone
                ? "bg-emerald-500"
                : "bg-indigo-600"
          }`}
          style={{ width: `${clampedPct}%` }}
        />
      </div>

      {/* Stage-by-stage stepper */}
      <ol className="mt-5 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
        {PIPELINE_STAGES.map((stage, idx) => {
          const isCompleted = !isFailed && (isDone || idx < currentIdx);
          const isActive = !isFailed && !isDone && idx === currentIdx;
          const isStageFailed = isFailed && idx === currentIdx;

          return (
            <li
              key={stage.key}
              data-testid={`stage-step-${stage.key}`}
              className={`flex items-center gap-2.5 rounded-xl border px-3 py-2.5 transition ${
                isStageFailed
                  ? "border-rose-200 bg-rose-50/80 text-rose-900"
                  : isActive
                    ? "border-indigo-200 bg-indigo-50/70 text-indigo-950"
                    : isCompleted
                      ? "border-emerald-200/80 bg-emerald-50/40 text-emerald-950"
                      : "border-slate-200/80 bg-slate-50/60 text-slate-400"
              }`}
            >
              <span
                className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${
                  isStageFailed
                    ? "bg-rose-600 text-white"
                    : isCompleted
                      ? "bg-emerald-600 text-white"
                      : isActive
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-200 text-slate-500"
                }`}
              >
                {isStageFailed ? (
                  <XCircle className="h-3.5 w-3.5" />
                ) : isCompleted ? (
                  <Check className="h-3.5 w-3.5" />
                ) : (
                  idx + 1
                )}
              </span>
              <div className="min-w-0">
                <p className="truncate text-xs font-semibold">{stage.label}</p>
                <p className="hidden truncate text-[11px] opacity-75 lg:block">
                  {stage.description}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
