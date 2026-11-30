"use client";

import { useCallback, useEffect, useState } from "react";
import { Disc3, Plus } from "lucide-react";
import {
  ApiRequestError,
  createJob,
  getJob,
  getScorePdfUrl,
  rerenderJob,
} from "@/lib/api";
import type {
  AppError,
  JobState,
  QuantizeResolution,
  RerenderRequest,
  TimeSignature,
} from "@/lib/types";
import { validateAudioFile } from "@/lib/validation";
import { ErrorBanner } from "./ErrorBanner";
import { PdfPreview } from "./PdfPreview";
import { ProgressTracker } from "./ProgressTracker";
import { ScoreControls } from "./ScoreControls";
import { ScoreEditor } from "./ScoreEditor";
import { UploadPanel } from "./UploadPanel";

const ACTIVE_STATUSES = new Set([
  "queued",
  "separating",
  "transcribing",
  "engraving",
]);

const POLL_INTERVAL_MS = 1000;

export function StudioWorkspace() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [bpm, setBpm] = useState<string>("");
  const [timeSignature, setTimeSignature] = useState<"" | TimeSignature>("");
  const [quantizeResolution, setQuantizeResolution] =
    useState<QuantizeResolution>("mixed_16th_triplet");
  const [useRepeatBars, setUseRepeatBars] = useState<boolean>(true);

  const [job, setJob] = useState<JobState | null>(null);
  const [error, setError] = useState<AppError | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isRerendering, setIsRerendering] = useState<boolean>(false);
  const [activeOutputTab, setActiveOutputTab] = useState<"preview" | "editor">(
    "preview",
  );

  const handleFileSelect = useCallback((file: File | null) => {
    setError(null);
    if (!file) {
      setSelectedFile(null);
      return;
    }
    const validationError = validateAudioFile(file);
    if (validationError) {
      setSelectedFile(null);
      setError(validationError);
      return;
    }
    setSelectedFile(file);
  }, []);

  const handleReset = useCallback(() => {
    setJob(null);
    setError(null);
    setSelectedFile(null);
    setIsSubmitting(false);
    setIsRerendering(false);
  }, []);

  const handleSubmit = useCallback(async () => {
    if (!selectedFile) return;

    const validationError = validateAudioFile(selectedFile);
    if (validationError) {
      setError(validationError);
      return;
    }

    const parsedBpm = bpm.trim() ? Number(bpm) : null;
    if (
      parsedBpm != null &&
      (!Number.isFinite(parsedBpm) || parsedBpm <= 20 || parsedBpm > 300)
    ) {
      setError({
        code: "VALIDATION_ERROR",
        message: "Tempo (BPM) must be between 20 and 300.",
        hint: "Leave BPM blank to auto-detect, or enter a value like 120.",
        retryable: true,
      });
      return;
    }

    setError(null);
    setIsSubmitting(true);
    try {
      const created = await createJob({
        file: selectedFile,
        bpm: parsedBpm,
        time_signature: timeSignature || null,
        quantize_resolution: quantizeResolution,
        use_repeat_bars: useRepeatBars,
      });
      setJob(created);
    } catch (err) {
      if (err instanceof ApiRequestError) {
        setError(err.appError);
      } else {
        setError({
          code: "NETWORK_ERROR",
          message: "Could not reach the transcription server.",
          hint: "Check that the backend API is running and accessible.",
          retryable: true,
        });
      }
    } finally {
      setIsSubmitting(false);
    }
  }, [selectedFile, bpm, timeSignature, quantizeResolution, useRepeatBars]);

  const handleRerender = useCallback(
    async (payload: RerenderRequest) => {
      if (!job) return;
      setError(null);
      setIsRerendering(true);
      try {
        const updated = await rerenderJob(job.job_id, payload);
        setJob(updated);
      } catch (err) {
        if (err instanceof ApiRequestError) {
          setError(err.appError);
        } else {
          setError({
            code: "NETWORK_ERROR",
            message: "Failed to trigger score re-render.",
            hint: "Please try again once the backend server is reachable.",
            retryable: true,
          });
        }
      } finally {
        setIsRerendering(false);
      }
    },
    [job],
  );

  // Poll job status while active
  useEffect(() => {
    if (!job || !ACTIVE_STATUSES.has(job.status)) {
      return;
    }

    let cancelled = false;
    const timer = setInterval(async () => {
      try {
        const latest = await getJob(job.job_id);
        if (cancelled) return;
        setJob(latest);
        if (latest.status === "failed" && latest.error) {
          setError(latest.error);
        }
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiRequestError) {
          setError(err.appError);
        }
      }
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [job]);

  const activeError =
    error ??
    (job?.status === "failed"
      ? (job.error ?? {
          code: "INTERNAL_ERROR",
          message: "Transcription job failed.",
          hint: "Try another audio file or adjust your settings.",
          retryable: true,
        })
      : null);

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Studio Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-white shadow-xs">
              <Disc3 className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900">
                Drum Score Maker
              </h1>
              <p className="hidden text-xs text-slate-500 sm:block">
                Audio stem separation · drum transcription · engraved sheet
                music
              </p>
            </div>
          </div>

          {job ? (
            <button
              type="button"
              onClick={handleReset}
              data-testid="new-job-button"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50"
            >
              <Plus className="h-3.5 w-3.5" />
              New Transcription
            </button>
          ) : null}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto flex max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-8">
        {activeError ? (
          <ErrorBanner error={activeError} onReset={handleReset} />
        ) : null}

        {!job ? (
          <div className="mx-auto w-full max-w-3xl">
            <UploadPanel
              selectedFile={selectedFile}
              bpm={bpm}
              timeSignature={timeSignature}
              quantizeResolution={quantizeResolution}
              useRepeatBars={useRepeatBars}
              isSubmitting={isSubmitting}
              onFileSelect={handleFileSelect}
              onBpmChange={setBpm}
              onTimeSignatureChange={setTimeSignature}
              onQuantizeResolutionChange={setQuantizeResolution}
              onUseRepeatBarsChange={setUseRepeatBars}
              onSubmit={handleSubmit}
            />
          </div>
        ) : (
          <>
            <ProgressTracker job={job} />

            {job.status === "done" ? (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <div className="flex flex-col gap-3 lg:col-span-8">
                  <div
                    role="tablist"
                    aria-label="Score output views"
                    className="inline-flex w-fit items-center rounded-xl border border-slate-200 bg-white p-1 shadow-2xs"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeOutputTab === "preview"}
                      onClick={() => setActiveOutputTab("preview")}
                      data-testid="tab-preview"
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                        activeOutputTab === "preview"
                          ? "bg-slate-900 text-white"
                          : "text-slate-600 hover:bg-slate-100"
                      }`}
                    >
                      PDF Score Preview
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeOutputTab === "editor"}
                      onClick={() => setActiveOutputTab("editor")}
                      data-testid="tab-editor"
                      className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                        activeOutputTab === "editor"
                          ? "bg-slate-900 text-white"
                          : "text-slate-600 hover:bg-slate-100"
                      }`}
                    >
                      Interactive Step Editor
                    </button>
                  </div>

                  {activeOutputTab === "preview" ? (
                    <PdfPreview
                      pdfUrl={getScorePdfUrl(job.job_id, job.updated_at)}
                      filename={job.filename}
                    />
                  ) : (
                    <ScoreEditor
                      jobId={job.job_id}
                      jobUpdatedAt={job.updated_at}
                      onScoreSaved={(updatedJob) => setJob(updatedJob)}
                      onError={(appErr) => setError(appErr)}
                    />
                  )}
                </div>
                <div className="lg:col-span-4">
                  <ScoreControls
                    job={job}
                    isRerendering={isRerendering}
                    onRerender={handleRerender}
                  />
                </div>
              </div>
            ) : null}
          </>
        )}
      </main>
    </div>
  );
}
