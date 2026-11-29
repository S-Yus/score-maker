"use client";

import { useRef, useState } from "react";
import { FileAudio, SlidersHorizontal, UploadCloud, X } from "lucide-react";
import {
  QUANTIZE_OPTIONS,
  TIME_SIGNATURE_OPTIONS,
  type QuantizeResolution,
  type TimeSignature,
} from "@/lib/types";
import { formatFileSize } from "@/lib/validation";

interface UploadPanelProps {
  selectedFile: File | null;
  bpm: string;
  timeSignature: "" | TimeSignature;
  quantizeResolution: QuantizeResolution;
  useRepeatBars: boolean;
  isSubmitting: boolean;
  onFileSelect: (file: File | null) => void;
  onBpmChange: (value: string) => void;
  onTimeSignatureChange: (value: "" | TimeSignature) => void;
  onQuantizeResolutionChange: (value: QuantizeResolution) => void;
  onUseRepeatBarsChange: (value: boolean) => void;
  onSubmit: () => void;
}

export function UploadPanel({
  selectedFile,
  bpm,
  timeSignature,
  quantizeResolution,
  useRepeatBars,
  isSubmitting,
  onFileSelect,
  onBpmChange,
  onTimeSignatureChange,
  onQuantizeResolutionChange,
  onUseRepeatBarsChange,
  onSubmit,
}: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    if (file) {
      onFileSelect(file);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    onFileSelect(file);
    e.target.value = "";
  };

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile || isSubmitting) return;
    onSubmit();
  };

  return (
    <form
      onSubmit={handleFormSubmit}
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs sm:p-8"
    >
      <div className="mb-6 flex flex-col gap-1">
        <h2 className="text-lg font-semibold tracking-tight text-slate-900">
          Upload Band or Drum Audio
        </h2>
        <p className="text-sm text-slate-500">
          Supports MP3, WAV, and FLAC up to 6 minutes (max 150 MB). Full band
          mixes are automatically separated before transcription.
        </p>
      </div>

      {/* Drag and drop zone */}
      <div
        data-testid="upload-dropzone"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        className={`group relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
          isDragging
            ? "border-indigo-500 bg-indigo-50/60"
            : selectedFile
              ? "border-emerald-300 bg-emerald-50/30 hover:border-emerald-400"
              : "border-slate-300 bg-slate-50/70 hover:border-slate-400 hover:bg-slate-100/60"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp3,.wav,.flac,audio/mpeg,audio/wav,audio/flac"
          onChange={handleFileInputChange}
          data-testid="file-input"
          className="sr-only"
          aria-label="Audio file upload"
        />

        {selectedFile ? (
          <div className="flex w-full max-w-md items-center justify-between gap-3 rounded-lg border border-emerald-200 bg-white px-4 py-3 text-left shadow-2xs">
            <div className="flex min-w-0 items-center gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-emerald-100 text-emerald-700">
                <FileAudio className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <p
                  data-testid="selected-filename"
                  className="truncate text-sm font-medium text-slate-900"
                >
                  {selectedFile.name}
                </p>
                <p className="font-mono text-xs text-slate-500">
                  {formatFileSize(selectedFile.size)}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onFileSelect(null);
              }}
              aria-label="Remove selected file"
              className="rounded-md p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <>
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-slate-200/70 text-slate-600 transition group-hover:bg-slate-200">
              <UploadCloud className="h-6 w-6" />
            </div>
            <p className="text-sm font-medium text-slate-800">
              Drag & drop your audio file here, or{" "}
              <span className="text-indigo-600 underline decoration-indigo-300 underline-offset-2">
                browse
              </span>
            </p>
            <p className="mt-1 font-mono text-xs text-slate-500">
              .MP3 · .WAV · .FLAC · MAX 6:00 · MAX 150 MB
            </p>
          </>
        )}
      </div>

      {/* Optional Initial Studio Settings */}
      <div className="mt-6 rounded-xl border border-slate-200/90 bg-slate-50/60 p-4 sm:p-5">
        <div className="mb-4 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
          <SlidersHorizontal className="h-3.5 w-3.5" />
          <span>Initial Transcription Options (Optional)</span>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <label
              htmlFor="initial-bpm"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Tempo (BPM)
            </label>
            <input
              id="initial-bpm"
              type="number"
              min={20}
              max={300}
              step="0.5"
              placeholder="Auto-detect"
              value={bpm}
              onChange={(e) => onBpmChange(e.target.value)}
              data-testid="initial-bpm-input"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 placeholder:font-sans placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          <div>
            <label
              htmlFor="initial-time-signature"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Time Signature
            </label>
            <select
              id="initial-time-signature"
              value={timeSignature}
              onChange={(e) =>
                onTimeSignatureChange(e.target.value as "" | TimeSignature)
              }
              data-testid="initial-time-signature-select"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            >
              <option value="">Auto-detect</option>
              {TIME_SIGNATURE_OPTIONS.map((ts) => (
                <option key={ts} value={ts}>
                  {ts}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="initial-quantize"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Quantize Grid
            </label>
            <select
              id="initial-quantize"
              value={quantizeResolution}
              onChange={(e) =>
                onQuantizeResolutionChange(e.target.value as QuantizeResolution)
              }
              data-testid="initial-quantize-select"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            >
              {QUANTIZE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 flex items-center justify-between gap-4 border-t border-slate-200/80 pt-3">
          <label
            htmlFor="initial-repeat-bars"
            className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-700"
          >
            <input
              id="initial-repeat-bars"
              type="checkbox"
              checked={useRepeatBars}
              onChange={(e) => onUseRepeatBarsChange(e.target.checked)}
              data-testid="initial-repeat-bars-checkbox"
              className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>
              Use repeat bar symbols (<span className="font-mono">%</span>) for
              identical consecutive measures
            </span>
          </label>
        </div>
      </div>

      <div className="mt-6 flex items-center justify-end">
        <button
          type="submit"
          disabled={!selectedFile || isSubmitting}
          data-testid="submit-button"
          className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 px-6 py-3 text-sm font-semibold text-white shadow-xs transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-500 sm:w-auto"
        >
          {isSubmitting ? "Uploading & Queuing..." : "Transcribe Drum Score"}
        </button>
      </div>
    </form>
  );
}
