"use client";

import { useEffect, useState } from "react";
import { Download, RefreshCw, Sliders } from "lucide-react";
import {
  QUANTIZE_OPTIONS,
  TIME_SIGNATURE_OPTIONS,
  type JobState,
  type QuantizeResolution,
  type RerenderRequest,
  type TimeSignature,
} from "@/lib/types";
import {
  getScoreMidiUrl,
  getScoreMusicXmlUrl,
  getScorePdfUrl,
} from "@/lib/api";

interface ScoreControlsProps {
  job: JobState;
  isRerendering: boolean;
  onRerender: (payload: RerenderRequest) => void;
}

export function ScoreControls({
  job,
  isRerendering,
  onRerender,
}: ScoreControlsProps) {
  const [bpm, setBpm] = useState<string>(
    job.applied_bpm != null
      ? String(job.applied_bpm)
      : job.detected_bpm != null
        ? String(job.detected_bpm)
        : "120",
  );
  const [timeSignature, setTimeSignature] = useState<TimeSignature>(
    job.applied_time_signature ?? job.detected_time_signature ?? "4/4",
  );
  const [quantizeResolution, setQuantizeResolution] =
    useState<QuantizeResolution>(
      job.quantize_resolution ?? "mixed_16th_triplet",
    );
  const [useRepeatBars, setUseRepeatBars] = useState<boolean>(
    job.use_repeat_bars ?? true,
  );

  useEffect(() => {
    const nextBpm = job.applied_bpm ?? job.detected_bpm;
    if (nextBpm != null) {
      setBpm(String(nextBpm));
    }
    if (job.applied_time_signature ?? job.detected_time_signature) {
      setTimeSignature(
        (job.applied_time_signature ??
          job.detected_time_signature) as TimeSignature,
      );
    }
    if (job.quantize_resolution) {
      setQuantizeResolution(job.quantize_resolution);
    }
    if (typeof job.use_repeat_bars === "boolean") {
      setUseRepeatBars(job.use_repeat_bars);
    }
  }, [
    job.applied_bpm,
    job.detected_bpm,
    job.applied_time_signature,
    job.detected_time_signature,
    job.quantize_resolution,
    job.use_repeat_bars,
  ]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parsedBpm = Number(bpm);
    onRerender({
      bpm: Number.isFinite(parsedBpm) && parsedBpm > 20 ? parsedBpm : null,
      time_signature: timeSignature,
      quantize_resolution: quantizeResolution,
      use_repeat_bars: useRepeatBars,
    });
  };

  const pdfUrl = getScorePdfUrl(job.job_id, job.updated_at);
  const midiUrl = getScoreMidiUrl(job.job_id);
  const musicXmlUrl = getScoreMusicXmlUrl(job.job_id);

  return (
    <aside className="flex flex-col gap-5">
      {/* Detected & Applied Metadata */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Detected Tempo & Meter
        </h3>
        <dl className="mt-3 grid grid-cols-2 gap-3">
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3">
            <dt className="text-xs text-slate-500">Detected BPM</dt>
            <dd
              data-testid="detected-bpm"
              className="mt-0.5 font-mono text-lg font-semibold tabular-nums text-slate-900"
            >
              {job.detected_bpm != null ? job.detected_bpm.toFixed(1) : "—"}
            </dd>
          </div>
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3">
            <dt className="text-xs text-slate-500">Detected Meter</dt>
            <dd
              data-testid="detected-time-signature"
              className="mt-0.5 font-mono text-lg font-semibold text-slate-900"
            >
              {job.detected_time_signature ?? "—"}
            </dd>
          </div>
        </dl>
      </div>

      {/* Interactive Re-render Controls */}
      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs"
      >
        <div className="mb-4 flex items-center gap-2">
          <Sliders className="h-4 w-4 text-slate-500" />
          <h3 className="text-sm font-semibold text-slate-900">
            Engraving & Quantize Controls
          </h3>
        </div>

        <div className="space-y-4">
          <div>
            <label
              htmlFor="rerender-bpm"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Tempo (BPM)
            </label>
            <input
              id="rerender-bpm"
              type="number"
              min={20}
              max={300}
              step="0.5"
              value={bpm}
              onChange={(e) => setBpm(e.target.value)}
              data-testid="rerender-bpm-input"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            />
          </div>

          <div>
            <label
              htmlFor="rerender-time-signature"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Time Signature
            </label>
            <select
              id="rerender-time-signature"
              value={timeSignature}
              onChange={(e) =>
                setTimeSignature(e.target.value as TimeSignature)
              }
              data-testid="rerender-time-signature-select"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            >
              {TIME_SIGNATURE_OPTIONS.map((ts) => (
                <option key={ts} value={ts}>
                  {ts}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="rerender-quantize"
              className="mb-1.5 block text-xs font-medium text-slate-700"
            >
              Quantize Resolution
            </label>
            <select
              id="rerender-quantize"
              value={quantizeResolution}
              onChange={(e) =>
                setQuantizeResolution(e.target.value as QuantizeResolution)
              }
              data-testid="rerender-quantize-select"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
            >
              {QUANTIZE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          <label
            htmlFor="rerender-repeat-bars"
            className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5 text-sm text-slate-700"
          >
            <input
              id="rerender-repeat-bars"
              type="checkbox"
              checked={useRepeatBars}
              onChange={(e) => setUseRepeatBars(e.target.checked)}
              data-testid="rerender-repeat-bars-checkbox"
              className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>
              Repeat bars (<span className="font-mono">%</span>)
            </span>
          </label>
        </div>

        <button
          type="submit"
          disabled={isRerendering}
          data-testid="rerender-button"
          className="mt-5 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-indigo-300"
        >
          <RefreshCw
            className={`h-4 w-4 ${isRerendering ? "animate-spin" : ""}`}
          />
          {isRerendering ? "Re-rendering..." : "Re-render Score"}
        </button>
      </form>

      {/* Export / Download Links */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="mb-3 text-sm font-semibold text-slate-900">
          Export Score
        </h3>
        <div className="flex flex-col gap-2.5">
          <a
            href={pdfUrl}
            download="drum-score.pdf"
            data-testid="download-pdf"
            className="inline-flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm font-medium text-slate-800 transition hover:border-slate-300 hover:bg-slate-100"
          >
            <span>Drum Sheet Music (PDF)</span>
            <Download className="h-4 w-4 text-slate-500" />
          </a>
          <a
            href={midiUrl}
            download="drum-score.mid"
            data-testid="download-midi"
            className="inline-flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm font-medium text-slate-800 transition hover:border-slate-300 hover:bg-slate-100"
          >
            <span>Quantized MIDI (.mid)</span>
            <Download className="h-4 w-4 text-slate-500" />
          </a>
          <a
            href={musicXmlUrl}
            download="drum-score.musicxml"
            data-testid="download-musicxml"
            className="inline-flex items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm font-medium text-slate-800 transition hover:border-slate-300 hover:bg-slate-100"
          >
            <span>MusicXML (.musicxml)</span>
            <Download className="h-4 w-4 text-slate-500" />
          </a>
        </div>
      </div>
    </aside>
  );
}
