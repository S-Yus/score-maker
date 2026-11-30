"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  ClipboardCopy,
  ClipboardPaste,
  Loader2,
  Save,
} from "lucide-react";
import {
  ApiRequestError,
  fetchQuantizedScore,
  saveEditedScore,
} from "@/lib/api";
import {
  DRUM_INSTRUMENTS_ORDER,
  type Articulation,
  type DrumInstrument,
  type JobState,
  type QuantizedMeasure,
  type QuantizedNote,
  type QuantizedScore,
  type TimeSignature,
} from "@/lib/types";

interface ScoreEditorProps {
  jobId: string;
  jobUpdatedAt: string;
  onScoreSaved: (updatedJob: JobState) => void;
  onError: (err: {
    code: string;
    message: string;
    hint?: string | null;
    retryable?: boolean;
  }) => void;
}

type NoteEditMode = "normal" | "ghost" | "accent";

const STEP_TOLERANCE = 0.05;

function getStepsForTimeSignature(ts: TimeSignature): number {
  return ts === "4/4" ? 16 : 12;
}

function getBeatGroupSize(ts: TimeSignature): number {
  return ts === "6/8" ? 3 : 4;
}

function getStepLabel(step: number, ts: TimeSignature): string {
  if (ts === "6/8") {
    const beat = Math.floor(step / 2) + 1;
    return step % 2 === 0 ? String(beat) : "&";
  }
  const sub = step % 4;
  if (sub === 0) return String(Math.floor(step / 4) + 1);
  if (sub === 1) return "e";
  if (sub === 2) return "&";
  return "a";
}

function sortMeasureNotes(notes: QuantizedNote[]): QuantizedNote[] {
  return [...notes].sort((a, b) => {
    if (a.position_16th !== b.position_16th) {
      return a.position_16th - b.position_16th;
    }
    return a.instrument.localeCompare(b.instrument);
  });
}

function createNoteForMode(
  instrument: DrumInstrument,
  step: number,
  mode: NoteEditMode,
): QuantizedNote {
  if (mode === "ghost") {
    return {
      position_16th: step,
      instrument,
      articulation: "ghost",
      is_ghost: true,
      velocity: 48,
      tuplet: "none",
    };
  }
  if (mode === "accent") {
    return {
      position_16th: step,
      instrument,
      articulation: "accent",
      is_ghost: false,
      velocity: 120,
      tuplet: "none",
    };
  }
  const articulation: Articulation =
    instrument === "hihat_open"
      ? "open"
      : instrument === "hihat_closed"
        ? "closed"
        : "normal";
  return {
    position_16th: step,
    instrument,
    articulation,
    is_ghost: false,
    velocity: 96,
    tuplet: "none",
  };
}

export function ScoreEditor({
  jobId,
  jobUpdatedAt,
  onScoreSaved,
  onError,
}: ScoreEditorProps) {
  const [score, setScore] = useState<QuantizedScore | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [savedNotice, setSavedNotice] = useState<boolean>(false);
  const [activeMeasureIdx, setActiveMeasureIdx] = useState<number>(0);
  const [noteMode, setNoteMode] = useState<NoteEditMode>("normal");
  const [copiedNotes, setCopiedNotes] = useState<QuantizedNote[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setIsLoading(true);
      try {
        const data = await fetchQuantizedScore(jobId);
        if (cancelled) return;
        setScore(data);
        setActiveMeasureIdx((prev) =>
          data.measures.length > 0 ? Math.min(prev, data.measures.length - 1) : 0,
        );
      } catch (err) {
        if (cancelled) return;
        if (err instanceof ApiRequestError) {
          onError(err.appError);
        } else {
          onError({
            code: "NETWORK_ERROR",
            message: "Could not load quantized score JSON for editing.",
            hint: "Check that the backend API is running.",
            retryable: true,
          });
        }
      } finally {
        if (!cancelled) setIsLoading(false);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [jobId, jobUpdatedAt, onError]);

  const currentMeasure: QuantizedMeasure | null =
    score && score.measures.length > 0
      ? (score.measures[activeMeasureIdx] ?? score.measures[0])
      : null;

  const activeTimeSignature: TimeSignature =
    currentMeasure?.time_signature ?? score?.time_signature ?? "4/4";
  const stepCount = getStepsForTimeSignature(activeTimeSignature);
  const beatGroupSize = getBeatGroupSize(activeTimeSignature);

  const tripletNotes = useMemo(() => {
    if (!currentMeasure) return [];
    return currentMeasure.notes.filter(
      (n) =>
        n.tuplet !== "none" ||
        Math.abs(n.position_16th - Math.round(n.position_16th)) > STEP_TOLERANCE,
    );
  }, [currentMeasure]);

  const findGridNote = useCallback(
    (instrument: DrumInstrument, step: number): QuantizedNote | undefined => {
      if (!currentMeasure) return undefined;
      return currentMeasure.notes.find(
        (n) =>
          n.instrument === instrument &&
          n.tuplet === "none" &&
          Math.abs(n.position_16th - step) <= STEP_TOLERANCE,
      );
    },
    [currentMeasure],
  );

  const handleToggleCell = useCallback(
    (instrument: DrumInstrument, step: number) => {
      setSavedNotice(false);
      setScore((prev) => {
        if (!prev) return prev;
        const nextMeasures = prev.measures.map((m, idx) => {
          if (idx !== activeMeasureIdx) return m;
          const existingIdx = m.notes.findIndex(
            (n) =>
              n.instrument === instrument &&
              n.tuplet === "none" &&
              Math.abs(n.position_16th - step) <= STEP_TOLERANCE,
          );
          let nextNotes: QuantizedNote[];
          if (existingIdx >= 0) {
            nextNotes = m.notes.filter((_, i) => i !== existingIdx);
          } else {
            nextNotes = sortMeasureNotes([
              ...m.notes,
              createNoteForMode(instrument, step, noteMode),
            ]);
          }
          return { ...m, notes: nextNotes };
        });
        return { ...prev, measures: nextMeasures };
      });
    },
    [activeMeasureIdx, noteMode],
  );

  const handleRemoveTripletNote = useCallback(
    (target: QuantizedNote) => {
      setSavedNotice(false);
      setScore((prev) => {
        if (!prev) return prev;
        const nextMeasures = prev.measures.map((m, idx) => {
          if (idx !== activeMeasureIdx) return m;
          return {
            ...m,
            notes: m.notes.filter((n) => n !== target),
          };
        });
        return { ...prev, measures: nextMeasures };
      });
    },
    [activeMeasureIdx],
  );

  const handleCopyBar = useCallback(() => {
    if (!currentMeasure) return;
    setCopiedNotes(currentMeasure.notes.map((n) => ({ ...n })));
  }, [currentMeasure]);

  const handlePasteBar = useCallback(() => {
    if (!copiedNotes) return;
    setSavedNotice(false);
    setScore((prev) => {
      if (!prev) return prev;
      const nextMeasures = prev.measures.map((m, idx) => {
        if (idx !== activeMeasureIdx) return m;
        return {
          ...m,
          notes: sortMeasureNotes(copiedNotes.map((n) => ({ ...n }))),
        };
      });
      return { ...prev, measures: nextMeasures };
    });
  }, [activeMeasureIdx, copiedNotes]);

  const handleSave = useCallback(async () => {
    if (!score) return;
    setIsSaving(true);
    setSavedNotice(false);
    try {
      const updatedJob = await saveEditedScore(jobId, score);
      setSavedNotice(true);
      onScoreSaved(updatedJob);
    } catch (err) {
      if (err instanceof ApiRequestError) {
        onError(err.appError);
      } else {
        onError({
          code: "NETWORK_ERROR",
          message: "Failed to save edited score.",
          hint: "Check that the backend server is reachable and try again.",
          retryable: true,
        });
      }
    } finally {
      setIsSaving(false);
    }
  }, [jobId, onError, onScoreSaved, score]);

  if (isLoading) {
    return (
      <section
        data-testid="score-editor-container"
        className="flex min-h-[420px] items-center justify-center rounded-2xl border border-slate-200 bg-white p-8 text-sm text-slate-500 shadow-xs"
      >
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" />
        Loading interactive drum grid...
      </section>
    );
  }

  if (!score || !currentMeasure) {
    return (
      <section
        data-testid="score-editor-container"
        className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 shadow-xs"
      >
        No quantized measures are available to edit.
      </section>
    );
  }

  return (
    <section
      data-testid="score-editor-container"
      aria-label="Interactive drum score editor"
      className="flex flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs"
    >
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/80 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center rounded-lg border border-slate-200 bg-white p-0.5 shadow-2xs">
            <button
              type="button"
              onClick={() => setActiveMeasureIdx((i) => Math.max(0, i - 1))}
              disabled={activeMeasureIdx <= 0}
              data-testid="editor-prev-measure"
              aria-label="Previous measure"
              className="rounded-md p-1.5 text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span
              data-testid="editor-measure-indicator"
              className="min-w-[6.5rem] px-2 text-center font-mono text-xs font-semibold tabular-nums text-slate-800"
            >
              Bar {currentMeasure.measure_number} / {score.measures.length}
            </span>
            <button
              type="button"
              onClick={() =>
                setActiveMeasureIdx((i) =>
                  Math.min(score.measures.length - 1, i + 1),
                )
              }
              disabled={activeMeasureIdx >= score.measures.length - 1}
              data-testid="editor-next-measure"
              aria-label="Next measure"
              className="rounded-md p-1.5 text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>

          <button
            type="button"
            onClick={handleCopyBar}
            data-testid="editor-copy-bar"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100"
          >
            <ClipboardCopy className="h-3.5 w-3.5" />
            Copy Bar
          </button>

          <button
            type="button"
            onClick={handlePasteBar}
            disabled={!copiedNotes}
            data-testid="editor-paste-bar"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <ClipboardPaste className="h-3.5 w-3.5" />
            Paste Bar
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Mode Toggle */}
          <div
            role="group"
            aria-label="Note articulation mode"
            className="flex items-center rounded-lg border border-slate-200 bg-white p-0.5 shadow-2xs"
          >
            {(["normal", "ghost", "accent"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setNoteMode(mode)}
                data-testid={`editor-mode-${mode}`}
                className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition ${
                  noteMode === mode
                    ? "bg-slate-900 text-white"
                    : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                {mode}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleSave}
            disabled={isSaving}
            data-testid="save-score-button"
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-2xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-indigo-300"
          >
            {isSaving ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Save className="h-3.5 w-3.5" />
            )}
            {isSaving ? "Saving..." : "Save & Export PDF"}
          </button>
        </div>
      </div>

      {/* Saved Confirmation */}
      {savedNotice ? (
        <div
          data-testid="save-score-confirmation"
          className="flex items-center gap-2 border-b border-emerald-200 bg-emerald-50 px-4 py-2 text-xs font-medium text-emerald-800"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>
            Score saved and re-engraved. PDF, MIDI, and MusicXML exports are
            updated.
          </span>
        </div>
      ) : null}

      {/* Measure Pill Strip */}
      <div className="flex items-center gap-1.5 overflow-x-auto border-b border-slate-200 bg-white px-4 py-2.5">
        {score.measures.map((m, idx) => (
          <button
            key={m.measure_number}
            type="button"
            onClick={() => setActiveMeasureIdx(idx)}
            data-testid={`editor-measure-pill-${m.measure_number}`}
            className={`shrink-0 rounded-md px-2.5 py-1 font-mono text-xs font-medium tabular-nums transition ${
              idx === activeMeasureIdx
                ? "bg-indigo-600 text-white shadow-2xs"
                : "border border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
            }`}
          >
            {m.measure_number}
          </button>
        ))}
      </div>

      {/* 16th-Note Step Grid */}
      <div className="overflow-x-auto p-4">
        <div className="min-w-[560px]">
          {/* Step Header */}
          <div className="mb-1.5 grid grid-cols-[110px_1fr] items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Instrument
            </span>
            <div
              className="grid gap-1"
              style={{
                gridTemplateColumns: `repeat(${stepCount}, minmax(0, 1fr))`,
              }}
            >
              {Array.from({ length: stepCount }, (_, step) => {
                const isBeatStart = step % beatGroupSize === 0;
                return (
                  <div
                    key={step}
                    className={`text-center font-mono text-[11px] ${
                      isBeatStart
                        ? "font-bold text-slate-800"
                        : "font-normal text-slate-400"
                    }`}
                  >
                    {getStepLabel(step, activeTimeSignature)}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Instrument Rows */}
          <div className="space-y-1">
            {DRUM_INSTRUMENTS_ORDER.map((inst) => (
              <div
                key={inst.id}
                className="grid grid-cols-[110px_1fr] items-center gap-2"
              >
                <span
                  title={inst.label}
                  className="truncate text-xs font-medium text-slate-700"
                >
                  {inst.shortLabel}
                </span>
                <div
                  className="grid gap-1"
                  style={{
                    gridTemplateColumns: `repeat(${stepCount}, minmax(0, 1fr))`,
                  }}
                >
                  {Array.from({ length: stepCount }, (_, step) => {
                    const note = findGridNote(inst.id, step);
                    const isBeatStart = step % beatGroupSize === 0;
                    const isGhost = note?.is_ghost || note?.articulation === "ghost";
                    const isAccent = note?.articulation === "accent";

                    return (
                      <button
                        key={step}
                        type="button"
                        onClick={() => handleToggleCell(inst.id, step)}
                        data-testid={`grid-cell-${inst.id}-${step}`}
                        aria-label={`${inst.label} step ${step + 1}${note ? " active" : ""}`}
                        aria-pressed={Boolean(note)}
                        className={`flex h-7 items-center justify-center rounded border text-[10px] font-bold transition ${
                          note
                            ? isGhost
                              ? "border-indigo-300 bg-indigo-100 text-indigo-800"
                              : isAccent
                                ? "border-amber-500 bg-amber-500 text-white"
                                : "border-indigo-600 bg-indigo-600 text-white"
                            : isBeatStart
                              ? "border-slate-300 bg-slate-100/90 hover:border-slate-400 hover:bg-slate-200/70"
                              : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                        }`}
                      >
                        {note ? (isGhost ? "g" : isAccent ? ">" : "●") : ""}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Existing Triplet / Tuplet Notes */}
      {tripletNotes.length > 0 ? (
        <div
          data-testid="editor-triplet-notes"
          className="border-t border-slate-200 bg-slate-50/70 px-4 py-3"
        >
          <p className="mb-2 text-xs font-semibold text-slate-600">
            Triplet / Off-Grid Notes in Bar {currentMeasure.measure_number} (click
            to remove)
          </p>
          <div className="flex flex-wrap gap-1.5">
            {tripletNotes.map((note, idx) => (
              <button
                key={`${note.instrument}-${note.position_16th}-${idx}`}
                type="button"
                onClick={() => handleRemoveTripletNote(note)}
                className="inline-flex items-center gap-1 rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 font-mono text-[11px] text-indigo-800 transition hover:bg-rose-50 hover:border-rose-200 hover:text-rose-800"
              >
                <span>{note.instrument}</span>
                <span>@{note.position_16th.toFixed(2)}</span>
                <span>×</span>
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
