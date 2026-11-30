import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ScoreEditor } from "../ScoreEditor";
import type { JobState, QuantizedScore } from "@/lib/types";

function makeSampleScore(): QuantizedScore {
  return {
    version: "1.0",
    title: "Test Groove",
    bpm: 120,
    time_signature: "4/4",
    quantize_resolution: "mixed_16th_triplet",
    use_repeat_bars: true,
    measures: [
      {
        measure_number: 1,
        notes: [
          {
            position_16th: 0,
            instrument: "kick",
            articulation: "normal",
            is_ghost: false,
            velocity: 100,
            tuplet: "none",
          },
          {
            position_16th: 4,
            instrument: "snare",
            articulation: "normal",
            is_ghost: false,
            velocity: 105,
            tuplet: "none",
          },
          {
            position_16th: 2.67,
            instrument: "hihat_closed",
            articulation: "closed",
            is_ghost: false,
            velocity: 80,
            tuplet: "triplet_8",
          },
        ],
      },
      {
        measure_number: 2,
        notes: [],
      },
    ],
  };
}

describe("ScoreEditor", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("loads score, toggles hits with articulation modes, copies/pastes a bar, and saves via PUT", async () => {
    const sampleScore = makeSampleScore();
    const updatedJob: JobState = {
      job_id: "job-edit-1",
      status: "done",
      progress_pct: 100,
      applied_bpm: 120,
      applied_time_signature: "4/4",
      quantize_resolution: "mixed_16th_triplet",
      use_repeat_bars: true,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:05:00Z",
    };

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(sampleScore), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(updatedJob), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    const onScoreSaved = vi.fn();
    const onError = vi.fn();

    render(
      <ScoreEditor
        jobId="job-edit-1"
        jobUpdatedAt="2026-11-30T00:00:00Z"
        onScoreSaved={onScoreSaved}
        onError={onError}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("editor-measure-indicator")).toHaveTextContent(
        "Bar 1 / 2",
      );
    });

    // Existing triplet note is displayed
    expect(screen.getByTestId("editor-triplet-notes")).toHaveTextContent(
      "hihat_closed",
    );

    // Kick at step 0 is active; toggle step 8 on in ghost mode for snare
    expect(screen.getByTestId("grid-cell-kick-0")).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    fireEvent.click(screen.getByTestId("editor-mode-ghost"));
    const snareStep6 = screen.getByTestId("grid-cell-snare-6");
    expect(snareStep6).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(snareStep6);
    expect(snareStep6).toHaveAttribute("aria-pressed", "true");
    expect(snareStep6).toHaveTextContent("g");

    // Copy Bar 1 -> move to Bar 2 -> Paste Bar
    fireEvent.click(screen.getByTestId("editor-copy-bar"));
    fireEvent.click(screen.getByTestId("editor-next-measure"));
    expect(screen.getByTestId("editor-measure-indicator")).toHaveTextContent(
      "Bar 2 / 2",
    );
    expect(screen.getByTestId("grid-cell-kick-0")).toHaveAttribute(
      "aria-pressed",
      "false",
    );
    fireEvent.click(screen.getByTestId("editor-paste-bar"));
    expect(screen.getByTestId("grid-cell-kick-0")).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    // Save & Export PDF
    fireEvent.click(screen.getByTestId("save-score-button"));

    await waitFor(() => {
      expect(screen.getByTestId("save-score-confirmation")).toBeInTheDocument();
    });

    expect(onScoreSaved).toHaveBeenCalledWith(updatedJob);
    expect(onError).not.toHaveBeenCalled();

    const putCall = fetchMock.mock.calls[1];
    expect(putCall?.[0]).toBe("http://localhost:8000/jobs/job-edit-1/score");
    expect(putCall?.[1]).toMatchObject({ method: "PUT" });
    const sentBody = JSON.parse(String(putCall?.[1]?.body)) as QuantizedScore;
    expect(sentBody.measures[1].notes.length).toBeGreaterThanOrEqual(3);
  });
});
