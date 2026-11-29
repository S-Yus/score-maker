import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StudioWorkspace } from "../StudioWorkspace";
import type { JobState } from "@/lib/types";

vi.mock("pdfjs-dist", () => ({
  GlobalWorkerOptions: { workerSrc: "" },
  getDocument: () => ({
    promise: Promise.reject(new Error("Canvas unavailable in jsdom")),
  }),
}));

describe("StudioWorkspace", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders upload panel and disables submit until a valid file is chosen", () => {
    render(<StudioWorkspace />);

    const submitBtn = screen.getByTestId("submit-button");
    expect(submitBtn).toBeDisabled();

    const fileInput = screen.getByTestId("file-input") as HTMLInputElement;
    const validFile = new File(["dummy-wav"], "groove.wav", {
      type: "audio/wav",
    });
    fireEvent.change(fileInput, { target: { files: [validFile] } });

    expect(screen.getByTestId("selected-filename")).toHaveTextContent(
      "groove.wav",
    );
    expect(submitBtn).toBeEnabled();
  });

  it("shows error banner when an unsupported file is selected and resets cleanly", () => {
    render(<StudioWorkspace />);

    const fileInput = screen.getByTestId("file-input") as HTMLInputElement;
    const invalidFile = new File(["text"], "readme.txt", {
      type: "text/plain",
    });
    fireEvent.change(fileInput, { target: { files: [invalidFile] } });

    const banner = screen.getByTestId("error-banner");
    expect(banner).toHaveTextContent("Unsupported audio file");
    expect(banner).toHaveTextContent("MP3, WAV, or FLAC");

    fireEvent.click(screen.getByTestId("error-reset-button"));
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
  });

  it("submits a job, polls until done, renders score preview, and triggers rerender", async () => {
    const queuedJob: JobState = {
      job_id: "job-abc",
      status: "queued",
      progress_pct: 10,
      stage_message: "Queued for drum separation",
      filename: "rock_beat.mp3",
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    };

    const doneJob: JobState = {
      job_id: "job-abc",
      status: "done",
      progress_pct: 100,
      stage_message: "Score ready",
      filename: "rock_beat.mp3",
      duration_sec: 125,
      detected_bpm: 120,
      detected_time_signature: "4/4",
      applied_bpm: 120,
      applied_time_signature: "4/4",
      quantize_resolution: "mixed_16th_triplet",
      use_repeat_bars: true,
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:10Z",
    };

    const rerenderingJob: JobState = {
      ...doneJob,
      status: "engraving",
      progress_pct: 85,
      stage_message: "Re-engraving score at 132 BPM",
      applied_bpm: 132,
      updated_at: "2026-11-30T00:00:15Z",
    };

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(queuedJob), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(doneJob), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(rerenderingJob), {
          status: 202,
          headers: { "Content-Type": "application/json" },
        }),
      );

    render(<StudioWorkspace />);

    const fileInput = screen.getByTestId("file-input") as HTMLInputElement;
    const validFile = new File(["mp3data"], "rock_beat.mp3", {
      type: "audio/mpeg",
    });
    fireEvent.change(fileInput, { target: { files: [validFile] } });
    fireEvent.click(screen.getByTestId("submit-button"));

    await waitFor(() => {
      expect(screen.getByTestId("progress-status")).toHaveTextContent("queued");
    });

    await waitFor(
      () => {
        expect(screen.getByTestId("progress-status")).toHaveTextContent("done");
      },
      { timeout: 3000 },
    );

    expect(screen.getByTestId("pdf-preview-container")).toBeInTheDocument();
    expect(screen.getByTestId("download-pdf")).toHaveAttribute(
      "href",
      "http://localhost:8000/jobs/job-abc/score.pdf?v=2026-11-30T00%3A00%3A10Z",
    );
    expect(screen.getByTestId("download-midi")).toHaveAttribute(
      "href",
      "http://localhost:8000/jobs/job-abc/score.mid",
    );
    expect(screen.getByTestId("download-musicxml")).toHaveAttribute(
      "href",
      "http://localhost:8000/jobs/job-abc/score.musicxml",
    );

    const bpmInput = screen.getByTestId(
      "rerender-bpm-input",
    ) as HTMLInputElement;
    fireEvent.change(bpmInput, { target: { value: "132" } });
    fireEvent.click(screen.getByTestId("rerender-button"));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "http://localhost:8000/jobs/job-abc/rerender",
        expect.objectContaining({ method: "POST" }),
      );
    });
  });

  it("displays error message and hint when a polled job fails", async () => {
    const failedJob: JobState = {
      job_id: "job-fail",
      status: "failed",
      progress_pct: 40,
      stage_message: "Separation failed",
      filename: "corrupt.wav",
      error: {
        code: "SEPARATION_FAILED",
        message: "Could not separate drum stem from audio.",
        hint: "Try uploading a cleaner stereo mix.",
        retryable: true,
      },
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:05Z",
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(failedJob), {
        status: 202,
        headers: { "Content-Type": "application/json" },
      }),
    );

    render(<StudioWorkspace />);
    const fileInput = screen.getByTestId("file-input") as HTMLInputElement;
    fireEvent.change(fileInput, {
      target: {
        files: [new File(["wav"], "corrupt.wav", { type: "audio/wav" })],
      },
    });
    fireEvent.click(screen.getByTestId("submit-button"));

    await waitFor(() => {
      const banner = screen.getByTestId("error-banner");
      expect(banner).toHaveTextContent(
        "Could not separate drum stem from audio.",
      );
      expect(banner).toHaveTextContent("Try uploading a cleaner stereo mix.");
    });
  });
});
