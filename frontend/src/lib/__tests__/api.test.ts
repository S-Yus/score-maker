import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiRequestError,
  createJob,
  getApiBaseUrl,
  getScoreMidiUrl,
  getScoreMusicXmlUrl,
  getScorePdfUrl,
  rerenderJob,
} from "../api";

describe("api client", () => {
  const originalEnv = process.env.NEXT_PUBLIC_API_URL;

  afterEach(() => {
    if (originalEnv === undefined) {
      delete process.env.NEXT_PUBLIC_API_URL;
    } else {
      process.env.NEXT_PUBLIC_API_URL = originalEnv;
    }
    vi.restoreAllMocks();
  });

  it("uses default localhost:8000 when NEXT_PUBLIC_API_URL is unset", () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    expect(getApiBaseUrl()).toBe("http://localhost:8000");
  });

  it("strips trailing slash from NEXT_PUBLIC_API_URL", () => {
    process.env.NEXT_PUBLIC_API_URL = "https://api.studio.local///";
    expect(getApiBaseUrl()).toBe("https://api.studio.local");
  });

  it("builds download URLs for PDF, MIDI, and MusicXML", () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    expect(getScorePdfUrl("job-123")).toBe(
      "http://localhost:8000/jobs/job-123/score.pdf",
    );
    expect(getScorePdfUrl("job-123", "v2")).toBe(
      "http://localhost:8000/jobs/job-123/score.pdf?v=v2",
    );
    expect(getScoreMidiUrl("job-123")).toBe(
      "http://localhost:8000/jobs/job-123/score.mid",
    );
    expect(getScoreMusicXmlUrl("job-123")).toBe(
      "http://localhost:8000/jobs/job-123/score.musicxml",
    );
  });

  it("parses AppError on failed createJob response", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          code: "AUDIO_TOO_LONG",
          message: "Audio exceeds 6 minutes.",
          hint: "Trim the track under 6:00.",
          retryable: true,
        }),
        { status: 400, headers: { "Content-Type": "application/json" } },
      ),
    );

    const file = new File(["audio"], "long.wav", { type: "audio/wav" });
    await expect(createJob({ file })).rejects.toThrow(ApiRequestError);
  });

  it("sends JSON payload on rerenderJob", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          job_id: "job-1",
          status: "engraving",
          progress_pct: 80,
          created_at: "2026-11-30T00:00:00Z",
          updated_at: "2026-11-30T00:01:00Z",
        }),
        { status: 202, headers: { "Content-Type": "application/json" } },
      ),
    );

    const res = await rerenderJob("job-1", {
      bpm: 128,
      time_signature: "4/4",
      quantize_resolution: "16th",
      use_repeat_bars: false,
    });

    expect(res.status).toBe("engraving");
    expect(fetchSpy).toHaveBeenCalledWith(
      "http://localhost:8000/jobs/job-1/rerender",
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
      }),
    );
  });
});
