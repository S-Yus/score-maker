import { describe, expect, it } from "vitest";
import {
  MAX_FILE_SIZE_BYTES,
  formatDuration,
  formatFileSize,
  validateAudioFile,
} from "../validation";

describe("validateAudioFile", () => {
  it("accepts valid mp3, wav, and flac files", () => {
    const mp3 = new File(["audio"], "track.mp3", { type: "audio/mpeg" });
    const wav = new File(["audio"], "drums.wav", { type: "audio/wav" });
    const flac = new File(["audio"], "beat.flac", { type: "audio/flac" });

    expect(validateAudioFile(mp3)).toBeNull();
    expect(validateAudioFile(wav)).toBeNull();
    expect(validateAudioFile(flac)).toBeNull();
  });

  it("rejects unsupported file formats", () => {
    const txt = new File(["hello"], "notes.txt", { type: "text/plain" });
    const err = validateAudioFile(txt);
    expect(err).not.toBeNull();
    expect(err?.code).toBe("INVALID_AUDIO_FORMAT");
    expect(err?.hint).toContain("MP3, WAV, or FLAC");
  });

  it("rejects files larger than 150 MB", () => {
    const bigFile = new File(["x"], "huge.wav", { type: "audio/wav" });
    Object.defineProperty(bigFile, "size", { value: MAX_FILE_SIZE_BYTES + 1 });
    const err = validateAudioFile(bigFile);
    expect(err).not.toBeNull();
    expect(err?.code).toBe("FILE_TOO_LARGE");
  });

  it("rejects empty files", () => {
    const emptyFile = new File([], "empty.mp3", { type: "audio/mpeg" });
    const err = validateAudioFile(emptyFile);
    expect(err).not.toBeNull();
    expect(err?.code).toBe("INVALID_AUDIO_FORMAT");
  });
});

describe("formatters", () => {
  it("formats duration in mm:ss", () => {
    expect(formatDuration(0)).toBe("0:00");
    expect(formatDuration(65)).toBe("1:05");
    expect(formatDuration(360)).toBe("6:00");
    expect(formatDuration(null)).toBe("--:--");
  });

  it("formats file size", () => {
    expect(formatFileSize(512)).toBe("512 B");
    expect(formatFileSize(2048)).toBe("2.0 KB");
    expect(formatFileSize(5 * 1024 * 1024)).toBe("5.0 MB");
  });
});
