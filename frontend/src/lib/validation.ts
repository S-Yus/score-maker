import type { AppError } from "./types";

export const MAX_FILE_SIZE_BYTES = 150 * 1024 * 1024; // 150 MB
export const MAX_DURATION_SECONDS = 360; // 6 minutes
export const ACCEPTED_EXTENSIONS = [".mp3", ".wav", ".flac"] as const;
export const ACCEPTED_MIME_TYPES = [
  "audio/mpeg",
  "audio/mp3",
  "audio/wav",
  "audio/x-wav",
  "audio/wave",
  "audio/flac",
  "audio/x-flac",
] as const;

export function validateAudioFile(file: File): AppError | null {
  const lowerName = file.name.toLowerCase();
  const hasValidExt = ACCEPTED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  const hasValidMime =
    file.type === "" ||
    ACCEPTED_MIME_TYPES.includes(file.type as (typeof ACCEPTED_MIME_TYPES)[number]);

  if (!hasValidExt && !hasValidMime) {
    return {
      code: "INVALID_AUDIO_FORMAT",
      message: `Unsupported audio file "${file.name}".`,
      hint: "Please upload an MP3, WAV, or FLAC file.",
      retryable: true,
    };
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    return {
      code: "FILE_TOO_LARGE",
      message: `File is ${sizeMb} MB, exceeding the 150 MB limit.`,
      hint: "Trim the audio or export a 16-bit WAV / MP3 under 150 MB.",
      retryable: true,
    };
  }

  if (file.size === 0) {
    return {
      code: "INVALID_AUDIO_FORMAT",
      message: "The selected audio file is empty.",
      hint: "Choose a valid MP3, WAV, or FLAC audio file.",
      retryable: true,
    };
  }

  return null;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) {
    return "--:--";
  }
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  if (secs === 60) {
    return `${mins + 1}:00`;
  }
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
