export type TimeSignature = "4/4" | "3/4" | "6/8";

export type QuantizeResolution =
  | "16th"
  | "mixed_16th_triplet"
  | "8th"
  | "triplet_8";

export type JobStatus =
  | "queued"
  | "separating"
  | "transcribing"
  | "engraving"
  | "done"
  | "failed";

export interface AppError {
  code: string;
  message: string;
  detail?: string | null;
  hint?: string | null;
  retryable?: boolean;
}

export interface JobState {
  job_id: string;
  status: JobStatus;
  progress_pct: number;
  stage_message?: string;
  filename?: string;
  duration_sec?: number | null;
  detected_bpm?: number | null;
  detected_time_signature?: TimeSignature | null;
  applied_bpm?: number | null;
  applied_time_signature?: TimeSignature | null;
  quantize_resolution?: QuantizeResolution;
  use_repeat_bars?: boolean;
  error?: AppError | null;
  created_at: string;
  updated_at: string;
}

export interface JobCreateParams {
  file: File;
  bpm?: number | null;
  time_signature?: TimeSignature | null;
  quantize_resolution?: QuantizeResolution;
  use_repeat_bars?: boolean;
}

export interface RerenderRequest {
  bpm?: number | null;
  time_signature?: TimeSignature | null;
  quantize_resolution?: QuantizeResolution | null;
  use_repeat_bars?: boolean | null;
}

export const PIPELINE_STAGES: readonly {
  key: Exclude<JobStatus, "failed">;
  label: string;
  description: string;
}[] = [
  { key: "queued", label: "Queued", description: "Waiting in studio queue" },
  {
    key: "separating",
    label: "Separating",
    description: "Isolating drum stem",
  },
  {
    key: "transcribing",
    label: "Transcribing",
    description: "Detecting tempo & drum hits",
  },
  {
    key: "engraving",
    label: "Engraving",
    description: "Quantizing & rendering score",
  },
  { key: "done", label: "Ready", description: "Score & exports ready" },
] as const;

export const QUANTIZE_OPTIONS: readonly {
  value: QuantizeResolution;
  label: string;
  description: string;
}[] = [
  {
    value: "mixed_16th_triplet",
    label: "Mixed 16th & Triplet",
    description: "Auto-selects straight 16ths or triplets per beat",
  },
  {
    value: "16th",
    label: "16th Notes",
    description: "Strict 16th-note grid",
  },
  {
    value: "8th",
    label: "8th Notes",
    description: "Simplified 8th-note grid",
  },
  {
    value: "triplet_8",
    label: "8th Triplets",
    description: "Shuffle / swing triplet grid",
  },
] as const;

export const TIME_SIGNATURE_OPTIONS: readonly TimeSignature[] = [
  "4/4",
  "3/4",
  "6/8",
];

export type DrumInstrument =
  | "crash"
  | "ride"
  | "hihat_open"
  | "hihat_closed"
  | "tom_high"
  | "tom_low"
  | "tom_floor"
  | "snare"
  | "kick"
  | "hihat_pedal";

export type Articulation = "normal" | "ghost" | "accent" | "open" | "closed";

export type TupletType = "none" | "triplet_8" | "triplet_16";

export interface QuantizedNote {
  position_16th: number;
  instrument: DrumInstrument;
  articulation: Articulation;
  is_ghost: boolean;
  velocity: number;
  tuplet: TupletType;
}

export interface QuantizedMeasure {
  measure_number: number;
  bpm?: number | null;
  time_signature?: TimeSignature | null;
  notes: QuantizedNote[];
}

export interface QuantizedScore {
  version: string;
  title: string;
  bpm: number;
  time_signature: TimeSignature;
  quantize_resolution: QuantizeResolution;
  use_repeat_bars: boolean;
  measures: QuantizedMeasure[];
}

export const DRUM_INSTRUMENTS_ORDER: readonly {
  id: DrumInstrument;
  label: string;
  shortLabel: string;
}[] = [
  { id: "crash", label: "Crash Cymbal", shortLabel: "Crash" },
  { id: "ride", label: "Ride Cymbal", shortLabel: "Ride" },
  { id: "hihat_open", label: "Hi-Hat (Open)", shortLabel: "HH Open" },
  { id: "hihat_closed", label: "Hi-Hat (Closed)", shortLabel: "HH Cls" },
  { id: "tom_high", label: "High Tom", shortLabel: "Tom Hi" },
  { id: "tom_low", label: "Low Tom", shortLabel: "Tom Lo" },
  { id: "tom_floor", label: "Floor Tom", shortLabel: "Floor" },
  { id: "snare", label: "Snare Drum", shortLabel: "Snare" },
  { id: "kick", label: "Kick Drum", shortLabel: "Kick" },
  { id: "hihat_pedal", label: "Hi-Hat (Pedal)", shortLabel: "HH Ped" },
] as const;

