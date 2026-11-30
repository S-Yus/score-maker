import type {
  AppError,
  JobCreateParams,
  JobState,
  QuantizedScore,
  RerenderRequest,
} from "./types";

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured && configured.length > 0) {
    return configured.replace(/\/+$/, "");
  }
  return "http://localhost:8000";
}

export class ApiRequestError extends Error {
  readonly status: number;
  readonly appError: AppError;

  constructor(status: number, appError: AppError) {
    super(appError.message);
    this.name = "ApiRequestError";
    this.status = status;
    this.appError = appError;
  }
}

async function parseErrorResponse(res: Response): Promise<AppError> {
  try {
    const data = (await res.json()) as Partial<AppError> & {
      detail?: AppError | string | null;
    };
    if (data && typeof data === "object") {
      if (data.detail && typeof data.detail === "object" && "message" in data.detail) {
        return data.detail as AppError;
      }
      if (typeof data.message === "string" && typeof data.code === "string") {
        return {
          code: data.code,
          message: data.message,
          detail: typeof data.detail === "string" ? data.detail : null,
          hint: data.hint ?? null,
          retryable: Boolean(data.retryable),
        };
      }
      if (typeof data.detail === "string") {
        return {
          code: `HTTP_${res.status}`,
          message: data.detail,
          retryable: res.status >= 500,
        };
      }
    }
  } catch {
    // Fall through to generic HTTP error
  }
  return {
    code: `HTTP_${res.status}`,
    message: res.statusText || `Request failed with status ${res.status}`,
    retryable: res.status >= 500,
  };
}

export async function createJob(params: JobCreateParams): Promise<JobState> {
  const formData = new FormData();
  formData.append("file", params.file);
  if (params.bpm != null && Number.isFinite(params.bpm)) {
    formData.append("bpm", String(params.bpm));
  }
  if (params.time_signature) {
    formData.append("time_signature", params.time_signature);
  }
  if (params.quantize_resolution) {
    formData.append("quantize_resolution", params.quantize_resolution);
  }
  if (typeof params.use_repeat_bars === "boolean") {
    formData.append("use_repeat_bars", String(params.use_repeat_bars));
  }

  const res = await fetch(`${getApiBaseUrl()}/jobs`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    throw new ApiRequestError(res.status, await parseErrorResponse(res));
  }
  return (await res.json()) as JobState;
}

export async function getJob(jobId: string): Promise<JobState> {
  const res = await fetch(`${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}`, {
    method: "GET",
    cache: "no-store",
  });

  if (!res.ok) {
    throw new ApiRequestError(res.status, await parseErrorResponse(res));
  }
  return (await res.json()) as JobState;
}

export async function rerenderJob(
  jobId: string,
  payload: RerenderRequest,
): Promise<JobState> {
  const res = await fetch(
    `${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}/rerender`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );

  if (!res.ok) {
    throw new ApiRequestError(res.status, await parseErrorResponse(res));
  }
  return (await res.json()) as JobState;
}

export function getScorePdfUrl(jobId: string, cacheBust?: string): string {
  const base = `${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}/score.pdf`;
  return cacheBust ? `${base}?v=${encodeURIComponent(cacheBust)}` : base;
}

export function getScoreMidiUrl(jobId: string): string {
  return `${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}/score.mid`;
}

export function getScoreMusicXmlUrl(jobId: string): string {
  return `${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}/score.musicxml`;
}

export async function fetchQuantizedScore(
  jobId: string,
): Promise<QuantizedScore> {
  const res = await fetch(
    `${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}/score.json`,
    {
      method: "GET",
      cache: "no-store",
    },
  );

  if (!res.ok) {
    throw new ApiRequestError(res.status, await parseErrorResponse(res));
  }
  return (await res.json()) as QuantizedScore;
}

export async function saveEditedScore(
  jobId: string,
  score: QuantizedScore,
): Promise<JobState> {
  const res = await fetch(
    `${getApiBaseUrl()}/jobs/${encodeURIComponent(jobId)}/score`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(score),
    },
  );

  if (!res.ok) {
    throw new ApiRequestError(res.status, await parseErrorResponse(res));
  }
  return (await res.json()) as JobState;
}
