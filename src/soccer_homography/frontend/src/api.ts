import type { AppSnapshot, ClipSummary } from "./types";

const csrfToken = document.querySelector<HTMLMetaElement>('meta[name="csrf-token"]')?.content;

export async function requestJson<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  const method = options.method?.toUpperCase();

  if (method && method !== "GET") {
    if (!csrfToken) {
      throw new Error("The page is missing its CSRF token.");
    }
    headers.set("X-CSRF-Token", csrfToken);
  }
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(path, { ...options, headers });
  const contentType = response.headers.get("content-type") ?? "";
  const body: unknown = contentType.includes("application/json") ? await response.json() : await response.text();

  if (!response.ok) {
    const detail =
      typeof body === "object" && body !== null && "error" in body
        ? String(body.error)
        : typeof body === "string" && body
          ? body
          : `Request failed (${response.status}).`;
    throw new Error(detail);
  }

  return body as T;
}

export function fetchClips(): Promise<ClipSummary[]> {
  return requestJson("/api/clips");
}

export function fetchAppState(): Promise<AppSnapshot> {
  return requestJson("/api/state");
}

/** POST /api/clips/load — enqueues a background job (202); completion arrives on /api/jobs/events. */
export function startLoadClip(clipId: number): Promise<void> {
  return requestJson("/api/clips/load", {
    method: "POST",
    body: JSON.stringify({ clip_id: clipId }),
  });
}
