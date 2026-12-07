import type { FrameSnapshot } from "./types";

export interface ProvidedFrame {
  frame: number;
  image: CanvasImageSource;
  width: number;
  height: number;
  state: FrameSnapshot;
}

export interface FrameProvider {
  getFrame(frame: number, signal?: AbortSignal): Promise<ProvidedFrame>;
}

async function responseError(response: Response): Promise<Error> {
  const contentType = response.headers.get("content-type") ?? "";
  let detail = "";

  if (contentType.includes("application/json")) {
    const body: unknown = await response.json().catch(() => null);
    if (typeof body === "object" && body !== null && "error" in body) {
      detail = String(body.error);
    }
  } else {
    detail = await response.text().catch(() => "");
  }

  return new Error(detail || `Request failed (${response.status} ${response.statusText}).`);
}

async function checkedFetch(path: string, signal?: AbortSignal): Promise<Response> {
  const response = await fetch(path, { signal });
  if (!response.ok) {
    throw await responseError(response);
  }
  return response;
}

export class JpegFrameProvider implements FrameProvider {
  async getFrame(frame: number, signal?: AbortSignal): Promise<ProvidedFrame> {
    if (!Number.isInteger(frame) || frame < 0) {
      throw new RangeError("Frame must be a non-negative integer.");
    }

    const framePath = `/api/frame/${frame}.jpg`;
    const statePath = `/api/frame-state/${frame}`;
    const [imageResponse, stateResponse] = await Promise.all([
      checkedFetch(framePath, signal),
      checkedFetch(statePath, signal),
    ]);

    const [blob, state] = await Promise.all([
      imageResponse.blob(),
      stateResponse.json() as Promise<FrameSnapshot>,
    ]);
    const image = await createImageBitmap(blob);
    if (signal?.aborted) {
      image.close();
      throw new DOMException("The operation was aborted.", "AbortError");
    }

    return {
      frame,
      image,
      width: image.width,
      height: image.height,
      state,
    };
  }
}

export const jpegFrameProvider: FrameProvider = new JpegFrameProvider();
