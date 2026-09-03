/**
 * Local bridge to the Python run_pipeline or web HTTP API.
 */

function getApi() {
  if (typeof window !== 'undefined' && window.pywebview?.api) {
    return window.pywebview.api;
  }
  return null;
}

export function waitForBridge(timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const api = getApi();
    if (api) {
      resolve(api);
      return;
    }

    // If not in pywebview, assume we're in the web and the API is ready
    if (typeof window !== 'undefined' && !window.pywebview) {
        resolve("web");
        return;
    }

    const started = Date.now();
    const tick = () => {
      const current = getApi();
      if (current) {
        resolve(current);
        return;
      }
      if (Date.now() - started > timeoutMs) {
        resolve("web"); // Fallback to web after timeout
        return;
      }
      requestAnimationFrame(tick);
    };
    tick();
  });
}

export async function runPipelineFromImageDataUrl(
  dataUrl,
  { includeDebug = false, source = 'upload' } = {},
) {
  const api = await waitForBridge();
  if (api !== "web") {
    return api.run_pipeline_from_base64(dataUrl, includeDebug, source);
  }

  // Web Fallback (FastAPI)
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  const formData = new FormData();
  formData.append("file", blob, "image.png");

  const response = await fetch("/predict", {
    method: "POST",
    body: formData
  });
  return response.json();
}

export async function previewCameraPreprocess(dataUrl) {
  const api = await waitForBridge();
  if (api !== "web") {
    return api.preview_camera_preprocess(dataUrl);
  }
  // Not implemented in web API yet
  return { status: "error", error: "Not implemented in web mode." };
}

export async function pingBridge() {
  try {
    const api = await waitForBridge(3000);
    if (api !== "web") {
      return api.ping();
    }
    const res = await fetch("/");
    return { ok: res.ok, bridge: "web" };
  } catch {
    return { ok: false, bridge: null };
  }
}
