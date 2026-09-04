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

import { client } from "@gradio/client";

export async function runPipelineFromImageDataUrl(
  dataUrl,
  { includeDebug = false, source = 'upload' } = {},
) {
  const api = await waitForBridge();
  if (api !== "web") {
    return api.run_pipeline_from_base64(dataUrl, includeDebug, source);
  }

  // Web Fallback (Hugging Face Gradio API)
  try {
    // Connect to the Hugging Face ZeroGPU Space
    const app = await client("Zseven7/MathGPT");
    
    // Fetch the dataUrl and convert to Blob so Gradio accepts it as an image
    const res = await fetch(dataUrl);
    const blob = await res.blob();
    
    // Call the /predict_equation endpoint on the Gradio API
    const result = await app.predict("/predict_equation", [
        blob,
    ]);
    
    // Gradio returns the output in result.data[0]
    return result.data[0];
  } catch (error) {
    console.error("Failed to connect to Hugging Face API:", error);
    return { status: "error", error: "Failed to connect to AI backend." };
  }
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
