/**
 * Local bridge to the Python run_pipeline — no HTTP.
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

    const started = Date.now();
    const tick = () => {
      const current = getApi();
      if (current) {
        resolve(current);
        return;
      }
      if (Date.now() - started > timeoutMs) {
        reject(
          new Error(
            'Python bridge not available. Start the app with: python run_ui.py',
          ),
        );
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
  return api.run_pipeline_from_base64(dataUrl, includeDebug, source);
}

export async function previewCameraPreprocess(dataUrl) {
  const api = await waitForBridge();
  return api.preview_camera_preprocess(dataUrl);
}

export async function pingBridge() {
  try {
    const api = await waitForBridge(3000);
    return api.ping();
  } catch {
    return { ok: false, bridge: null };
  }
}
