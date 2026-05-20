/** Turn canvas, blob URL, or data URL into a PNG data URL for the Python bridge. */

export function canvasToDataUrl(canvas) {
  return canvas.toDataURL('image/png');
}

export async function blobUrlToDataUrl(blobUrl) {
  const response = await fetch(blobUrl);
  const blob = await response.blob();
  return blobToDataUrl(blob);
}

export function blobToDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.readAsDataURL(blob);
  });
}

export async function fileToDataUrl(file) {
  return blobToDataUrl(file);
}
