const HINTS = [
  {
    match: /no mathematical symbols/i,
    tip: 'Make symbols larger and darker. Leave clear space between characters.',
  },
  {
    match: /no symbols remained/i,
    tip: 'Try cropping closer to the equation or increasing contrast.',
  },
  {
    match: /could not parse/i,
    tip: 'Recognition may be incomplete. Redraw with simpler notation or use the draw board.',
  },
  {
    match: /decode|empty image/i,
    tip: 'Image could not be read. Capture or upload again.',
  },
];

export function formatPipelineError(message) {
  const text = message || 'Something went wrong while processing your equation.';
  const hint = HINTS.find((h) => h.match.test(text))?.tip;
  return { message: text, hint };
}
