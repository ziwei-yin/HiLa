declare module '*projection.json?preview' {
  const preview: { colors: string[][]; counts: number[][] };
  export default preview;
}

declare module '*classification.json?preview' {
  const preview: { sequence: number[][][]; typing: { text: string; prob: number[][] }[] };
  export default preview;
}

declare module '*meg.json?preview' {
  const preview: { traces: number[][] }[];
  export default preview;
}
