import { paint, type Layer } from './filaments';

self.onmessage = ({ data }: MessageEvent<Layer[]>) => {
  for (const layer of data) {
    const canvas = new OffscreenCanvas(layer.width, layer.height);
    paint(canvas, layer);
    const bitmap = canvas.transferToImageBitmap();
    self.postMessage(bitmap, { transfer: [bitmap] });
  }
};
