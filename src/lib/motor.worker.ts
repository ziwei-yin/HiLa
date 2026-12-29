import { renderer, type Assets, type Frame } from './renderMotor';

const canvas = new OffscreenCanvas(1480, 1920);
let paint: ReturnType<typeof renderer>;
self.onmessage = ({ data }: MessageEvent<Assets | Frame>) => {
  if (!Array.isArray(data)) {
    paint = renderer(canvas, data);
    return;
  }
  paint(data);
  const image = canvas.transferToImageBitmap();
  self.postMessage(image, { transfer: [image] });
};
