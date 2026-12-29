import { Typing } from './Typing';
import { Transfer } from './Transfer';
import { Representation } from './Representation';
import { SensorStudy } from './Sensors';

export default function AnalysisPage() {
  return (
    <>
      <Typing />
      <Transfer />
      <Representation />
      <SensorStudy />
    </>
  );
}
