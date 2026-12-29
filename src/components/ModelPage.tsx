import { useState, useEffect } from 'react';
import { Press } from './Press';
import { Architecture } from './Architecture';
import { Decoding, Benchmarks } from './Decoding';

export default function ModelPage() {
  const [finger, pick] = useState(4);
  const [seq, setSeq] = useState(0);
  useEffect(() => {
    const params = new URLSearchParams(location.search);
    const n = params.get('finger');
    if (n && /^[1-5]$/.test(n)) pick(Number(n));
    if (params.get('order') === 'B') setSeq(1);
  }, []);
  const selection = { finger, pick, seq, setSeq };
  return (
    <>
      <Architecture {...selection} />
      <Press {...selection} />
      <Decoding />
      <Benchmarks />
    </>
  );
}
