import { useState } from 'react';
import { Motor } from './Motor';

export default function HomePage() {
  const [finger, pick] = useState(4);
  const [seq, setSeq] = useState(0);
  return <Motor {...{ finger, pick, seq, setSeq }} />;
}
