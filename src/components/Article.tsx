import { memo, useRef, useState, useEffect } from 'react';
import { Trace, Press } from './Press';
import { Architecture } from './Architecture';
import { Decoding, Benchmarks } from './Decoding';
import { Typing } from './Typing';
import { Transfer } from './Transfer';
import { Representation } from './Representation';
import { SensorStudy } from './Sensors';
import { Icon } from './UI';

const sections = [
  ['scores-demo', 'Press decoder'],
  ['method', 'Model & ablation'],
  ['results', 'Supervision'],
  ['benchmarks', 'Benchmarks'],
  ['typing', 'Keystrokes'],
  ['analysis', 'Transfer'],
  ['branches', 'Representations'],
  ['variants', 'Loss variants'],
  ['sensors', 'Sensor ablation'],
  ['gradients', 'Task gradients'],
  ['code', 'Reproduction'],
  ['citation', 'Citation'],
];
const citation = `@inproceedings{yin2027hila,
  title     = {Hierarchical Latent Factorization for Non-invasive Sequential Motor Decoding},
  author    = {Yin, Ziwei and Wu, Rining and Liu, Jian K.},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=whosb2J6SI}
}`;
const commands = 'python -m pip install -e .\npython -m hila.train\npython -m hila.train --task typing';
function Snippet({ id, text, action }: { id: string; text: string; action: string }) {
  const [status, setStatus] = useState('');
  const snippet = useRef<HTMLElement>(null);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setStatus('Copied');
    } catch {
      const range = document.createRange();
      range.selectNodeContents(snippet.current!);
      const sel = window.getSelection();
      sel?.removeAllRanges();
      sel?.addRange(range);
      let copied = false;
      try {
        copied = document.execCommand('copy');
      } catch {
        /* Keep the selected text available for manual copy. */
      }
      if (copied) sel?.removeAllRanges();
      setStatus(copied ? 'Copied' : 'Text selected. Use Ctrl+C or ⌘C.');
    }
  }
  return (
    <div className="snippet">
      <div className="pair">
        <span role="status">{status}</span>
        <button className="text-link" onClick={copy}>
          <Icon name="copy" />
          {action}
        </button>
      </div>
      <pre>
        <code id={id} ref={snippet}>
          {text}
        </code>
      </pre>
    </div>
  );
}

const Results = memo(function Results() {
  return (
    <>
      <Decoding />
      <Benchmarks />
      <Typing />
      <Transfer />
      <Representation />
      <SensorStudy />
      <section className="chapter" id="code">
        <h2>Reproduction</h2>
        <p className="dek">
          Run the two training examples from the <a id="repository-link">HiLa repository</a> in a Python
          3.10+ environment. Both examples use synthetic data to check the training loop on a CPU.
        </p>
        <Snippet id="commands" text={commands} action="Copy commands" />
        <h3>Data access</h3>
        <p>
          The experiments use <a href="https://doi.org/10.1016/j.neuron.2019.01.018">Neuron2019</a> for
          sequential finger tapping and <a href="https://doi.org/10.1038/s41593-026-02303-2">SpanishBCBL</a>{' '}
          for typing. A <a href="https://doi.org/10.17632/fxbmm66cr6.1">public tapping example</a> covers
          only part of the study. For the complete datasets or reproduction materials, contact{' '}
          <a href="mailto:zxy370@student.bham.ac.uk">Ziwei Yin</a>.
        </p>
      </section>
      <section id="citation" className="chapter">
        <h2>Cite HiLa</h2>
        <Snippet id="bibtex" text={citation} action="Copy BibTeX" />
      </section>
      <footer>
        <a href="#home">
          Back to top <Icon name="up" />
        </a>
        <a href="https://openreview.net/forum?id=whosb2J6SI">
          OpenReview <Icon name="open" />
        </a>
      </footer>
    </>
  );
});

export default function Article() {
  useEffect(() => {
    window.dispatchEvent(new Event('hila:interactive'));
  }, []);
  const [finger, pick] = useState(4);
  const [seq, setSeq] = useState(0);
  const selection = { finger, pick, seq, setSeq };
  return (
    <>
      <Trace finger={finger} pick={pick} />
      <div className="publication-body">
        <aside>
          <div className="chapter-mobile">
            <button className="menu-toggle" aria-expanded="false" aria-controls="chapters">
              <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
                <path d="M3 5h18M3 12h13M3 19h16" />
              </svg>
              <span>Press decoder</span>
            </button>
            <span className="chapter-counter">1 / {sections.length}</span>
            <a className="prev-section" href="#explore" aria-label="Previous section">
              <Icon name="up" />
            </a>
            <a className="next-section" href="#method" aria-label="Next section">
              <Icon name="down" />
            </a>
          </div>
          <nav className="chapters" id="chapters" aria-label="Article contents">
            {sections.map(([key, label]) => (
              <a key={key} href={'#' + key}>
                {label}
              </a>
            ))}
          </nav>
        </aside>
        <article>
          <Press {...selection} />
          <Architecture {...selection} />
          <Results />
        </article>
      </div>
    </>
  );
}
