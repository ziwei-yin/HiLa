import { ReaderHeader } from './ReaderHeader';
import { InitialChinese, useTranslation } from '../lib/language';
import { Fragment, memo, useRef, useState, useEffect } from 'react';
import type { ReactNode } from 'react';
import { repositoryUrl, sections as pages, type Page } from '../lib/pages';
import { Icon } from './UI';

const citation = `@inproceedings{yin2027hila,
  title     = {Hierarchical Latent Factorization for Non-invasive Sequential Motor Decoding},
  author    = {Yin, Ziwei and Wu, Rining and Liu, Jian K.},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=whosb2J6SI}
}`;

function Citation() {
  const [status, setStatus] = useState('');
  const snippet = useRef<HTMLElement>(null);
  async function copy() {
    try {
      await navigator.clipboard.writeText(citation);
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
          Copy BibTeX
        </button>
      </div>
      <pre>
        <code id="bibtex" ref={snippet}>
          {citation}
        </code>
      </pre>
    </div>
  );
}

const PageFooter = memo(function PageFooter() {
  return (
    <footer>
      <section className="chapter" id="code">
        <h2>Code access</h2>
        <p className="dek">
          The HiLa source code is available under the MIT License.{' '}
          <a id="repository-link" href={repositoryUrl} target="_blank" rel="noopener noreferrer">
            GitHub <Icon name="open" />
          </a>
        </p>
        <h3>Data access</h3>
        <p>
          We used{' '}
          <a target="_blank" rel="noopener noreferrer" href="https://doi.org/10.1016/j.neuron.2019.01.018">
            Neuron2019
          </a>{' '}
          for sequential finger tapping and{' '}
          <a target="_blank" rel="noopener noreferrer" href="https://doi.org/10.1038/s41593-026-02303-2">
            SpanishBCBL
          </a>{' '}
          for typing. A{' '}
          <a target="_blank" rel="noopener noreferrer" href="https://doi.org/10.17632/fxbmm66cr6.1">
            public tapping example
          </a>{' '}
          contains a subset of the study data. For the full datasets or materials to reproduce the results, contact{' '}
          <a href="mailto:zxy370@student.bham.ac.uk">Ziwei Yin</a>.
        </p>
      </section>
      <section id="citation" className="chapter">
        <h2>Cite HiLa</h2>
        <Citation />
      </section>
      <div className="footer-links">
        <a href="#home">
          Back to top <Icon name="up" />
        </a>
        <p className="site-credit">
          <span>Ziwei Yin, Rining Wu &amp; Jian K. Liu</span>
          <span>Built with Astro and React</span>
        </p>
        <a href="https://openreview.net/forum?id=whosb2J6SI" target="_blank" rel="noopener noreferrer">
          OpenReview <Icon name="open" />
        </a>
      </div>
    </footer>
  );
});

const subsections: Record<string, [string, string][]> = {
  method: [
    ['activations', 'Layer activations'],
    ['ablation', 'Component ablation'],
  ],
  results: [['objective-detail', 'Paired comparisons']],
  typing: [['key-rates', 'Recall by class']],
  analysis: [['new-sequences', 'Unseen sequences']],
  branches: [
    ['branch-information', 'Branch information'],
    ['cross-order', 'Cross-order decoding'],
  ],
  gradients: [['similarity', 'Task similarity']],
};

type ArticleProps = { page: Page; children: ReactNode };

export default function Article({ zh, ...props }: ArticleProps & { zh: boolean }) {
  return (
    <InitialChinese.Provider value={zh}>
      <ArticleBody {...props} />
    </InitialChinese.Provider>
  );
}

function ArticleBody({ page, children }: ArticleProps) {
  const sections = pages[page];
  const { tr } = useTranslation();
  useEffect(() => {
    document.getElementById('article')!.dataset.interactive = 'true';
    window.dispatchEvent(new Event('hila:interactive'));
  }, []);
  return (
    <>
      {page === 'home' && children}
      {page !== 'home' && (
        <div className="publication-body">
          <aside>
            <div className="chapter-mobile">
              <button className="menu-toggle" aria-expanded="false" aria-controls="chapters">
                <svg className="icon" viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M3 5h18M3 12h13M3 19h16" />
                </svg>
                <span>{tr(sections[0][1])}</span>
              </button>
              <span className="chapter-counter">1 / {sections.length}</span>
              <a className="prev-section" href="#home" aria-label={tr('Previous section')}>
                <Icon name="up" />
              </a>
              <a className="next-section" href={'#' + sections[1][0]} aria-label={tr('Next section')}>
                <Icon name="down" />
              </a>
            </div>
            <nav className="chapters" id="chapters" aria-label={tr('Article contents')}>
              {sections.map(([key, label]) => (
                <Fragment key={key}>
                  <a href={'#' + key} aria-current={key === sections[0][0] ? 'location' : undefined}>
                    {tr(label)}
                  </a>
                  {subsections[key]?.map(([id, title]) => (
                    <a className="subchapter" href={'#' + id} key={id}>
                      {tr(title)}
                    </a>
                  ))}
                </Fragment>
              ))}
            </nav>
          </aside>
          <article>
            <ReaderHeader model={page === 'model'} />
            {children}
          </article>
        </div>
      )}
      <div className="publication-body footer-body" lang="en" translate="no">
        <PageFooter />
      </div>
    </>
  );
}
