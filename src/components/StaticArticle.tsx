import Article from './Article';
import Home from './HomePage';
import Model from './ModelPage';
import Analysis from './AnalysisPage';
import type { Page } from '../lib/pages';

// Keep the whole tree in one React render, so all charts see the same
// language context. Only the selected page is imported in the browser.
export default function StaticArticle({ page, zh }: { page: Page; zh: boolean }) {
  const Content = { home: Home, model: Model, analysis: Analysis }[page];
  return (
    <Article page={page} zh={zh}>
      <Content />
    </Article>
  );
}
