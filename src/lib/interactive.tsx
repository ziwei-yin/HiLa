import { hydrateRoot } from 'react-dom/client';
import Article from '../components/Article';
import type { Page } from './pages';

export function hydrate(page: Page, Content: React.ComponentType) {
  hydrateRoot(
    document.getElementById('article')!,
    <Article page={page} zh={document.body.dataset.language === 'zh-CN'}>
      <Content />
    </Article>,
  );
}
