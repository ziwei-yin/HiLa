import { hydrateRoot } from 'react-dom/client';
import Article from '../components/Article';

// Retain the server-rendered article when JS is slow. Its plots share the
// selected press and condition, so hydrate the linked controls together.
hydrateRoot(document.getElementById('article')!, <Article />);
