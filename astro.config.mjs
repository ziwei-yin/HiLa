import { defineConfig } from 'astro/config';
import react from '@astrojs/react';
import compression from 'compression';

// Vite transforms the same source files for server rendering and the browser.
// Keep the full datasets available to interactive views without maintaining
// separate copies of their initial labels, counts or tapping scores.
function figurePreviews() {
  return {
    name: 'hila-figure-previews',
    enforce: 'pre',
    transform(source, id) {
      if (!id.endsWith('.json?preview')) return;
      const data = JSON.parse(source);
      const asModule = (value) => ({
        code: 'export default ' + JSON.stringify(value),
        moduleType: 'js',
        map: null,
      });
      if (id.endsWith('/projection.json?preview')) {
        const counts = data.panels.map((panel) => panel.map((points) => points.length));
        return asModule({ colors: data.colors, counts });
      }
      if (id.endsWith('/classification.json?preview')) {
        // Scores determine the height of the caption, including before the first switch.
        const typing = data.typing.map(({ text, prob }) => ({ text, prob }));
        return asModule({ sequence: data.sequence, typing });
      }
      if (id.endsWith('/meg.json?preview')) {
        // Only the 12 traces are drawn in the model diagram. The full replay
        // on the Explore page also uses the spatial sensor amplitudes.
        return asModule(data.map(({ traces }) => ({ traces })));
      }
    },
  };
}

export default defineConfig({
  base: process.env.BASE_PATH || '/',
  integrations: [react()],
  output: 'static',
  devToolbar: { enabled: false },
  build: { inlineStylesheets: 'always' },
  vite: {
    // Compress modules for browsers connecting to the development server.
    plugins: [
      figurePreviews(),
      {
        name: 'compress-dev-responses',
        apply: 'serve',
        configureServer(server) {
          server.middlewares.use(compression({ level: 3 }));
          // Vite appends a base64 copy of the source to each JS response, even
          // for prebundled dependencies. Keep the maps available on request.
          if (process.env.HILA_SOURCEMAPS === '1') return;
          server.middlewares.use((_req, res, next) => {
            const end = res.end;
            res.end = function (body, ...args) {
              if (typeof body === 'string' && String(this.getHeader('Content-Type')).includes('javascript')) {
                const offset = body.lastIndexOf('\n//# sourceMappingURL=data:application/json;base64,');
                if (offset !== -1) body = body.slice(0, offset);
              }
              return end.call(this, body, ...args);
            };
            next();
          });
        },
      },
    ],
    // Independent cache keys for the largest scientific arrays. The cover
    // and navigation can run while the linked figure modules are loading.
    build: {
      rolldownOptions: {
        output: {
          codeSplitting: {
            groups: [
              { name: 'activations', test: /layers\.json$/ },
              { name: 'projections', test: /projection\.json$/ },
            ],
          },
        },
      },
    },
  },
});
