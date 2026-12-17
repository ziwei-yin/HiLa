import { defineConfig } from 'astro/config';
import react from '@astrojs/react';

export default defineConfig({
  base: process.env.BASE_PATH || '/',
  integrations: [react()],
  output: 'static',
  devToolbar: { enabled: false },
  build: { inlineStylesheets: 'always' },
  vite: {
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
