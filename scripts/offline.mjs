/** Create a single-file preview from an Astro production build. */
import { build } from 'esbuild';
import { readFile, mkdir, writeFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const dist = path.join(root, 'dist');
const read = (name) => readFile(path.join(dist, name));
const url = async (name, mime) => 'data:' + mime + ';base64,' + (await read(name)).toString('base64');
let html = (await read('index.html')).toString();
// Select the prerendered body before importing the interactive code. Keeping the
// other pages in templates prevents a flash of the English cover at file://.
const templates = [];
for (const locale of ['', 'zh/']) {
  for (const page of ['home', 'model', 'analysis']) {
    const source = (await read(locale + (page === 'home' ? '' : page + '/') + 'index.html')).toString();
    const body = source.match(/<body[^>]*>([\s\S]*?)<\/body>/)[1];
    const key = (locale ? 'zh-CN' : 'en') + '-' + page;
    templates.push(
      '<template id="' +
        key +
        '">' +
        body
          .replace(/<script[^>]*\bsrc="[^"]+"[^>]*><\/script>/g, '')
          .replace(/src="[^"]*\/figures\/model\.webp"/g, 'data-diagram') +
        '</template>',
    );
  }
}
const scripts = [...html.matchAll(/<script\b[^>]*\bsrc="([^"]+)"[^>]*><\/script>/g)];
if (scripts.length !== 1 || !scripts[0][1].includes('/_astro/'))
  throw Error('Expected a single Astro browser entry point');
const file = scripts[0][1].split('/_astro/').at(-1);
const bundle = await build({
  entryPoints: [path.join(dist, '_astro', file)],
  bundle: true,
  write: false,
  minify: true,
  format: 'esm',
  target: 'es2022',
  platform: 'browser',
  legalComments: 'inline',
  metafile: true,
  // Astro uses a Vite preloader for linked chunks. Bundling the imports alone
  // would leave those speculative network requests in an otherwise local file.
  plugins: [
    {
      name: 'inline-chunks',
      setup(builder) {
        builder.onLoad({ filter: /\.js$/ }, async ({ path: file }) => {
          const contents = (await readFile(file, 'utf8')).replace(/__vite__mapDeps\(\[[\d, ]+\]\)/g, '[]');
          return { contents, loader: 'js' };
        });
      },
    },
  ],
});
if (Object.values(bundle.metafile.outputs).some((o) => o.imports.length))
  throw Error('Remaining script imports');
const diagram = await url('figures/model.webp', 'image/webp');
const selectPage = `<script>
  const query = new URLSearchParams(location.search).get('page');
  const page = query === 'model' || query === 'analysis' ? query : 'home';
  let lang = 'en';
  try {
    if (localStorage.getItem('hila-language') === 'zh-CN') lang = 'zh-CN';
  } catch {}
  document.documentElement.lang = lang;
  document.body.dataset.language = lang;
  document.body.dataset.page = page;
  const body = document.getElementById(lang + '-' + page).content;
  const diagram = body.querySelector('[data-diagram]');
  if (diagram) {
    diagram.removeAttribute('data-diagram');
    diagram.src = '${diagram}';
  }
  document.body.replaceChildren(body);
</script>`;
html = html
  .replace(/<script type="speculationrules">[\s\S]*?<\/script>/g, '')
  .replace(/<link rel="preload"[^>]*as="font"[^>]*>/g, '')
  .replace(scripts[0][0], '')
  .replace(
    /(<body[^>]*>)[\s\S]*?<\/body>/,
    (_, opening) => opening + templates.join('') + selectPage + '</body>',
  )
  .replace(
    /href="\.\.?\/(model|analysis)\/([?#][^"]*)?"/g,
    (_, page, suffix = '') => 'href="?page=' + page + suffix.replace(/^\?/, '&') + '"',
  )
  .replaceAll('href="../"', 'href="?page=home"');
const js = bundle.outputFiles[0].text;
const mark = await url('mark.svg', 'image/svg+xml');
html = html.replace(/(href|src)="[^"]*\/mark.svg"/g, (_, attr) => attr + '="' + mark + '"');
let notices = '';
for (const font of await readdir(path.join(dist, 'fonts'))) {
  if (font.endsWith('.woff2')) {
    const data = await url('fonts/' + font, 'font/woff2');
    const token = new RegExp(
      'url\\([\x27\x22]?[^()]*?/fonts/' + font.replace('.', '\\.') + '[\x27\x22]?\\)',
      'g',
    );
    html = html.replace(token, () => 'url("' + data + '")');
  } else if (font.endsWith('.txt')) notices += (await read('fonts/' + font)).toString() + '\n';
}
for (const f of ['LICENSE', 'public/NOTICE.txt'])
  notices += (await readFile(path.join(root, f), 'utf8')) + '\n';
const safe = (s) => s.replace(/<\/script/gi, '<\\/script');
const content =
  '<script type="text/plain" id="hila-notices">' +
  safe(notices) +
  '</script>' +
  '<script type="module">' +
  safe(js) +
  '</script>';
html = html.replace('</body>', () => content + '</body>');
if (/<script[^>]+\bsrc=|<img\b[^>]+src="(?!data:)|url\(["']?[^()]*?\/fonts\//.test(html))
  throw Error('Offline preview contains an unresolved local dependency');
await mkdir(path.join(root, 'offline'), { recursive: true });
await writeFile(path.join(root, 'offline/HiLa-preview.html'), html);
console.log('Wrote offline/HiLa-preview.html (' + (Buffer.byteLength(html) / 1024 ** 2).toFixed(2) + ' MiB)');
