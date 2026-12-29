export const repositoryUrl = 'https://github.com/ziwei-yin/HiLa';

export const coverLabels = {
  'Skip to content': '跳至正文',
  Explore: '探索',
  'Model & Results': '模型与结果',
  Analysis: '分析',
  Paper: '论文',
  Finger: '手指',
  Position: '位置',
  Sequence: '序列',
  'Explore a press': '探索一次敲击',
} as const;

export const sections = {
  home: [],
  model: [
    ['method', 'Model & ablation'],
    ['scores-demo', 'Press decoder'],
    ['results', 'Supervision'],
    ['benchmarks', 'Benchmarks'],
  ],
  analysis: [
    ['typing', 'Keystrokes'],
    ['analysis', 'Transfer'],
    ['branches', 'Representations'],
    ['variants', 'Loss variants'],
    ['sensors', 'Sensor ablation'],
    ['gradients', 'Task gradients'],
  ],
};
export type Page = keyof typeof sections;

export function pageLink(from: Page, to: Page, query = '') {
  if (typeof location !== 'undefined' && location.protocol === 'file:')
    return '?page=' + to + (query ? '&' + query : '');
  const root = from === 'home' ? './' : '../';
  return root + (to === 'home' ? '' : to + '/') + (query ? '?' + query : '');
}
