import { createContext, useContext, useSyncExternalStore } from 'react';
import messages from './zh.json';

const chinese: Record<string, string> = messages;
function translate(text: string) {
  return Object.hasOwn(chinese, text) ? chinese[text] : text;
}
const english = (text: string) => text;
const current = () => (document.documentElement.lang === 'zh-CN' ? translate : english);
function subscribe(notify: () => void) {
  window.addEventListener('hila:language', notify);
  return () => window.removeEventListener('hila:language', notify);
}
// The hydration snapshot must match the static document, even if someone
// toggles the language while the interactive bundle is still downloading.
export const InitialChinese = createContext(false);

export function useTranslation() {
  const initial = useContext(InitialChinese) ? translate : english;
  const tr = useSyncExternalStore(subscribe, current, () => initial);
  return { tr, zh: tr === translate };
}
