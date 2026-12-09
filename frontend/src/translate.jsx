import { Children, useEffect, useState } from "react";
import Markdown from "react-markdown";
import { api } from "./api.js";
import { useLanguage } from "./ui.jsx";

// Shared across components: one cache, one micro-batched request queue.
const cache = new Map();
const failed = new Set();
const listeners = new Set();
let queue = new Set();
let timer = null;

function flush() {
  const texts = [...queue];
  queue = new Set();
  timer = null;
  api("/translate", { method: "POST", body: { texts } })
    .then(({ texts: out }) => texts.forEach((t, i) => cache.set(t, out[i])))
    .catch(() => texts.forEach((t) => failed.add(t)))
    .finally(() => listeners.forEach((fn) => fn()));
}

function request(text) {
  if (cache.has(text) || failed.has(text) || queue.has(text)) return;
  queue.add(text);
  if (!timer) timer = setTimeout(flush, 60);
}

/** Cache-or-request lookup (used by t() for strings missing from the dictionary). */
export function lookup(text) {
  if (cache.has(text)) return cache.get(text);
  if (!failed.has(text)) request(text);
  return text;
}
export function subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); }

/** Pre-load known translations (used by the offline sample preview). */
export function seedTranslations(map) {
  Object.entries(map).forEach(([en, ja]) => cache.set(en, ja));
}

/** Returns [translate(text), pending]. English mode is a pass-through. */
export function useTranslate() {
  const { language } = useLanguage();
  const [, bump] = useState(0);
  useEffect(() => {
    const fn = () => bump((n) => n + 1);
    listeners.add(fn);
    return () => listeners.delete(fn);
  }, []);
  const active = language === "ja";
  let pending = false;
  const tr = (text) => {
    if (!active || !text || typeof text !== "string") return text;
    if (cache.has(text)) return cache.get(text);
    if (!failed.has(text)) { request(text); pending = true; }
    return text;
  };
  return [tr, () => pending];
}

// Same structure the PDF uses: bold-only first line = small label, italic-only = note.
// The leading "# title" is dropped because the masthead already shows the product name.
const stripTitle = (text) => text.replace(/^\s*# .*\n+/, "");
const MD_COMPONENTS = {
  p: ({ children }) => {
    const kids = Children.toArray(children);
    const first = kids[0];
    if (first?.type === "strong" && (kids.length === 1 || kids[1]?.type === "br")) {
      const rest = kids.slice(kids.length === 1 ? 1 : 2);
      return <><span className="md-label">{first.props.children}</span>{rest.length > 0 && <p>{rest}</p>}</>;
    }
    if (kids.length === 1 && first?.type === "em") return <p className="md-note">{first.props.children}</p>;
    return <p>{children}</p>;
  },
};

/** Translated markdown for a whole generated newsletter (one cached request). */
export function TranslatedMarkdown({ children }) {
  const { language } = useLanguage();
  const [ja, setJa] = useState({ source: null, text: null, loading: false });
  useEffect(() => {
    if (language !== "ja" || !children || ja.source === children) return;
    let live = true;
    setJa({ source: children, text: null, loading: true });
    api("/newsletter/translate", { method: "POST" })
      .then(({ markdown }) => live && setJa({ source: children, text: markdown, loading: false }))
      .catch(() => live && setJa({ source: children, text: null, loading: false }));
    return () => { live = false; };
  }, [language, children]); // eslint-disable-line react-hooks/exhaustive-deps
  const showJa = language === "ja" && ja.source === children && ja.text;
  return (
    <>
      {language === "ja" && ja.loading && <p className="caption">翻訳中…</p>}
      <Markdown components={MD_COMPONENTS}>{stripTitle(showJa ? ja.text : children)}</Markdown>
    </>
  );
}
