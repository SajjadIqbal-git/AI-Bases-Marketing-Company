/** Reusable Tailwind CSS class compositions shared across Postroom pages. */

export const BTN_BASE =
  "inline-flex items-center justify-center gap-2 min-h-10 px-4 py-2 rounded-[8px] font-semibold text-[0.9375rem] leading-[1.2] no-underline whitespace-nowrap transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed";

export const BTN_PRIMARY = `${BTN_BASE} text-white border border-transparent bg-[linear-gradient(135deg,#1769aa_0%,#0f8b8d_100%)] shadow-[0_6px_18px_-6px_rgba(15,139,141,0.55)] hover:not-disabled:-translate-y-px hover:not-disabled:brightness-105 hover:not-disabled:text-white hover:not-disabled:shadow-[0_10px_24px_-8px_rgba(15,139,141,0.68)] active:not-disabled:translate-y-0`;

export const BTN_GHOST = `${BTN_BASE} bg-surface text-brand-text border border-brand-line hover:bg-brand-soft hover:border-brand hover:text-brand-text`;

export const BTN_TEXT =
  "bg-transparent text-inherit py-1 px-0 text-left hover:text-brand-text disabled:opacity-50 disabled:cursor-not-allowed";

export const PAGE_HEAD_CLS =
  "relative overflow-hidden grid grid-cols-[minmax(0,1fr)_auto] max-[720px]:grid-cols-1 gap-x-4 gap-y-1.5 items-center mb-3.5 rounded-[12px] text-side-ink shadow-card py-2 px-4 [&_h1]:text-[1.25rem] max-[720px]:[&_h1]:text-[1.15rem] bg-[radial-gradient(90%_140%_at_100%_0%,var(--accent-glow),transparent_62%),linear-gradient(110deg,var(--brand-deep-3)_0%,var(--brand-deep)_45%,var(--brand-deep-2)_100%)] after:content-[''] after:absolute after:inset-x-0 after:bottom-0 after:h-[3px] after:bg-[linear-gradient(90deg,var(--accent-on-dark),var(--accent)_40%,transparent)]";

export const PAGE_HEAD_PRIMARY =
  "inline-flex items-center justify-center gap-1.5 min-h-8 px-3 py-1 rounded-[7px] font-semibold text-[0.8125rem] leading-[1.2] no-underline whitespace-nowrap transition-all duration-150 bg-white text-brand-text border border-white shadow-[0_6px_18px_-8px_rgba(0,0,0,0.45)] hover:bg-accent-soft hover:border-accent-soft hover:text-brand-text";

export const PAGE_HEAD_GHOST =
  "inline-flex items-center justify-center gap-1.5 min-h-8 px-3 py-1 rounded-[7px] font-semibold text-[0.8125rem] leading-[1.2] no-underline whitespace-nowrap transition-all duration-150 bg-white/[0.08] text-white border border-white/40 hover:bg-white/[0.16] hover:border-white hover:text-white";

export const SECTION_TITLE_CLS =
  "font-display text-[1.0625rem] font-semibold m-0 mb-3 tracking-tight text-brand-text before:content-[''] before:inline-block before:w-1 before:h-[0.95em] before:mr-2 before:rounded-[2px] before:bg-accent before:align-[-0.1em]";

export const CARD_CLS =
  "bg-surface border border-line rounded-[14px] shadow-card overflow-hidden transition-all duration-200";

export const PANEL_CLS =
  "bg-surface border border-line rounded-[14px] shadow-card p-[clamp(1.125rem,2.5vw,1.5rem)] transition-all duration-200 hover:shadow-[0_12px_28px_-14px_rgba(18,59,115,0.22)]";

export const HINT_CLS = "text-muted text-[0.8125rem] leading-normal";
export const LEDE_CLS = "text-muted text-[1.0625rem] max-[720px]:text-[0.9375rem] leading-normal max-w-[66ch] m-0";

export const CHECKLINE_CLS =
  "flex gap-2.5 items-start text-[0.9375rem] font-medium [&_span]:text-ink [&_span]:font-medium [&_span]:ml-0 [&_input]:mt-0.5";

export const SPINNER_CLS =
  "inline-block w-[1em] h-[1em] shrink-0 border-2 border-current border-r-transparent rounded-full animate-spin";

export function statusPillClass(tone = "") {
  const base =
    "inline-flex items-center gap-1.5 py-0.5 px-2.5 rounded-full text-[0.75rem] font-semibold leading-[1.6] border m-0 whitespace-nowrap before:content-[''] before:w-1.5 before:h-1.5 before:rounded-full before:bg-current before:opacity-70";
  if (tone === "ok") return `${base} bg-ok-soft text-ok border-[#c4e3d2]`;
  if (tone === "warn") return `${base} bg-warn-soft text-warn border-[#f1d9a8]`;
  if (tone === "err") return `${base} bg-danger-soft text-danger border-[#f5c8c2]`;
  return `${base} bg-brand-soft text-brand-text border-brand-line`;
}

export const AUTH_LAYOUT_CLS = "grid grid-cols-[minmax(0,5fr)_minmax(0,6fr)] max-[900px]:grid-cols-1 min-h-screen";
export const AUTH_MAIN_CLS =
  "flex items-center justify-center max-[720px]:items-start p-[clamp(1.5rem,5vw,4rem)_clamp(1rem,4vw,3rem)] bg-[radial-gradient(60%_50%_at_100%_0%,var(--brand-soft),transparent_70%),var(--canvas)]";
export const AUTH_CARD_CLS =
  "relative w-full max-w-[440px] bg-surface border border-line rounded-[14px] shadow-pop overflow-hidden p-[clamp(1.5rem,3.5vw,2.25rem)] animate-fade-up before:content-[''] before:absolute before:inset-x-0 before:top-0 before:h-1 before:bg-[linear-gradient(90deg,var(--brand),var(--accent))]";
