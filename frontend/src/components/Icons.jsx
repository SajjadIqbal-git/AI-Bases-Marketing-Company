import React from "react";
import blueLedgerLogo from "../assets/blueledger-logo.png";
import blueLedgerMark from "../assets/blueledger-mark.png";

const PLATFORM_STYLE = {
  linkedin: "bg-[#0a66c2]",
  linkedin_personal: "bg-[#0a66c2]",
  linkedin_organization: "bg-[#0a66c2]",
  facebook_page: "bg-[#1877f2]",
  instagram_reels: "bg-[linear-gradient(135deg,#f58529_0%,#dd2a7b_55%,#8134af_100%)]",
  tiktok: "bg-[#111]",
  twitter_x: "bg-[#0f1419]",
};

export function PlatformIcon({ platform, compact = false, size = "md" }) {
  const bg = PLATFORM_STYLE[platform];
  if (!bg) return null;
  const effectiveSize = size === "xs" ? "xs" : compact ? "sm" : "md";
  const sizeCls =
    effectiveSize === "xs" ? "w-5 h-5 rounded-[5px]" : effectiveSize === "sm" ? "w-8 h-8 rounded-[8px]" : "w-9 h-9 rounded-[8px]";
  const iconPx = effectiveSize === "xs" ? 13 : platform === "twitter_x" ? 18 : 20;
  const boxCls = `${sizeCls} grid place-items-center shrink-0 text-white ${bg}`;

  if (platform === "linkedin" || platform === "linkedin_personal" || platform === "linkedin_organization") {
    return (
      <span className={boxCls} aria-hidden="true">
        <svg width={iconPx} height={iconPx} viewBox="0 0 24 24" fill="currentColor">
          <path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77z" />
        </svg>
      </span>
    );
  }
  if (platform === "facebook_page") {
    return (
      <span className={boxCls} aria-hidden="true">
        <svg width={iconPx} height={iconPx} viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 2.04c-5.5 0-10 4.49-10 10.02 0 5 3.66 9.15 8.44 9.9v-7H7.9v-2.9h2.54V9.85c0-2.51 1.49-3.89 3.78-3.89 1.09 0 2.23.19 2.23.19v2.47h-1.26c-1.24 0-1.63.77-1.63 1.56v1.88h2.78l-.45 2.9h-2.33v7a10 10 0 0 0 8.44-9.9c0-5.53-4.5-10.02-10-10.02z" />
        </svg>
      </span>
    );
  }
  if (platform === "instagram_reels") {
    return (
      <span className={boxCls} aria-hidden="true">
        <svg width={iconPx} height={iconPx} viewBox="0 0 24 24" fill="currentColor">
          <path d="M7.8 2h8.4C19.4 2 22 4.6 22 7.8v8.4a5.8 5.8 0 0 1-5.8 5.8H7.8C4.6 22 2 19.4 2 16.2V7.8A5.8 5.8 0 0 1 7.8 2m-.2 2A3.6 3.6 0 0 0 4 7.6v8.8C4 18.39 5.61 20 7.6 20h8.8a3.6 3.6 0 0 0 3.6-3.6V7.6C20 5.61 18.39 4 16.4 4H7.6m9.65 1.5a1.25 1.25 0 0 1 1.25 1.25A1.25 1.25 0 0 1 17.25 8 1.25 1.25 0 0 1 16 6.75a1.25 1.25 0 0 1 1.25-1.25M12 7a5 5 0 0 1 5 5 5 5 0 0 1-5 5 5 5 0 0 1-5-5 5 5 0 0 1 5-5m0 2a3 3 0 0 0-3 3 3 3 0 0 0 3 3 3 3 0 0 0 3-3 3 3 0 0 0-3-3Z" />
        </svg>
      </span>
    );
  }
  if (platform === "tiktok") {
    return (
      <span className={boxCls} aria-hidden="true">
        <svg width={iconPx} height={iconPx} viewBox="0 0 24 24" fill="currentColor">
          <path d="M16.6 5.82s.51.5 0 0A4.28 4.28 0 0 1 15.54 3h-3.09v12.4a2.59 2.59 0 0 1-2.59 2.5c-1.42 0-2.6-1.16-2.6-2.6 0-1.72 1.66-3.01 3.37-2.48V9.66c-3.45-.46-6.47 2.22-6.47 5.64 0 3.33 2.76 5.7 5.69 5.7 3.14 0 5.69-2.55 5.69-5.7V9.01a7.35 7.35 0 0 0 4.3 1.38V7.3s-1.88.09-3.24-1.48z" />
        </svg>
      </span>
    );
  }
  if (platform === "twitter_x") {
    return (
      <span className={boxCls} aria-hidden="true">
        <svg width={iconPx} height={iconPx} viewBox="0 0 24 24" fill="currentColor">
          <path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" />
        </svg>
      </span>
    );
  }
  return null;
}

export function BrandLogo({ className = "h-7 w-auto", compact = false }) {
  if (compact) {
    return (
      <span className="inline-grid place-items-center w-9 h-9 rounded-[9px] bg-white p-1 shadow-[0_2px_10px_-4px_rgba(0,0,0,0.35)]">
        <img
          src={blueLedgerMark}
          alt="Blue Ledger"
          className="w-full h-full object-contain block"
        />
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-[10px] bg-white px-3 py-1.5 shadow-[0_2px_10px_-4px_rgba(0,0,0,0.35)]">
      <img
        src={blueLedgerLogo}
        alt="Blue Ledger Advisory & CPAs"
        className={`${className} object-contain block`}
      />
    </span>
  );
}

export function BrandMark({ size = 22, onDark = true }) {
  return (
    <svg className="shrink-0" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <rect
        x="5"
        y="5"
        width="14"
        height="14"
        rx="2"
        fill={onDark ? "#ffffff" : "var(--brand)"}
      />
      <rect
        x="5"
        y="5"
        width="14"
        height="14"
        rx="2"
        fill={onDark ? "var(--accent-mark)" : "var(--accent)"}
        opacity={onDark ? "1" : "0.92"}
        transform="rotate(45 12 12)"
      />
    </svg>
  );
}

export function UiIcon({ name, size = 18, className = "" }) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {name === "dashboard" && (
        <>
          <rect x="3" y="3" width="7.5" height="9" rx="1.5" />
          <rect x="13.5" y="3" width="7.5" height="5" rx="1.5" />
          <rect x="13.5" y="11" width="7.5" height="10" rx="1.5" />
          <rect x="3" y="15" width="7.5" height="6" rx="1.5" />
        </>
      )}
      {name === "create" && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v8M8 12h8" />
        </>
      )}
      {name === "history" && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 7v5l3.2 2" />
        </>
      )}
      {name === "accounts" && (
        <>
          <circle cx="6" cy="12" r="2.6" />
          <circle cx="18" cy="6" r="2.6" />
          <circle cx="18" cy="18" r="2.6" />
          <path d="m8.4 10.8 7.2-3.6M8.4 13.2l7.2 3.6" />
        </>
      )}
      {name === "settings" && (
        <>
          <path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1" />
          <circle cx="15" cy="6" r="2" />
          <circle cx="9" cy="12" r="2" />
          <circle cx="17" cy="18" r="2" />
        </>
      )}
      {name === "logout" && (
        <path d="M14 4h4a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-4M9 16l-4-4 4-4M5 12h10" />
      )}
      {name === "image" && (
        <>
          <rect x="3" y="3" width="18" height="18" rx="2.5" />
          <circle cx="8.5" cy="8.5" r="1.5" />
          <path d="m21 15-5-5L5 21" />
        </>
      )}
      {name === "video" && (
        <>
          <rect x="2.5" y="5" width="14" height="14" rx="2.5" />
          <path d="m21.5 8-5 4 5 4V8z" />
        </>
      )}
      {name === "info" && (
        <>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 11v5M12 8h.01" />
        </>
      )}
      {name === "check" && <path d="m5 12.5 4.2 4.2L19 7" />}
      {name === "realistic" && (
        <>
          <path d="M3 7h3l2-3h8l2 3h3v13H3z" />
          <circle cx="12" cy="13" r="4" />
        </>
      )}
      {name === "presenter" && (
        <>
          <circle cx="12" cy="8" r="4" />
          <path d="M4 21c1.2-4 4.3-6 8-6s6.8 2 8 6" />
        </>
      )}
      {name === "animated" && <path d="M4 18 9 6l4 9 3-5 4 8z" />}
      {name === "sparkle" && (
        <path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M18 6l-2.5 2.5M8.5 15.5 6 18" />
      )}
      {name === "trash" && (
        <>
          <path d="M3 6h18" />
          <path d="M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2" />
          <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
          <path d="M10 11v6M14 11v6" />
        </>
      )}
    </svg>
  );
}

const HEX_TOKEN_RE = /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;

export function BrandSwatches({ text, inline = false }) {
  const tokens = String(text || "")
    .replace(/[,;]/g, " ")
    .split(/\s+/)
    .map((s) => s.trim())
    .filter((s) => HEX_TOKEN_RE.test(s));

  return (
    <span
      className={
        inline
          ? "inline-flex flex-wrap gap-1.5 items-center align-middle ml-1"
          : "flex flex-wrap gap-1.5 items-center"
      }
    >
      {tokens.length > 0 ? (
        tokens.map((c, idx) => (
          <span
            key={`${c}-${idx}`}
            className="w-7 h-7 rounded-[8px] shadow-[inset_0_0_0_1px_rgba(23,32,51,0.15),0_1px_2px_rgba(23,32,51,0.12)]"
            style={{ background: c }}
            title={c}
          />
        ))
      ) : (
        <span>{text}</span>
      )}
    </span>
  );
}
