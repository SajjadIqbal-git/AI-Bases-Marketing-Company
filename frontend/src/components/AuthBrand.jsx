import React from "react";
import { BrandLogo } from "./Icons";

export default function AuthBrand({ label, title, description, foot, ordered = false, children }) {
  const ListTag = ordered ? "ol" : "ul";
  return (
    <section
      className="relative overflow-hidden flex flex-col justify-between gap-10 text-side-ink p-[clamp(1.5rem,4vw,3.5rem)] bg-[linear-gradient(145deg,#0b1e3d_0%,#123b73_48%,#0f8b8d_100%)] max-[900px]:gap-5"
      aria-label={label}
    >
      <svg
        aria-hidden="true"
        viewBox="0 0 100 100"
        className="pointer-events-none absolute -right-36 -top-36 w-[26rem] h-[26rem] max-[900px]:w-64 max-[900px]:h-64 max-[900px]:-right-24 max-[900px]:-top-24"
      >
        <g fill="none" stroke="#19b5b7" strokeWidth="0.6" opacity="0.5">
          <rect x="20" y="20" width="60" height="60" rx="3" />
          <rect x="20" y="20" width="60" height="60" rx="3" transform="rotate(45 50 50)" />
          <rect x="32" y="32" width="36" height="36" rx="2" />
          <rect x="32" y="32" width="36" height="36" rx="2" transform="rotate(45 50 50)" />
        </g>
      </svg>

      <span className="relative z-[1] inline-flex items-center self-start">
        <BrandLogo className="h-8 w-auto" />
      </span>

      <div className="relative z-[1]">
        <h1 className="text-white text-[clamp(1.875rem,3.4vw,2.75rem)] leading-[1.12] max-w-[17ch] mb-4 max-[720px]:text-[1.5rem] max-[720px]:m-0">
          {title}
        </h1>
        <p className="max-w-[46ch] text-[1.0625rem] leading-normal text-side-ink max-[720px]:hidden">
          {description}
        </p>
        <ListTag className="list-none mt-7 mb-0 p-0 grid gap-3.5 max-w-[44ch] max-[720px]:hidden">
          {children}
        </ListTag>
      </div>

      <p className="relative z-[1] m-0 text-[0.8125rem] text-side-muted">{foot}</p>
    </section>
  );
}

export function AuthPoint({ badge, children }) {
  return (
    <li className="grid grid-cols-[1.5rem_1fr] gap-3 items-start text-side-ink">
      <span className="w-6 h-6 rounded-full grid place-items-center bg-accent-strong text-white text-[0.75rem] font-bold">
        {badge}
      </span>
      <span>{children}</span>
    </li>
  );
}
