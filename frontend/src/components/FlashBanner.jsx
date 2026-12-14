import React from "react";

export default function FlashBanner({ flash }) {
  if (!flash || !flash.message) return null;
  const isOk = flash.kind === "ok";
  return (
    <p
      className={`relative m-0 mb-4 py-3 pr-4 pl-11 rounded-[10px] border text-[0.9375rem] leading-normal ${
        isOk
          ? "bg-ok-soft text-[#145c3d] border-[#bfe2cf]"
          : "bg-danger-soft text-danger border-[#f5c8c2]"
      }`}
      role="status"
    >
      <span
        aria-hidden="true"
        className={`absolute left-3.5 top-[0.8rem] w-5 h-5 rounded-full grid place-items-center text-white text-[0.75rem] font-bold leading-none ${
          isOk ? "bg-ok" : "bg-danger"
        }`}
      >
        {isOk ? "\u2713" : "!"}
      </span>
      {flash.message}
    </p>
  );
}
