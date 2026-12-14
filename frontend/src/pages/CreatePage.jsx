import React, { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { apiError, apiGet } from "../api/client";
import LinkedInImageWorkspace from "../components/create/LinkedInImageWorkspace";
import VideoWorkspace from "../components/create/VideoWorkspace";
import FlashBanner from "../components/FlashBanner";
import { PlatformIcon, UiIcon } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import { HINT_CLS, PAGE_HEAD_CLS } from "../ui/classes";

export default function CreatePage() {
  useDocumentTitle("Create Content");
  const { company, flash } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const [ctx, setCtx] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [testMode, setTestMode] = useState(false);

  const formatSwitchRef = useRef(null);

  const urlPlatform = searchParams.get("platform") || "linkedin";
  const urlFormat = searchParams.get("format") || "image";

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const qs = new URLSearchParams({
          platform: urlPlatform,
          format: urlFormat,
        });
        const { resp, data, ok } = await apiGet(`/api/studio/context?${qs.toString()}`, {
          cache: "no-store",
        });
        if (!active) return;
        if (!ok) {
          setError(apiError(resp, data, "Could not load studio workspace."));
        } else {
          setCtx(data);
        }
      } catch {
        if (active) setError("Can't reach the server. Refresh to try again.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const contentPlatforms = useMemo(() => ctx?.content_platforms || [], [ctx]);
  const platformsMap = useMemo(
    () => Object.fromEntries(contentPlatforms.map((p) => [p.key, p])),
    [contentPlatforms]
  );

  // Derive active platform and format directly from URL searchParams (single source of truth)
  const selectedPlatform = platformsMap[urlPlatform]
    ? urlPlatform
    : ctx?.initial_platform || "linkedin";

  const activeMeta = platformsMap[selectedPlatform] ||
    contentPlatforms[0] || {
      key: selectedPlatform,
      display_name: "LinkedIn",
      formats: ["image", "video"],
      default_aspect: "16:9",
      aspect_hint: "",
    };

  const effectiveFormat = useMemo(() => {
    const formats = activeMeta.formats || ["video"];
    if (!formats.includes("image")) return "video";
    if (!formats.includes("video")) return "image";
    return urlFormat === "video" ? "video" : "image";
  }, [activeMeta.formats, urlFormat]);

  function selectFormat(fmt) {
    const next = new URLSearchParams(searchParams);
    next.set("platform", selectedPlatform);
    if ((activeMeta.formats || []).length > 1) {
      next.set("format", fmt);
    } else {
      next.delete("format");
    }
    setSearchParams(next, { replace: true });
  }

  function handleFormatKeyDown(e) {
    if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(e.key)) return;
    const nodes = Array.from(formatSwitchRef.current?.querySelectorAll("button") || []);
    const idx = nodes.indexOf(document.activeElement);
    if (idx < 0) return;
    e.preventDefault();
    const values = ["image", "video"];
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
    const nextIdx = (idx + step + nodes.length) % nodes.length;
    nodes[nextIdx]?.focus();
    selectFormat(values[nextIdx]);
  }

  return (
    <>
      <header className={PAGE_HEAD_CLS}>
        <div className="col-start-1 relative flex items-center gap-3">
          <PlatformIcon platform={activeMeta.key} compact />
          <h1 className="mb-0 text-white">{activeMeta.display_name}</h1>
        </div>
        {(activeMeta.formats || []).length >= 2 && (
          <div className="col-start-2 row-start-1 row-span-3 self-center flex gap-2 relative max-[720px]:col-start-1 max-[720px]:row-auto">
            <div
              ref={formatSwitchRef}
              className="inline-grid grid-flow-col gap-0.5 p-[3px] m-0 bg-white/10 border border-white/25 rounded-[9px]"
              id="formatSwitch"
              role="radiogroup"
              aria-label="Post format"
              onKeyDown={handleFormatKeyDown}
            >
              <button
                type="button"
                role="radio"
                aria-checked={effectiveFormat === "image"}
                onClick={() => selectFormat("image")}
                className={`inline-flex items-center justify-center gap-1.5 min-h-8 py-1 px-3 rounded-[7px] text-[0.8125rem] font-semibold transition-colors ${
                  effectiveFormat === "image"
                    ? "bg-white text-brand-text shadow-sm"
                    : "bg-transparent text-white/85 hover:text-white hover:bg-white/10"
                }`}
              >
                <svg
                  className="shrink-0"
                  width="15"
                  height="15"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  aria-hidden="true"
                >
                  <rect x="3" y="3" width="18" height="18" rx="2" />
                  <circle cx="8.5" cy="8.5" r="1.5" />
                  <path d="m21 15-5-5L5 21" />
                </svg>
                Image post
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={effectiveFormat === "video"}
                onClick={() => selectFormat("video")}
                className={`inline-flex items-center justify-center gap-1.5 min-h-8 py-1 px-3 rounded-[7px] text-[0.8125rem] font-semibold transition-colors ${
                  effectiveFormat === "video"
                    ? "bg-white text-brand-text shadow-sm"
                    : "bg-transparent text-white/85 hover:text-white hover:bg-white/10"
                }`}
              >
                <svg
                  className="shrink-0"
                  width="15"
                  height="15"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  aria-hidden="true"
                >
                  <rect x="2" y="5" width="14" height="14" rx="2" />
                  <path d="m22 8-6 4 6 4V8z" />
                </svg>
                Video post
              </button>
            </div>
          </div>
        )}
      </header>

      <div
        id="testModeBanner"
        className="flex gap-3 items-start m-0 mb-4 py-3.5 px-4 rounded-[10px] bg-accent-soft border border-accent-line border-l-4 border-l-accent text-ink-2 text-[0.9375rem]"
        role="status"
        hidden={!testMode}
      >
        <UiIcon name="info" size={20} className="text-accent-text shrink-0 mt-0.5" />
        <p className="m-0">
          <strong className="text-ink">Test mode is on.</strong> Videos are made from free sample
          footage, and no AI credits are charged.
        </p>
      </div>

      <FlashBanner flash={error ? { message: error, kind: "error" } : null} />

      {loading && !ctx ? (
        <p className={HINT_CLS}>Loading studio…</p>
      ) : ctx ? (
        <>
          {effectiveFormat === "image" && (
            <LinkedInImageWorkspace
              company={ctx.company || company}
              initialDraft={ctx.draft}
              initialHasImage={ctx.has_image}
              linkedin={ctx.linkedin}
              linkedinReady={ctx.linkedin_ready}
              openaiModels={ctx.openai_models}
              linkedinFormats={ctx.linkedin_formats}
              initialFlash={ctx.flash || flash}
            />
          )}

          <VideoWorkspace
            company={ctx.company || company}
            models={ctx.models || []}
            platformsMap={platformsMap}
            selectedPlatform={selectedPlatform}
            linkedinPageName={ctx.linkedin_page_name || ""}
            visible={effectiveFormat === "video"}
            onTestModeChange={setTestMode}
          />
        </>
      ) : null}
    </>
  );
}
