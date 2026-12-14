import React, { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { apiDelete, apiError, apiGet } from "../api/client";
import FlashBanner from "../components/FlashBanner";
import { PlatformIcon, UiIcon } from "../components/Icons";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  BTN_GHOST,
  BTN_PRIMARY,
  HINT_CLS,
  PAGE_HEAD_CLS,
  PAGE_HEAD_PRIMARY,
  PANEL_CLS,
  SECTION_TITLE_CLS,
  SPINNER_CLS,
  statusPillClass,
} from "../ui/classes";

const SOCIAL_PLATFORMS = [
  { key: "all", label: "All Platforms", subtitle: "Every channel", supportsImages: true },
  { key: "linkedin", label: "LinkedIn", subtitle: "Photos & Videos", supportsImages: true },
  { key: "facebook_page", label: "Facebook", subtitle: "Videos", supportsImages: false },
  { key: "instagram_reels", label: "Instagram", subtitle: "Videos", supportsImages: false },
  { key: "tiktok", label: "TikTok", subtitle: "Videos", supportsImages: false },
  { key: "twitter_x", label: "X (Twitter)", subtitle: "Videos", supportsImages: false },
];

const MEDIA_TABS = [
  { key: "all", label: "All" },
  { key: "image", label: "Photos" },
  { key: "video", label: "Videos" },
];

function videoModeLabel(mode) {
  if (mode === "animated") return "animated video";
  if (mode === "talking_avatar") return "presenter video";
  return "video";
}

function videoStatusTone(status) {
  if (status === "COMPLETED") return "ok";
  if (["FAILED", "EXPIRED", "CANCELLED"].includes(status)) return "err";
  return "warn";
}

const CARD_BTN_GHOST = `${BTN_GHOST} min-h-8 py-1 px-2.5 text-[0.75rem]`;
const CARD_BTN_PRIMARY = `${BTN_PRIMARY} min-h-8 py-1 px-2.5 text-[0.75rem]`;

function DeleteControl({ label, isConfirming, isDeleting, onRequestConfirm, onCancel, onConfirm }) {
  if (isConfirming) {
    return (
      <>
        <button
          type="button"
          disabled={isDeleting}
          onClick={onConfirm}
          className="inline-flex items-center gap-1 min-h-8 py-1 px-2.5 rounded-[8px] text-[0.75rem] font-semibold bg-danger text-white hover:brightness-110 disabled:opacity-50 cursor-pointer"
        >
          {isDeleting ? "Deleting…" : "Confirm"}
        </button>
        <button
          type="button"
          disabled={isDeleting}
          onClick={onCancel}
          className={CARD_BTN_GHOST}
        >
          Cancel
        </button>
      </>
    );
  }
  return (
    <button
      type="button"
      onClick={onRequestConfirm}
      title={label}
      className="inline-flex items-center gap-1 min-h-8 py-1 px-2.5 rounded-[8px] text-[0.75rem] font-medium border border-[#f5c8c2] bg-danger-soft text-danger hover:bg-danger hover:text-white transition-colors cursor-pointer"
    >
      <UiIcon name="trash" size={13} />
      Delete
    </button>
  );
}

export default function HistoryPage() {
  useDocumentTitle("Content History");
  const [searchParams, setSearchParams] = useSearchParams();
  const initialPlatform = searchParams.get("platform");
  const validPlatform = SOCIAL_PLATFORMS.some((p) => p.key === initialPlatform)
    ? initialPlatform
    : "linkedin";

  const [imageItems, setImageItems] = useState([]);
  const [videoItems, setVideoItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [flash, setFlash] = useState(null);
  const [selectedPlatform, setSelectedPlatform] = useState(validPlatform);
  const [mediaTab, setMediaTab] = useState("all");
  const [confirmKey, setConfirmKey] = useState("");
  const [deletingKey, setDeletingKey] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const { resp, data, ok } = await apiGet("/api/history", { cache: "no-store" });
        if (!active) return;
        if (!ok) {
          setFlash({ message: apiError(resp, data, "Could not load content history."), kind: "error" });
        } else {
          setImageItems(data.image_items || []);
          setVideoItems(data.video_items || []);
        }
      } catch {
        if (active) {
          setFlash({ message: "Can't reach the server. Refresh to try again.", kind: "error" });
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const allItems = useMemo(() => {
    const imgs = imageItems.map((d) => ({
      uid: `image-${d.id}`,
      kind: "image",
      platform: "linkedin",
      createdAt: d.created_at || "",
      data: d,
    }));
    const vids = videoItems.map((v) => ({
      uid: `video-${v.id}`,
      kind: "video",
      platform: v.target_platform || "facebook_page",
      createdAt: v.created_at || "",
      data: v,
    }));
    return [...imgs, ...vids].sort((a, b) =>
      String(b.createdAt).localeCompare(String(a.createdAt))
    );
  }, [imageItems, videoItems]);

  const countsByPlatform = useMemo(() => {
    const map = {};
    for (const p of SOCIAL_PLATFORMS) {
      map[p.key] = { total: 0, image: 0, video: 0 };
    }
    for (const item of allItems) {
      map.all.total += 1;
      map.all[item.kind] += 1;
      if (map[item.platform]) {
        map[item.platform].total += 1;
        map[item.platform][item.kind] += 1;
      }
    }
    return map;
  }, [allItems]);

  const platformItems = useMemo(() => {
    if (selectedPlatform === "all") return allItems;
    return allItems.filter((item) => item.platform === selectedPlatform);
  }, [allItems, selectedPlatform]);

  const visibleItems = useMemo(() => {
    if (mediaTab === "all") return platformItems;
    return platformItems.filter((item) => item.kind === mediaTab);
  }, [platformItems, mediaTab]);

  const currentPlatformMeta =
    SOCIAL_PLATFORMS.find((p) => p.key === selectedPlatform) || SOCIAL_PLATFORMS[0];
  const currentCounts = countsByPlatform[selectedPlatform] || { total: 0, image: 0, video: 0 };

  function handleSelectPlatform(platformKey) {
    setSelectedPlatform(platformKey);
    setMediaTab("all");
    setConfirmKey("");
    setSearchParams(platformKey === "all" ? {} : { platform: platformKey }, { replace: true });
  }

  async function handleDelete(item) {
    setDeletingKey(item.uid);
    setFlash(null);
    const endpoint =
      item.kind === "image"
        ? `/api/history/images/${item.data.id}`
        : `/api/history/videos/${item.data.id}`;
    try {
      const { resp, data, ok } = await apiDelete(endpoint);
      if (!ok) {
        setFlash({
          message: apiError(resp, data, "Could not delete this item."),
          kind: "error",
        });
      } else {
        if (item.kind === "image") {
          setImageItems((prev) => prev.filter((d) => d.id !== item.data.id));
        } else {
          setVideoItems((prev) => prev.filter((v) => v.id !== item.data.id));
        }
        setConfirmKey("");
        setFlash({
          message: `${item.kind === "image" ? "Photo post" : "Video"} deleted permanently.`,
          kind: "ok",
        });
      }
    } catch {
      setFlash({ message: "Can't reach the server to delete this item.", kind: "error" });
    } finally {
      setDeletingKey("");
    }
  }

  const createHref =
    selectedPlatform === "all"
      ? "/create"
      : `/create?platform=${selectedPlatform}${
          mediaTab === "video"
            ? "&format=video"
            : selectedPlatform === "linkedin" && mediaTab === "image"
              ? "&format=image"
              : ""
        }`;

  return (
    <>
      <header className={PAGE_HEAD_CLS}>
        <div className="col-start-1 relative">
          <h1 className="mb-0 text-white">Content History</h1>
        </div>
        <div className="col-start-2 row-start-1 row-span-3 self-center flex gap-2 relative max-[720px]:col-start-1 max-[720px]:row-auto">
          <Link to={createHref} className={PAGE_HEAD_PRIMARY}>
            <UiIcon name="create" size={14} />
            Create content
          </Link>
        </div>
      </header>

      <FlashBanner flash={flash} />

      <div className="grid gap-3.5">
        {/* Social Platform Selector Cards */}
        <section aria-label="Social platforms">
          <div className="grid grid-cols-6 max-[960px]:grid-cols-3 max-[520px]:grid-cols-2 gap-2.5">
            {SOCIAL_PLATFORMS.map((p) => {
              const active = selectedPlatform === p.key;
              const stats = countsByPlatform[p.key] || { total: 0, image: 0, video: 0 };
              return (
                <button
                  key={p.key}
                  type="button"
                  onClick={() => handleSelectPlatform(p.key)}
                  aria-pressed={active}
                  className={`text-left rounded-[12px] border p-2.5 transition-all duration-150 flex flex-col gap-2 cursor-pointer ${
                    active
                      ? "bg-brand-soft/85 border-brand ring-2 ring-brand/20 shadow-card"
                      : "bg-surface border-line shadow-card hover:border-brand-line hover:bg-surface-2"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 w-full">
                    {p.key === "all" ? (
                      <span className="w-8 h-8 rounded-[8px] grid place-items-center bg-brand text-white shrink-0">
                        <UiIcon name="history" size={17} />
                      </span>
                    ) : (
                      <PlatformIcon platform={p.key} size="sm" />
                    )}
                    <span
                      className={`text-[0.75rem] font-bold tabular-nums px-2 py-0.5 rounded-full ${
                        active
                          ? "bg-brand text-white"
                          : "bg-surface-2 text-ink-2 border border-line"
                      }`}
                    >
                      {stats.total}
                    </span>
                  </div>
                  <div className="min-w-0">
                    <div className="font-display font-semibold text-[0.875rem] text-ink truncate">
                      {p.label}
                    </div>
                    <div className="text-[0.7rem] text-muted truncate">
                      {stats.total === 0
                        ? p.subtitle
                        : p.supportsImages
                          ? `${stats.image} photo${stats.image === 1 ? "" : "s"} · ${stats.video} video${stats.video === 1 ? "" : "s"}`
                          : `${stats.video} video${stats.video === 1 ? "" : "s"}`}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Opened Social Platform Data Panel */}
        <section className={`${PANEL_CLS} !p-4`} aria-labelledby="platformPanelTitle">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 mb-3 border-b border-line">
            <div className="flex items-center gap-2.5 min-w-0">
              {currentPlatformMeta.key === "all" ? (
                <span className="w-8 h-8 rounded-[8px] grid place-items-center bg-brand text-white shrink-0">
                  <UiIcon name="history" size={17} />
                </span>
              ) : (
                <PlatformIcon platform={currentPlatformMeta.key} size="sm" />
              )}
              <div className="min-w-0">
                <h2 className={`${SECTION_TITLE_CLS} m-0`} id="platformPanelTitle">
                  {currentPlatformMeta.label} Content
                </h2>
                <p className={`${HINT_CLS} m-0 mt-0.5`}>
                  {currentPlatformMeta.key === "all"
                    ? "All generated photos and videos across every social platform"
                    : currentPlatformMeta.supportsImages
                      ? `Browse and manage ${currentPlatformMeta.label} photos and videos`
                      : `Browse and manage ${currentPlatformMeta.label} videos`}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div
                className="inline-flex items-center gap-1 p-1 rounded-[10px] bg-surface-2 border border-line"
                role="tablist"
                aria-label="Filter media by type"
              >
                {MEDIA_TABS.filter(
                  (t) => t.key !== "image" || currentPlatformMeta.supportsImages || currentCounts.image > 0
                ).map((t) => {
                  const tabCount =
                    t.key === "all"
                      ? currentCounts.total
                      : t.key === "image"
                        ? currentCounts.image
                        : currentCounts.video;
                  const active = mediaTab === t.key;
                  return (
                    <button
                      key={t.key}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => {
                        setMediaTab(t.key);
                        setConfirmKey("");
                      }}
                      className={`inline-flex items-center gap-1.5 min-h-7 py-1 px-2.5 rounded-[7px] text-[0.75rem] transition-colors cursor-pointer ${
                        active
                          ? "bg-brand text-white font-semibold shadow-sm"
                          : "bg-transparent text-ink-2 font-medium hover:text-brand-text hover:bg-surface"
                      }`}
                    >
                      <span>{t.label}</span>
                      <span
                        className={`text-[0.6875rem] tabular-nums px-1.5 rounded-full ${
                          active ? "bg-white/20 text-white" : "bg-surface text-muted border border-line"
                        }`}
                      >
                        {tabCount}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {loading ? (
            <div className="flex items-center gap-2 py-8 justify-center text-sm text-muted">
              <span className={SPINNER_CLS} aria-hidden="true" />
              <span>Loading {currentPlatformMeta.label} content…</span>
            </div>
          ) : visibleItems.length === 0 ? (
            <div className="text-center py-8 px-5 border border-dashed border-line rounded-[12px]">
              <div className="w-12 h-12 rounded-full bg-accent-soft mx-auto mb-3 grid place-items-center text-accent-text shadow-[0_0_0_5px_var(--brand-soft)]">
                {currentPlatformMeta.key === "all" ? (
                  <UiIcon name={mediaTab === "video" ? "video" : "history"} size={22} />
                ) : (
                  <PlatformIcon platform={currentPlatformMeta.key} size="sm" />
                )}
              </div>
              <h3 className="text-brand-text mb-1">
                No {mediaTab === "image" ? "photos" : mediaTab === "video" ? "videos" : "content"} in{" "}
                {currentPlatformMeta.label} yet
              </h3>
              <p className="text-muted max-w-[44ch] mx-auto mb-4 text-[0.875rem]">
                {currentPlatformMeta.key === "all"
                  ? "Photos and videos you generate will open here by platform with download and delete controls."
                  : `Generate ${
                      mediaTab === "image"
                        ? "a photo post"
                        : mediaTab === "video"
                          ? "a video"
                          : currentPlatformMeta.supportsImages
                            ? "a photo or video"
                            : "a video"
                    } for ${currentPlatformMeta.label} to see it listed here.`}
              </p>
              <Link to={createHref} className={BTN_PRIMARY}>
                <UiIcon name="create" size={14} />
                Create for {currentPlatformMeta.key === "all" ? "your channels" : currentPlatformMeta.label}
              </Link>
            </div>
          ) : (
            <div className="grid grid-cols-3 max-[980px]:grid-cols-2 max-[620px]:grid-cols-1 gap-3.5" id="historyList">
              {visibleItems.map((item) => {
                const isConfirming = confirmKey === item.uid;
                const isDeleting = deletingKey === item.uid;

                if (item.kind === "image") {
                  const d = item.data;
                  return (
                    <article
                      key={item.uid}
                      className="flex flex-col bg-surface border border-line rounded-[12px] overflow-hidden shadow-card transition-all duration-150 hover:border-brand-line"
                      data-type="image"
                      data-platform="linkedin"
                    >
                      <div className="relative aspect-[16/10] bg-brand-soft overflow-hidden border-b border-line">
                        {d.image_url ? (
                          <img
                            src={d.image_url}
                            alt={d.alt_text || `LinkedIn photo #${d.id}`}
                            loading="lazy"
                            className="w-full h-full object-cover block"
                          />
                        ) : (
                          <div className="w-full h-full grid place-items-center text-brand-text">
                            <UiIcon name="image" size={28} />
                          </div>
                        )}
                        <span className="absolute top-2 left-2 inline-flex items-center gap-1 py-0.5 px-2 rounded-full text-[0.6875rem] font-semibold bg-black/65 text-white backdrop-blur-sm">
                          <UiIcon name="image" size={11} />
                          Photo
                        </span>
                        <span className="absolute top-2 right-2">
                          <span className={statusPillClass(d.linkedin_post_id ? "ok" : "")}>
                            {d.status_label}
                          </span>
                        </span>
                      </div>

                      <div className="p-3.5 flex-1 flex flex-col gap-2">
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <PlatformIcon platform="linkedin" size="xs" />
                            <strong className="text-[0.875rem] text-brand-text truncate">
                              LinkedIn photo #{d.id}
                            </strong>
                          </div>
                        </div>
                        <p className={`${HINT_CLS} m-0 text-[0.75rem]`}>
                          Created {d.created_label}
                        </p>
                        {d.caption && (
                          <p className="m-0 text-ink-2 text-[0.8125rem] line-clamp-3 break-words">
                            {d.caption}
                          </p>
                        )}

                        <div className="mt-auto pt-2.5 border-t border-line flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap gap-1.5 items-center">
                            {d.image_url && (
                              <>
                                <a
                                  href={d.image_url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className={CARD_BTN_GHOST}
                                >
                                  Open
                                </a>
                                <a href={`${d.image_url}?download=1`} className={CARD_BTN_PRIMARY}>
                                  Download
                                </a>
                              </>
                            )}
                          </div>

                          <div className="flex items-center gap-1.5 ml-auto">
                            <DeleteControl
                              label="Delete photo"
                              isConfirming={isConfirming}
                              isDeleting={isDeleting}
                              onRequestConfirm={() => setConfirmKey(item.uid)}
                              onCancel={() => setConfirmKey("")}
                              onConfirm={() => handleDelete(item)}
                            />
                          </div>
                        </div>
                      </div>
                    </article>
                  );
                }

                const v = item.data;
                const completedWithMedia = Boolean(v.media_url && v.status === "COMPLETED");
                return (
                  <article
                    key={item.uid}
                    className="flex flex-col bg-surface border border-line rounded-[12px] overflow-hidden shadow-card transition-all duration-150 hover:border-brand-line"
                    data-type="video"
                    data-platform={item.platform}
                  >
                    <div className="relative aspect-[16/10] bg-monitor overflow-hidden border-b border-line">
                      {completedWithMedia ? (
                        <video
                          src={`${v.media_url}#t=0.5`}
                          controls
                          preload="metadata"
                          playsInline
                          className="w-full h-full object-cover block"
                        />
                      ) : (
                        <div className="w-full h-full grid place-items-center text-monitor-ink">
                          <UiIcon name="video" size={28} />
                        </div>
                      )}
                      <span className="absolute top-2 left-2 inline-flex items-center gap-1 py-0.5 px-2 rounded-full text-[0.6875rem] font-semibold bg-black/65 text-white backdrop-blur-sm pointer-events-none">
                        <UiIcon name="video" size={11} />
                        Video
                      </span>
                      <span className="absolute top-2 right-2 pointer-events-none">
                        <span className={statusPillClass(videoStatusTone(v.status))}>
                          {v.status_label}
                        </span>
                      </span>
                    </div>

                    <div className="p-3.5 flex-1 flex flex-col gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <PlatformIcon platform={item.platform} size="xs" />
                        <strong className="text-[0.875rem] text-brand-text truncate">
                          {v.platform_label} {videoModeLabel(v.generation_mode)} #{v.id}
                        </strong>
                      </div>
                      <p className={`${HINT_CLS} m-0 text-[0.75rem]`}>
                        Created {v.created_label}
                        {v.duration ? ` · ${v.duration}s` : ""} · {v.publish_summary}
                      </p>
                      {v.prompt && (
                        <p className="m-0 text-ink-2 text-[0.8125rem] line-clamp-3 break-words">
                          {v.prompt}
                        </p>
                      )}
                      {!completedWithMedia && v.error_message && (
                        <p className="m-0 text-danger text-[0.8125rem] break-words">
                          {v.error_message}
                        </p>
                      )}

                      <div className="mt-auto pt-2.5 border-t border-line flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap gap-1.5 items-center">
                          {completedWithMedia && (
                            <>
                              <a
                                href={v.media_url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className={CARD_BTN_GHOST}
                              >
                                Watch
                              </a>
                              <a href={`${v.media_url}?download=1`} className={CARD_BTN_PRIMARY}>
                                Download MP4
                              </a>
                            </>
                          )}
                        </div>

                        <div className="flex items-center gap-1.5 ml-auto">
                          <DeleteControl
                            label="Delete video"
                            isConfirming={isConfirming}
                            isDeleting={isDeleting}
                            onRequestConfirm={() => setConfirmKey(item.uid)}
                            onCancel={() => setConfirmKey("")}
                            onConfirm={() => handleDelete(item)}
                          />
                        </div>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </>
  );
}
