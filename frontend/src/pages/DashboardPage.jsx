import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { apiError, apiGet } from "../api/client";
import FlashBanner from "../components/FlashBanner";
import { PlatformIcon, UiIcon } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  BTN_GHOST,
  HINT_CLS,
  PAGE_HEAD_CLS,
  PAGE_HEAD_PRIMARY,
  PANEL_CLS,
  SECTION_TITLE_CLS,
} from "../ui/classes";

const PLATFORM_BAR_COLOR = {
  linkedin: "bg-[#0a66c2]",
  facebook_page: "bg-[#1877f2]",
  instagram_reels: "bg-[linear-gradient(180deg,#f58529_0%,#dd2a7b_55%,#8134af_100%)]",
  tiktok: "bg-[#111111]",
  twitter_x: "bg-[#0f1419]",
};

const PLATFORM_FILTERS = [
  { key: "all", label: "All Platforms" },
  { key: "linkedin", label: "LinkedIn" },
  { key: "facebook_page", label: "Facebook" },
  { key: "instagram_reels", label: "Instagram" },
  { key: "tiktok", label: "TikTok" },
  { key: "twitter_x", label: "X (Twitter)" },
];

export default function DashboardPage() {
  useDocumentTitle("Dashboard");
  const { flash } = useAuth();
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [selectedPlatform, setSelectedPlatform] = useState("all");
  const [monthRange, setMonthRange] = useState(6);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const { resp, data: json, ok } = await apiGet("/api/dashboard", { cache: "no-store" });
        if (!active) return;
        if (!ok) {
          setError(apiError(resp, json, "Could not load dashboard."));
        } else {
          setData(json);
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
  }, []);

  const platformStats = useMemo(() => data?.platform_stats || [], [data]);
  const monthlyStats = useMemo(() => data?.monthly_stats || [], [data]);

  const totals = useMemo(() => {
    const totalCreated = platformStats.reduce((s, p) => s + (p.created_count || 0), 0);
    const totalUploaded = platformStats.reduce((s, p) => s + (p.uploaded_count || 0), 0);
    const connected = data?.connected_video_count || 0;
    return { totalCreated, totalUploaded, connected };
  }, [platformStats, data]);

  const maxGraphValue = useMemo(() => {
    const maxVal = platformStats.reduce(
      (m, p) => Math.max(m, p.created_count || 0, p.uploaded_count || 0),
      0
    );
    return Math.max(4, maxVal);
  }, [platformStats]);

  const monthlySeries = useMemo(() => {
    const slice = monthRange === 6 ? monthlyStats.slice(-6) : monthlyStats;
    return slice.map((m) => {
      if (selectedPlatform === "all") {
        return {
          ...m,
          uploaded: m.uploaded_count || 0,
          created: m.created_count || 0,
        };
      }
      const plat = m.by_platform?.[selectedPlatform] || {};
      return {
        ...m,
        uploaded: plat.uploaded_count || 0,
        created: plat.created_count || 0,
      };
    });
  }, [monthlyStats, monthRange, selectedPlatform]);

  const maxMonthlyValue = useMemo(() => {
    const maxVal = monthlySeries.reduce(
      (m, item) => Math.max(m, item.created, item.uploaded),
      0
    );
    return Math.max(4, maxVal);
  }, [monthlySeries]);

  const monthlyHighlights = useMemo(() => {
    const current = monthlySeries[monthlySeries.length - 1] || {
      full_label: "This Month",
      uploaded: 0,
      created: 0,
    };
    const previous = monthlySeries[monthlySeries.length - 2] || {
      full_label: "Last Month",
      uploaded: 0,
      created: 0,
    };
    const peak = monthlySeries.reduce(
      (best, cur) =>
        cur.uploaded + cur.created > best.uploaded + best.created ? cur : best,
      monthlySeries[0] || { full_label: "—", uploaded: 0, created: 0 }
    );
    const totalUploadedRange = monthlySeries.reduce((s, m) => s + m.uploaded, 0);
    const totalCreatedRange = monthlySeries.reduce((s, m) => s + m.created, 0);
    return { current, previous, peak, totalUploadedRange, totalCreatedRange };
  }, [monthlySeries]);

  const selectedPlatformLabel =
    PLATFORM_FILTERS.find((p) => p.key === selectedPlatform)?.label || "All Platforms";

  return (
    <>
      <header className={PAGE_HEAD_CLS}>
        <div className="col-start-1 relative">
          <h1 className="mb-0 text-white">Dashboard</h1>
        </div>
        <div className="col-start-2 row-start-1 row-span-3 self-center flex gap-2 relative max-[720px]:col-start-1 max-[720px]:row-auto">
          <Link to="/create" className={PAGE_HEAD_PRIMARY}>
            <UiIcon name="create" size={14} />
            Create content
          </Link>
        </div>
      </header>

      <FlashBanner flash={error ? { message: error, kind: "error" } : flash} />

      {loading && !data ? (
        <p className={HINT_CLS}>Loading dashboard…</p>
      ) : (
        <div className="grid gap-3.5">
          {/* Compact stats summary */}
          <div className="grid grid-cols-3 max-[720px]:grid-cols-1 gap-2.5">
            <div className="bg-surface border border-line border-t-[3px] border-t-accent rounded-[12px] py-2.5 px-3.5 shadow-card">
              <span className="text-muted text-[0.75rem] block">Total Uploaded</span>
              <strong className="block font-display text-[1.35rem] font-semibold leading-[1.2] text-brand-text tabular-nums mt-0.5">
                {totals.totalUploaded}
              </strong>
            </div>
            <div className="bg-surface border border-line border-t-[3px] border-t-brand rounded-[12px] py-2.5 px-3.5 shadow-card">
              <span className="text-muted text-[0.75rem] block">Total Created Posts</span>
              <strong className="block font-display text-[1.35rem] font-semibold leading-[1.2] text-brand-text tabular-nums mt-0.5">
                {totals.totalCreated}
              </strong>
            </div>
            <div className="bg-surface border border-line border-t-[3px] border-t-[#1769aa] rounded-[12px] py-2.5 px-3.5 shadow-card">
              <span className="text-muted text-[0.75rem] block">Connected Platforms</span>
              <strong className="block font-display text-[1.35rem] font-semibold leading-[1.2] text-brand-text tabular-nums mt-0.5">
                {totals.connected} of 5
              </strong>
            </div>
          </div>

          {/* Platform Uploads Graph */}
          <section className={`${PANEL_CLS} !p-4`} aria-labelledby="graphTitle">
            <div className="flex flex-wrap items-center justify-between gap-2.5 mb-3">
              <div>
                <h2 className={`${SECTION_TITLE_CLS} m-0`} id="graphTitle">
                  Platform Uploads Graph
                </h2>
                <p className={`${HINT_CLS} m-0 mt-0.5`}>
                  Uploaded vs created posts across LinkedIn, Facebook, Instagram, TikTok &amp; X
                </p>
              </div>
              <div className="flex items-center gap-4 text-[0.75rem] font-medium text-ink-2">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-[3px] bg-accent inline-block" />
                  Uploaded
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-[3px] bg-brand-soft border border-brand-line inline-block" />
                  Created
                </span>
              </div>
            </div>

            {/* Bar Chart */}
            <div className="relative pt-2 pb-1">
              {/* Background horizontal reference lines */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 top-2 bottom-[3.25rem] flex flex-col justify-between"
              >
                {[0, 1, 2, 3].map((lineIdx) => (
                  <div key={lineIdx} className="w-full border-t border-dashed border-line" />
                ))}
              </div>

              <div className="relative z-[1] grid grid-cols-5 max-[720px]:grid-cols-2 max-[480px]:grid-cols-1 gap-2 items-end">
                {platformStats.map((stat) => {
                  const uploadedPct = Math.round(
                    ((stat.uploaded_count || 0) / maxGraphValue) * 100
                  );
                  const createdPct = Math.round(
                    ((stat.created_count || 0) / maxGraphValue) * 100
                  );
                  const isActiveFilter = selectedPlatform === stat.key;

                  return (
                    <div
                      key={stat.key}
                      onClick={() =>
                        setSelectedPlatform((cur) => (cur === stat.key ? "all" : stat.key))
                      }
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          setSelectedPlatform((cur) => (cur === stat.key ? "all" : stat.key));
                        }
                      }}
                      title={`Filter monthly graph by ${stat.display_name}`}
                      className={`group cursor-pointer rounded-[10px] border p-2 transition-all duration-150 ${
                        isActiveFilter
                          ? "border-brand bg-brand-soft/60 shadow-sm"
                          : "border-transparent hover:border-line hover:bg-surface-2"
                      }`}
                    >
                      {/* Bars stage */}
                      <div className="h-28 flex items-end justify-center gap-2 px-1.5 pb-1.5 border-b border-line">
                        {/* Uploaded bar */}
                        <div className="flex flex-col items-center justify-end h-full w-7">
                          <span className="text-[0.75rem] font-bold text-brand-text tabular-nums mb-1">
                            {stat.uploaded_count}
                          </span>
                          <div
                            className={`w-full rounded-t-[6px] transition-all duration-300 ${
                              PLATFORM_BAR_COLOR[stat.key] || "bg-accent"
                            }`}
                            style={{
                              height: `${stat.uploaded_count > 0 ? Math.max(10, uploadedPct) : 4}%`,
                              opacity: stat.uploaded_count > 0 ? 1 : 0.25,
                            }}
                          />
                        </div>

                        {/* Created bar */}
                        <div className="flex flex-col items-center justify-end h-full w-7">
                          <span className="text-[0.75rem] font-semibold text-muted tabular-nums mb-1">
                            {stat.created_count}
                          </span>
                          <div
                            className="w-full rounded-t-[6px] bg-brand-soft border border-brand-line transition-all duration-300"
                            style={{
                              height: `${stat.created_count > 0 ? Math.max(10, createdPct) : 4}%`,
                            }}
                          />
                        </div>
                      </div>

                      {/* Platform Label */}
                      <div className="pt-2 flex items-center justify-center gap-1.5">
                        <PlatformIcon platform={stat.key} size="xs" />
                        <span className="font-display font-semibold text-[0.8125rem] text-ink truncate">
                          {stat.display_name}
                        </span>
                      </div>
                      <p className="m-0 mt-0.5 text-center text-[0.7rem] text-muted tabular-nums">
                        {stat.uploaded_count} uploaded · {stat.created_count} created
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Monthly Uploads & Activity Graph */}
          <section className={`${PANEL_CLS} !p-4`} aria-labelledby="monthlyGraphTitle">
            <div className="flex flex-wrap items-center justify-between gap-2.5 mb-3">
              <div>
                <h2 className={`${SECTION_TITLE_CLS} m-0`} id="monthlyGraphTitle">
                  Monthly Uploads Graph
                </h2>
                <p className={`${HINT_CLS} m-0 mt-0.5`}>
                  Month-by-month uploaded vs created content for {selectedPlatformLabel}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div
                  className="inline-flex items-center gap-1 p-1 rounded-[9px] bg-surface-2 border border-line"
                  role="group"
                  aria-label="Select month range"
                >
                  {[6, 12].map((rangeVal) => (
                    <button
                      key={rangeVal}
                      type="button"
                      aria-pressed={monthRange === rangeVal}
                      onClick={() => setMonthRange(rangeVal)}
                      className={`min-h-7 py-0.5 px-2.5 rounded-[6px] text-[0.75rem] transition-colors cursor-pointer ${
                        monthRange === rangeVal
                          ? "bg-brand text-white font-semibold shadow-sm"
                          : "bg-transparent text-ink-2 font-medium hover:text-brand-text"
                      }`}
                    >
                      {rangeVal} Months
                    </button>
                  ))}
                </div>
                <Link
                  to={
                    selectedPlatform === "all"
                      ? "/history"
                      : `/history?platform=${selectedPlatform}`
                  }
                  className={`${BTN_GHOST} min-h-8 py-1 px-3 text-[0.75rem]`}
                >
                  <UiIcon name="history" size={14} />
                  Content History
                </Link>
              </div>
            </div>

            {/* Platform Filter Pills + Quick Monthly Summary */}
            <div className="flex flex-wrap items-center justify-between gap-2.5 mb-3">
              <div
                className="flex flex-wrap gap-1.5 items-center"
                role="toolbar"
                aria-label="Filter monthly graph by platform"
              >
                {PLATFORM_FILTERS.map((f) => (
                  <button
                    key={f.key}
                    type="button"
                    aria-pressed={selectedPlatform === f.key}
                    onClick={() => setSelectedPlatform(f.key)}
                    className={`min-h-7 py-0.5 px-2.5 rounded-full border text-[0.75rem] transition-colors cursor-pointer ${
                      selectedPlatform === f.key
                        ? "bg-brand text-brand-ink border-brand font-semibold"
                        : "border-line-strong bg-surface text-ink-2 font-medium hover:border-brand-line hover:bg-brand-soft hover:text-brand-text"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-4 text-[0.75rem] font-medium text-ink-2">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-[3px] bg-accent inline-block" />
                  Uploaded ({monthlyHighlights.totalUploadedRange})
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-[3px] bg-brand inline-block opacity-30" />
                  Created ({monthlyHighlights.totalCreatedRange})
                </span>
              </div>
            </div>

            {/* Monthly Bar Chart */}
            <div className="relative pt-2 pb-1">
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 top-2 bottom-9 flex flex-col justify-between"
              >
                {[0, 1, 2, 3].map((lineIdx) => (
                  <div key={lineIdx} className="w-full border-t border-dashed border-line" />
                ))}
              </div>

              <div
                className={`relative z-[1] grid gap-1.5 items-end ${
                  monthRange === 6
                    ? "grid-cols-6 max-[620px]:grid-cols-3"
                    : "grid-cols-12 max-[900px]:grid-cols-6 max-[520px]:grid-cols-4"
                }`}
              >
                {monthlySeries.map((m) => {
                  const uploadedPct = Math.round((m.uploaded / maxMonthlyValue) * 100);
                  const createdPct = Math.round((m.created / maxMonthlyValue) * 100);
                  const isCurrent =
                    monthlySeries.length > 0 &&
                    m.month_key === monthlySeries[monthlySeries.length - 1].month_key;
                  return (
                    <div
                      key={m.month_key}
                      title={`${m.full_label}: ${m.uploaded} uploaded, ${m.created} created`}
                      className={`rounded-[10px] p-1.5 transition-colors ${
                        isCurrent ? "bg-brand-soft/60 border border-brand-line/60" : "hover:bg-surface-2"
                      }`}
                    >
                      <div className="h-28 flex items-end justify-center gap-1.5 px-1 pb-1.5 border-b border-line">
                        <div className="flex flex-col items-center justify-end h-full w-4 max-[620px]:w-3.5">
                          <span className="text-[0.6875rem] font-bold text-brand-text tabular-nums mb-0.5">
                            {m.uploaded}
                          </span>
                          <div
                            className="w-full rounded-t-[4px] bg-accent transition-all duration-300"
                            style={{
                              height: `${m.uploaded > 0 ? Math.max(10, uploadedPct) : 4}%`,
                              opacity: m.uploaded > 0 ? 1 : 0.25,
                            }}
                          />
                        </div>
                        <div className="flex flex-col items-center justify-end h-full w-4 max-[620px]:w-3.5">
                          <span className="text-[0.6875rem] font-semibold text-muted tabular-nums mb-0.5">
                            {m.created}
                          </span>
                          <div
                            className="w-full rounded-t-[4px] bg-brand-soft border border-brand-line transition-all duration-300"
                            style={{
                              height: `${m.created > 0 ? Math.max(10, createdPct) : 4}%`,
                            }}
                          />
                        </div>
                      </div>
                      <div className="pt-1.5 text-center">
                        <span
                          className={`block text-[0.75rem] tabular-nums ${
                            isCurrent ? "font-bold text-brand-text" : "font-medium text-ink-2"
                          }`}
                        >
                          {m.label}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Monthly Summary Strip */}
            <div className="grid grid-cols-3 max-[640px]:grid-cols-1 gap-2.5 mt-3 pt-3 border-t border-line">
              <div className="rounded-[10px] bg-surface-2 border border-line py-2 px-3 flex items-center justify-between gap-2">
                <span className="text-[0.75rem] text-muted">
                  This Month ({monthlyHighlights.current.label || "Now"})
                </span>
                <strong className="text-[0.8125rem] font-semibold text-brand-text tabular-nums">
                  {monthlyHighlights.current.uploaded} uploaded · {monthlyHighlights.current.created} created
                </strong>
              </div>
              <div className="rounded-[10px] bg-surface-2 border border-line py-2 px-3 flex items-center justify-between gap-2">
                <span className="text-[0.75rem] text-muted">
                  Last Month ({monthlyHighlights.previous.label || "Prev"})
                </span>
                <strong className="text-[0.8125rem] font-semibold text-ink tabular-nums">
                  {monthlyHighlights.previous.uploaded} uploaded · {monthlyHighlights.previous.created} created
                </strong>
              </div>
              <div className="rounded-[10px] bg-surface-2 border border-line py-2 px-3 flex items-center justify-between gap-2">
                <span className="text-[0.75rem] text-muted">Peak Month</span>
                <strong className="text-[0.8125rem] font-semibold text-ink tabular-nums">
                  {monthlyHighlights.peak.full_label} ({monthlyHighlights.peak.created + monthlyHighlights.peak.uploaded})
                </strong>
              </div>
            </div>
          </section>
        </div>
      )}
    </>
  );
}
