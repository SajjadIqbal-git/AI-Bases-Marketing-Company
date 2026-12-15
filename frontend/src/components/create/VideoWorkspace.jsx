import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { apiError, apiGet, apiPost } from "../../api/client";
import {
  BTN_GHOST,
  BTN_PRIMARY,
  CARD_CLS,
  CHECKLINE_CLS,
  HINT_CLS,
  statusPillClass,
} from "../../ui/classes";
import FlashBanner from "../FlashBanner";
import { UiIcon } from "../Icons";

const AVATAR_MODEL_IDS = [
  "minimax/h3-max/lip-sync/image-to-video",
  "fal-ai/kling-video/ai-avatar/v2/standard",
  "fal-ai/kling-video/ai-avatar/v2/pro",
];
const DEFAULT_SCENE_MODEL = "minimax/h3-max-turbo/text-to-video";
const STATUS_LABELS = {
  QUEUED: "Queued",
  CLAIMED: "Starting",
  SUBMITTING: "Starting",
  PROCESSING: "Generating",
  DOWNLOADING: "Editing",
  COMPOSING: "Finishing",
  COMPLETED: "Ready",
  FAILED: "Failed",
  CANCEL_REQUESTED: "Cancelling…",
  CANCELLED: "Cancelled",
  EXPIRED: "Expired",
};
const TERMINAL_STATUSES = ["COMPLETED", "FAILED", "CANCELLED", "EXPIRED"];
const STAGE_FOR_STATUS = {
  QUEUED: 0,
  CLAIMED: 1,
  SUBMITTING: 2,
  PROCESSING: 2,
  DOWNLOADING: 3,
  COMPOSING: 4,
};
const OPENAI_VIDEO_USD_PER_SECOND = 0.012;
const RESOLUTION_LABELS = {
  "480P": "480p",
  "512P": "512p",
  "720P": "720p",
  "768P": "720p",
  "1080P": "1080p",
};
const DURATION_OPTIONS = new Set(["auto", "5", "10", "15", "20", "30", "40", "45", "60"]);
const POLL_MIN_MS = 2500;
const POLL_MAX_MS = 10000;
const QUEUE_WARN_MS = 60000;
const PROGRESS_STEPS = [
  "Understanding your idea",
  "Planning the scenes",
  "Recording the voiceover and generating footage",
  "Editing the cut and adding captions and music",
  "Finishing the video",
];

const STEP_RAIL_CARD =
  "relative ml-11 mb-3.5 max-[720px]:ml-0 bg-surface border border-line rounded-[14px] pt-4 px-5 pb-5 max-[720px]:p-4 shadow-card transition-[border-color,box-shadow] duration-150 focus-within:border-brand-line focus-within:shadow-[0_0_0_3px_var(--brand-soft),var(--shadow-card)] before:content-[''] before:absolute before:-left-[1.875rem] before:top-11 before:-bottom-3.5 before:w-0.5 before:bg-[linear-gradient(180deg,var(--brand-line),var(--accent-line))] last:before:hidden max-[720px]:before:hidden";

const STEP_NUM_CLS =
  "absolute -left-11 top-4 max-[720px]:static inline-grid place-items-center w-[1.875rem] h-[1.875rem] rounded-full text-white font-sans text-[0.8125rem] font-bold shrink-0 tabular-nums bg-[linear-gradient(135deg,#1769aa_0%,#0f8b8d_100%)] shadow-[0_4px_12px_-4px_rgba(23,105,170,0.55)]";

const STEP_TITLE_CLS =
  "flex items-center gap-2.5 m-0 mb-4 pt-0.5 font-display font-semibold text-[1.0625rem] text-brand-text";

function statusLabel(status) {
  return (
    STATUS_LABELS[status] ||
    String(status || "")
      .replace(/_/g, " ")
      .toLowerCase()
      .replace(/^./, (c) => c.toUpperCase())
  );
}

function styleCardClass(selected, disabled) {
  const base =
    "relative flex flex-col gap-1.5 pt-3.5 px-4 pb-4 rounded-[10px] border text-left transition-all duration-200";
  if (disabled) {
    return `${base} opacity-60 cursor-not-allowed bg-surface-2 border-line-strong text-inherit`;
  }
  if (selected) {
    return `${base} border-brand bg-brand-soft text-inherit shadow-[inset_0_0_0_1px_var(--brand)] hover:-translate-y-0.5 hover:border-accent hover:shadow-[0_10px_24px_-12px_rgba(23,105,170,0.28)]`;
  }
  return `${base} border-line-strong bg-surface text-inherit hover:-translate-y-0.5 hover:border-accent hover:shadow-[0_10px_24px_-12px_rgba(23,105,170,0.28)]`;
}

export default function VideoWorkspace({
  company,
  models,
  platformsMap,
  selectedPlatform,
  linkedinPageName,
  visible,
  onTestModeChange,
}) {
  const meta = platformsMap[selectedPlatform] || {
    key: selectedPlatform,
    display_name: selectedPlatform || "Video",
    formats: ["video"],
    default_aspect: "16:9",
    aspect_hint: "",
  };

  const promptRef = useRef(null);
  const customDurRef = useRef(null);
  const costApproveRef = useRef(null);
  const costWrapRef = useRef(null);

  const [banner, setBanner] = useState(null);
  const [validatedPlan, setValidatedPlan] = useState(null);
  const [validatingPlan, setValidatingPlan] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [selectedStyle, setSelectedStyle] = useState("realistic");
  const [animationStyle, setAnimationStyle] = useState("anim_3d");
  const [cartoonCharacter, setCartoonCharacter] = useState("auto");

  const [durationSelect, setDurationSelect] = useState("15");
  const [customDuration, setCustomDuration] = useState("25");
  const [durationHint, setDurationHint] = useState("15 seconds selected.");
  const [aspectRatio, setAspectRatio] = useState(meta.default_aspect || "9:16");

  const [language, setLanguage] = useState("en");
  const [voiceover, setVoiceover] = useState("en");
  const [voiceGender, setVoiceGender] = useState("auto");
  const [presenterAge, setPresenterAge] = useState("auto");
  const [voiceStyle, setVoiceStyle] = useState("auto");
  const [subtitles, setSubtitles] = useState("en");
  const [music, setMusic] = useState("none");

  const [falModel, setFalModel] = useState(DEFAULT_SCENE_MODEL);
  const [falRes, setFalRes] = useState("768P");
  const [subtitleSize, setSubtitleSize] = useState(20);
  const [subtitlePos, setSubtitlePos] = useState("bottom");
  const [musicVolume, setMusicVolume] = useState(0.2);

  const [readinessLoaded, setReadinessLoaded] = useState(false);
  const [readinessFailed, setReadinessFailed] = useState(false);
  const [freeMode, setFreeMode] = useState(false);
  const [falVideoReady, setFalVideoReady] = useState(false);
  const [openaiVideoReady, setOpenaiVideoReady] = useState(false);
  const [realisticReady, setRealisticReady] = useState(true);
  const [presenterReady, setPresenterReady] = useState(true);
  const [workerOnline, setWorkerOnline] = useState(true);
  const [voReady, setVoReady] = useState(true);
  const [animationStylesList, setAnimationStylesList] = useState([
    { key: "anim_3d", label: "3D Character Animation" },
    { key: "anim_2d", label: "2D Character Animation" },
    { key: "anim_3d_motion", label: "3D Motion Graphics" },
    { key: "anim_3d_explainer", label: "3D Corporate Explainer" },
  ]);
  const [cartoonCharactersList, setCartoonCharactersList] = useState([
    { key: "auto", label: "Auto (match the voiceover)" },
    { key: "male", label: "Saudi professional man (thobe & shemagh)" },
    { key: "female", label: "Saudi professional woman (abaya & hijab)" },
  ]);
  const [musicTracks, setMusicTracks] = useState([]);

  const [costApproved, setCostApproved] = useState(false);
  const [estimateState, setEstimateState] = useState("loading");
  const [estimateMeta, setEstimateMeta] = useState("Checking the cost estimate…");
  const estimateSeqRef = useRef(0);
  const estimateTimerRef = useRef(null);

  const [planBox, setPlanBox] = useState(null);
  const lastPlanRef = useRef(null);
  const [publishCaption, setPublishCaption] = useState("");
  const lastAutoCaptionRef = useRef("");
  const [captionOptions, setCaptionOptions] = useState([]);
  const [captionOptionIdx, setCaptionOptionIdx] = useState(0);
  const [captionSourceHint, setCaptionSourceHint] = useState("");

  const [suggesting, setSuggesting] = useState(false);
  const [planning, setPlanning] = useState(false);
  const [recommendingDur, setRecommendingDur] = useState(false);
  const [videoSubmitting, setVideoSubmitting] = useState(false);

  const [activeJob, setActiveJob] = useState(null);
  const [progressStage, setProgressStage] = useState(0);
  const [cancelling, setCancelling] = useState(false);
  const [publishing, setPublishing] = useState(false);
  const [publishResults, setPublishResults] = useState("");
  const [linkedinAs, setLinkedinAs] = useState("linkedin_personal");
  const [platformsCache, setPlatformsCache] = useState([]);

  const pollRef = useRef({
    id: null,
    timer: null,
    inFlight: false,
    delay: POLL_MIN_MS,
    failures: 0,
    gen: 0,
    lastStatus: null,
    queuedSince: 0,
    queueWarned: false,
  });

  const workerOnlineRef = useRef(workerOnline);
  workerOnlineRef.current = workerOnline;
  const visibleRef = useRef(visible);
  visibleRef.current = visible;
  const selectedPlatformRef = useRef(selectedPlatform);
  selectedPlatformRef.current = selectedPlatform;

  useEffect(() => {
    if (meta.default_aspect && meta.default_aspect !== aspectRatio) {
      setAspectRatio(meta.default_aspect);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPlatform]);

  const resolvedDurationValue = useCallback(
    (durSel = durationSelect, customVal = customDuration) => {
      if (durSel === "auto") return null;
      if (durSel === "custom") {
        const n = Number(customVal);
        return Number.isFinite(n) && customVal !== "" ? n : NaN;
      }
      return Number(durSel);
    },
    [durationSelect, customDuration]
  );

  const isCustomDurationInvalid = useCallback(
    (durSel = durationSelect, customVal = customDuration) => {
      if (durSel !== "custom") return false;
      const n = resolvedDurationValue(durSel, customVal);
      return !Number.isFinite(n) || n < 5 || n > 60;
    },
    [durationSelect, customDuration, resolvedDurationValue]
  );

  const defaultRealisticModel = useCallback(
    (style = selectedStyle, modelId = falModel) => {
      const chosenId =
        style === "talking_avatar"
          ? AVATAR_MODEL_IDS.includes(modelId)
            ? modelId
            : AVATAR_MODEL_IDS[0]
          : modelId;
      return (
        models.find((m) => m.id === chosenId) ||
        models.find((m) => m.mode === "realistic" && m.generation_mode === "text_to_video") ||
        models[0]
      );
    },
    [models, selectedStyle, falModel]
  );

  const videoCostKind = useCallback(
    (style = selectedStyle) => {
      if (freeMode || style === "animated") return "free";
      if (falVideoReady) return "fal";
      if (style === "realistic" && openaiVideoReady) return "openai";
      return "free";
    },
    [freeMode, falVideoReady, openaiVideoReady, selectedStyle]
  );

  const refreshEstimate = useCallback(
    ({
      delay = 0,
      style = selectedStyle,
      durSel = durationSelect,
      customVal = customDuration,
      modelId = falModel,
      resVal = falRes,
      loaded = readinessLoaded,
    } = {}) => {
      const seq = ++estimateSeqRef.current;
      clearTimeout(estimateTimerRef.current);
      setCostApproved(false);

      const kind = videoCostKind(style);
      if (!loaded) {
        setEstimateState("loading");
        return;
      }
      if (kind === "free") {
        setEstimateState("none");
        return;
      }

      if (isCustomDurationInvalid(durSel, customVal)) {
        setEstimateState("error");
        setEstimateMeta("Enter a custom length between 5 and 60 seconds to see the cost estimate.");
        return;
      }

      setEstimateState("loading");
      setEstimateMeta("Checking the cost estimate…");

      const finish = (ok, text) => {
        if (seq !== estimateSeqRef.current) return;
        setEstimateState(ok ? "ok" : "error");
        setEstimateMeta(text);
      };

      estimateTimerRef.current = setTimeout(async () => {
        const requested = resolvedDurationValue(durSel, customVal);
        if (kind === "openai") {
          const secs = requested === null ? 60 : Math.max(5, Math.min(60, Math.round(requested)));
          let usdNum = OPENAI_VIDEO_USD_PER_SECOND * secs;
          try {
            const { resp, data } = await apiPost("/api/video/estimate", {
              model: "openai/ai-scene-video-v1",
              duration: secs,
              resolution: "720P",
              scene_count: 1,
            });
            if (resp.ok && data?.estimate && typeof data.estimate.estimated_total_usd === "number") {
              usdNum = data.estimate.estimated_total_usd;
            }
          } catch {
            // keep local rate
          }
          if (seq !== estimateSeqRef.current) return;
          const usd = usdNum.toFixed(2);
          const text =
            requested === null
              ? `Estimated cost: up to about $${usd} (AI-generated scenes; the AI picks the length, at most 60 seconds).`
              : `Estimated cost: about $${usd} (${secs} seconds of AI-generated scenes with narration).`;
          finish(true, text);
          return;
        }

        const m = defaultRealisticModel(style, modelId);
        if (!m) {
          finish(false, "No video model is configured.");
          return;
        }
        const requestedDur = requested || 15;
        const isPresenter = (m.generation_mode || m.mode) === "talking_avatar";
        const isMulti =
          !isPresenter && requestedDur >= 10 && (m.generation_mode || m.mode) === "text_to_video";
        const supported = m.durations || [5];
        const candidates = supported.filter((d) => d <= Math.min(15, requestedDur));
        const dur = isPresenter
          ? Math.max(5, Math.min(60, Math.round(requestedDur)))
          : isMulti
            ? 5
            : candidates.length
              ? Math.max(...candidates)
              : m.default_duration || 5;
        const rawRes = resVal || m.default_resolution;
        const resCode = (m.supported_resolutions || []).includes(rawRes)
          ? rawRes
          : m.default_resolution;
        const resLabel =
          RESOLUTION_LABELS[String(resCode).toUpperCase()] || String(resCode).toLowerCase();

        let resp = null;
        let data = {};
        try {
          const result = await apiPost(
            "/api/video/estimate",
            isMulti
              ? {
                  model: m.id,
                  duration: Math.max(10, Math.min(60, Math.round(requestedDur))),
                  resolution: resCode,
                  multi_scene: true,
                }
              : {
                  model: m.id,
                  duration: dur,
                  resolution: resCode,
                  scene_count: 1,
                }
          );
          resp = result.resp;
          data = result.data;
        } catch {
          finish(
            false,
            "Couldn't check the cost estimate because the server can't be reached. Check your connection, then change a setting to try again."
          );
          return;
        }

        if (!resp.ok || !data.ok || !data.estimate) {
          finish(
            false,
            `Couldn't check the cost estimate: ${apiError(
              resp,
              data,
              "the server didn't return one"
            )}. Change a setting to try again.`
          );
          return;
        }

        const clips = Number(data.broll_clips || 0);
        const lay = data.layout;
        const usdTotal = Number(data.estimate.estimated_total_usd);
        if (data.estimate.within_spend_limit === false) {
          finish(
            false,
            `This video would cost about $${usdTotal.toFixed(2)}, above the $${Number(
              data.estimate.max_spend_limit_usd
            ).toFixed(2)} limit per video. Choose a shorter length or a lower resolution.`
          );
          return;
        }
        const budget = data.daily_budget;
        if (budget && usdTotal > 0 && usdTotal > Number(budget.remaining_usd) + 1e-9) {
          finish(
            false,
            `This video would cost about $${usdTotal.toFixed(2)}, but only $${Number(
              budget.remaining_usd
            ).toFixed(2)} of today's $${Number(budget.limit_usd).toFixed(
              2
            )} video budget is left. Choose a shorter length or try again later.`
          );
          return;
        }

        const desc =
          isMulti && lay
            ? `${lay.target_seconds} seconds: ${lay.scene_count} AI scenes of ${
                lay.clip_seconds
              } seconds at ${resLabel}${
                lay.end_card_seconds ? ` and a ${lay.end_card_seconds}-second branded end card` : ""
              }`
            : clips
              ? `${dur}-second presenter at ${resLabel} and ${clips} B-roll cutaway${
                  clips === 1 ? "" : "s"
                }`
              : !isPresenter && requested && Math.round(requested) !== dur
                ? `a ${dur}-second AI clip at ${resLabel}, extended to ${Math.round(requested)} seconds`
                : `${dur} seconds at ${resLabel}`;
        finish(
          true,
          `Estimated cost: about $${usdTotal.toFixed(2)} (${desc}, plus voiceover, captions and music).`
        );
      }, delay);
    },
    [
      selectedStyle,
      durationSelect,
      customDuration,
      falModel,
      falRes,
      readinessLoaded,
      videoCostKind,
      isCustomDurationInvalid,
      resolvedDurationValue,
      defaultRealisticModel,
    ]
  );

  useEffect(() => {
    if (readinessLoaded) {
      refreshEstimate();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [readinessLoaded, aspectRatio]);

  const fetchPlan = useCallback(
    async (applyDuration) => {
      const promptText = prompt.trim() || "Corporate business overview";
      const before = resolvedDurationValue();
      let resp = null;
      let data = {};
      try {
        const res = await apiPost("/api/video/plan", {
          prompt: promptText,
          target_platform: selectedPlatformRef.current,
          video_mode: selectedStyle,
          animation_style: selectedStyle === "animated" ? animationStyle || "anim_3d" : "anim_3d",
          duration: applyDuration || isCustomDurationInvalid() ? null : resolvedDurationValue(),
          aspect_ratio: aspectRatio,
          language,
        });
        resp = res.resp;
        data = res.data;
      } catch {
        return {
          ok: false,
          message: "Can't reach the server. Check your connection and try again.",
        };
      }
      if (!resp.ok || !data.ok || !data.plan) {
        return {
          ok: false,
          message: apiError(resp, data, "The scene plan couldn't be prepared. Try again."),
        };
      }

      const plan = data.plan;
      lastPlanRef.current = plan;
      let durationChanged = false;
      let nextDurSel = durationSelect;
      let nextCustom = customDuration;

      if (applyDuration && plan.duration_seconds) {
        const recDur = String(plan.duration_seconds);
        if (DURATION_OPTIONS.has(recDur)) {
          nextDurSel = recDur;
          setDurationSelect(recDur);
        } else {
          nextDurSel = "custom";
          nextCustom = recDur;
          setDurationSelect("custom");
          setCustomDuration(recDur);
        }
        setDurationHint(
          `Recommended: ${recDur} seconds. ${plan.duration_recommendation?.reason || ""}`
        );
        durationChanged = resolvedDurationValue(nextDurSel, nextCustom) !== before;
      }

      setPlanBox({
        trendNote: plan.trend_context?.trend_note || "",
        scenes: plan.scenes || [],
      });

      const planCaption = plan.platform_caption || "";
      const opts =
        Array.isArray(plan.caption_options) && plan.caption_options.length
          ? plan.caption_options
          : planCaption
            ? [planCaption]
            : [];
      setCaptionOptions(opts);
      setCaptionOptionIdx(0);
      setCaptionSourceHint(
        plan.caption_detected
          ? "Detected caption from your brief."
          : opts.length > 1
            ? `Option 1 of ${opts.length} (generated with hashtags).`
            : ""
      );

      if (planCaption && (!publishCaption.trim() || publishCaption === lastAutoCaptionRef.current)) {
        setPublishCaption(planCaption);
        lastAutoCaptionRef.current = planCaption;
      }

      if (durationChanged) {
        refreshEstimate({ durSel: nextDurSel, customVal: nextCustom });
      }
      return {
        ok: true,
        durationChanged,
        nextDurationValue: resolvedDurationValue(nextDurSel, nextCustom),
      };
    },
    [
      prompt,
      selectedStyle,
      animationStyle,
      aspectRatio,
      language,
      durationSelect,
      customDuration,
      publishCaption,
      resolvedDurationValue,
      isCustomDurationInvalid,
      refreshEstimate,
    ]
  );

  const fetchPlanRef = useRef(fetchPlan);
  fetchPlanRef.current = fetchPlan;

  const stopPolling = useCallback(() => {
    clearTimeout(pollRef.current.timer);
    pollRef.current.timer = null;
    pollRef.current.id = null;
    pollRef.current.gen += 1;
  }, []);

  const checkQueueWait = useCallback(async (job) => {
    const p = pollRef.current;
    if (job.status !== "QUEUED") {
      if (p.queueWarned) {
        p.queueWarned = false;
        setBanner(null);
      }
      p.queuedSince = 0;
      return;
    }
    if (!p.queuedSince) {
      const created = Date.parse(job.created_at || "");
      p.queuedSince = Number.isFinite(created) ? Math.min(Date.now(), created) : Date.now();
    }
    if (p.queueWarned || Date.now() - p.queuedSince < QUEUE_WARN_MS) return;
    p.queueWarned = true;
    let online = workerOnlineRef.current;
    try {
      const { resp, data } = await apiGet("/api/video/capabilities");
      if (resp.ok && data.ok) online = data.worker_online !== false;
    } catch {
      // keep last known worker state
    }
    if (p.id !== job.id || p.lastStatus !== "QUEUED") return;
    setBanner({
      message: online
        ? `Video #${job.id} is still waiting in the queue behind other videos. It starts automatically, so you can keep this page open or come back later.`
        : `Video #${job.id} has been waiting for over a minute because the video worker isn't running. Start it with python -m video.worker (or set VIDEO_WORKER_EMBEDDED=true in .env and restart the app). The video starts automatically once the worker is running.`,
      kind: online ? "ok" : "error",
    });
  }, []);

  const pollOnce = useCallback(async () => {
    const p = pollRef.current;
    if (!p.id || p.inFlight || document.hidden) return;
    const gen = p.gen;
    const id = p.id;
    p.inFlight = true;
    let resp = null;
    let data = null;
    try {
      const res = await apiGet(`/api/video/jobs/${id}`, { cache: "no-store" });
      resp = res.resp;
      data = res.data;
    } catch {
      data = null;
    } finally {
      p.inFlight = false;
    }
    if (gen !== p.gen) {
      if (p.id) pollOnce();
      return;
    }
    if (resp && [401, 403, 404].includes(resp.status)) {
      stopPolling();
      setBanner({
        message:
          resp.status === 404
            ? `Video #${id} is no longer available. It may have expired.`
            : "Your session has expired. Sign in again to keep following this video.",
        kind: "error",
      });
      return;
    }
    if (!resp || !resp.ok || !data || !data.ok || !data.job) {
      p.failures += 1;
      if (p.failures >= 8) {
        stopPolling();
        setBanner({
          message:
            "Can't reach the server to check progress. Check your connection and refresh the page.",
          kind: "error",
        });
        return;
      }
      p.delay = Math.min(POLL_MAX_MS, Math.round(p.delay * 1.5));
      clearTimeout(p.timer);
      p.timer = document.hidden ? null : setTimeout(pollOnce, p.delay);
      return;
    }

    p.failures = 0;
    const job = data.job;
    if (job.status !== p.lastStatus) {
      p.lastStatus = job.status;
      p.delay = POLL_MIN_MS;
    } else {
      p.delay = Math.min(POLL_MAX_MS, Math.round(p.delay * 1.4));
    }

    setActiveJob(job);
    if (job.status in STAGE_FOR_STATUS) {
      setProgressStage((prev) => Math.max(prev, STAGE_FOR_STATUS[job.status]));
    }
    if (job.status === "COMPLETED") {
      if (job.assets && job.assets.length) {
        setPublishCaption((cur) => {
          if (!cur.trim()) {
            if (lastPlanRef.current?.platform_caption) {
              lastAutoCaptionRef.current = lastPlanRef.current.platform_caption;
              return lastPlanRef.current.platform_caption;
            }
            fetchPlanRef.current(false);
          }
          return cur;
        });
      } else {
        setBanner({
          message: `Video #${job.id} finished, but its file is no longer available. It may have expired.`,
          kind: "error",
        });
      }
    } else if (["FAILED", "CANCELLED", "EXPIRED"].includes(job.status)) {
      setBanner({
        message:
          job.error_message ||
          `Video #${job.id} ended with status ${statusLabel(job.status).toLowerCase()}.`,
        kind: "error",
      });
    }

    if (TERMINAL_STATUSES.includes(job.status)) {
      stopPolling();
      return;
    }
    checkQueueWait(job);
    clearTimeout(p.timer);
    if (p.id && !document.hidden) {
      p.timer = setTimeout(pollOnce, p.delay);
    }
  }, [checkQueueWait, stopPolling]);

  const startPolling = useCallback(
    (id) => {
      stopPolling();
      Object.assign(pollRef.current, {
        id,
        delay: POLL_MIN_MS,
        failures: 0,
        lastStatus: null,
        queuedSince: 0,
        queueWarned: false,
      });
      pollOnce();
    },
    [pollOnce, stopPolling]
  );

  useEffect(() => {
    const onVis = () => {
      if (document.hidden || !pollRef.current.id) return;
      clearTimeout(pollRef.current.timer);
      pollRef.current.delay = POLL_MIN_MS;
      pollOnce();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      document.removeEventListener("visibilitychange", onVis);
      stopPolling();
      clearTimeout(estimateTimerRef.current);
    };
  }, [pollOnce, stopPolling]);

  useEffect(() => {
    let cancelled = false;

    async function loadPlatformsStatus() {
      try {
        const { resp, data } = await apiGet("/api/video/social/platforms");
        if (!cancelled && resp.ok && data.ok) {
          setPlatformsCache(data.platforms || []);
        }
      } catch {
        // optional
      }
    }

    async function resumeActiveJob() {
      if (pollRef.current.id) return;
      try {
        const { resp, data } = await apiGet("/api/video/jobs", { cache: "no-store" });
        if (!cancelled && resp.ok) {
          const active = (data.jobs || []).find((j) => !TERMINAL_STATUSES.includes(j.status));
          if (!active || pollRef.current.id) return;
          setProgressStage(0);
          setPublishResults("");
          if (visibleRef.current) {
            setBanner({
              message: `Picking up where you left off: video #${active.id} is still being made.`,
              kind: "ok",
            });
          }
          startPolling(active.id);
        }
      } catch {
        // nothing to resume
      }
    }

    async function loadReadiness(attempt = 1) {
      let data = null;
      try {
        const { resp, data: json } = await apiGet("/api/video/capabilities");
        if (cancelled) return;
        if (resp.status === 401) {
          setReadinessFailed(true);
          setBanner({
            message: "Your session has expired. Sign in again to create videos.",
            kind: "error",
          });
          return;
        }
        if (resp.ok && json.ok) data = json;
      } catch {
        data = null;
      }
      if (cancelled) return;
      if (!data) {
        if (attempt < 3) {
          setTimeout(() => {
            if (!cancelled) loadReadiness(attempt + 1);
          }, 2000 * attempt);
          return;
        }
        setReadinessFailed(true);
        setBanner({
          message:
            "Couldn't check which video services are set up, so video generation is paused. Refresh the page to try again.",
          kind: "error",
        });
        return;
      }

      onTestModeChange?.(data.test_mode === true);
      const wOnline = data.worker_online !== false;
      setWorkerOnline(wOnline);
      if (!wOnline) {
        setBanner({
          message:
            "The video worker isn't running, so new videos will wait in the queue. Start it with python -m video.worker, or set VIDEO_WORKER_EMBEDDED=true in .env and restart.",
          kind: "error",
        });
      }

      const fm = data.free_mode === true;
      const falR = !fm && Boolean(data.modes?.realistic?.fal_configured);
      const oaiR = !fm && Boolean(data.modes?.realistic?.openai_video_configured);
      const realR = fm || falR || oaiR || Boolean(data.modes?.realistic?.configured);
      const presR = fm || falR;

      setFreeMode(fm);
      setFalVideoReady(falR);
      setOpenaiVideoReady(oaiR);
      setRealisticReady(realR);
      setPresenterReady(presR);

      const voiceReady = Boolean(data.tts_providers?.local_tts?.available);
      setVoReady(voiceReady);
      if (!voiceReady) setVoiceover("none");

      const anim = data.modes?.animated || {};
      if (Array.isArray(anim.animation_styles) && anim.animation_styles.length) {
        setAnimationStylesList(anim.animation_styles);
        setAnimationStyle((prev) =>
          anim.animation_styles.some((s) => s.key === prev) ? prev : anim.animation_styles[0].key
        );
      }
      if (Array.isArray(anim.cartoon_characters) && anim.cartoon_characters.length) {
        setCartoonCharactersList(anim.cartoon_characters);
        setCartoonCharacter((prev) =>
          anim.cartoon_characters.some((c) => c.key === prev)
            ? prev
            : anim.cartoon_characters[0].key
        );
      }
      setMusicTracks(data.music?.tracks || []);

      setSelectedStyle((cur) => {
        if (cur === "talking_avatar" && !presR) return realR ? "realistic" : "animated";
        if (cur === "realistic" && !realR) return "animated";
        return cur;
      });
      setReadinessLoaded(true);
      resumeActiveJob();
    }

    loadReadiness();
    loadPlatformsStatus();
    return () => {
      cancelled = true;
    };
  }, [onTestModeChange, startPolling]);

  function handleSelectStyle(style) {
    let next = style;
    if (next === "talking_avatar" && !presenterReady) {
      next = realisticReady ? "realistic" : "animated";
    } else if (next === "realistic" && !realisticReady) {
      next = "animated";
    }
    setSelectedStyle(next);

    let nextModel = falModel;
    if (next === "talking_avatar") {
      if (!AVATAR_MODEL_IDS.includes(nextModel)) {
        nextModel = AVATAR_MODEL_IDS[0];
        setFalModel(nextModel);
      }
      if (voiceover === "none" && voReady) {
        setVoiceover("en");
      }
    } else if (next === "realistic" && AVATAR_MODEL_IDS.includes(nextModel)) {
      nextModel = DEFAULT_SCENE_MODEL;
      setFalModel(nextModel);
    }
    refreshEstimate({ style: next, modelId: nextModel });
  }

  async function handleDurationChange(val) {
    setDurationSelect(val);
    refreshEstimate({ durSel: val });
    if (val === "auto") {
      setDurationHint("Picking a length for your idea…");
      const res = await fetchPlan(true);
      if (!res.ok) {
        setDurationHint(
          `Couldn't pick a length right now (${res.message}). The AI will choose one when you generate.`
        );
      }
    } else if (val === "custom") {
      setDurationHint(
        isCustomDurationInvalid(val, customDuration)
          ? "Enter a length between 5 and 60 seconds."
          : `${resolvedDurationValue(val, customDuration)} seconds selected.`
      );
    } else {
      setDurationHint(`${resolvedDurationValue(val, customDuration)} seconds selected.`);
    }
  }

  function handleCustomDurationInput(val) {
    setCustomDuration(val);
    setDurationHint(
      isCustomDurationInvalid("custom", val)
        ? "Enter a length between 5 and 60 seconds."
        : `${resolvedDurationValue("custom", val)} seconds selected.`
    );
    refreshEstimate({ delay: 450, durSel: "custom", customVal: val });
  }

  async function suggestPrompt(brief) {
    try {
      const { resp, data } = await apiPost("/api/video/prompt-suggest", {
        brief,
        generation_mode: selectedStyle === "animated" ? "animated" : "realistic",
        aspect_ratio: aspectRatio,
        duration: isCustomDurationInvalid() ? 15 : resolvedDurationValue() || 15,
        use_ai: false,
      });
      if (!resp.ok || !data.ok) {
        return {
          ok: false,
          prompt: "",
          message: apiError(resp, data, "Couldn't suggest an idea. Try again."),
        };
      }
      return { ok: true, prompt: data.prompt || "" };
    } catch {
      return {
        ok: false,
        prompt: "",
        message: "Can't reach the server. Check your connection and try again.",
      };
    }
  }

  async function handleSuggestPrompt() {
    if (suggesting) return;
    setSuggesting(true);
    try {
      const res = await suggestPrompt(prompt);
      if (!res.ok) {
        setBanner({ message: `Couldn't suggest an idea: ${res.message}`, kind: "error" });
      } else if (res.prompt) {
        setPrompt(res.prompt);
      }
    } finally {
      setSuggesting(false);
    }
  }

  async function handlePreviewPlan() {
    if (planning) return;
    setPlanning(true);
    try {
      const res = await fetchPlan(false);
      if (!res.ok) {
        setBanner({ message: `Couldn't preview the scene plan: ${res.message}`, kind: "error" });
      }
    } finally {
      setPlanning(false);
    }
  }

  async function handleRecommendDuration() {
    if (recommendingDur) return;
    setRecommendingDur(true);
    try {
      const res = await fetchPlan(true);
      if (!res.ok) {
        setBanner({ message: `Couldn't recommend a length: ${res.message}`, kind: "error" });
      }
    } finally {
      setRecommendingDur(false);
    }
  }

  async function handleSubmitVideo(e) {
    e.preventDefault();
    if (videoSubmitting || !readinessLoaded) return;
    setVideoSubmitting(true);
    setBanner(null);

    try {
      if (isCustomDurationInvalid()) {
        setBanner({ message: "Enter a custom length between 5 and 60 seconds.", kind: "error" });
        customDurRef.current?.focus();
        return;
      }
      if (selectedStyle === "talking_avatar" && !falVideoReady && !freeMode) {
        setBanner({
          message:
            "Talking presenter isn't available on this server. Choose Realistic or Animated instead.",
          kind: "error",
        });
        return;
      }

      const costKind = videoCostKind();
      const needsApproval = costKind !== "free";
      if (needsApproval) {
        if (estimateState === "loading") {
          setBanner({
            message: "The cost estimate is still loading. Wait a moment, then approve it.",
            kind: "error",
          });
          return;
        }
        if (estimateState !== "ok") {
          setBanner({
            message:
              "The cost estimate couldn't be checked, so this video can't be approved yet. Change a setting or refresh the page to try again.",
            kind: "error",
          });
          return;
        }
        if (!costApproved) {
          setBanner({ message: "Approve the estimated cost before generating.", kind: "error" });
          costApproveRef.current?.focus();
          return;
        }
      }

      const idempotencyKey =
        window.crypto && crypto.randomUUID
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random()}`;
      const isAnim = selectedStyle === "animated";
      let promptText = prompt.trim();
      if (!promptText) {
        const sug = await suggestPrompt("");
        if (sug.ok && sug.prompt) {
          promptText = sug.prompt;
          setPrompt(promptText);
        }
      }

      const planRes = await fetchPlan(durationSelect === "auto");
      if (needsApproval && planRes.ok && planRes.durationChanged) {
        setBanner({
          message: `The AI chose ${planRes.nextDurationValue} seconds for this video, so the cost estimate changed. Review the new estimate, approve it, then choose Generate video again.`,
          kind: "error",
        });
        costWrapRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
        return;
      }

      const durMode = durationSelect === "auto" ? "auto" : "manual";
      const rawDur =
        durationSelect === "auto" && planRes.ok
          ? planRes.nextDurationValue
          : resolvedDurationValue();
      const durVal = rawDur === null ? null : Math.max(5, Math.min(60, Math.round(rawDur)));
      const useFal = costKind === "fal";
      const useOpenAI = costKind === "openai";
      const m = defaultRealisticModel();
      const rawRes = falRes || m.default_resolution;
      const chosenRes = (m.supported_resolutions || []).includes(rawRes)
        ? rawRes
        : m.default_resolution;
      const falMode = m.generation_mode || m.mode || "text_to_video";
      const isPresenter = useFal && falMode === "talking_avatar";
      const isMultiScene =
        useFal && !isPresenter && (durVal === null || durVal >= 10) && falMode === "text_to_video";
      const needsExtend =
        useFal &&
        !isPresenter &&
        !isMultiScene &&
        (durVal === null || !(m.durations || []).includes(durVal));

      const payload = {
        provider:
          freeMode || isAnim
            ? "free_engine"
            : useFal
              ? "fal"
              : useOpenAI
                ? "openai_video"
                : "stock",
        video_mode: isAnim ? "animated" : "realistic",
        target_platform: selectedPlatform,
        auto_compose: true,
        duration_mode: durMode,
        hybrid_extend: needsExtend,
        multi_scene: isMultiScene,
        model:
          freeMode || isAnim
            ? "free/scene-video-v1"
            : useFal
              ? m.id
              : useOpenAI
                ? "openai/ai-scene-video-v1"
                : "stock/realistic-v1",
        generation_mode: freeMode
          ? selectedStyle === "talking_avatar"
            ? "talking_avatar"
            : isAnim
              ? "animated"
              : "text_to_video"
          : useFal
            ? falMode
            : isAnim
              ? "animated"
              : "text_to_video",
        prompt: promptText,
        duration: durVal,
        aspect_ratio: aspectRatio,
        resolution: useFal ? chosenRes : "720P",
        cost_approved: needsApproval ? costApproved : true,
        animation_style: isAnim ? animationStyle || "anim_3d" : "",
        cartoon_character: cartoonCharacter || "auto",
        voiceover_language: voiceover,
        voiceover_provider: "auto",
        voice_gender: voiceGender || "auto",
        presenter_age: presenterAge || "auto",
        voice_tone: voiceStyle || "auto",
        idempotency_key: idempotencyKey,
        subtitle_language: subtitles,
        subtitle_font_size: Number(subtitleSize || 20),
        subtitle_position: subtitlePos || "bottom",
        background_music: music,
        music_volume: Number(musicVolume || 0.2),
        duck_music: true,
      };

      const { resp, data } = await apiPost("/api/video/jobs", payload);
      if (!resp.ok || !data.ok || !data.job) {
        setBanner({
          message: apiError(resp, data, "The video couldn't be started. Try again."),
          kind: "error",
        });
        return;
      }

      setCostApproved(false);
      setBanner({ message: `Video #${data.job.id} is in the queue.`, kind: "ok" });
      setProgressStage(0);
      setPublishResults("");
      setActiveJob(data.job);
      startPolling(data.job.id);
    } catch {
      setBanner({
        message:
          "Can't reach the server, so the video wasn't started. Check your connection and try again.",
        kind: "error",
      });
    } finally {
      setVideoSubmitting(false);
    }
  }

  async function handleCancelJob() {
    if (!activeJob || cancelling) return;
    setCancelling(true);
    try {
      const { resp, data } = await apiPost(`/api/video/jobs/${activeJob.id}/cancel`);
      if (!resp.ok || data.ok === false) {
        setBanner({
          message: apiError(resp, data, "The video couldn't be cancelled. Try again."),
          kind: "error",
        });
      }
    } catch {
      setBanner({
        message: "Can't reach the server, so the video wasn't cancelled. Try again.",
        kind: "error",
      });
    } finally {
      setCancelling(false);
      startPolling(activeJob.id);
    }
  }

  function handleNextCaption() {
    if (!captionOptions.length) return;
    const nextIdx = (captionOptionIdx + 1) % captionOptions.length;
    const nextCap = captionOptions[nextIdx];
    setCaptionOptionIdx(nextIdx);
    setPublishCaption(nextCap);
    lastAutoCaptionRef.current = nextCap;
    setCaptionSourceHint(`Option ${nextIdx + 1} of ${captionOptions.length}`);
  }

  function publishTarget() {
    return linkedinPageName && selectedPlatform === "linkedin" ? linkedinAs : selectedPlatform;
  }

  async function handlePublishVideo() {
    if (!activeJob || publishing) return;
    const target = publishTarget();
    setPublishing(true);
    setPublishResults(
      "Publishing. This can take a minute or two for LinkedIn while it processes the video."
    );
    try {
      const { resp, data } = await apiPost(`/api/video/jobs/${activeJob.id}/publish`, {
        platforms: [target],
        caption: publishCaption,
        confirmed: true,
        idempotency_key: `pub-${activeJob.id}-${target}-${Math.floor(Date.now() / 60000)}`,
      });
      const results = Array.isArray(data.results) ? data.results : [];
      let msg = data.message || "";
      if (!msg && results.length) {
        msg = results
          .map((x) => {
            const label =
              x.status === "PUBLISHED"
                ? "Published"
                : String(x.status || "")
                    .replace(/_/g, " ")
                    .toLowerCase();
            return `${meta.display_name}: ${label}${x.error_message ? `. ${x.error_message}` : ""}`;
          })
          .join("\n");
      }
      if (!msg && !resp.ok) msg = apiError(resp, data, "Publishing failed.");
      setPublishResults(msg || (data.ok ? "Sent for publishing." : "Publishing failed."));
    } catch {
      setPublishResults(
        "Can't reach the server. Check the platform before retrying, in case the post went through."
      );
    } finally {
      setPublishing(false);
    }
  }

  const isAnim = selectedStyle === "animated";
  const engine = isAnim || freeMode;
  const showCharacter =
    (isAnim && animationStyle !== "anim_3d_motion") ||
    (freeMode && selectedStyle === "talking_avatar");

  const freeEngineHint = useMemo(() => {
    if (!engine) return "";
    const realistic = selectedStyle === "realistic";
    const is3d = selectedStyle === "talking_avatar" || (isAnim && animationStyle !== "anim_2d");
    if (realistic) {
      return "Free: stock footage and AI images matched to each scene, with voiceover, word-by-word captions and your branding. A 40-second video takes about 2 to 3 minutes.";
    }
    if (animationStyle === "anim_3d_motion") {
      return "Free: 3D motion graphics with animated charts, dashboards, floating records, camera moves, captions and your branding.";
    }
    if (is3d) {
      return "Free: 3D character animation presents your script with hand gestures in moving 3D scenes, with camera moves, word-by-word captions and your branding.";
    }
    return "Free: a 2D character presents your script with gestures in illustrated scenes, with camera moves, word-by-word captions and your branding.";
  }, [engine, selectedStyle, isAnim, animationStyle]);

  const providerStatusHint = useMemo(() => {
    if (!readinessLoaded || freeMode) return "";
    if (!realisticReady) {
      return "Realistic AI video generation is currently unavailable. Please configure the AI video provider. Animated videos still work at no cost.";
    }
    if (!falVideoReady) {
      return "Talking presenter is turned off because the AI presenter service (fal.ai) hasn't been connected on this server. Realistic and animated videos work as normal.";
    }
    return "";
  }, [readinessLoaded, freeMode, realisticReady, falVideoReady]);

  const costKind = videoCostKind();
  const submitText = videoSubmitting
    ? "Starting…"
    : !readinessLoaded
      ? readinessFailed
        ? "Setup check failed"
        : "Checking setup…"
      : "Generate video";

  const platformSocial = platformsCache.find((x) => x.content_platform === selectedPlatform);

  const jobSettings = activeJob?.settings || {};
  const jobMeta =
    platformsMap[jobSettings.target_platform || activeJob?.target_platform || selectedPlatform] ||
    meta;
  const animNames = {
    anim_3d: "3D Character Animation",
    anim_2d: "2D Character Animation",
    anim_3d_motion: "3D Motion Graphics",
    anim_3d_explainer: "3D Corporate Explainer",
    character_3d: "3D Character Animation",
    cartoon_character: "2D Character Animation",
  };
  const isAnimJob =
    activeJob &&
    (activeJob.generation_mode === "animated" || jobSettings.video_mode === "animated");
  const jobAnimLabel = isAnimJob
    ? animNames[jobSettings.animation_style] || "3D Character Animation"
    : "Not applicable";
  const jobStyleLabel = activeJob
    ? isAnimJob
      ? jobSettings.animation_style === "anim_2d" ||
        jobSettings.animation_style === "cartoon_character"
        ? "2D Animated Video"
        : "3D Animated Video"
      : activeJob.generation_mode === "glass_promo"
        ? "Glass Promo"
        : activeJob.generation_mode === "commercial_3d"
          ? "Commercial 3D"
          : activeJob.generation_mode === "talking_avatar"
          ? "Talking Presenter"
          : "Realistic AI Video"
    : "";

  const completedAssets =
    activeJob?.status === "COMPLETED" && Array.isArray(activeJob.assets) && activeJob.assets.length
      ? activeJob.assets
      : null;
  const primaryAsset = completedAssets
    ? completedAssets.find((a) => a.asset_type === "composed_video") ||
      completedAssets.find((a) => a.asset_type === "video") ||
      completedAssets[0]
    : null;

  const jobInfoText = useMemo(() => {
    if (!activeJob) return "";
    const dur =
      jobSettings.target_duration || jobSettings.duration || activeJob.duration_seconds || "";
    const vc = activeJob.voice_cast;
    const voice =
      vc && vc.voice
        ? `\nVoice: ${vc.voice} (${vc.gender}, ${vc.age_group}, ${vc.personality}${
            vc.source === "content" ? ", chosen from the content" : ""
          })`
        : "";
    const resStr =
      RESOLUTION_LABELS[String(jobSettings.resolution || "").toUpperCase()] ||
      jobSettings.resolution ||
      "";
    return `Platform: ${jobMeta.display_name}\nStyle: ${jobStyleLabel}\nDuration: ${dur} s\nFormat: ${
      jobSettings.aspect_ratio || ""
    }\nResolution: ${resStr}${voice}`;
  }, [activeJob, jobSettings, jobMeta, jobStyleLabel]);

  const jobDone = activeJob?.status === "COMPLETED";
  const jobRunning = Boolean(activeJob && activeJob.status in STAGE_FOR_STATUS);
  const jobTone = jobDone
    ? "ok"
    : ["FAILED", "CANCELLED", "EXPIRED"].includes(activeJob?.status)
      ? "err"
      : "warn";

  const monitorMissingBoxCls =
    aspectRatio === "16:9"
      ? "aspect-video h-auto w-full"
      : aspectRatio === "1:1"
        ? "aspect-square h-auto w-[min(100%,360px)]"
        : "aspect-[9/16] h-[min(420px,62vh)] w-auto max-w-full";

  const styleIconBox = (selected) =>
    `mb-1 p-1.5 w-[2.125rem] h-[2.125rem] rounded-[8px] box-border ${
      selected ? "text-white bg-accent-strong" : "text-brand-text bg-brand-soft"
    }`;

  return (
    <section
      id="videoWorkspace"
      className="grid grid-cols-[minmax(0,1fr)_minmax(340px,440px)] max-[1100px]:grid-cols-1 gap-x-8 gap-y-6 items-start"
      aria-label="Video post"
      hidden={!visible}
    >
      <section>
        <div className="mb-4">
          <h2 className="mb-0.5 text-[1.5rem] text-brand-text" id="videoPlatformTitle">
            {meta.display_name} video
          </h2>
          <p className={`${HINT_CLS} m-0 text-[0.9375rem]`} id="videoPlatformSub">
            Script, scenes, voiceover, subtitles and music, cut to the platform's format.
          </p>
        </div>
        <FlashBanner flash={banner} />

        <form onSubmit={handleSubmitVideo} className="gap-0">
          <div className={STEP_RAIL_CARD}>
            <p className={STEP_TITLE_CLS}>
              <span className={STEP_NUM_CLS}>1</span>Describe the video
            </p>
            <label>
              What is the video about?{" "}
              <span>
                Optional. Leave blank to build it from your company profile. Supports long detailed
                scripts &amp; scene descriptions (up to 10,000 characters).
              </span>
              <textarea
                ref={promptRef}
                id="promptInput"
                name="prompt"
                rows={8}
                maxLength={10000}
                className="min-h-[170px] resize-y"
                placeholder="Describe the scenario, scenes, product, audience, tone, and the one action viewers should take. You can paste a detailed multi-scene brief here."
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
              />
            </label>
            <div className="flex flex-wrap gap-2 items-center mt-3">
              <button
                type="button"
                className={BTN_GHOST}
                disabled={suggesting}
                onClick={handleSuggestPrompt}
              >
                {suggesting ? "Suggesting…" : "Suggest an idea"}
              </button>
              <button
                type="button"
                className={BTN_GHOST}
                disabled={planning}
                onClick={handlePreviewPlan}
              >
                {planning ? "Planning…" : "Preview scene plan"}
              </button>
              <button
                type="button"
                className={BTN_GHOST}
                disabled={validatingPlan}
                onClick={async () => {
                  setValidatingPlan(true);
                  try {
                    const resp = await fetch("/api/video/plan", {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({
                        description: prompt,
                        platform,
                        video_mode: selectedStyle,
                        animation_style: selectedStyle === "animated" ? animationStyle : "",
                        duration: Number(durationSelect === "custom" ? customDuration : durationSelect) || 40,
                        aspect_ratio: aspectRatio || "16:9",
                        language: language || "en",
                        subtitles: subtitles !== "none",
                      }),
                    });
                    const data = await resp.json();
                    if (data && data.ok) setValidatedPlan(data.plan);
                  } catch {
                    setBanner({ message: "Could not validate production plan.", kind: "error" });
                  } finally {
                    setValidatingPlan(false);
                  }
                }}
              >
                {validatingPlan ? "Validating…" : "Validate plan"}
              </button>
            </div>
            {validatedPlan && (
              <div
                id="planValidationBox"
                className="mt-3 py-3 px-4 rounded-[10px] bg-surface-2 border border-line text-[0.8125rem] space-y-2"
              >
                <div>
                  <strong>
                    Plan Validation: {validatedPlan.validation_status}
                  </strong>{" "}
                  · {validatedPlan.scenes?.length || 0} scenes · {validatedPlan.total_planned_duration}s planned
                </div>
                {validatedPlan.warnings?.length > 0 && (
                  <ul className="list-disc pl-5 text-amber-700">
                    {validatedPlan.warnings.map((w, i) => (
                      <li key={i}>{w}</li>
                    ))}
                  </ul>
                )}
                {validatedPlan.validation_checks?.length > 0 && (
                  <div className="flex flex-wrap gap-1.5" id="planChecksList">
                    {validatedPlan.validation_checks.map((c, i) => (
                      <span
                        key={i}
                        className={`px-2 py-0.5 rounded-full text-[0.75rem] border ${
                          c.status === "PASS"
                            ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                            : c.status === "FAIL"
                              ? "bg-rose-50 border-rose-200 text-rose-800"
                              : "bg-amber-50 border-amber-200 text-amber-800"
                        }`}
                        title={c.message}
                      >
                        {c.check}: {c.status}
                      </span>
                    ))}
                  </div>
                )}
                {validatedPlan.scenes?.length > 0 && (
                  <ol className="space-y-1 pl-4 list-decimal text-[0.78rem]" id="planScenesList">
                    {validatedPlan.scenes.map((sc) => (
                      <li key={sc.scene_id}>
                        <strong>
                          {sc.scene_id} ({sc.start_time}s–{sc.end_time}s, {sc.duration}s)
                        </strong>
                        : {sc.visual_description}
                      </li>
                    ))}
                  </ol>
                )}
              </div>
            )}
            {planBox && (
              <div
                id="aiPlanBox"
                className="mt-4 py-3.5 px-4 rounded-[10px] bg-brand-soft border border-brand-line"
              >
                <strong className="text-[0.8125rem] text-brand-text">Scene plan</strong>
                {planBox.trendNote && (
                  <p className={`${HINT_CLS} mt-1 mb-2`}>{planBox.trendNote}</p>
                )}
                <div className={`${HINT_CLS} grid gap-1.5`}>
                  {planBox.scenes.map((s) => (
                    <div key={s.index} className="py-1.5 pl-3 border-l-2 border-l-accent">
                      <strong>
                        Scene {s.index} ({s.duration_seconds} s):
                      </strong>{" "}
                      {s.on_screen_text}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className={STEP_RAIL_CARD}>
            <p className={STEP_TITLE_CLS}>
              <span className={STEP_NUM_CLS}>2</span>Choose a style
            </p>
            <div className="grid grid-cols-2 max-[720px]:grid-cols-1 gap-2.5" id="styleCards">
              <button
                type="button"
                className={styleCardClass(selectedStyle === "realistic", !realisticReady)}
                disabled={!realisticReady}
                aria-disabled={!realisticReady}
                aria-pressed={selectedStyle === "realistic"}
                title={realisticReady ? "" : "Realistic AI video isn't set up on this server yet."}
                onClick={() => handleSelectStyle("realistic")}
              >
                <UiIcon
                  name="realistic"
                  size={22}
                  className={styleIconBox(selectedStyle === "realistic")}
                />
                <span
                  aria-hidden="true"
                  className={`absolute top-3.5 right-3.5 w-4 h-4 rounded-full bg-surface ${
                    selectedStyle === "realistic"
                      ? "border-[5px] border-accent-strong"
                      : "border-[1.5px] border-line-strong"
                  }`}
                />
                <strong
                  className={`pr-5 text-[0.9375rem] ${
                    selectedStyle === "realistic" ? "text-brand-text" : ""
                  }`}
                >
                  Realistic AI Video
                </strong>
                <span className={HINT_CLS}>
                  {freeMode
                    ? "Stock footage and AI images for each scene, with voiceover, captions and your logo. Free."
                    : "Three fast, cinematic scenes with headline overlays, your logo and voiceover."}
                </span>
              </button>

              <button
                type="button"
                className={styleCardClass(selectedStyle === "talking_avatar", !presenterReady)}
                disabled={!presenterReady}
                aria-disabled={!presenterReady}
                aria-pressed={selectedStyle === "talking_avatar"}
                title={
                  presenterReady
                    ? ""
                    : "Needs the AI presenter service (fal.ai), which isn't set up on this server yet."
                }
                onClick={() => handleSelectStyle("talking_avatar")}
              >
                <UiIcon
                  name="presenter"
                  size={22}
                  className={styleIconBox(selectedStyle === "talking_avatar")}
                />
                <span
                  aria-hidden="true"
                  className={`absolute top-3.5 right-3.5 w-4 h-4 rounded-full bg-surface ${
                    selectedStyle === "talking_avatar"
                      ? "border-[5px] border-accent-strong"
                      : "border-[1.5px] border-line-strong"
                  }`}
                />
                <strong
                  className={`pr-5 text-[0.9375rem] ${
                    selectedStyle === "talking_avatar" ? "text-brand-text" : ""
                  }`}
                >
                  Talking presenter
                </strong>
                <span className={HINT_CLS}>
                  {freeMode
                    ? "A 3D character presents your script with lip sync and gestures. Free."
                    : "A presenter speaks to camera with lip sync and natural gestures. Takes 3 to 5 minutes."}
                </span>
                {!presenterReady && (
                  <span className="text-[0.8125rem] leading-normal text-warn font-medium">
                    Not available on this server yet.
                  </span>
                )}
              </button>

              <button
                type="button"
                className={styleCardClass(selectedStyle === "animated", false)}
                aria-pressed={selectedStyle === "animated"}
                onClick={() => handleSelectStyle("animated")}
              >
                <UiIcon
                  name="animated"
                  size={22}
                  className={styleIconBox(selectedStyle === "animated")}
                />
                <span
                  aria-hidden="true"
                  className={`absolute top-3.5 right-3.5 w-4 h-4 rounded-full bg-surface ${
                    selectedStyle === "animated"
                      ? "border-[5px] border-accent-strong"
                      : "border-[1.5px] border-line-strong"
                  }`}
                />
                <strong
                  className={`pr-5 text-[0.9375rem] ${
                    selectedStyle === "animated" ? "text-brand-text" : ""
                  }`}
                >
                  Animated Video
                </strong>
                <span className={HINT_CLS}>
                  {freeMode
                    ? "A talking 2D or 3D character in moving scenes. Free."
                    : "A talking 2D or 3D character in moving scenes, or realistic stock footage with AI images. Free."}
                </span>
              </button>

              <button
                type="button"
                id="styleCardGlassPromo"
                className={styleCardClass(selectedStyle === "glass_promo", false)}
                aria-pressed={selectedStyle === "glass_promo"}
                onClick={() => handleSelectStyle("glass_promo")}
              >
                <UiIcon
                  name="realistic"
                  size={22}
                  className={styleIconBox(selectedStyle === "glass_promo")}
                />
                <span
                  aria-hidden="true"
                  className={`absolute top-3.5 right-3.5 w-4 h-4 rounded-full bg-surface ${
                    selectedStyle === "glass_promo"
                      ? "border-[5px] border-accent-strong"
                      : "border-[1.5px] border-line-strong"
                  }`}
                />
                <strong
                  className={`pr-5 text-[0.9375rem] ${
                    selectedStyle === "glass_promo" ? "text-brand-text" : ""
                  }`}
                >
                  Glass Promo
                </strong>
                <span className={HINT_CLS}>
                  Dark-teal frosted glassmorphism cards with 01–02–03 stepper, logo end card, voiceover and subtitles. Free.
                </span>
              </button>

              <button
                type="button"
                id="styleCardCommercial3D"
                className={styleCardClass(selectedStyle === "commercial_3d", false)}
                aria-pressed={selectedStyle === "commercial_3d"}
                onClick={() => handleSelectStyle("commercial_3d")}
              >
                <UiIcon
                  name="animated"
                  size={22}
                  className={styleIconBox(selectedStyle === "commercial_3d")}
                />
                <span
                  aria-hidden="true"
                  className={`absolute top-3.5 right-3.5 w-4 h-4 rounded-full bg-surface ${
                    selectedStyle === "commercial_3d"
                      ? "border-[5px] border-accent-strong"
                      : "border-[1.5px] border-line-strong"
                  }`}
                />
                <strong
                  className={`pr-5 text-[0.9375rem] ${
                    selectedStyle === "commercial_3d" ? "text-brand-text" : ""
                  }`}
                >
                  Commercial 3D
                </strong>
                <span className={HINT_CLS}>
                  4-beat storyboard with 3D scenes, glassmorphism KPI cards, brand end card, voiceover and subtitles. Free.
                </span>
              </button>
            </div>

            <div
              className="grid grid-cols-2 max-[720px]:grid-cols-1 gap-x-4 gap-y-3.5 mt-3.5"
              id="animatedOptions"
              hidden={!(isAnim || showCharacter)}
            >
              <label hidden={!isAnim}>
                Animation style
                <select
                  value={animationStyle}
                  onChange={(e) => {
                    setAnimationStyle(e.target.value);
                    refreshEstimate();
                  }}
                >
                  {animationStylesList.map((s) => (
                    <option key={s.key} value={s.key}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>
              <label hidden={!showCharacter}>
                <span>Character</span>
                <select
                  value={cartoonCharacter}
                  onChange={(e) => setCartoonCharacter(e.target.value)}
                >
                  {cartoonCharactersList.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {engine && <p className={`${HINT_CLS} mt-2 mb-0`}>{freeEngineHint}</p>}
            {providerStatusHint && <p className={`${HINT_CLS} mt-3 mb-0`}>{providerStatusHint}</p>}
          </div>

          <div className={STEP_RAIL_CARD}>
            <p className={STEP_TITLE_CLS}>
              <span className={STEP_NUM_CLS}>3</span>Length and format
            </p>
            <div className="grid grid-cols-2 max-[720px]:grid-cols-1 gap-x-4 gap-y-3.5">
              <label>
                Duration
                <select
                  value={durationSelect}
                  onChange={(e) => handleDurationChange(e.target.value)}
                >
                  <option value="auto">Let AI decide</option>
                  <option value="5">5 seconds</option>
                  <option value="10">10 seconds</option>
                  <option value="15">15 seconds</option>
                  <option value="20">20 seconds</option>
                  <option value="30">30 seconds</option>
                  <option value="40">40 seconds</option>
                  <option value="45">45 seconds</option>
                  <option value="60">60 seconds</option>
                  <option value="custom">Custom (5 to 60 seconds)</option>
                </select>
              </label>
              <label hidden={durationSelect !== "custom"}>
                Custom length in seconds
                <input
                  ref={customDurRef}
                  type="number"
                  min={5}
                  max={60}
                  value={customDuration}
                  onChange={(e) => handleCustomDurationInput(e.target.value)}
                />
              </label>
              <label>
                Format
                <select value={aspectRatio} onChange={(e) => setAspectRatio(e.target.value)}>
                  <option value="9:16">Portrait (9:16)</option>
                  <option value="16:9">Landscape (16:9)</option>
                  <option value="1:1">Square (1:1)</option>
                </select>
              </label>
            </div>
            <p className={`${HINT_CLS} mt-2.5 mb-0`}>{durationHint}</p>
            <p className={`${HINT_CLS} mt-1 mb-0`}>{meta.aspect_hint}</p>
            <button
              type="button"
              className={`${BTN_GHOST} mt-3`}
              disabled={recommendingDur}
              onClick={handleRecommendDuration}
            >
              {recommendingDur ? "Thinking…" : "Recommend a length"}
            </button>
          </div>

          <div className={STEP_RAIL_CARD}>
            <p className={STEP_TITLE_CLS}>
              <span className={STEP_NUM_CLS}>4</span>Voice, subtitles and music
            </p>
            <div className="grid grid-cols-2 max-[720px]:grid-cols-1 gap-x-4 gap-y-3.5">
              <label>
                Language
                <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                  <option value="en">English</option>
                  <option value="ar">Arabic</option>
                  <option value="both">English and Arabic</option>
                </select>
              </label>
              <label>
                Voiceover
                <select value={voiceover} onChange={(e) => setVoiceover(e.target.value)}>
                  <option value="none">No voiceover</option>
                  <option value="en" disabled={!voReady}>
                    English voiceover
                  </option>
                  <option value="ar" disabled={!voReady}>
                    Arabic voiceover
                  </option>
                </select>
              </label>
              <label>
                Voice gender
                <select value={voiceGender} onChange={(e) => setVoiceGender(e.target.value)}>
                  <option value="auto">Auto (match presenter or content)</option>
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
              </label>
              <label>
                Voice age
                <select value={presenterAge} onChange={(e) => setPresenterAge(e.target.value)}>
                  <option value="auto">Auto (match presenter or content)</option>
                  <option value="young">Young professional (25 to 35)</option>
                  <option value="middle">Experienced executive (40 to 50)</option>
                  <option value="senior">Senior leader (55 to 65)</option>
                </select>
              </label>
              <label>
                Voice personality
                <select value={voiceStyle} onChange={(e) => setVoiceStyle(e.target.value)}>
                  <option value="auto">Auto (fit the content)</option>
                  <option value="authoritative">Authoritative</option>
                  <option value="professional">Professional</option>
                  <option value="warm">Warm</option>
                  <option value="friendly">Friendly</option>
                  <option value="energetic">Energetic</option>
                  <option value="calm">Calm</option>
                  <option value="premium">Premium</option>
                  <option value="inspiring">Inspiring</option>
                </select>
              </label>
              <label>
                Subtitles
                <select value={subtitles} onChange={(e) => setSubtitles(e.target.value)}>
                  <option value="none">None</option>
                  <option value="en">English</option>
                  <option value="ar">Arabic</option>
                  <option value="both">English and Arabic</option>
                </select>
              </label>
              <label className="col-span-full">
                Background music
                <select value={music} onChange={(e) => setMusic(e.target.value)}>
                  <option value="none">None</option>
                  {musicTracks.map((t) => (
                    <option key={t.filename} value={t.filename}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <p className={`${HINT_CLS} mt-3 mb-0`}>
              On Auto, the voice follows the presenter's gender, age and personality. Without a
              presenter, it is picked to suit the content, industry and platform.
            </p>
            {!voReady && (
              <p className={`${HINT_CLS} mt-1 mb-0`}>
                Voiceover is unavailable right now. Videos will still have subtitles and music.
              </p>
            )}

            <details className="group mt-4 border-t border-line pt-3">
              <summary className="cursor-pointer font-semibold text-[0.8125rem] text-ink-2 list-none inline-flex items-center gap-2 py-1 group-open:mb-3 [&::-webkit-details-marker]:hidden">
                <span
                  aria-hidden="true"
                  className="w-[0.45rem] h-[0.45rem] border-r-[1.6px] border-b-[1.6px] border-current -rotate-45 transition-transform duration-150 group-open:rotate-45"
                />
                Advanced Settings
              </summary>
              <div className="grid grid-cols-2 max-[720px]:grid-cols-1 gap-x-4 gap-y-3.5">
                <label className="col-span-full" hidden={!falVideoReady}>
                  AI video model
                  <select
                    value={falModel}
                    onChange={(e) => {
                      const val = e.target.value;
                      setFalModel(val);
                      const isAvatar = AVATAR_MODEL_IDS.includes(val);
                      if (isAvatar && selectedStyle !== "talking_avatar" && presenterReady) {
                        handleSelectStyle("talking_avatar");
                      } else if (!isAvatar && selectedStyle === "talking_avatar") {
                        handleSelectStyle("realistic");
                      } else {
                        refreshEstimate({ modelId: val });
                      }
                    }}
                  >
                    <option value="minimax/h3-max-turbo/text-to-video">
                      Dynamic scenes (about $0.13 to $0.20 per 5 s)
                    </option>
                    <option value="minimax/h3-max/lip-sync/image-to-video">
                      Talking presenter, fast (ready in about 1 minute, about $0.40 per 5 s)
                    </option>
                    <option value="fal-ai/kling-video/ai-avatar/v2/standard">
                      Talking presenter, more gestures (slower, about $0.28 per 5 s)
                    </option>
                    <option value="fal-ai/kling-video/ai-avatar/v2/pro">
                      Talking presenter, most realistic (about $0.58 per 5 s)
                    </option>
                    <option value="fal-ai/ltx-video">Low-cost test draft (about $0.02 per 5 s)</option>
                  </select>
                </label>
                <label hidden={!falVideoReady}>
                  Quality
                  <select
                    value={falRes}
                    onChange={(e) => {
                      setFalRes(e.target.value);
                      refreshEstimate({ resVal: e.target.value });
                    }}
                  >
                    <option value="480P">480p (lowest cost)</option>
                    <option value="768P">720p (balanced)</option>
                  </select>
                </label>
                <label>
                  Subtitle size
                  <input
                    type="number"
                    min={14}
                    max={36}
                    value={subtitleSize}
                    onChange={(e) => setSubtitleSize(e.target.value)}
                  />
                </label>
                <label>
                  Subtitle position
                  <select value={subtitlePos} onChange={(e) => setSubtitlePos(e.target.value)}>
                    <option value="bottom">Bottom</option>
                    <option value="top">Top</option>
                    <option value="center">Center</option>
                  </select>
                </label>
                <label>
                  Music volume
                  <input
                    type="number"
                    min={0.05}
                    max={0.8}
                    step={0.05}
                    value={musicVolume}
                    onChange={(e) => setMusicVolume(e.target.value)}
                  />
                </label>
              </div>
            </details>
          </div>

          <div
            className={`${STEP_RAIL_CARD} border-accent-line border-t-4 border-t-accent shadow-pop`}
          >
            <p className={STEP_TITLE_CLS}>
              <span className={STEP_NUM_CLS}>5</span>Review cost and generate
            </p>
            <div
              ref={costWrapRef}
              id="costApproveWrap"
              className="m-0 mb-4 py-4 px-[1.125rem] rounded-[10px] bg-brand-soft border border-brand-line border-l-4 border-l-brand"
              hidden={!readinessLoaded || costKind === "free"}
            >
              <p
                className={`m-0 mb-3.5 text-[0.9375rem] leading-normal tabular-nums ${
                  estimateState === "error" ? "text-danger" : "text-ink"
                }`}
                aria-live="polite"
              >
                {estimateMeta}
              </p>
              <label
                className={`${CHECKLINE_CLS} py-3 px-3.5 rounded-[8px] border transition-colors ${
                  estimateState !== "ok"
                    ? "cursor-not-allowed bg-surface border-brand-line [&_span]:text-muted"
                    : costApproved
                      ? "cursor-pointer border-accent-strong bg-accent-soft shadow-[inset_0_0_0_1px_var(--accent-strong)]"
                      : "cursor-pointer bg-surface border-brand-line"
                }`}
              >
                <input
                  ref={costApproveRef}
                  type="checkbox"
                  checked={costApproved}
                  disabled={estimateState !== "ok"}
                  onChange={(e) => setCostApproved(e.target.checked)}
                />
                <span>I approve the estimated cost for this video.</span>
              </label>
            </div>
            <p
              className="m-0 mb-4 flex gap-2 items-center py-2.5 px-3 rounded-[8px] bg-accent-soft text-accent-text font-semibold text-[0.8125rem]"
              hidden={!readinessLoaded || costKind !== "free"}
            >
              <UiIcon name="check" size={16} />
              This video doesn't use paid AI credits, so no approval is needed.
            </p>
            <button
              type="submit"
              id="submitVideoBtn"
              className={`${BTN_PRIMARY} w-full min-h-12 text-[1.0625rem]`}
              disabled={videoSubmitting || !readinessLoaded}
            >
              {submitText}
            </button>
          </div>
        </form>
      </section>

      <section
        className="sticky top-6 max-[1100px]:static min-[1101px]:max-h-[calc(100vh-3rem)] min-[1101px]:overflow-y-auto min-[1101px]:overscroll-contain min-[1101px]:rounded-[14px] [scrollbar-width:thin]"
        aria-label="Video preview"
      >
        <article className={CARD_CLS}>
          <header className="py-4 px-[1.125rem] flex gap-3 items-center border-b border-brand-line bg-[linear-gradient(180deg,var(--brand-soft),var(--surface))]">
            <span
              className="w-10 h-10 rounded-full grid place-items-center shrink-0 bg-brand text-brand-ink font-display font-semibold shadow-[0_0_0_2px_var(--surface),0_0_0_4px_var(--accent)]"
              aria-hidden="true"
            >
              {(company?.company_name || "P").slice(0, 1)}
            </span>
            <div className="min-w-0">
              <strong className="block text-[0.9375rem]">
                {activeJob ? `Video #${activeJob.id}` : company?.company_name}
              </strong>
              <span className="block text-muted text-[0.8125rem]">
                {activeJob
                  ? `${jobMeta.display_name} · Style: ${jobStyleLabel} · Animation: ${jobAnimLabel}`
                  : `${meta.display_name} video`}
              </span>
            </div>
          </header>

          <div
            id="previewStage"
            className="p-4 grid place-items-center bg-[radial-gradient(80%_60%_at_50%_0%,var(--accent-glow),transparent_70%),linear-gradient(180deg,var(--brand-deep),var(--brand-deep-3))]"
            data-aspect={aspectRatio}
          >
            {primaryAsset ? (
              <video
                key={primaryAsset.media_url}
                className="w-full max-h-[min(560px,70vh)] object-contain rounded-[6px] bg-monitor block"
                controls
                playsInline
                src={primaryAsset.media_url}
              />
            ) : (
              <div
                className={`${monitorMissingBoxCls} grid place-items-center content-center gap-3 text-side-muted border border-dashed border-side-line rounded-[8px] p-6 text-center text-[0.8125rem] bg-[rgba(255,255,255,0.04)]`}
              >
                {activeJob
                  ? "Your video is being made. The preview appears here when it is ready."
                  : "Your video preview appears here."}
              </div>
            )}
          </div>

          {activeJob && (
            <div id="progressPanel" className="py-4 px-[1.125rem]">
              <div className="flex items-center justify-between gap-3">
                <strong>Progress</strong>
                <p id="activeJobStatus" className={statusPillClass(jobTone)} role="status">
                  {statusLabel(activeJob.status)}
                </p>
              </div>
              <ol className="list-none grid gap-0 mt-3.5 mb-2 p-0" id="progressSteps">
                {PROGRESS_STEPS.map((label, idx) => {
                  const isDone = jobDone || idx < progressStage;
                  const isActive = jobRunning && idx === progressStage;
                  return (
                    <li
                      key={idx}
                      className={`relative flex items-center gap-3 min-h-[2.125rem] py-1 text-[0.8125rem] ${
                        isActive
                          ? "text-brand-text font-semibold"
                          : isDone
                            ? "text-ink-2"
                            : "text-muted"
                      }`}
                    >
                      {idx > 0 && (
                        <span
                          aria-hidden="true"
                          className={`absolute left-[calc(0.5625rem-1px)] bottom-[calc(50%+0.5625rem)] h-[calc(100%-1.125rem)] w-0.5 ${
                            isDone || isActive ? "bg-accent-strong" : "bg-line"
                          }`}
                        />
                      )}
                      <span
                        aria-hidden="true"
                        className={`relative z-[1] w-[1.125rem] h-[1.125rem] rounded-full shrink-0 border-2 grid place-items-center ${
                          isDone
                            ? "border-accent-strong bg-accent-strong text-white"
                            : isActive
                              ? "border-accent-strong bg-surface animate-pulse shadow-[inset_0_0_0_3px_var(--surface),inset_0_0_0_9px_var(--accent-strong),0_0_0_4px_var(--accent-soft)]"
                              : "border-line-strong bg-surface"
                        }`}
                      >
                        {isDone && <UiIcon name="check" size={11} />}
                      </span>
                      <span>{label}</span>
                    </li>
                  );
                })}
              </ol>
              {!TERMINAL_STATUSES.includes(activeJob.status) && (
                <button
                  type="button"
                  className={BTN_GHOST}
                  disabled={cancelling || activeJob.status === "CANCEL_REQUESTED"}
                  onClick={handleCancelJob}
                >
                  {cancelling || activeJob.status === "CANCEL_REQUESTED"
                    ? "Cancelling…"
                    : "Cancel"}
                </button>
              )}
            </div>
          )}

          {primaryAsset && (
            <div id="resultMetaPanel" className="py-4 px-[1.125rem]">
              <p className="m-0 mb-3.5 text-[0.8125rem] text-muted whitespace-pre-line">
                {jobInfoText}
              </p>
              <div className="flex flex-wrap gap-2 items-center">
                <a href={`${primaryAsset.media_url}?download=1`} className={BTN_PRIMARY}>
                  Download MP4
                </a>
                <button
                  type="button"
                  className={BTN_GHOST}
                  onClick={() => {
                    promptRef.current?.focus();
                    promptRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
                  }}
                >
                  Change and regenerate
                </button>
              </div>

              <div className="mt-4 border-t border-line pt-4 grid gap-2">
                <label className="mt-1">
                  Caption and hashtags
                  <textarea
                    rows={4}
                    maxLength={3000}
                    placeholder="Caption for this platform"
                    value={publishCaption}
                    onChange={(e) => {
                      lastAutoCaptionRef.current = "";
                      setPublishCaption(e.target.value);
                    }}
                  />
                </label>
                <div className="flex flex-wrap gap-2 items-center mt-1.5">
                  {captionOptions.length >= 2 && (
                    <button type="button" className={BTN_GHOST} onClick={handleNextCaption}>
                      Try another caption
                    </button>
                  )}
                  {captionSourceHint && <span className={HINT_CLS}>{captionSourceHint}</span>}
                </div>

                <div className={HINT_CLS}>
                  {!platformSocial
                    ? platformsCache.length
                      ? `Direct publishing to ${meta.display_name} isn't available yet. Download the MP4 instead.`
                      : ""
                    : platformSocial.connected
                      ? `Posting as ${
                          platformSocial.account_name ||
                          platformSocial.account_id ||
                          meta.display_name
                        }.`
                      : `${meta.display_name} isn't connected. Connect it to publish, or download the MP4.`}
                </div>

                {linkedinPageName && selectedPlatform === "linkedin" && (
                  <label className="mt-1">
                    Post on LinkedIn as
                    <select value={linkedinAs} onChange={(e) => setLinkedinAs(e.target.value)}>
                      <option value="linkedin_personal">Your profile</option>
                      <option value="linkedin_organization">
                        Company Page: {linkedinPageName}
                      </option>
                    </select>
                  </label>
                )}

                <div className="flex flex-wrap gap-2 items-center">
                  <button
                    type="button"
                    className={BTN_PRIMARY}
                    disabled={publishing || !platformSocial?.connected}
                    onClick={handlePublishVideo}
                  >
                    {publishing ? "Publishing…" : `Publish to ${meta.display_name}`}
                  </button>
                  {platformSocial &&
                    !platformSocial.connected &&
                    (selectedPlatform === "linkedin" ? (
                      <a href="/auth/linkedin" className={BTN_GHOST}>
                        Connect account
                      </a>
                    ) : (
                      <Link to="/accounts" className={BTN_GHOST}>
                        Connect account
                      </Link>
                    ))}
                </div>
                {publishResults && (
                  <div className={`${HINT_CLS} whitespace-pre-line`} role="status">
                    {publishResults}
                  </div>
                )}
              </div>
            </div>
          )}
        </article>
      </section>
    </section>
  );
}
