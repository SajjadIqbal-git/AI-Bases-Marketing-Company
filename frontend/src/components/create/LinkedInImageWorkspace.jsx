import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiError, apiPost } from "../../api/client";
import {
  BTN_GHOST,
  BTN_PRIMARY,
  CARD_CLS,
  HINT_CLS,
  SPINNER_CLS,
} from "../../ui/classes";
import FlashBanner from "../FlashBanner";
import { UiIcon } from "../Icons";

const STEP_RAIL_CARD =
  "relative ml-11 mb-3.5 max-[720px]:ml-0 bg-surface border border-line rounded-[14px] pt-4 px-5 pb-5 max-[720px]:p-4 shadow-card transition-[border-color,box-shadow] duration-150 focus-within:border-brand-line focus-within:shadow-[0_0_0_3px_var(--brand-soft),var(--shadow-card)] before:content-[''] before:absolute before:-left-[1.875rem] before:top-11 before:-bottom-3.5 before:w-0.5 before:bg-[linear-gradient(180deg,var(--brand-line),var(--accent-line))] last:before:hidden max-[720px]:before:hidden";

const STEP_NUM_CLS =
  "absolute -left-11 top-4 max-[720px]:static inline-grid place-items-center w-[1.875rem] h-[1.875rem] rounded-full text-white font-sans text-[0.8125rem] font-bold shrink-0 tabular-nums bg-[linear-gradient(135deg,#1769aa_0%,#0f8b8d_100%)] shadow-[0_4px_12px_-4px_rgba(23,105,170,0.55)]";

const CARD_HEAD_CLS =
  "py-4 px-[1.125rem] flex gap-3 items-center border-b border-brand-line bg-[linear-gradient(180deg,var(--brand-soft),var(--surface))]";

const AVATAR_CLS =
  "w-10 h-10 rounded-full grid place-items-center shrink-0 bg-brand text-brand-ink font-display font-semibold shadow-[0_0_0_2px_var(--surface),0_0_0_4px_var(--accent)]";

export default function LinkedInImageWorkspace({
  company,
  initialDraft,
  initialHasImage,
  linkedin,
  linkedinReady,
  openaiModels,
  linkedinFormats,
  initialFlash,
}) {
  const [draft, setDraft] = useState(initialDraft || null);
  const [hasImage, setHasImage] = useState(Boolean(initialHasImage));
  const [captionText, setCaptionText] = useState(initialDraft?.caption || "");
  const [imageTick, setImageTick] = useState(0);

  const [brief, setBrief] = useState("");
  const [contentLanguage, setContentLanguage] = useState("en");
  const [imageFormat, setImageFormat] = useState(linkedinFormats?.[0]?.key || "square");
  const [banner, setBanner] = useState(initialFlash || null);

  const [generating, setGenerating] = useState(false);
  const [approving, setApproving] = useState(false);
  const [publishing, setPublishing] = useState(false);
  const [revising, setRevising] = useState(false);
  const [regenerating, setRegenerating] = useState(false);

  useEffect(() => {
    setDraft(initialDraft || null);
    setHasImage(Boolean(initialHasImage));
    setCaptionText(initialDraft?.caption || "");
  }, [initialDraft, initialHasImage]);

  useEffect(() => {
    if (initialFlash && initialFlash.message) {
      setBanner(initialFlash);
    }
  }, [initialFlash]);

  const anyBusy = generating || approving || publishing || revising || regenerating;

  async function handleGenerate(e) {
    e.preventDefault();
    if (anyBusy) return;
    setBanner(null);
    setGenerating(true);
    try {
      const { resp, data, ok } = await apiPost("/api/studio/generate", {
        provider: "openai",
        model_openai: openaiModels?.[0] || "",
        visual_style: "auto",
        brief,
        content_language: contentLanguage,
        image_format: imageFormat,
      });
      if (!ok) {
        setBanner({
          message: apiError(resp, data, "Could not generate the post."),
          kind: "error",
        });
        return;
      }
      setDraft(data.draft || null);
      setHasImage(Boolean(data.has_image));
      setCaptionText(data.draft?.caption || "");
      setImageTick((t) => t + 1);
      setBanner({ message: data.message, kind: "ok" });
    } catch {
      setBanner({
        message: "Can't reach the server. Check your connection and try again.",
        kind: "error",
      });
    } finally {
      setGenerating(false);
    }
  }

  async function handleApprove(e) {
    e.preventDefault();
    if (anyBusy || !draft) return;
    setBanner(null);
    setApproving(true);
    try {
      const { resp, data, ok } = await apiPost("/api/studio/approve", {
        draft_id: draft.id,
        caption: captionText,
      });
      if (!ok) {
        setBanner({ message: apiError(resp, data, "Could not approve caption."), kind: "error" });
        return;
      }
      setDraft(data.draft || draft);
      setHasImage(Boolean(data.has_image));
      setCaptionText(data.draft?.caption || captionText);
      setBanner({ message: data.message, kind: "ok" });
    } catch {
      setBanner({ message: "Can't reach the server. Try again.", kind: "error" });
    } finally {
      setApproving(false);
    }
  }

  async function handlePublish(e) {
    e.preventDefault();
    if (anyBusy || !draft) return;
    setBanner(null);
    setPublishing(true);
    try {
      const { resp, data, ok } = await apiPost("/api/studio/publish", {
        draft_id: draft.id,
      });
      if (data.draft) {
        setDraft(data.draft);
      }
      if (!ok) {
        setBanner({ message: apiError(resp, data, "Could not publish post."), kind: "error" });
        return;
      }
      setHasImage(Boolean(data.has_image));
      setBanner({ message: data.message || "Posted to your LinkedIn profile.", kind: "ok" });
    } catch {
      setBanner({
        message: "Can't reach the server. Check LinkedIn before trying again.",
        kind: "error",
      });
    } finally {
      setPublishing(false);
    }
  }

  async function handleRevise(e) {
    e.preventDefault();
    if (anyBusy || !draft) return;
    setBanner(null);
    setRevising(true);
    try {
      const { resp, data, ok } = await apiPost("/api/studio/revise", {
        draft_id: draft.id,
      });
      if (!ok) {
        setBanner({ message: apiError(resp, data, "Could not reopen caption."), kind: "error" });
        return;
      }
      setDraft(data.draft || draft);
      setCaptionText(data.draft?.caption || captionText);
      setBanner({ message: data.message, kind: "ok" });
    } catch {
      setBanner({ message: "Can't reach the server. Try again.", kind: "error" });
    } finally {
      setRevising(false);
    }
  }

  async function handleRegenerateImage(e) {
    e.preventDefault();
    if (anyBusy || !draft) return;
    setBanner(null);
    setRegenerating(true);
    try {
      const { resp, data, ok } = await apiPost("/api/studio/regenerate-image", {
        draft_id: draft.id,
        image_format: draft.image_format || "square",
        visual_style: draft.visual_style || "auto",
        image_prompt: draft.image_prompt || "",
      });
      if (!ok) {
        setBanner({
          message: apiError(resp, data, "Could not regenerate the image."),
          kind: "error",
        });
        return;
      }
      setDraft(data.draft || draft);
      setHasImage(Boolean(data.has_image));
      setImageTick((t) => t + 1);
      setBanner({ message: data.message, kind: "ok" });
    } catch {
      setBanner({ message: "Can't reach the server. Try again.", kind: "error" });
    } finally {
      setRegenerating(false);
    }
  }

  const authorName =
    linkedin && linkedin.display_name ? linkedin.display_name : company?.company_name || "Company";
  const imageSrc = draft ? `/media/${draft.id}${imageTick ? `?t=${imageTick}` : ""}` : "";

  return (
    <section
      id="linkedinWorkspace"
      className="grid grid-cols-[minmax(0,1fr)_minmax(340px,440px)] max-[1100px]:grid-cols-1 gap-x-8 gap-y-6 items-start"
      aria-label="LinkedIn image post"
    >
      <section>
        <div className="mb-4">
          <h2 className="mb-0.5 text-[1.5rem] text-brand-text">LinkedIn image post</h2>
        </div>
        <FlashBanner flash={banner} />

        <form onSubmit={handleGenerate} className="gap-0">
          <div className={STEP_RAIL_CARD}>
            <p className="flex items-center gap-2.5 m-0 mb-4 pt-0.5 font-display font-semibold text-[1.0625rem] text-brand-text">
              <span className={STEP_NUM_CLS}>1</span>Describe the post
            </p>
            <label>
              Post idea <span>Optional. Leave blank to write from your company profile.</span>
              <textarea
                name="brief"
                rows={4}
                placeholder="e.g. Our Q4 ZATCA e-invoicing readiness review for Riyadh CFOs"
                value={brief}
                onChange={(e) => setBrief(e.target.value)}
              />
            </label>
          </div>

          <div className={STEP_RAIL_CARD}>
            <p className="flex items-center gap-2.5 m-0 mb-4 pt-0.5 font-display font-semibold text-[1.0625rem] text-brand-text">
              <span className={STEP_NUM_CLS}>2</span>Language and format
            </p>
            <div className="grid grid-cols-2 max-[720px]:grid-cols-1 gap-x-4 gap-y-3.5">
              <label>
                Language
                <select
                  name="content_language"
                  value={contentLanguage}
                  onChange={(e) => setContentLanguage(e.target.value)}
                >
                  <option value="en">English</option>
                  <option value="ar">Arabic</option>
                  <option value="both">English and Arabic</option>
                </select>
              </label>
              <label>
                Image format
                <select
                  name="image_format"
                  value={imageFormat}
                  onChange={(e) => setImageFormat(e.target.value)}
                >
                  {(linkedinFormats || []).map((fmt) => (
                    <option key={fmt.key} value={fmt.key}>
                      {fmt.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="col-span-full">
                Publish to
                <select name="linkedin_destination" defaultValue="personal">
                  <option value="personal">
                    Personal profile
                    {linkedin && linkedin.display_name ? ` (${linkedin.display_name})` : ""}
                  </option>
                  <option value="company" disabled>
                    Company page (needs organization access)
                  </option>
                </select>
              </label>
            </div>
          </div>

          <div
            className={`${STEP_RAIL_CARD} border-accent-line border-t-4 border-t-accent shadow-pop`}
          >
            <p className="flex items-center gap-2.5 m-0 mb-4 pt-0.5 font-display font-semibold text-[1.0625rem] text-brand-text">
              <span className={STEP_NUM_CLS}>3</span>Generate and review
            </p>
            <p className={`${HINT_CLS} -mt-2.5 mb-4`}>
              Postroom writes the caption and designs the image. You can edit the caption and
              approve it before anything is published.
            </p>
            <button
              type="submit"
              className={`${BTN_PRIMARY} w-full min-h-12 text-[1.0625rem]`}
              id="generatePostBtn"
              disabled={anyBusy}
              aria-busy={generating ? "true" : undefined}
            >
              {generating ? (
                <>
                  <span className={SPINNER_CLS} aria-hidden="true" />
                  Generating…
                </>
              ) : (
                "Generate post"
              )}
            </button>
            <p
              className={`${HINT_CLS} text-center mt-3 mb-0`}
              role="status"
              hidden={!generating}
            >
              Writing the caption and designing the image. This usually takes under a minute, so
              keep this page open.
            </p>
            <p className={`${HINT_CLS} mt-3 mb-0`}>
              {linkedin ? (
                <>
                  Posting as <strong>{linkedin.display_name || "LinkedIn"}</strong>.
                </>
              ) : linkedinReady ? (
                <>
                  LinkedIn isn't connected. <a href="/auth/linkedin">Connect LinkedIn</a> to publish
                  directly, or generate and download.
                </>
              ) : (
                "LinkedIn sign-in isn't configured yet. You can still generate and download images."
              )}
            </p>
          </div>
        </form>
      </section>

      <section
        className="sticky top-6 max-[1100px]:static min-[1101px]:max-h-[calc(100vh-3rem)] min-[1101px]:overflow-y-auto min-[1101px]:overscroll-contain min-[1101px]:rounded-[14px] [scrollbar-width:thin]"
        aria-label="LinkedIn post preview"
      >
        {!draft ? (
          <article className={CARD_CLS}>
            <header className={CARD_HEAD_CLS}>
              <span className={AVATAR_CLS} aria-hidden="true">
                {(company?.company_name || "P").slice(0, 1)}
              </span>
              <div className="min-w-0">
                <strong className="block text-[0.9375rem]">{company?.company_name}</strong>
                <span className="block text-muted text-[0.8125rem]">
                  LinkedIn image post preview
                </span>
              </div>
            </header>
            <div className="w-full aspect-square bg-sunken grid place-items-center content-center gap-3 text-muted p-8 text-center text-[0.9375rem]">
              <UiIcon name="image" size={28} />
              <span>Your post preview appears here after you choose Generate post.</span>
            </div>
          </article>
        ) : (
          <article className={CARD_CLS}>
            <header className={CARD_HEAD_CLS}>
              <span className={AVATAR_CLS} aria-hidden="true">
                {authorName.slice(0, 1)}
              </span>
              <div className="min-w-0">
                <strong className="block text-[0.9375rem]">{authorName}</strong>
                <span className="block text-muted text-[0.8125rem]">LinkedIn image post</span>
              </div>
            </header>

            {hasImage ? (
              <img
                src={imageSrc}
                alt={draft.alt_text || "Generated LinkedIn post image"}
                className="w-full aspect-square object-cover block bg-sunken"
              />
            ) : (
              <div className="w-full aspect-square bg-sunken grid place-items-center content-center gap-3 text-muted p-8 text-center text-[0.9375rem]">
                {draft.image_status === "DELETED"
                  ? "This temporary image expired and was deleted."
                  : "The image isn't ready yet."}
              </div>
            )}

            {draft.linkedin_post_id ? (
              <div className="py-4 px-[1.125rem]">
                <p className="m-0 mb-1 font-semibold text-accent-text text-[0.8125rem]">
                  Published to LinkedIn
                </p>
                <p className="mt-1.5 mb-3 whitespace-pre-wrap">{draft.caption}</p>
              </div>
            ) : !draft.approved ? (
              <form onSubmit={handleApprove} className="py-4 px-[1.125rem]">
                <label className="mt-1">
                  Caption
                  <textarea
                    name="caption"
                    rows={6}
                    maxLength={3000}
                    required
                    value={captionText}
                    onChange={(e) => setCaptionText(e.target.value)}
                  />
                </label>
                <div className="flex flex-wrap gap-2 items-center">
                  <button
                    type="submit"
                    className={BTN_PRIMARY}
                    disabled={anyBusy}
                    aria-busy={approving ? "true" : undefined}
                  >
                    {approving ? (
                      <>
                        <span className={SPINNER_CLS} aria-hidden="true" />
                        Saving…
                      </>
                    ) : (
                      "Approve caption"
                    )}
                  </button>
                  {hasImage && (
                    <a href={`/media/${draft.id}?download=1`} className={BTN_GHOST}>
                      Download image
                    </a>
                  )}
                </div>
              </form>
            ) : (
              <div className="py-4 px-[1.125rem]">
                <p className="m-0 mb-1 font-semibold text-accent-text text-[0.8125rem]">
                  Approved
                </p>
                <p className="mt-1.5 mb-3 whitespace-pre-wrap">{draft.caption}</p>
                <div className="flex flex-wrap gap-2 items-center">
                  <form onSubmit={handlePublish} className="inline-flex">
                    <button
                      type="submit"
                      className={BTN_PRIMARY}
                      disabled={anyBusy || !linkedin || !hasImage}
                      aria-busy={publishing ? "true" : undefined}
                    >
                      {publishing ? (
                        <>
                          <span className={SPINNER_CLS} aria-hidden="true" />
                          Publishing…
                        </>
                      ) : (
                        "Publish to LinkedIn"
                      )}
                    </button>
                  </form>
                  <form onSubmit={handleRevise} className="inline-flex">
                    <button
                      type="submit"
                      className={BTN_GHOST}
                      disabled={anyBusy}
                      aria-busy={revising ? "true" : undefined}
                    >
                      {revising ? (
                        <>
                          <span className={SPINNER_CLS} aria-hidden="true" />
                          Opening…
                        </>
                      ) : (
                        "Edit caption"
                      )}
                    </button>
                  </form>
                  {hasImage && (
                    <a href={`/media/${draft.id}?download=1`} className={BTN_GHOST}>
                      Download image
                    </a>
                  )}
                </div>
                {!linkedin && (
                  <p className={`${HINT_CLS} mt-2.5`}>
                    <Link to="/accounts">Connect LinkedIn</Link> to publish, or download the image.
                  </p>
                )}
              </div>
            )}

            {!draft.linkedin_post_id && (
              <form
                onSubmit={handleRegenerateImage}
                className="py-4 px-[1.125rem] border-t border-line"
              >
                <div className="flex flex-wrap gap-2 items-center">
                  <button
                    type="submit"
                    className={BTN_GHOST}
                    disabled={anyBusy}
                    aria-busy={regenerating ? "true" : undefined}
                  >
                    {regenerating ? (
                      <>
                        <span className={SPINNER_CLS} aria-hidden="true" />
                        Regenerating image…
                      </>
                    ) : (
                      "Regenerate image"
                    )}
                  </button>
                </div>
              </form>
            )}
          </article>
        )}
      </section>
    </section>
  );
}
