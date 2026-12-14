import React, { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiError, apiGet, apiPost } from "../api/client";
import FlashBanner from "../components/FlashBanner";
import { PlatformIcon } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  BTN_GHOST,
  BTN_PRIMARY,
  BTN_TEXT,
  CARD_CLS,
  CHECKLINE_CLS,
  HINT_CLS,
  PAGE_HEAD_CLS,
  PAGE_HEAD_GHOST,
  statusPillClass,
} from "../ui/classes";

const APP_NAMES = {
  linkedin: "LinkedIn",
  meta: "Meta (Facebook and Instagram)",
  tiktok: "TikTok",
  x: "X (Twitter)",
};

export default function AccountsPage() {
  useDocumentTitle("Social Accounts");
  const { company, isAdmin, flash: globalFlash, clearFlash } = useAuth();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [banner, setBanner] = useState(null);

  const [metaChoiceId, setMetaChoiceId] = useState("");
  const [metaIncludeIg, setMetaIncludeIg] = useState(true);
  const [linkedinChoiceId, setLinkedinChoiceId] = useState("");
  const [busyAction, setBusyAction] = useState(false);

  const loadAccounts = useCallback(async () => {
    try {
      const { resp, data: json, ok } = await apiGet("/api/accounts", { cache: "no-store" });
      if (!ok) {
        setBanner({ message: apiError(resp, json, "Could not load accounts."), kind: "error" });
      } else {
        setData(json);
        if (json.flash && json.flash.message) {
          setBanner(json.flash);
        }
        const metaChoices = json.pending?.meta || [];
        if (metaChoices.length) setMetaChoiceId(String(metaChoices[0].id));
        const liChoices = json.pending?.linkedin || [];
        if (liChoices.length) setLinkedinChoiceId(String(liChoices[0].id));
      }
    } catch {
      setBanner({ message: "Can't reach the server. Refresh to try again.", kind: "error" });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAccounts();
  }, [loadAccounts]);

  async function handleChoose(appKey, choiceId, includeInstagram = false) {
    if (busyAction || !choiceId) return;
    clearFlash();
    setBusyAction(true);
    try {
      const { resp, data: json, ok } = await apiPost(`/api/accounts/choose/${appKey}`, {
        choice_id: choiceId,
        include_instagram: includeInstagram,
      });
      if (!ok) {
        setBanner({ message: apiError(resp, json, "Could not connect Page."), kind: "error" });
      } else {
        setBanner({ message: json.message || "Connected.", kind: "ok" });
        await loadAccounts();
      }
    } catch {
      setBanner({ message: "Can't reach the server. Try again.", kind: "error" });
    } finally {
      setBusyAction(false);
    }
  }

  async function handleChooseCancel(appKey) {
    if (busyAction) return;
    setBusyAction(true);
    try {
      await apiPost(`/api/accounts/choose/${appKey}/cancel`);
      await loadAccounts();
    } catch {
      setBanner({ message: "Can't reach the server. Try again.", kind: "error" });
    } finally {
      setBusyAction(false);
    }
  }

  async function handleDisconnect(platform) {
    if (busyAction) return;
    clearFlash();
    setBusyAction(true);
    try {
      const { resp, data: json, ok } = await apiPost("/api/accounts/disconnect", { platform });
      if (!ok) {
        setBanner({ message: apiError(resp, json, "Could not disconnect."), kind: "error" });
      } else {
        setBanner({ message: json.message || "Disconnected.", kind: "ok" });
        await loadAccounts();
      }
    } catch {
      setBanner({ message: "Can't reach the server. Try again.", kind: "error" });
    } finally {
      setBusyAction(false);
    }
  }

  const comp = data?.company || company || {};
  const admin = data?.is_admin ?? isAdmin;
  const cards = data?.cards || [];
  const pending = data?.pending || {};
  const activeFlash = banner || globalFlash;

  return (
    <>
      <div className={PAGE_HEAD_CLS}>
        <p className="col-start-1 relative m-0 mb-1 text-accent-on-dark text-[0.8125rem] font-semibold tracking-[0.02em]">
          {comp.company_name}
        </p>
        <h1 className="col-start-1 relative mb-0 text-white">Social Accounts</h1>
        {admin && (
          <div className="col-start-2 row-start-1 row-span-3 self-center flex gap-2 relative max-[720px]:col-start-1 max-[720px]:row-auto">
            <Link className={PAGE_HEAD_GHOST} to="/integrations">
              Platform setup
            </Link>
          </div>
        )}
      </div>

      <FlashBanner flash={activeFlash} />

      {pending.meta && pending.meta.length > 0 && (
        <article className={`${CARD_CLS} py-[1.125rem] px-5 mb-4 grid gap-3`} id="metaPicker">
          <h2 className="m-0">Choose your Facebook Page</h2>
          <p className={HINT_CLS}>
            You manage more than one Page. Pick the one to publish videos to. If an Instagram
            professional account is linked to that Page, it can be connected at the same time.
          </p>
          <form
            className="grid gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              handleChoose("meta", metaChoiceId, metaIncludeIg);
            }}
          >
            <fieldset className="gap-2">
              <legend>Facebook Pages</legend>
              {pending.meta.map((p) => (
                <label key={p.id} className={CHECKLINE_CLS}>
                  <input
                    type="radio"
                    name="choice_id"
                    value={p.id}
                    required
                    checked={String(metaChoiceId) === String(p.id)}
                    onChange={() => setMetaChoiceId(String(p.id))}
                  />
                  <span>
                    <strong>{p.name}</strong>
                    {p.has_instagram ? (
                      <span className={HINT_CLS}>
                        {" "}
                        · Instagram {p.ig_username ? `@${p.ig_username}` : "account linked"}
                      </span>
                    ) : (
                      <span className={HINT_CLS}> · no linked Instagram account</span>
                    )}
                  </span>
                </label>
              ))}
            </fieldset>
            <label className={CHECKLINE_CLS}>
              <input
                type="checkbox"
                checked={metaIncludeIg}
                onChange={(e) => setMetaIncludeIg(e.target.checked)}
              />
              <span>Also connect the Page's linked Instagram account for Reels</span>
            </label>
            <div className="flex flex-wrap gap-2 items-center">
              <button type="submit" className={BTN_PRIMARY} disabled={busyAction}>
                Connect this Page
              </button>
            </div>
          </form>
          <div className="inline-flex">
            <button
              type="button"
              className={BTN_TEXT}
              disabled={busyAction}
              onClick={() => handleChooseCancel("meta")}
            >
              Cancel
            </button>
          </div>
        </article>
      )}

      {pending.linkedin && pending.linkedin.length > 0 && (
        <article className={`${CARD_CLS} py-[1.125rem] px-5 mb-4 grid gap-3`} id="linkedinPicker">
          <h2 className="m-0">Choose your LinkedIn Page</h2>
          <p className={HINT_CLS}>
            You are an admin of more than one LinkedIn Page. Pick the one to post to as your
            company.
          </p>
          <form
            className="grid gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              handleChoose("linkedin", linkedinChoiceId, false);
            }}
          >
            <fieldset className="gap-2">
              <legend>LinkedIn Pages</legend>
              {pending.linkedin.map((p) => (
                <label key={p.id} className={CHECKLINE_CLS}>
                  <input
                    type="radio"
                    name="choice_id"
                    value={p.id}
                    required
                    checked={String(linkedinChoiceId) === String(p.id)}
                    onChange={() => setLinkedinChoiceId(String(p.id))}
                  />
                  <span>
                    <strong>{p.name}</strong>
                  </span>
                </label>
              ))}
            </fieldset>
            <div className="flex flex-wrap gap-2 items-center">
              <button type="submit" className={BTN_PRIMARY} disabled={busyAction}>
                Connect this Page
              </button>
            </div>
          </form>
          <div className="inline-flex">
            <button
              type="button"
              className={BTN_TEXT}
              disabled={busyAction}
              onClick={() => handleChooseCancel("linkedin")}
            >
              Cancel
            </button>
          </div>
        </article>
      )}

      {loading && !data ? (
        <p className={HINT_CLS}>Loading social accounts…</p>
      ) : (
        <div className="grid gap-3" id="accountsStack">
          {cards.map((c) => {
            const borderStatus =
              c.status === "connected"
                ? "border-l-accent bg-[linear-gradient(90deg,var(--accent-soft),var(--surface)_45%)]"
                : c.status === "needs_reconnect"
                  ? "border-l-[#d08a12]"
                  : c.platform === "linkedin_personal"
                    ? "border-brand-line border-l-brand"
                    : "border-l-line-strong";
            return (
              <article
                key={c.platform}
                className={`flex flex-wrap items-center justify-between gap-4 py-4 px-5 rounded-[14px] bg-surface border border-line border-l-4 shadow-card max-[720px]:flex-col max-[720px]:items-start ${borderStatus}`}
                data-platform={c.platform}
                data-status={c.status}
              >
                <div className="flex items-center gap-3.5 min-w-0">
                  <PlatformIcon platform={c.platform} />
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <strong className="text-[1.0625rem] text-brand-text">{c.label}</strong>
                      <span
                        className={
                          c.platform === "linkedin_personal"
                            ? "text-[0.75rem] text-accent-text font-semibold bg-accent-soft py-0.5 px-2 rounded-full"
                            : "text-[0.75rem] font-medium text-muted"
                        }
                      >
                        {c.posts}
                      </span>
                      {c.status === "connected" ? (
                        <span className={statusPillClass("ok")}>Connected</span>
                      ) : c.status === "needs_reconnect" ? (
                        <span className={statusPillClass("warn")}>Needs reconnect</span>
                      ) : c.status === "not_set_up" ? (
                        <span className={statusPillClass("")}>Not set up yet</span>
                      ) : (
                        <span className={statusPillClass("")}>Not connected</span>
                      )}
                    </div>
                    <p className={`${HINT_CLS} mt-1 mb-0`}>
                      {c.status === "connected"
                        ? `Connected as ${c.account_name}.`
                        : c.status === "needs_reconnect"
                          ? `The sign-in for ${
                              c.account_name || c.label
                            } expired or was revoked. Click Reconnect to sign in again; nothing else changes.`
                          : c.status === "not_set_up"
                            ? admin
                              ? `${
                                  APP_NAMES[c.app] || c.app
                                } isn't set up for this workspace yet. Add its app details under Platform setup.`
                              : `${c.label} isn't set up for this workspace yet. Ask your admin to set it up.`
                            : c.platform === "instagram_reels"
                              ? "Instagram connects through Facebook: sign in and pick the Facebook Page your Instagram professional account is linked to."
                              : c.platform === "linkedin_organization"
                                ? "Sign in with a LinkedIn account that is an admin of your company Page."
                                : `Connect ${c.label} to publish directly from Postroom.`}
                    </p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2 items-center">
                  {c.status === "connected" && (
                    <button
                      type="button"
                      className={BTN_GHOST}
                      disabled={busyAction}
                      onClick={() => handleDisconnect(c.platform)}
                    >
                      Disconnect
                    </button>
                  )}
                  {c.status === "needs_reconnect" && (
                    <>
                      <a className={BTN_PRIMARY} href={c.connect_url}>
                        Reconnect
                      </a>
                      <button
                        type="button"
                        className={BTN_GHOST}
                        disabled={busyAction}
                        onClick={() => handleDisconnect(c.platform)}
                      >
                        Disconnect
                      </button>
                    </>
                  )}
                  {c.status === "not_set_up" && admin && (
                    <Link className={BTN_GHOST} to={`/integrations#app-${c.app}`}>
                      Set up
                    </Link>
                  )}
                  {c.status !== "connected" &&
                    c.status !== "needs_reconnect" &&
                    c.status !== "not_set_up" && (
                      <a className={BTN_PRIMARY} href={c.connect_url}>
                        {c.platform === "instagram_reels" ? "Connect with Facebook" : "Connect"}
                      </a>
                    )}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </>
  );
}
