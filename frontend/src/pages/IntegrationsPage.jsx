import React, { useCallback, useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { apiError, apiGet, apiPost } from "../api/client";
import FlashBanner from "../components/FlashBanner";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  BTN_GHOST,
  BTN_PRIMARY,
  BTN_TEXT,
  CARD_CLS,
  CHECKLINE_CLS,
  HINT_CLS,
  LEDE_CLS,
  PAGE_HEAD_CLS,
  PAGE_HEAD_GHOST,
  statusPillClass,
} from "../ui/classes";

function IntegrationAppCard({ app, onSaved, onRemoved, onError }) {
  const spec = app.spec;
  const [clientId, setClientId] = useState(app.source === "db" ? app.client_id || "" : "");
  const [clientSecret, setClientSecret] = useState("");
  const [redirectUri, setRedirectUri] = useState(app.redirect_uri || "");
  const [extra, setExtra] = useState(() => {
    const init = {};
    (spec.extra_fields || []).forEach((f) => {
      if (f.kind === "checkbox") {
        init[f.name] = Boolean(app.extra?.[f.name]);
      } else {
        init[f.name] = app.extra?.[f.name] || "";
      }
    });
    return init;
  });
  const [copyLabel, setCopyLabel] = useState("Copy");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setClientId(app.source === "db" ? app.client_id || "" : "");
    setClientSecret("");
    setRedirectUri(app.redirect_uri || "");
    const nextExtra = {};
    (spec.extra_fields || []).forEach((f) => {
      if (f.kind === "checkbox") {
        nextExtra[f.name] = Boolean(app.extra?.[f.name]);
      } else {
        nextExtra[f.name] = app.extra?.[f.name] || "";
      }
    });
    setExtra(nextExtra);
  }, [app, spec.extra_fields]);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(String(app.redirect_uri || "").trim());
      setCopyLabel("Copied");
    } catch {
      setCopyLabel("Select and copy");
    }
    setTimeout(() => setCopyLabel("Copy"), 2000);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (saving) return;
    setSaving(true);
    try {
      const { resp, data, ok } = await apiPost(`/api/integrations/${app.key}`, {
        client_id: clientId,
        client_secret: clientSecret,
        redirect_uri: redirectUri,
        extra,
      });
      if (!ok) {
        onError(apiError(resp, data, `Could not save ${spec.display_name}.`));
        return;
      }
      setClientSecret("");
      onSaved(data.message || `${spec.display_name} saved.`);
    } catch {
      onError("Can't reach the server. Check your connection and try again.");
    } finally {
      setSaving(false);
    }
  }

  async function handleRemove() {
    const confirmed = window.confirm(
      `Remove the ${spec.display_name} app details? Client companies will not be able to connect or refresh ${spec.display_name} until they are added again.`
    );
    if (!confirmed || saving) return;
    setSaving(true);
    try {
      const { resp, data, ok } = await apiPost(`/api/integrations/${app.key}/remove`);
      if (!ok) {
        onError(apiError(resp, data, `Could not remove ${spec.display_name}.`));
        return;
      }
      onRemoved(data.message || `${spec.display_name} app details removed.`);
    } catch {
      onError("Can't reach the server. Try again.");
    } finally {
      setSaving(false);
    }
  }

  const secretPlaceholder =
    app.has_saved_secret && app.secret_last4
      ? `Saved •••• ${app.secret_last4} (leave empty to keep)`
      : app.has_saved_secret
        ? "Saved (leave empty to keep)"
        : "Paste the secret";

  return (
    <article
      className={`${CARD_CLS} p-5 grid gap-2 hover:shadow-[0_12px_28px_-14px_rgba(18,59,115,0.22)]`}
      id={`app-${app.key}`}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="m-0 text-brand-text">{spec.display_name}</h2>
        {app.secret_unreadable ? (
          <span className={statusPillClass("err")}>Secret needs re-entering</span>
        ) : app.configured && app.source === "db" ? (
          <span className={statusPillClass("ok")}>Set up</span>
        ) : app.configured ? (
          <span className={statusPillClass("warn")}>Using server settings</span>
        ) : (
          <span className={statusPillClass("")}>Not set up</span>
        )}
      </div>
      <p className={HINT_CLS}>Covers {spec.covers}.</p>
      {app.source === "env" && (
        <p className={HINT_CLS}>
          This app currently comes from the server's {spec.env_id} / {spec.env_secret} settings.
          Saving here replaces them.
        </p>
      )}
      {app.secret_unreadable && (
        <p className={HINT_CLS}>
          The saved secret can't be read any more (the server's encryption key changed). Paste the
          secret again and save.
        </p>
      )}

      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] max-[860px]:grid-cols-1 gap-6 mt-2">
        <section>
          <h3 className="m-0 mb-2 text-[0.95rem]">1. In the {spec.display_name} developer portal</h3>
          <ol className="m-0 mb-3 pl-5 grid gap-1.5 text-ink-2 text-[0.85rem]">
            {(spec.steps || []).map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ol>
          <p className="mt-3 mb-1.5 text-[0.85rem] font-semibold text-ink-2">
            Redirect URL to paste into the portal
          </p>
          <div className="flex items-center gap-2 py-2 px-2.5 border border-line rounded-[8px] bg-surface-2">
            <code className="flex-1 min-w-0 break-words text-[0.85rem]" id={`redirect-${app.key}`}>
              {app.redirect_uri}
            </code>
            <button type="button" className={BTN_GHOST} onClick={handleCopy}>
              {copyLabel}
            </button>
          </div>
          <p className="mt-3 mb-1.5 text-[0.85rem] font-semibold text-ink-2">
            Permissions (scopes) to enable
          </p>
          <p className="flex flex-wrap gap-1.5 m-0 mb-3">
            {(spec.permissions || []).map((s) => (
              <code
                key={s}
                className="py-0.5 px-2 border border-line rounded-[8px] bg-surface-2 text-[0.78rem]"
              >
                {s}
              </code>
            ))}
          </p>
          <p className={HINT_CLS}>
            <strong>Review:</strong> {spec.review}
          </p>
          <p className={HINT_CLS}>
            <a href={spec.portal_url} target="_blank" rel="noopener noreferrer">
              Open the developer portal
            </a>
            {" · Docs:"}
            {(spec.docs || []).map((d, idx) => (
              <React.Fragment key={d}>
                {" "}
                <a href={d} target="_blank" rel="noopener noreferrer">
                  {idx + 1}
                </a>
              </React.Fragment>
            ))}
          </p>
        </section>

        <section>
          <h3 className="m-0 mb-2 text-[0.95rem]">2. Paste the app details here</h3>
          <form onSubmit={handleSubmit} className="grid gap-4" autoComplete="off">
            <label>
              {spec.id_label}
              <input
                type="text"
                name="client_id"
                required
                maxLength={256}
                spellCheck={false}
                value={clientId}
                onChange={(e) => setClientId(e.target.value)}
              />
            </label>
            <label>
              {spec.secret_label}
              <input
                type="password"
                name="client_secret"
                maxLength={512}
                autoComplete="new-password"
                spellCheck={false}
                required={!app.has_saved_secret}
                placeholder={secretPlaceholder}
                value={clientSecret}
                onChange={(e) => setClientSecret(e.target.value)}
              />
            </label>
            <label>
              Redirect URL
              <input
                type="url"
                name="redirect_uri"
                maxLength={500}
                spellCheck={false}
                value={redirectUri}
                onChange={(e) => setRedirectUri(e.target.value)}
              />
              <span className={HINT_CLS}>
                Must match the portal exactly. Suggested: {app.suggested_redirect_uri}
              </span>
            </label>
            {(spec.extra_fields || []).map((f) =>
              f.kind === "checkbox" ? (
                <label key={f.name} className={CHECKLINE_CLS}>
                  <input
                    type="checkbox"
                    checked={Boolean(extra[f.name])}
                    onChange={(e) =>
                      setExtra((prev) => ({ ...prev, [f.name]: e.target.checked }))
                    }
                  />
                  <span>
                    {f.label}
                    <br />
                    <span className={HINT_CLS}>{f.help}</span>
                  </span>
                </label>
              ) : (
                <label key={f.name}>
                  {f.label}
                  <input
                    type="text"
                    maxLength={200}
                    spellCheck={false}
                    value={extra[f.name] || ""}
                    onChange={(e) =>
                      setExtra((prev) => ({ ...prev, [f.name]: e.target.value }))
                    }
                  />
                  <span className={HINT_CLS}>{f.help}</span>
                </label>
              )
            )}
            <div className="flex flex-wrap gap-2 items-center">
              <button type="submit" className={BTN_PRIMARY} disabled={saving}>
                {saving ? "Saving…" : `Save ${spec.display_name}`}
              </button>
            </div>
          </form>
          {app.has_saved_secret && (
            <div className="inline-flex mt-2">
              <button type="button" className={BTN_TEXT} disabled={saving} onClick={handleRemove}>
                Remove these app details
              </button>
            </div>
          )}
        </section>
      </div>
    </article>
  );
}

export default function IntegrationsPage() {
  useDocumentTitle("Platform setup");
  const { company } = useAuth();
  const { hash } = useLocation();
  const [apps, setApps] = useState([]);
  const [loading, setLoading] = useState(true);
  const [banner, setBanner] = useState(null);

  const loadIntegrations = useCallback(async () => {
    try {
      const { resp, data, ok } = await apiGet("/api/integrations", { cache: "no-store" });
      if (!ok) {
        setBanner({ message: apiError(resp, data, "Could not load integrations."), kind: "error" });
      } else {
        setApps(data.apps || []);
        if (data.flash && data.flash.message) {
          setBanner(data.flash);
        }
      }
    } catch {
      setBanner({ message: "Can't reach the server. Refresh to try again.", kind: "error" });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadIntegrations();
  }, [loadIntegrations]);

  useEffect(() => {
    if (!loading && hash) {
      const el = document.getElementById(hash.slice(1));
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, [loading, hash]);

  return (
    <>
      <div className={PAGE_HEAD_CLS}>
        <p className="col-start-1 relative m-0 mb-1 text-accent-on-dark text-[0.8125rem] font-semibold tracking-[0.02em]">
          Admin · {company?.company_name}
        </p>
        <h1 className="col-start-1 relative mb-1 text-white">Platform setup</h1>
        <p className={`${LEDE_CLS} col-start-1 relative text-side-ink opacity-100`}>
          Register one developer app per platform, once. After that, every client company connects
          its own accounts from Social Accounts with a single Connect button. Client companies never
          see these details.
        </p>
        <div className="col-start-2 row-start-1 row-span-3 self-center flex gap-2 relative max-[720px]:col-start-1 max-[720px]:row-auto">
          <Link className={PAGE_HEAD_GHOST} to="/accounts">
            Back to Social Accounts
          </Link>
        </div>
      </div>

      <FlashBanner flash={banner} />

      {loading ? (
        <p className={HINT_CLS}>Loading platform setup…</p>
      ) : (
        <div className="grid gap-4">
          {apps.map((a) => (
            <IntegrationAppCard
              key={a.key}
              app={a}
              onSaved={(msg) => {
                setBanner({ message: msg, kind: "ok" });
                loadIntegrations();
              }}
              onRemoved={(msg) => {
                setBanner({ message: msg, kind: "ok" });
                loadIntegrations();
              }}
              onError={(msg) => setBanner({ message: msg, kind: "error" })}
            />
          ))}
        </div>
      )}
    </>
  );
}
