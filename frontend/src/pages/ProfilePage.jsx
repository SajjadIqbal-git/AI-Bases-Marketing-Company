import React, { useEffect, useState } from "react";
import { apiError, apiGet, apiPost } from "../api/client";
import FlashBanner from "../components/FlashBanner";
import { BrandSwatches } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import { BTN_PRIMARY, HINT_CLS, PAGE_HEAD_CLS, PANEL_CLS } from "../ui/classes";

const SECTION_CLS =
  "grid grid-cols-[minmax(0,260px)_minmax(0,1fr)] max-[900px]:grid-cols-1 gap-x-10 gap-y-4 py-7 border-t border-line first-of-type:border-t-0 first-of-type:pt-1";
const INTRO_CLS = "pl-3.5 border-l-[3px] border-l-accent";
const FOOTER_CLS =
  "sticky bottom-0 z-[5] flex flex-wrap items-center justify-between gap-3 mt-2 py-4 border-t border-brand-line bg-canvas";

export default function ProfilePage() {
  useDocumentTitle("Profile");
  const { company, applyServerPayload, flash: globalFlash, clearFlash } = useAuth();
  const [banner, setBanner] = useState(null);
  const [loading, setLoading] = useState(true);

  const [form, setForm] = useState({
    company_name: company?.company_name || "",
    what_they_do: company?.what_they_do || "",
    website: company?.website || "",
    audience: company?.audience || "",
    offer: company?.offer || "",
    proof: company?.proof || "",
    voice: company?.voice || "",
    brand_colors: company?.brand_colors || "",
  });
  const [savingProfile, setSavingProfile] = useState(false);

  const [pwForm, setPwForm] = useState({
    current_password: "",
    new_password: "",
    confirm_password: "",
  });
  const [savingPw, setSavingPw] = useState(false);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const { resp, data, ok } = await apiGet("/api/profile", { cache: "no-store" });
        if (!active) return;
        if (ok && data.company) {
          applyServerPayload(data);
          setForm({
            company_name: data.company.company_name || "",
            what_they_do: data.company.what_they_do || "",
            website: data.company.website || "",
            audience: data.company.audience || "",
            offer: data.company.offer || "",
            proof: data.company.proof || "",
            voice: data.company.voice || "",
            brand_colors: data.company.brand_colors || "",
          });
        } else if (!ok) {
          setBanner({ message: apiError(resp, data, "Could not load profile."), kind: "error" });
        }
      } catch {
        if (active) {
          setBanner({ message: "Can't reach the server. Refresh to try again.", kind: "error" });
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [applyServerPayload]);

  function updateField(name) {
    return (e) => setForm((prev) => ({ ...prev, [name]: e.target.value }));
  }

  async function handleSaveProfile(e) {
    e.preventDefault();
    if (savingProfile) return;
    clearFlash();
    setBanner(null);
    setSavingProfile(true);
    try {
      const { resp, data, ok } = await apiPost("/api/profile", form);
      if (!ok) {
        setBanner({ message: apiError(resp, data, "Could not save profile."), kind: "error" });
        return;
      }
      applyServerPayload(data);
      setBanner({ message: data.message || "Profile saved.", kind: "ok" });
    } catch {
      setBanner({
        message: "Can't reach the server. Check your connection and try again.",
        kind: "error",
      });
    } finally {
      setSavingProfile(false);
    }
  }

  async function handleChangePassword(e) {
    e.preventDefault();
    if (savingPw) return;
    clearFlash();
    setBanner(null);
    setSavingPw(true);
    try {
      const { resp, data, ok } = await apiPost("/api/profile/password", pwForm);
      if (!ok) {
        setBanner({ message: apiError(resp, data, "Could not change password."), kind: "error" });
        return;
      }
      setPwForm({ current_password: "", new_password: "", confirm_password: "" });
      setBanner({ message: data.message || "Password changed successfully.", kind: "ok" });
    } catch {
      setBanner({
        message: "Can't reach the server. Check your connection and try again.",
        kind: "error",
      });
    } finally {
      setSavingPw(false);
    }
  }

  const activeFlash = banner || globalFlash;

  return (
    <>
      <header className={PAGE_HEAD_CLS}>
        <div className="col-start-1 relative">
          <h1 className="mb-0 text-white">Brand settings</h1>
        </div>
      </header>

      <FlashBanner flash={activeFlash} />

      {loading && !company ? (
        <p className={HINT_CLS}>Loading brand settings…</p>
      ) : (
        <>
          <form onSubmit={handleSaveProfile} className="gap-0 max-w-[960px]">
            <section className={SECTION_CLS} aria-labelledby="setCompany">
              <div className={INTRO_CLS}>
                <h2 id="setCompany" className="text-[1.0625rem] mb-1 text-brand-text">
                  Company
                </h2>
                <p className="text-muted text-[0.8125rem] m-0">
                  How Postroom names and describes your business.
                </p>
              </div>
              <div className={`${PANEL_CLS} grid gap-4`}>
                <label>
                  Company name
                  <input
                    type="text"
                    name="company_name"
                    autoComplete="organization"
                    required
                    value={form.company_name}
                    onChange={updateField("company_name")}
                  />
                </label>
                <label>
                  What you do
                  <textarea
                    name="what_they_do"
                    rows={3}
                    required
                    value={form.what_they_do}
                    onChange={updateField("what_they_do")}
                  />
                </label>
                <label>
                  Website <span>Optional</span>
                  <input
                    type="url"
                    name="website"
                    placeholder="https://"
                    value={form.website}
                    onChange={updateField("website")}
                  />
                </label>
              </div>
            </section>

            <section className={SECTION_CLS} aria-labelledby="setAudience">
              <div className={INTRO_CLS}>
                <h2 id="setAudience" className="text-[1.0625rem] mb-1 text-brand-text">
                  Audience and offer
                </h2>
                <p className="text-muted text-[0.8125rem] m-0">
                  Who the content is written for, and what it should lead them to.
                </p>
              </div>
              <div className={`${PANEL_CLS} grid gap-4`}>
                <label>
                  Who you serve
                  <textarea
                    name="audience"
                    rows={2}
                    required
                    value={form.audience}
                    onChange={updateField("audience")}
                  />
                </label>
                <label>
                  What you offer
                  <textarea
                    name="offer"
                    rows={2}
                    required
                    value={form.offer}
                    onChange={updateField("offer")}
                  />
                </label>
                <label>
                  A proof point <span>A result, a number, or a customer moment</span>
                  <textarea
                    name="proof"
                    rows={2}
                    required
                    value={form.proof}
                    onChange={updateField("proof")}
                  />
                </label>
              </div>
            </section>

            <section className={SECTION_CLS} aria-labelledby="setVoice">
              <div className={INTRO_CLS}>
                <h2 id="setVoice" className="text-[1.0625rem] mb-1 text-brand-text">
                  Voice and look
                </h2>
                <p className="text-muted text-[0.8125rem] m-0">
                  The tone of every caption and the colours used in images and video graphics.
                </p>
              </div>
              <div className={`${PANEL_CLS} grid gap-4`}>
                <label>
                  Voice
                  <input
                    type="text"
                    name="voice"
                    required
                    value={form.voice}
                    onChange={updateField("voice")}
                  />
                </label>
                <label>
                  Brand colours <span>Names or hex codes, separated by commas</span>
                  <input
                    type="text"
                    name="brand_colors"
                    required
                    value={form.brand_colors}
                    onChange={updateField("brand_colors")}
                  />
                </label>
                <div className={HINT_CLS}>
                  Current colours: <BrandSwatches text={form.brand_colors} inline />
                </div>
              </div>
            </section>

            <div className={FOOTER_CLS}>
              <p className={`${HINT_CLS} m-0`}>Signed in as {company?.email}.</p>
              <button type="submit" className={BTN_PRIMARY} disabled={savingProfile}>
                {savingProfile ? "Saving…" : "Save profile"}
              </button>
            </div>
          </form>

          <form onSubmit={handleChangePassword} className="gap-0 max-w-[960px] mt-8">
            <section className={SECTION_CLS} aria-labelledby="setSecurity">
              <div className={INTRO_CLS}>
                <h2 id="setSecurity" className="text-[1.0625rem] mb-1 text-brand-text">
                  Password &amp; security
                </h2>
                <p className="text-muted text-[0.8125rem] m-0">
                  Change the password for {company?.email}.
                </p>
              </div>
              <div className={`${PANEL_CLS} grid gap-4`}>
                <label>
                  Current password
                  <input
                    type="password"
                    name="current_password"
                    autoComplete="current-password"
                    required
                    value={pwForm.current_password}
                    onChange={(e) =>
                      setPwForm((prev) => ({ ...prev, current_password: e.target.value }))
                    }
                  />
                </label>
                <label>
                  New password <span>At least 8 characters</span>
                  <input
                    type="password"
                    name="new_password"
                    minLength={8}
                    autoComplete="new-password"
                    required
                    value={pwForm.new_password}
                    onChange={(e) =>
                      setPwForm((prev) => ({ ...prev, new_password: e.target.value }))
                    }
                  />
                </label>
                <label>
                  Confirm new password
                  <input
                    type="password"
                    name="confirm_password"
                    minLength={8}
                    autoComplete="new-password"
                    required
                    value={pwForm.confirm_password}
                    onChange={(e) =>
                      setPwForm((prev) => ({ ...prev, confirm_password: e.target.value }))
                    }
                  />
                </label>
              </div>
            </section>
            <div className={FOOTER_CLS}>
              <p className={`${HINT_CLS} m-0`}>Takes effect immediately.</p>
              <button type="submit" className={BTN_PRIMARY} disabled={savingPw}>
                {savingPw ? "Changing…" : "Change password"}
              </button>
            </div>
          </form>
        </>
      )}
    </>
  );
}
