import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { apiError, apiPost } from "../api/client";
import AuthBrand, { AuthPoint } from "../components/AuthBrand";
import FlashBanner from "../components/FlashBanner";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  AUTH_CARD_CLS,
  AUTH_LAYOUT_CLS,
  AUTH_MAIN_CLS,
  BTN_PRIMARY,
  HINT_CLS,
} from "../ui/classes";

export default function RegisterPage() {
  useDocumentTitle("Register");
  const navigate = useNavigate();
  const { flash, showFlash, clearFlash, applyServerPayload } = useAuth();
  const [form, setForm] = useState({
    email: "",
    password: "",
    company_name: "",
    website: "",
    what_they_do: "",
    audience: "",
    offer: "",
    proof: "",
    voice: "",
    brand_colors: "",
  });
  const [submitting, setSubmitting] = useState(false);

  function updateField(name) {
    return (e) => setForm((prev) => ({ ...prev, [name]: e.target.value }));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (submitting) return;
    clearFlash();
    setSubmitting(true);
    try {
      const { resp, data, ok } = await apiPost("/api/auth/register", form);
      if (!ok) {
        showFlash(apiError(resp, data, "Could not register company."), "error");
        return;
      }
      applyServerPayload(data);
      navigate("/dashboard", { replace: true });
    } catch {
      showFlash("Can't reach the server. Check your connection and try again.", "error");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className={AUTH_LAYOUT_CLS}>
      <AuthBrand
        ordered
        label="How Postroom works"
        title="Brief Postroom once. Every post starts from it."
        description="Your company details become the brief behind every caption, image and video. You can still add a specific idea each time you create."
        foot="You can change any of these details later in Settings."
      >
        <AuthPoint badge="1">Register your company and brand details</AuthPoint>
        <AuthPoint badge="2">
          Pick a channel and describe the idea, or leave it to Postroom
        </AuthPoint>
        <AuthPoint badge="3">Review the result, approve it, then publish or download</AuthPoint>
      </AuthBrand>

      <section className={AUTH_MAIN_CLS}>
        <div className={`${AUTH_CARD_CLS} max-w-[640px]`}>
          <h2 className="text-[1.875rem] font-semibold tracking-tight mb-1 text-brand-text">
            Register your company
          </h2>
          <p className={`${HINT_CLS} mb-6 text-[0.9375rem]`}>
            Takes about two minutes. Specific answers give better posts.
          </p>
          <FlashBanner flash={flash} />
          <form onSubmit={handleSubmit} className="grid gap-4">
            <fieldset className="border-0 p-0 m-0 grid gap-4">
              <legend className="p-0 mb-1 font-display text-[1.0625rem] font-semibold text-brand-text">
                Your account
              </legend>
              <div className="grid grid-cols-2 gap-4 max-[720px]:grid-cols-1">
                <label>
                  Work email
                  <input
                    type="email"
                    name="email"
                    autoComplete="username"
                    required
                    value={form.email}
                    onChange={updateField("email")}
                  />
                </label>
                <label>
                  Password <span>At least 8 characters</span>
                  <input
                    type="password"
                    name="password"
                    autoComplete="new-password"
                    minLength={8}
                    required
                    value={form.password}
                    onChange={updateField("password")}
                  />
                </label>
              </div>
            </fieldset>

            <fieldset className="border-0 p-0 m-0 mt-2 grid gap-4">
              <legend className="p-0 mb-1 font-display text-[1.0625rem] font-semibold text-brand-text">
                Your brand
              </legend>
              <div className="grid grid-cols-2 gap-4 max-[720px]:grid-cols-1">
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
              <label>
                What you do
                <textarea
                  name="what_they_do"
                  rows={3}
                  required
                  placeholder="e.g. Audit, tax and ZATCA e-invoicing advisory for Saudi companies"
                  value={form.what_they_do}
                  onChange={updateField("what_they_do")}
                />
              </label>
              <div className="grid grid-cols-2 gap-4 max-[720px]:grid-cols-1">
                <label>
                  Who you serve
                  <textarea
                    name="audience"
                    rows={2}
                    required
                    placeholder="e.g. CFOs at mid-size companies in Riyadh"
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
                    placeholder="e.g. Fixed-fee readiness reviews"
                    value={form.offer}
                    onChange={updateField("offer")}
                  />
                </label>
              </div>
              <label>
                A proof point
                <textarea
                  name="proof"
                  rows={2}
                  required
                  placeholder="A result, a number, or a customer moment."
                  value={form.proof}
                  onChange={updateField("proof")}
                />
              </label>
              <div className="grid grid-cols-2 gap-4 max-[720px]:grid-cols-1">
                <label>
                  Voice
                  <input
                    type="text"
                    name="voice"
                    required
                    placeholder="Plain, specific, a little dry."
                    value={form.voice}
                    onChange={updateField("voice")}
                  />
                </label>
                <label>
                  Brand colours <span>Names or hex codes</span>
                  <input
                    type="text"
                    name="brand_colors"
                    required
                    placeholder="#0F4C81, #D4AF37"
                    value={form.brand_colors}
                    onChange={updateField("brand_colors")}
                  />
                </label>
              </div>
            </fieldset>

            <button
              type="submit"
              className={`${BTN_PRIMARY} w-full min-h-[2.875rem] mt-1`}
              disabled={submitting}
            >
              {submitting ? "Creating account…" : "Create account"}
            </button>
          </form>
          <p className="text-muted leading-normal mt-5 mb-0 text-[0.9375rem]">
            Already registered? <Link to="/login">Log in</Link>
          </p>
        </div>
      </section>
    </main>
  );
}
