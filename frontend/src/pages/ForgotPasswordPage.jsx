import React, { useState } from "react";
import { Link } from "react-router-dom";
import { apiError, apiPost } from "../api/client";
import AuthBrand, { AuthPoint } from "../components/AuthBrand";
import FlashBanner from "../components/FlashBanner";
import { UiIcon } from "../components/Icons";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  AUTH_CARD_CLS,
  AUTH_LAYOUT_CLS,
  AUTH_MAIN_CLS,
  BTN_PRIMARY,
  HINT_CLS,
} from "../ui/classes";

export default function ForgotPasswordPage() {
  useDocumentTitle("Forgot password");
  const [email, setEmail] = useState("");
  const [flash, setFlash] = useState(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    if (submitting) return;
    setFlash(null);
    setSubmitting(true);
    try {
      const { resp, data, ok } = await apiPost("/api/auth/forgot-password", { email });
      if (!ok) {
        setFlash({ message: apiError(resp, data, "Could not request reset link."), kind: "error" });
        return;
      }
      setFlash({ message: data.message, kind: "ok" });
    } catch {
      setFlash({
        message: "Can't reach the server. Check your connection and try again.",
        kind: "error",
      });
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className={AUTH_LAYOUT_CLS}>
      <AuthBrand
        label="About Postroom"
        title="Get back into your workspace."
        description="Enter your work email to request a password reset link. Links expire after 30 minutes and can only be used once."
        foot="Built for marketing teams and agencies across the GCC."
      >
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Signed, single-use reset tokens stored securely
        </AuthPoint>
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Automatic 30-minute expiration
        </AuthPoint>
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Logged-in users can also change password in Settings
        </AuthPoint>
      </AuthBrand>

      <section className={AUTH_MAIN_CLS}>
        <div className={AUTH_CARD_CLS}>
          <h2 className="text-[1.875rem] font-semibold tracking-tight mb-1 text-brand-text">
            Forgot password
          </h2>
          <p className={`${HINT_CLS} mb-6 text-[0.9375rem]`}>
            We'll create a reset link for your registered work email.
          </p>
          <FlashBanner flash={flash} />
          <form onSubmit={handleSubmit} className="gap-4">
            <label>
              Work email
              <input
                type="email"
                name="email"
                autoComplete="username"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </label>
            <button
              type="submit"
              className={`${BTN_PRIMARY} w-full min-h-[2.875rem] mt-1`}
              disabled={submitting}
            >
              {submitting ? "Sending…" : "Send reset link"}
            </button>
          </form>
          <p className="text-muted leading-normal mt-5 mb-0 text-[0.9375rem]">
            <Link to="/login">Back to log in</Link>
          </p>
        </div>
      </section>
    </main>
  );
}
