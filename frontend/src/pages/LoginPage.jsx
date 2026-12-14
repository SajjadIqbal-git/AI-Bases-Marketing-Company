import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { apiError, apiPost } from "../api/client";
import AuthBrand, { AuthPoint } from "../components/AuthBrand";
import FlashBanner from "../components/FlashBanner";
import { UiIcon } from "../components/Icons";
import { useAuth } from "../context/AuthContext";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import {
  AUTH_CARD_CLS,
  AUTH_LAYOUT_CLS,
  AUTH_MAIN_CLS,
  BTN_PRIMARY,
  HINT_CLS,
} from "../ui/classes";

export default function LoginPage() {
  useDocumentTitle("Log in");
  const navigate = useNavigate();
  const { flash, showFlash, clearFlash, applyServerPayload } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    if (submitting) return;
    clearFlash();
    setSubmitting(true);
    try {
      const { resp, data, ok } = await apiPost("/api/auth/login", { email, password });
      if (!ok) {
        showFlash(apiError(resp, data, "That email and password do not match."), "error");
        return;
      }
      applyServerPayload(data);
      const target = data.redirect_to || "/dashboard";
      if (target.startsWith("/auth/")) {
        window.location.assign(target);
      } else {
        navigate(target, { replace: true });
      }
    } catch {
      showFlash("Can't reach the server. Check your connection and try again.", "error");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className={AUTH_LAYOUT_CLS}>
      <AuthBrand
        label="About Postroom"
        title="On-brand posts and videos, ready when your team is."
        description="Postroom writes the caption, designs the image or produces the video in your company's voice and colours, then publishes once you approve it."
        foot="Built for marketing teams and agencies across the GCC."
      >
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Image posts and short videos for LinkedIn, Instagram, TikTok, Facebook and X
        </AuthPoint>
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Captions, voiceover and subtitles in English and Arabic
        </AuthPoint>
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Nothing is published or charged until you approve it
        </AuthPoint>
      </AuthBrand>

      <section className={AUTH_MAIN_CLS}>
        <div className={AUTH_CARD_CLS}>
          <h2 className="text-[1.875rem] font-semibold tracking-tight mb-1 text-brand-text">
            Log in
          </h2>
          <p className={`${HINT_CLS} mb-6 text-[0.9375rem]`}>Sign in to your company workspace.</p>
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
            <label>
              Password
              <input
                type="password"
                name="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </label>
            <p className={`${HINT_CLS} text-right -mt-1.5 mb-3`}>
              <Link to="/forgot-password">Forgot password?</Link>
            </p>
            <button
              type="submit"
              className={`${BTN_PRIMARY} w-full min-h-[2.875rem] mt-1`}
              disabled={submitting}
            >
              {submitting ? "Logging in…" : "Log in"}
            </button>
          </form>
          <p className="text-muted leading-normal mt-5 mb-0 text-[0.9375rem]">
            New to Postroom? <Link to="/register">Register your company</Link>
          </p>
        </div>
      </section>
    </main>
  );
}
