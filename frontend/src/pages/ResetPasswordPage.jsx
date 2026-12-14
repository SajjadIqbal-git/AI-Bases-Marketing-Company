import React, { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { apiError, apiGet, apiPost } from "../api/client";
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

export default function ResetPasswordPage() {
  useDocumentTitle("Reset password");
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const token = (searchParams.get("token") || "").trim();
  const { showFlash } = useAuth();

  const [checking, setChecking] = useState(true);
  const [tokenValid, setTokenValid] = useState(false);
  const [localFlash, setLocalFlash] = useState(null);
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    async function validate() {
      if (!token) {
        if (active) {
          setTokenValid(false);
          setChecking(false);
        }
        return;
      }
      try {
        const { resp, data } = await apiGet(
          `/api/auth/reset-password/validate?token=${encodeURIComponent(token)}`
        );
        if (!active) return;
        const valid = Boolean(resp.ok && data?.valid);
        setTokenValid(valid);
        if (!valid) {
          setLocalFlash({
            message: data?.message || "This reset link is invalid or has expired.",
            kind: "error",
          });
        }
      } catch {
        if (active) {
          setTokenValid(false);
          setLocalFlash({ message: "Could not verify the reset link.", kind: "error" });
        }
      } finally {
        if (active) setChecking(false);
      }
    }
    validate();
    return () => {
      active = false;
    };
  }, [token]);

  async function handleSubmit(e) {
    e.preventDefault();
    if (submitting) return;
    setLocalFlash(null);
    setSubmitting(true);
    try {
      const { resp, data, ok } = await apiPost("/api/auth/reset-password", {
        token,
        password,
        confirm_password: confirmPassword,
      });
      if (!ok) {
        setLocalFlash({ message: apiError(resp, data, "Could not update password."), kind: "error" });
        return;
      }
      showFlash(data.message || "Password updated. You can now log in.", "ok");
      navigate("/login", { replace: true });
    } catch {
      setLocalFlash({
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
        title="Choose a new password."
        description="Pick a strong password of at least 8 characters for your company workspace."
        foot="Built for marketing teams and agencies across the GCC."
      >
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Encrypted with bcrypt before saving
        </AuthPoint>
        <AuthPoint badge={<UiIcon name="check" size={12} />}>
          Reset link is invalidated immediately after use
        </AuthPoint>
      </AuthBrand>

      <section className={AUTH_MAIN_CLS}>
        <div className={AUTH_CARD_CLS}>
          <h2 className="text-[1.875rem] font-semibold tracking-tight mb-1 text-brand-text">
            Reset password
          </h2>
          <p className={`${HINT_CLS} mb-6 text-[0.9375rem]`}>
            Enter and confirm your new password below.
          </p>
          <FlashBanner flash={localFlash} />
          {checking ? (
            <p className={HINT_CLS}>Verifying reset link…</p>
          ) : tokenValid ? (
            <form onSubmit={handleSubmit} className="gap-4">
              <label>
                New password
                <input
                  type="password"
                  name="password"
                  minLength={8}
                  autoComplete="new-password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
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
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                />
              </label>
              <button
                type="submit"
                className={`${BTN_PRIMARY} w-full min-h-[2.875rem] mt-1`}
                disabled={submitting}
              >
                {submitting ? "Updating…" : "Update password"}
              </button>
            </form>
          ) : (
            <p className={HINT_CLS}>
              <Link to="/forgot-password">Request a new reset link</Link>
            </p>
          )}
          <p className="text-muted leading-normal mt-5 mb-0 text-[0.9375rem]">
            <Link to="/login">Back to log in</Link>
          </p>
        </div>
      </section>
    </main>
  );
}
