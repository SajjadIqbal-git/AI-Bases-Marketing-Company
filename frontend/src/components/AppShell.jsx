import React, { useEffect, useState } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { AUTH_CARD_CLS, AUTH_LAYOUT_CLS, AUTH_MAIN_CLS, SPINNER_CLS } from "../ui/classes";
import Sidebar from "./Sidebar";

function AdminDeniedRedirect() {
  const { showFlash } = useAuth();
  useEffect(() => {
    showFlash("Only your workspace admin can open Platform setup.", "error");
  }, [showFlash]);
  return <Navigate to="/accounts" replace />;
}

export function ProtectedRoute({ children, requireAdmin = false }) {
  const { loading, authenticated, isAdmin } = useAuth();
  const location = useLocation();
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return window.localStorage.getItem("postroom_sidebar_collapsed") === "1";
    } catch {
      return false;
    }
  });

  function toggleSidebar() {
    setCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("postroom_sidebar_collapsed", next ? "1" : "0");
      } catch {
        // ignore storage restrictions
      }
      return next;
    });
  }

  if (loading) {
    return (
      <main className="mx-auto max-w-[1200px] pt-8 pb-16 px-[clamp(1rem,3.2vw,2.5rem)]">
        <div className="flex items-center gap-2.5 py-6 text-sm text-muted">
          <span className={SPINNER_CLS} aria-hidden="true" />
          <span>Loading workspace…</span>
        </div>
      </main>
    );
  }

  if (!authenticated) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  if (requireAdmin && !isAdmin) {
    return <AdminDeniedRedirect />;
  }

  return (
    <div
      className={`min-h-screen transition-[padding] duration-200 max-[900px]:pl-0 max-[900px]:bg-none ${
        collapsed
          ? "pl-[64px] bg-[linear-gradient(90deg,var(--brand-deep-3)_64px,var(--canvas)_0)]"
          : "pl-[216px] bg-[linear-gradient(90deg,var(--brand-deep-3)_216px,var(--canvas)_0)]"
      }`}
    >
      <Sidebar collapsed={collapsed} onToggleCollapse={toggleSidebar} />
      <main className="mx-auto max-w-[1200px] pt-4 pb-10 px-[clamp(1rem,3.2vw,2.5rem)] max-[720px]:pt-3 animate-fade-up">
        {children}
      </main>
    </div>
  );
}

export function PublicOnlyRoute({ children }) {
  const { loading, authenticated } = useAuth();

  if (loading) {
    return (
      <main className={AUTH_LAYOUT_CLS}>
        <section className={AUTH_MAIN_CLS}>
          <div className={AUTH_CARD_CLS}>
            <div className="flex items-center gap-2.5 text-sm text-muted">
              <span className={SPINNER_CLS} aria-hidden="true" />
              <span>Loading…</span>
            </div>
          </div>
        </section>
      </main>
    );
  }

  if (authenticated) {
    return <Navigate to="/dashboard" replace />;
  }

  return children;
}
