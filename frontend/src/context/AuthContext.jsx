import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiGet, apiPost } from "../api/client";

const AuthContext = createContext(null);

function applyThemeToHead(themeCss, themeColor) {
  let styleEl = document.getElementById("brandTheme");
  if (themeCss) {
    if (!styleEl) {
      styleEl = document.createElement("style");
      styleEl.id = "brandTheme";
      document.head.appendChild(styleEl);
    }
    styleEl.textContent = themeCss;
  } else if (styleEl) {
    styleEl.textContent = "";
  }
  if (themeColor) {
    let meta = document.querySelector('meta[name="theme-color"]');
    if (!meta) {
      meta = document.createElement("meta");
      meta.name = "theme-color";
      document.head.appendChild(meta);
    }
    meta.setAttribute("content", themeColor);
  }
}

export function AuthProvider({ children }) {
  const [state, setState] = useState({
    loading: true,
    authenticated: false,
    company: null,
    isAdmin: false,
  });
  const [flash, setFlash] = useState(null);

  const applyServerPayload = useCallback((data) => {
    if (!data) return;
    if ("theme_css" in data || "theme_color" in data) {
      applyThemeToHead(data.theme_css || "", data.theme_color || "#16325C");
    }
    if ("authenticated" in data) {
      setState({
        loading: false,
        authenticated: Boolean(data.authenticated),
        company: data.company || null,
        isAdmin: Boolean(data.is_admin ?? data.company?.is_admin),
      });
    } else if (data.company) {
      setState((prev) => ({
        ...prev,
        loading: false,
        authenticated: true,
        company: data.company,
        isAdmin: Boolean(data.is_admin ?? data.company?.is_admin),
      }));
    }
    if (data.flash && data.flash.message) {
      setFlash(data.flash);
    }
  }, []);

  const refreshMe = useCallback(async () => {
    try {
      const { resp, data } = await apiGet("/api/me", { cache: "no-store" });
      if (resp.ok && data) {
        applyServerPayload(data);
        return data;
      }
    } catch {
      // keep unauthenticated fallback
    }
    setState({ loading: false, authenticated: false, company: null, isAdmin: false });
    return null;
  }, [applyServerPayload]);

  useEffect(() => {
    refreshMe();
  }, [refreshMe]);

  const logout = useCallback(async () => {
    try {
      await apiPost("/api/auth/logout");
    } catch {
      // clear local state even if network failed
    }
    applyThemeToHead("", "#16325C");
    setState({ loading: false, authenticated: false, company: null, isAdmin: false });
    setFlash({ message: "Logged out.", kind: "ok" });
  }, []);

  const clearFlash = useCallback(() => setFlash(null), []);
  const showFlash = useCallback((message, kind = "error") => {
    setFlash(message ? { message, kind } : null);
  }, []);

  return (
    <AuthContext.Provider
      value={{
        ...state,
        flash,
        showFlash,
        clearFlash,
        refreshMe,
        applyServerPayload,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
