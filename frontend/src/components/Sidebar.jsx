import React, { useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { BrandLogo, PlatformIcon, UiIcon } from "./Icons";

const CREATE_CHANNELS = [
  { key: "linkedin", label: "LinkedIn" },
  { key: "facebook_page", label: "Facebook" },
  { key: "instagram_reels", label: "Instagram" },
  { key: "tiktok", label: "TikTok" },
  { key: "twitter_x", label: "X (Twitter)" },
];

const NAV_LINKS_BEFORE = [{ to: "/dashboard", icon: "dashboard", label: "Dashboard" }];
const NAV_LINKS_AFTER = [
  { to: "/history", icon: "history", label: "Content History" },
  { to: "/accounts", icon: "accounts", label: "Social Accounts" },
  { to: "/profile", icon: "settings", label: "Settings" },
];

export default function Sidebar({ collapsed = false, onToggleCollapse }) {
  const { pathname } = useLocation();
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const { company, logout } = useAuth();

  const onCreatePage = pathname === "/create";
  const activePlatform = onCreatePage ? searchParams.get("platform") || "linkedin" : "";
  // Stays closed until the user explicitly clicks "Create Content"
  const [createOpen, setCreateOpen] = useState(false);

  async function handleLogout(e) {
    e.preventDefault();
    await logout();
    navigate("/login", { replace: true });
  }

  function handleCreateClick() {
    if (collapsed && onToggleCollapse) {
      onToggleCollapse();
      setCreateOpen(true);
      return;
    }
    setCreateOpen((prev) => !prev);
  }

  const navLinkClass = (active) =>
    `relative flex items-center rounded-[7px] no-underline text-[0.8125rem] transition-all duration-200 max-[900px]:shrink-0 max-[900px]:py-1 max-[900px]:px-2.5 max-[900px]:text-[0.75rem] max-[900px]:whitespace-nowrap max-[900px]:gap-1.5 ${
      collapsed ? "justify-center py-2 px-0" : "gap-2.5 py-1.5 px-2.5"
    } ${
      active
        ? "text-white font-semibold border border-[#49a5e8]/30 bg-[linear-gradient(90deg,rgba(21,194,196,0.28),rgba(73,165,232,0.22))] shadow-[0_6px_16px_-10px_rgba(21,194,196,0.65)] max-[900px]:shadow-[inset_0_-2px_0_var(--accent-on-dark)]"
        : `text-side-ink font-medium hover:bg-brand-deep-2 hover:text-white ${
            collapsed ? "" : "hover:translate-x-[3px]"
          }`
    }`;

  return (
    <div
      className={`fixed inset-y-0 left-0 z-30 transition-[width] duration-200 max-[900px]:static max-[900px]:inset-auto max-[900px]:w-auto ${
        collapsed ? "w-[64px]" : "w-[216px]"
      }`}
    >
      {onToggleCollapse && (
        <button
          type="button"
          onClick={onToggleCollapse}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!collapsed}
          className="absolute -right-2.5 top-5 z-40 w-5 h-5 rounded-full bg-white border-[1.5px] border-ink ring-1 ring-white text-muted grid place-items-center shadow-[0_2px_6px_rgba(23,32,51,0.16)] hover:text-ink hover:scale-105 transition-all max-[900px]:hidden"
        >
          <svg
            width="10"
            height="10"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
            className={`transition-transform duration-200 ${collapsed ? "rotate-180" : ""}`}
          >
            <path d="m15 18-6-6 6-6" />
          </svg>
        </button>
      )}

      <aside
        className={`h-full w-full flex flex-col gap-4 pt-4 pb-3.5 text-side-ink overflow-y-auto transition-[padding] duration-200 bg-[linear-gradient(170deg,#0b1e3d_0%,var(--brand-deep)_52%,#0e4a6f_100%)] shadow-[4px_0_24px_-12px_rgba(11,30,61,0.45)] [&_:focus-visible]:outline-[var(--accent-on-dark)] max-[900px]:h-auto max-[900px]:flex-row max-[900px]:flex-wrap max-[900px]:items-center max-[900px]:justify-between max-[900px]:gap-x-4 max-[900px]:gap-y-2 max-[900px]:pt-2.5 max-[900px]:px-4 max-[900px]:pb-0 max-[900px]:overflow-visible max-[900px]:border-b-[3px] max-[900px]:border-b-accent ${
          collapsed ? "px-2" : "px-3"
        }`}
      >
        <div className={`flex items-center ${collapsed ? "justify-center" : "justify-start"}`}>
          <Link
            className="inline-flex items-center no-underline"
            to="/dashboard"
            title="Blue Ledger Advisory & CPAs"
          >
            <BrandLogo compact={collapsed} className="h-6 w-auto" />
          </Link>
        </div>

      <nav
        className="grid gap-0.5 max-[900px]:order-3 max-[900px]:w-[calc(100%+2rem)] max-[900px]:-mx-4 max-[900px]:flex max-[900px]:flex-wrap max-[900px]:gap-1 max-[900px]:px-4 max-[900px]:pb-2.5"
        aria-label="Main"
      >
        {NAV_LINKS_BEFORE.map((item) => {
          const active = pathname === item.to;
          return (
            <Link
              key={item.to}
              to={item.to}
              title={collapsed ? item.label : undefined}
              onClick={() => setCreateOpen(false)}
              aria-current={active ? "page" : undefined}
              className={navLinkClass(active)}
            >
              <UiIcon
                name={item.icon}
                size={15}
                className={`shrink-0 transition-colors duration-150 max-[900px]:w-3.5 max-[900px]:h-3.5 ${
                  active ? "text-accent-on-dark" : "text-side-muted"
                }`}
              />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </Link>
          );
        })}

        <div className="grid gap-0.5 max-[900px]:relative">
          <button
            type="button"
            title={collapsed ? "Create Content" : undefined}
            aria-expanded={!collapsed && createOpen}
            aria-controls="sidebarCreateDropdown"
            onClick={handleCreateClick}
            className={`${navLinkClass(onCreatePage)} w-full ${
              collapsed ? "justify-center" : "justify-between text-left"
            }`}
          >
            <span className="inline-flex items-center gap-2.5 max-[900px]:gap-1.5">
              <UiIcon
                name="create"
                size={15}
                className={`shrink-0 transition-colors duration-150 max-[900px]:w-3.5 max-[900px]:h-3.5 ${
                  onCreatePage ? "text-accent-on-dark" : "text-side-muted"
                }`}
              />
              {!collapsed && <span className="truncate">Create Content</span>}
            </span>
            {!collapsed && (
              <svg
                width="12"
                height="12"
                viewBox="0 0 12 12"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
                className={`shrink-0 text-side-muted transition-transform duration-150 ${
                  createOpen ? "rotate-180" : ""
                }`}
              >
                <path d="M2.5 4.5 6 8l3.5-3.5" />
              </svg>
            )}
          </button>

          {!collapsed && createOpen && (
            <div
              id="sidebarCreateDropdown"
              className="grid gap-0.5 pl-2 ml-2.5 border-l border-side-line/70 py-0.5 max-[900px]:absolute max-[900px]:left-0 max-[900px]:top-full max-[900px]:mt-1 max-[900px]:z-40 max-[900px]:w-48 max-[900px]:rounded-[10px] max-[900px]:bg-brand-deep-3 max-[900px]:p-1.5 max-[900px]:ml-0 max-[900px]:border max-[900px]:border-side-line max-[900px]:shadow-pop"
            >
              {CREATE_CHANNELS.map((ch) => {
                const isSelected = onCreatePage && activePlatform === ch.key;
                return (
                  <Link
                    key={ch.key}
                    to={`/create?platform=${ch.key}`}
                    onClick={() => {
                      if (window.innerWidth <= 900) setCreateOpen(false);
                    }}
                    className={`flex items-center gap-2 py-1 px-2 rounded-[6px] no-underline text-[0.75rem] transition-all duration-150 ${
                      isSelected
                        ? "bg-white/15 text-white font-semibold shadow-[inset_0_0_0_1px_rgba(73,165,232,0.35)]"
                        : "text-side-ink/90 font-medium hover:bg-brand-deep-2 hover:text-white"
                    }`}
                  >
                    <PlatformIcon platform={ch.key} size="xs" />
                    <span className="truncate">{ch.label}</span>
                  </Link>
                );
              })}
            </div>
          )}
        </div>

        {NAV_LINKS_AFTER.map((item) => {
          const active = pathname === item.to;
          return (
            <Link
              key={item.to}
              to={item.to}
              title={collapsed ? item.label : undefined}
              onClick={() => setCreateOpen(false)}
              aria-current={active ? "page" : undefined}
              className={navLinkClass(active)}
            >
              <UiIcon
                name={item.icon}
                size={15}
                className={`shrink-0 transition-colors duration-150 max-[900px]:w-3.5 max-[900px]:h-3.5 ${
                  active ? "text-accent-on-dark" : "text-side-muted"
                }`}
              />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </Link>
          );
        })}
      </nav>

      <div
        className={`mt-auto pt-3 border-t border-side-line grid gap-1 max-[900px]:order-2 max-[900px]:m-0 max-[900px]:p-0 max-[900px]:border-0 ${
          collapsed ? "px-0 justify-items-center" : "px-2"
        }`}
      >
        {!collapsed && company?.email && (
          <p
            className="m-0 text-side-muted text-[0.75rem] truncate max-[900px]:hidden"
            title={company.email}
          >
            {company.email}
          </p>
        )}
        <form onSubmit={handleLogout} className="block">
          <button
            type="submit"
            title={collapsed ? "Log out" : undefined}
            aria-label="Log out"
            className="bg-transparent py-1 px-0 text-left inline-flex items-center gap-2 text-[0.8125rem] font-semibold text-side-ink hover:text-accent-on-dark"
          >
            <UiIcon name="logout" size={15} />
            {!collapsed && <span>Log out</span>}
          </button>
        </form>
      </div>
      </aside>
    </div>
  );
}
