"""Developer-app credentials for each social platform, managed from the admin "Platform setup" page.

One record per *app* (not per client company): every client company connects its own social accounts
through the same LinkedIn / Meta / TikTok / X developer app. Secrets are stored AES-256-GCM encrypted
(video.social.crypto) and are never sent back to the browser — the UI only sees "saved •••• 1234".

Lookup order: database record (set in the UI) -> legacy environment variables (backward compatible).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import db
from video.social.crypto import decrypt_token, encrypt_token

APP_KEYS: tuple[str, ...] = ("linkedin", "meta", "tiktok", "x")

#: Which developer app a publishing platform connects through.
PLATFORM_APP: dict[str, str] = {
    "linkedin_personal": "linkedin",
    "linkedin_organization": "linkedin",
    "facebook_page": "meta",
    "instagram_reels": "meta",
    "tiktok": "tiktok",
    "twitter_x": "x",
}


@dataclass(frozen=True)
class AppField:
    name: str
    label: str
    kind: str = "text"  # "text" | "checkbox"
    help: str = ""


@dataclass(frozen=True)
class AppSpec:
    key: str
    display_name: str
    covers: str
    id_label: str
    secret_label: str
    env_id: str
    env_secret: str
    env_redirect: str
    portal_url: str
    permissions: tuple[str, ...]
    steps: tuple[str, ...]
    review: str
    docs: tuple[str, ...]
    extra_fields: tuple[AppField, ...] = field(default_factory=tuple)


SPECS: dict[str, AppSpec] = {
    "linkedin": AppSpec(
        key="linkedin",
        display_name="LinkedIn",
        covers="LinkedIn profiles (and LinkedIn Pages if your app has the Community Management API)",
        id_label="Client ID",
        secret_label="Client Secret",
        env_id="LINKEDIN_CLIENT_ID",
        env_secret="LINKEDIN_CLIENT_SECRET",
        env_redirect="LINKEDIN_REDIRECT_URI",
        portal_url="https://www.linkedin.com/developers/apps",
        permissions=("openid", "profile", "w_member_social"),
        steps=(
            "Open LinkedIn Developers, create an app and link it to your company's LinkedIn Page.",
            "On the Products tab add “Sign In with LinkedIn using OpenID Connect” and “Share on LinkedIn”.",
            "On the Auth tab, add the redirect URL shown below under “Authorized redirect URLs for your app”.",
            "Copy the Client ID and Client Secret from the Auth tab into this form.",
        ),
        review=(
            "Profile posting is self-serve. Posting to LinkedIn Pages needs the Community Management API "
            "(LinkedIn reviews it, and it must be requested on an app with no other products). Only tick "
            "“LinkedIn Pages” below once LinkedIn has approved it, or every connection will fail."
        ),
        docs=(
            "https://learn.microsoft.com/en-us/linkedin/shared/authentication/authorization-code-flow",
            "https://learn.microsoft.com/en-us/linkedin/consumer/integrations/self-serve/share-on-linkedin",
            "https://learn.microsoft.com/en-us/linkedin/marketing/community-management/community-management-overview",
        ),
        extra_fields=(
            AppField(
                "org_pages",
                "LinkedIn Pages approved (Community Management API)",
                "checkbox",
                "Adds w_organization_social, r_organization_social and rw_organization_admin to the connect request.",
            ),
        ),
    ),
    "meta": AppSpec(
        key="meta",
        display_name="Meta (Facebook and Instagram)",
        covers="Facebook Pages and the Instagram professional accounts linked to them",
        id_label="App ID",
        secret_label="App Secret",
        env_id="META_APP_ID",
        env_secret="META_APP_SECRET",
        env_redirect="META_REDIRECT_URI",
        portal_url="https://developers.facebook.com/apps",
        permissions=(
            "pages_show_list",
            "pages_read_engagement",
            "pages_manage_posts",
            "instagram_basic",
            "instagram_content_publish",
        ),
        steps=(
            "Open Meta for Developers, create an app of type “Business” and add the “Facebook Login for Business” product.",
            "In Facebook Login settings, add the redirect URL shown below to “Valid OAuth Redirect URIs”.",
            "Under App settings > Basic, copy the App ID and App Secret into this form.",
            "Instagram posting only works for Instagram professional (Business or Creator) accounts linked to a Facebook Page.",
        ),
        review=(
            "While the app is in development only people with a role on the app can connect. To let client "
            "companies connect, submit each permission above for Advanced Access in App Review (screencast per "
            "permission) and complete Business Verification."
        ),
        docs=(
            "https://developers.facebook.com/docs/facebook-login/guides/advanced/manual-flow",
            "https://developers.facebook.com/docs/facebook-login/guides/access-tokens/get-long-lived",
            "https://developers.facebook.com/docs/video-api/guides/reels-publishing",
            "https://developers.facebook.com/docs/instagram-platform/content-publishing",
            "https://developers.facebook.com/docs/permissions",
        ),
        extra_fields=(
            AppField(
                "config_id",
                "Login configuration ID (optional)",
                "text",
                "Only if you use a Facebook Login for Business configuration; leave empty to request the permissions above directly.",
            ),
        ),
    ),
    "tiktok": AppSpec(
        key="tiktok",
        display_name="TikTok",
        covers="TikTok accounts",
        id_label="Client key",
        secret_label="Client secret",
        env_id="TIKTOK_CLIENT_KEY",
        env_secret="TIKTOK_CLIENT_SECRET",
        env_redirect="TIKTOK_REDIRECT_URI",
        portal_url="https://developers.tiktok.com/apps",
        permissions=("user.info.basic", "video.publish"),
        steps=(
            "Open TikTok for Developers, create an app and add the “Login Kit” and “Content Posting API” products.",
            "In Login Kit, add the redirect URL shown below (it must match exactly, with no query string).",
            "In Content Posting API, turn on “Direct Post”, and add the scopes user.info.basic and video.publish.",
            "Copy the Client key and Client secret into this form.",
        ),
        review=(
            "Until TikTok audits the app, videos can only be posted as private (only-me) and at most 5 users "
            "can post per day. Submit the app for the Content Posting API audit to post publicly."
        ),
        docs=(
            "https://developers.tiktok.com/doc/login-kit-web",
            "https://developers.tiktok.com/doc/oauth-user-access-token-management",
            "https://developers.tiktok.com/doc/content-posting-api-get-started",
            "https://developers.tiktok.com/doc/content-sharing-guidelines",
        ),
    ),
    "x": AppSpec(
        key="x",
        display_name="X (Twitter)",
        covers="X accounts",
        id_label="OAuth 2.0 Client ID",
        secret_label="OAuth 2.0 Client Secret",
        env_id="X_CLIENT_ID",
        env_secret="X_CLIENT_SECRET",
        env_redirect="X_REDIRECT_URI",
        portal_url="https://developer.x.com/en/portal/dashboard",
        permissions=("tweet.read", "tweet.write", "users.read", "media", "offline.access"),
        steps=(
            "Open the X Developer Portal, create a project and app, then open “User authentication settings”.",
            "Choose app permissions “Read and write”, type of app “Web App, Automated App or Bot” (a confidential client).",
            "Add the redirect URL shown below as the “Callback URI / Redirect URL”, and your website URL.",
            "Copy the OAuth 2.0 Client ID and Client Secret (not the API key) into this form.",
        ),
        review=(
            "The X API is paid (pay-per-use credits). Posting fails once the developer account's credit "
            "balance runs out."
        ),
        docs=(
            "https://docs.x.com/fundamentals/authentication/oauth-2-0/authorization-code",
            "https://docs.x.com/fundamentals/authentication/oauth-2-0/user-access-token",
            "https://docs.x.com/x-api/media/quickstart/media-upload-chunked",
        ),
    ),
}


@dataclass(frozen=True)
class AppCredentials:
    app: str
    client_id: str
    client_secret: str
    redirect_uri: str
    source: str  # "db" | "env"
    extra: dict[str, Any]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def base_url(request_base: str | None = None) -> str:
    """Public address of this app: PUBLIC_BASE_URL, else PRODUCTION_URL, else the current request's host."""
    for name in ("PUBLIC_BASE_URL", "PRODUCTION_URL"):
        val = os.getenv(name, "").strip().rstrip("/")
        if val.startswith(("http://", "https://")) and "your-domain.com" not in val:
            return val
    if request_base:
        return request_base.rstrip("/")
    return "http://localhost:8000"


def default_redirect_uri(app: str, request_base: str | None = None) -> str:
    return f"{base_url(request_base)}/auth/{app}/callback"


def _row(app: str) -> dict[str, Any] | None:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM platform_apps WHERE app = ?", (app,)).fetchone()
    return dict(row) if row else None


def _extra(row: dict[str, Any] | None) -> dict[str, Any]:
    try:
        data = json.loads((row or {}).get("extra_json") or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def get_credentials(app: str, *, request_base: str | None = None) -> AppCredentials | None:
    """Credentials for one developer app, or None when it has not been set up yet."""
    spec = SPECS.get(app)
    if spec is None:
        return None
    row = _row(app)
    if row and row.get("client_id") and row.get("client_secret_enc"):
        try:
            secret = decrypt_token(str(row["client_secret_enc"]))
        except ValueError:
            secret = ""  # encryption key changed: the admin has to re-enter the secret
        if secret:
            return AppCredentials(
                app=app,
                client_id=str(row["client_id"]),
                client_secret=secret,
                redirect_uri=str(row.get("redirect_uri") or "") or default_redirect_uri(app, request_base),
                source="db",
                extra=_extra(row),
            )
    env_id = os.getenv(spec.env_id, "").strip()
    env_secret = os.getenv(spec.env_secret, "").strip()
    if env_id and env_secret:
        redirect = os.getenv(spec.env_redirect, "").strip()
        if not redirect and app == "linkedin":
            redirect = "http://localhost:8000/auth/callback"  # historic default of the LinkedIn-only release
        return AppCredentials(
            app=app,
            client_id=env_id,
            client_secret=env_secret,
            redirect_uri=redirect or default_redirect_uri(app, request_base),
            source="env",
            extra={},
        )
    return None


def is_configured(app: str) -> bool:
    return get_credentials(app) is not None


def save_credentials(
    app: str,
    *,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    extra: dict[str, Any],
    updated_by: int,
) -> None:
    """Create/update an app record. A blank client_secret keeps the stored one (secrets are write-only)."""
    if app not in SPECS:
        raise ValueError("Unknown platform app.")
    client_id = client_id.strip()
    client_secret = client_secret.strip()
    redirect_uri = redirect_uri.strip()
    if not client_id or len(client_id) > 256:
        raise ValueError(f"Enter the {SPECS[app].id_label}.")
    if len(client_secret) > 512:
        raise ValueError("That secret is too long.")
    if redirect_uri:
        parts = urlsplit(redirect_uri)
        if parts.scheme not in ("http", "https") or not parts.netloc or parts.query or parts.fragment:
            raise ValueError("The redirect URL must be a full http(s) address with no ? or # part.")
    existing = _row(app)
    if not client_secret:
        if not existing:
            raise ValueError(f"Enter the {SPECS[app].secret_label}.")
        secret_enc = str(existing["client_secret_enc"])
        last4 = existing.get("secret_last4")
    else:
        secret_enc = encrypt_token(client_secret)
        last4 = client_secret[-4:] if len(client_secret) >= 8 else ""
    clean_extra: dict[str, Any] = {}
    for f in SPECS[app].extra_fields:
        val = extra.get(f.name)
        if f.kind == "checkbox":
            clean_extra[f.name] = bool(val)
        else:
            clean_extra[f.name] = str(val or "").strip()[:200]
    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO platform_apps (app, client_id, client_secret_enc, secret_last4, redirect_uri, extra_json,
                                       updated_by, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(app) DO UPDATE SET
                client_id = excluded.client_id,
                client_secret_enc = excluded.client_secret_enc,
                secret_last4 = excluded.secret_last4,
                redirect_uri = excluded.redirect_uri,
                extra_json = excluded.extra_json,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (app, client_id, secret_enc, last4, redirect_uri or None, json.dumps(clean_extra), updated_by, _now_iso()),
        )


def clear_credentials(app: str) -> None:
    with db.session() as conn:
        conn.execute("DELETE FROM platform_apps WHERE app = ?", (app,))


def admin_summary(request_base: str | None = None) -> list[dict[str, Any]]:
    """Everything the Platform setup page shows — never the secret itself."""
    out: list[dict[str, Any]] = []
    for key in APP_KEYS:
        spec = SPECS[key]
        row = _row(key)
        creds = get_credentials(key, request_base=request_base)
        secret_ok = False
        if row and row.get("client_secret_enc"):
            try:
                secret_ok = bool(decrypt_token(str(row["client_secret_enc"])))
            except ValueError:
                secret_ok = False
        out.append(
            {
                "key": key,
                "spec": spec,
                "configured": creds is not None,
                "source": creds.source if creds else "",
                "client_id": (row or {}).get("client_id") or (creds.client_id if creds else ""),
                "has_saved_secret": bool(row),
                "secret_unreadable": bool(row) and not secret_ok,
                "secret_last4": (row or {}).get("secret_last4") or "",
                "redirect_uri": creds.redirect_uri if creds else default_redirect_uri(key, request_base),
                "suggested_redirect_uri": default_redirect_uri(key, request_base),
                "extra": _extra(row),
                "updated_at": (row or {}).get("updated_at") or "",
            }
        )
    return out
