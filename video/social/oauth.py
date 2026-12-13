"""OAuth 2.0 "Connect" flows for every client company: LinkedIn, Meta (Facebook Pages + Instagram), TikTok, X.

Each flow is the same shape:
    start()    -> authorize URL (state stored server-side + bound to the browser session; PKCE where required)
    finish()   -> exchange the code, look up the account(s), store tokens per company (encrypted)
    refresh    -> before publishing, expiring tokens are refreshed; a failed refresh marks the connection
                  "needs_reconnect" so the Accounts page asks the client to connect again.

Endpoints, parameters and scopes were checked against the official docs (December 2026):
  LinkedIn  https://learn.microsoft.com/en-us/linkedin/shared/authentication/authorization-code-flow
            https://learn.microsoft.com/en-us/linkedin/shared/authentication/programmatic-refresh-tokens
            https://learn.microsoft.com/en-us/linkedin/marketing/community-management/organizations/organization-access-control-by-role
  Meta      https://developers.facebook.com/docs/facebook-login/guides/advanced/manual-flow
            https://developers.facebook.com/docs/facebook-login/guides/access-tokens/get-long-lived
            https://developers.facebook.com/docs/facebook-login/facebook-login-for-business  (config_id)
            https://developers.facebook.com/docs/instagram-platform/instagram-api-with-facebook-login/get-started
  TikTok    https://developers.tiktok.com/doc/login-kit-web  (web: no PKCE)
            https://developers.tiktok.com/docs/en/oauth-get-a-user-access-token
            https://developers.tiktok.com/docs/en/oauth-refresh-a-user-access-token
            https://developers.tiktok.com/doc/tiktok-api-v2-get-user-info
  X         https://docs.x.com/fundamentals/authentication/oauth-2-0/authorization-code  (PKCE required)
            https://docs.x.com/fundamentals/authentication/oauth-2-0/user-access-token
            https://docs.x.com/x-api/users/get-my-user
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

import db
from video.social import apps
from video.social.base import PLATFORM_CAPABILITIES, SocialAuthError
from video.social.crypto import decrypt_token, encrypt_token

logger = logging.getLogger("postroom.video.social.oauth")

PENDING_TTL_SECONDS = 30 * 60
REFRESH_MARGIN = timedelta(minutes=5)


def graph_version() -> str:
    # Graph API versions live about two years; v27.0 is current (changelog, Nov 2026).
    return os.getenv("META_GRAPH_API_VERSION", "v27.0").strip() or "v27.0"


LINKEDIN_AUTHORIZE = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_BASE_SCOPES = ("openid", "profile", "w_member_social")
LINKEDIN_ORG_SCOPES = ("w_organization_social", "r_organization_social", "rw_organization_admin")

META_SCOPES = apps.SPECS["meta"].permissions

TIKTOK_AUTHORIZE = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_USERINFO = "https://open.tiktokapis.com/v2/user/info/"
TIKTOK_SCOPES = ("user.info.basic", "video.publish")

X_AUTHORIZE = "https://x.com/i/oauth2/authorize"
X_TOKEN = "https://api.x.com/2/oauth2/token"
X_ME = "https://api.x.com/2/users/me"
# "media" replaced the deprecated "media.write" alias for the v2 media upload endpoints.
X_DEFAULT_SCOPES = ("tweet.read", "tweet.write", "users.read", "media", "offline.access")


class OAuthFlowError(Exception):
    """User-facing problem during a connect flow (message is safe to show)."""


@dataclass
class TokenSet:
    access_token: str
    refresh_token: str | None = None
    expires_at: str | None = None
    refresh_expires_at: str | None = None
    scopes: str = ""
    raw: dict[str, Any] | None = None


# --- helpers ---------------------------------------------------------------------------------

def _http() -> httpx.Client:
    """Single seam for all outbound OAuth HTTP calls (tests replace it with a mock transport)."""
    return httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_in(seconds: Any) -> str | None:
    try:
        secs = int(seconds)
    except (TypeError, ValueError):
        return None
    if secs <= 0:
        return None
    return (_now() + timedelta(seconds=secs)).isoformat(timespec="seconds")


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _json(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _error_text(resp: httpx.Response) -> str:
    data = _json(resp)
    err = data.get("error")
    if isinstance(err, dict):  # Meta / TikTok shape
        return str(err.get("message") or err.get("code") or "")[:300]
    return str(data.get("error_description") or err or resp.text or "")[:300]


def pkce_pair() -> tuple[str, str]:
    """RFC 7636 S256: verifier (43-128 chars) and BASE64URL(SHA256(verifier)) without padding."""
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


def app_for(key: str) -> str | None:
    key = (key or "").strip().lower()
    if key in apps.SPECS:
        return key
    return apps.PLATFORM_APP.get(key)


# --- start -----------------------------------------------------------------------------------

def linkedin_scopes(creds: apps.AppCredentials) -> tuple[str, ...]:
    scopes = LINKEDIN_BASE_SCOPES
    if creds.extra.get("org_pages"):
        scopes = scopes + LINKEDIN_ORG_SCOPES
    return scopes


def x_scopes() -> tuple[str, ...]:
    raw = os.getenv("X_OAUTH_SCOPES", "").strip()
    return tuple(raw.split()) if raw else X_DEFAULT_SCOPES


def start(app: str, company_id: int, *, return_to: str = "/accounts", request_base: str | None = None) -> tuple[str, str]:
    """Create a one-time state (and PKCE verifier for X) and return (state, authorize_url)."""
    creds = apps.get_credentials(app, request_base=request_base)
    if creds is None:
        raise OAuthFlowError(f"{apps.SPECS[app].display_name} isn't set up yet. Ask your workspace admin to add it under Platform setup.")
    state = secrets.token_urlsafe(32)
    verifier: str | None = None
    if app == "linkedin":
        params = {
            "response_type": "code",
            "client_id": creds.client_id,
            "redirect_uri": creds.redirect_uri,
            "state": state,
            "scope": " ".join(linkedin_scopes(creds)),
        }
        url = LINKEDIN_AUTHORIZE + "?" + urllib.parse.urlencode(params)
    elif app == "meta":
        params = {
            "client_id": creds.client_id,
            "redirect_uri": creds.redirect_uri,
            "state": state,
            "response_type": "code",
        }
        config_id = str(creds.extra.get("config_id") or "").strip()
        if config_id:
            # Facebook Login for Business: permissions come from the saved configuration, not `scope`.
            params["config_id"] = config_id
            params["override_default_response_type"] = "true"
        else:
            params["scope"] = ",".join(META_SCOPES)
        url = f"https://www.facebook.com/{graph_version()}/dialog/oauth?" + urllib.parse.urlencode(params)
    elif app == "tiktok":
        # Login Kit for Web: PKCE is only required for desktop/mobile apps.
        params = {
            "client_key": creds.client_id,
            "response_type": "code",
            "scope": ",".join(TIKTOK_SCOPES),
            "redirect_uri": creds.redirect_uri,
            "state": state,
        }
        url = TIKTOK_AUTHORIZE + "?" + urllib.parse.urlencode(params)
    elif app == "x":
        verifier, challenge = pkce_pair()
        params = {
            "response_type": "code",
            "client_id": creds.client_id,
            "redirect_uri": creds.redirect_uri,
            "scope": " ".join(x_scopes()),
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        url = X_AUTHORIZE + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    else:
        raise OAuthFlowError("Unknown platform.")
    db.save_oauth_state(state, company_id, platform=app, code_verifier=verifier, return_to=return_to)
    return state, url


# --- token endpoints -------------------------------------------------------------------------

def _linkedin_tokens(data: dict[str, Any]) -> TokenSet:
    return TokenSet(
        access_token=str(data.get("access_token") or ""),
        refresh_token=str(data.get("refresh_token") or "") or None,  # only for approved MDP partners
        expires_at=_iso_in(data.get("expires_in")),
        refresh_expires_at=_iso_in(data.get("refresh_token_expires_in")),
        scopes=str(data.get("scope") or ""),
        raw=data,
    )


def _tiktok_tokens(data: dict[str, Any]) -> TokenSet:
    payload = data.get("data") if isinstance(data.get("data"), dict) else data
    return TokenSet(
        access_token=str(payload.get("access_token") or ""),
        refresh_token=str(payload.get("refresh_token") or "") or None,
        # Lifetimes changed in 2026 (docs show both 24h/365d and 2h/180d): always trust the response.
        expires_at=_iso_in(payload.get("expires_in")),
        refresh_expires_at=_iso_in(payload.get("refresh_expires_in")),
        scopes=str(payload.get("scope") or ""),
        raw=payload,
    )


def _x_tokens(data: dict[str, Any]) -> TokenSet:
    return TokenSet(
        access_token=str(data.get("access_token") or ""),
        refresh_token=str(data.get("refresh_token") or "") or None,
        expires_at=_iso_in(data.get("expires_in")),
        scopes=str(data.get("scope") or ""),
        raw=data,
    )


def _x_basic(creds: apps.AppCredentials) -> str:
    raw = f"{urllib.parse.quote(creds.client_id, safe='')}:{urllib.parse.quote(creds.client_secret, safe='')}"
    return "Basic " + base64.b64encode(raw.encode("utf-8")).decode("ascii")


def exchange_code(app: str, creds: apps.AppCredentials, code: str, verifier: str = "") -> TokenSet:
    form_headers = {"Content-Type": "application/x-www-form-urlencoded"}
    tokens = TokenSet(access_token="")
    with _http() as client:
        if app == "linkedin":
            resp = client.post(
                LINKEDIN_TOKEN,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": creds.redirect_uri,
                    "client_id": creds.client_id,
                    "client_secret": creds.client_secret,
                },
                headers=form_headers,
            )
            if resp.status_code == 200:
                tokens = _linkedin_tokens(_json(resp))
        elif app == "meta":
            v = graph_version()
            resp = client.get(
                f"https://graph.facebook.com/{v}/oauth/access_token",
                params={
                    "client_id": creds.client_id,
                    "redirect_uri": creds.redirect_uri,
                    "client_secret": creds.client_secret,
                    "code": code,
                },
            )
            if resp.status_code == 200:
                short = str(_json(resp).get("access_token") or "")
                # Swap for a ~60-day user token: Page tokens derived from it don't expire.
                resp = client.get(
                    f"https://graph.facebook.com/{v}/oauth/access_token",
                    params={
                        "grant_type": "fb_exchange_token",
                        "client_id": creds.client_id,
                        "client_secret": creds.client_secret,
                        "fb_exchange_token": short,
                    },
                )
                if resp.status_code == 200:
                    data = _json(resp)
                    tokens = TokenSet(
                        access_token=str(data.get("access_token") or ""),
                        expires_at=_iso_in(data.get("expires_in")),
                        raw=data,
                    )
        elif app == "tiktok":
            resp = client.post(
                TIKTOK_TOKEN,
                data={
                    "client_key": creds.client_id,
                    "client_secret": creds.client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": creds.redirect_uri,
                },
                headers=form_headers,
            )
            if resp.status_code == 200:
                tokens = _tiktok_tokens(_json(resp))
        elif app == "x":
            resp = client.post(
                X_TOKEN,
                data={
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": creds.redirect_uri,
                    "code_verifier": verifier,
                    "client_id": creds.client_id,
                },
                headers={**form_headers, "Authorization": _x_basic(creds)},
            )
            if resp.status_code == 200:
                tokens = _x_tokens(_json(resp))
        else:
            raise OAuthFlowError("Unknown platform.")
    name = apps.SPECS[app].display_name
    if resp.status_code != 200:
        detail = _error_text(resp)
        if "invalid_client" in detail or ("client" in detail.lower() and "secret" in detail.lower()):
            raise OAuthFlowError(
                f"{name} rejected the app credentials. Ask your admin to check the {apps.SPECS[app].id_label} "
                "and secret under Platform setup."
            )
        raise OAuthFlowError(f"{name} did not accept the sign-in ({resp.status_code}). {detail}".strip())
    if not tokens.access_token:
        detail = _error_text(resp)  # TikTok answers 200 with an error object
        raise OAuthFlowError(f"{name} did not return an access token. {detail} Please try Connect again.".replace("  ", " "))
    return tokens


def refresh_tokens(app: str, creds: apps.AppCredentials, refresh_token: str) -> TokenSet:
    """Exchange a refresh token. Raises SocialAuthError when the platform refuses (=> needs reconnect)."""
    form_headers = {"Content-Type": "application/x-www-form-urlencoded"}
    with _http() as client:
        if app == "linkedin":
            resp = client.post(
                LINKEDIN_TOKEN,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": creds.client_id,
                    "client_secret": creds.client_secret,
                },
                headers=form_headers,
            )
            parse = _linkedin_tokens
        elif app == "tiktok":
            resp = client.post(
                TIKTOK_TOKEN,
                data={
                    "client_key": creds.client_id,
                    "client_secret": creds.client_secret,
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                },
                headers=form_headers,
            )
            parse = _tiktok_tokens
        elif app == "x":
            resp = client.post(
                X_TOKEN,
                data={"grant_type": "refresh_token", "refresh_token": refresh_token, "client_id": creds.client_id},
                headers={**form_headers, "Authorization": _x_basic(creds)},
            )
            parse = _x_tokens
        else:
            raise SocialAuthError(f"{app} tokens cannot be refreshed.")
    if resp.status_code != 200:
        raise SocialAuthError(f"Token refresh was refused ({resp.status_code}): {_error_text(resp)}")
    tokens = parse(_json(resp))
    if not tokens.access_token:
        # TikTok answers 200 with an error object when the refresh token is invalid.
        raise SocialAuthError(f"Token refresh was refused: {_error_text(resp) or 'no access token returned'}")
    return tokens


# --- account lookups -------------------------------------------------------------------------

def _linkedin_profile(client: httpx.Client, token: str) -> dict[str, Any]:
    resp = client.get(LINKEDIN_USERINFO, headers={"Authorization": f"Bearer {token}"})
    if resp.status_code != 200:
        raise OAuthFlowError(f"LinkedIn didn't return your profile ({resp.status_code}). Please try Connect again.")
    return _json(resp)


def _linkedin_orgs(client: httpx.Client, token: str) -> list[dict[str, Any]]:
    """LinkedIn Pages this member administers. Empty when the org scopes were not granted."""
    from linkedin import _version

    headers = {"Authorization": f"Bearer {token}", "LinkedIn-Version": _version(), "X-Restli-Protocol-Version": "2.0.0"}
    resp = client.get(
        "https://api.linkedin.com/rest/organizationAcls",
        params={"q": "roleAssignee", "role": "ADMINISTRATOR", "state": "APPROVED", "count": "50"},
        headers=headers,
    )
    if resp.status_code != 200:
        logger.info("LinkedIn organizationAcls unavailable (%s); skipping Pages.", resp.status_code)
        return []
    orgs: list[dict[str, Any]] = []
    for el in _json(resp).get("elements") or []:
        # Doc samples use both `organization` and `organizationTarget` for the org URN.
        urn = str(el.get("organization") or el.get("organizationTarget") or "")
        org_id = urn.rsplit(":", 1)[-1] if urn else ""
        if not org_id or any(o["id"] == org_id for o in orgs):
            continue
        name = f"LinkedIn Page {org_id}"
        o_resp = client.get(f"https://api.linkedin.com/rest/organizations/{org_id}", headers=headers)
        if o_resp.status_code == 200:
            name = str(_json(o_resp).get("localizedName") or name)
        orgs.append({"id": org_id, "name": name})
    return orgs


def _meta_pages(client: httpx.Client, user_token: str) -> list[dict[str, Any]]:
    v = graph_version()
    pages: list[dict[str, Any]] = []
    url: str | None = f"https://graph.facebook.com/{v}/me/accounts"
    params: dict[str, str] | None = {
        "fields": "id,name,access_token,instagram_business_account{id,username}",
        "limit": "100",
        "access_token": user_token,
    }
    for _ in range(5):  # follow paging.next for people managing many Pages
        if not url:
            break
        resp = client.get(url, params=params)
        if resp.status_code != 200:
            raise OAuthFlowError(f"Facebook didn't return your Pages ({resp.status_code}). {_error_text(resp)}".strip())
        data = _json(resp)
        for p in data.get("data") or []:
            if not p.get("id") or not p.get("access_token"):
                continue
            ig = p.get("instagram_business_account") or {}
            pages.append(
                {
                    "id": str(p["id"]),
                    "name": str(p.get("name") or p["id"]),
                    "access_token": str(p["access_token"]),
                    "ig_id": str(ig.get("id") or ""),
                    "ig_username": str(ig.get("username") or ""),
                }
            )
        url = ((data.get("paging") or {}).get("next")) or None
        params = None  # the next URL already carries every parameter
    return pages


def _tiktok_user(client: httpx.Client, token: str, fallback_open_id: str) -> tuple[str, str]:
    resp = client.get(
        TIKTOK_USERINFO,
        params={"fields": "open_id,display_name"},
        headers={"Authorization": f"Bearer {token}"},
    )
    user = ((_json(resp).get("data") or {}).get("user") or {}) if resp.status_code == 200 else {}
    open_id = str(user.get("open_id") or fallback_open_id or "")
    if not open_id:
        raise OAuthFlowError("TikTok didn't return your account id. Please try Connect again.")
    return open_id, str(user.get("display_name") or "TikTok account")


def _x_user(client: httpx.Client, token: str) -> tuple[str, str]:
    resp = client.get(X_ME, headers={"Authorization": f"Bearer {token}"})
    if resp.status_code != 200:
        raise OAuthFlowError(f"X didn't return your account ({resp.status_code}). Please try Connect again.")
    data = _json(resp).get("data") or {}
    if not data.get("id"):
        raise OAuthFlowError("X didn't return your account id. Please try Connect again.")
    username = str(data.get("username") or "")
    return str(data["id"]), f"@{username}" if username else str(data.get("name") or "X account")


# --- finish ----------------------------------------------------------------------------------

def finish(app: str, company_id: int, code: str, verifier: str = "", *, request_base: str | None = None) -> str:
    """Complete a connect flow and store the result for this company. Returns a success message."""
    from video.social.service import save_social_connection

    creds = apps.get_credentials(app, request_base=request_base)
    if creds is None:
        raise OAuthFlowError(f"{apps.SPECS[app].display_name} isn't set up yet. Ask your workspace admin.")
    tokens = exchange_code(app, creds, code, verifier)

    if app == "linkedin":
        with _http() as client:
            profile = _linkedin_profile(client, tokens.access_token)
            granted = set(tokens.scopes.replace(",", " ").split())
            orgs = (
                _linkedin_orgs(client, tokens.access_token)
                if creds.extra.get("org_pages") and (not granted or "w_organization_social" in granted)
                else []
            )
        if not profile.get("sub"):
            raise OAuthFlowError("LinkedIn didn't return your member id. Please try Connect again.")
        db.save_linkedin(
            company_id,
            access_token=tokens.access_token,
            member_sub=profile.get("sub"),
            display_name=profile.get("name"),
            email=profile.get("email"),
            refresh_token=tokens.refresh_token,
            expires_at=tokens.expires_at,
            refresh_expires_at=tokens.refresh_expires_at,
            scopes=tokens.scopes,
        )
        name = profile.get("name") or "your LinkedIn profile"
        candidates = [
            {**o, "access_token": tokens.access_token, "refresh_token": tokens.refresh_token or "",
             "expires_at": tokens.expires_at or "", "scopes": tokens.scopes}
            for o in orgs
        ]
        if len(candidates) == 1:
            _save_linkedin_org(company_id, candidates[0])
            return f"LinkedIn connected as {name}, with the Page {candidates[0]['name']}."
        if len(candidates) > 1:
            save_pending(company_id, "linkedin", candidates)
            return f"LinkedIn connected as {name}. Choose which LinkedIn Page to connect below."
        return f"LinkedIn connected as {name}."

    if app == "meta":
        with _http() as client:
            pages = _meta_pages(client, tokens.access_token)
        if not pages:
            raise OAuthFlowError(
                "No Facebook Pages came back. Make sure you manage at least one Page and that you ticked it "
                "when Facebook asked which Pages to share."
            )
        if len(pages) == 1:
            return save_meta_page(company_id, pages[0], include_instagram=True)
        save_pending(company_id, "meta", pages)
        return "Facebook connected. Choose the Page to publish to below."

    if app == "tiktok":
        open_id_hint = str((tokens.raw or {}).get("open_id") or "")
        with _http() as client:
            open_id, display = _tiktok_user(client, tokens.access_token, open_id_hint)
        _replace_single(company_id, "tiktok")
        save_social_connection(
            company_id=company_id, platform="tiktok", account_id=open_id, account_name=display,
            access_token=tokens.access_token, refresh_token=tokens.refresh_token, scopes=tokens.scopes,
            expires_at=tokens.expires_at, refresh_expires_at=tokens.refresh_expires_at,
        )
        return f"TikTok connected as {display}."

    if app == "x":
        with _http() as client:
            user_id, display = _x_user(client, tokens.access_token)
        _replace_single(company_id, "twitter_x")
        save_social_connection(
            company_id=company_id, platform="twitter_x", account_id=user_id, account_name=display,
            access_token=tokens.access_token, refresh_token=tokens.refresh_token, scopes=tokens.scopes,
            expires_at=tokens.expires_at,
        )
        return f"X connected as {display}."
    raise OAuthFlowError("Unknown platform.")


def _replace_single(company_id: int, platform: str) -> None:
    """One account per platform per company: a new connection replaces the previous one."""
    with db.session() as conn:
        conn.execute("DELETE FROM social_connections WHERE company_id = ? AND platform = ?", (company_id, platform))


def _save_linkedin_org(company_id: int, org: dict[str, Any]) -> None:
    from video.social.service import save_social_connection

    _replace_single(company_id, "linkedin_organization")
    save_social_connection(
        company_id=company_id, platform="linkedin_organization", account_id=str(org["id"]),
        account_name=str(org["name"]), access_token=str(org["access_token"]),
        refresh_token=str(org.get("refresh_token") or "") or None, scopes=str(org.get("scopes") or ""),
        expires_at=str(org.get("expires_at") or "") or None,
    )


def save_meta_page(company_id: int, page: dict[str, Any], *, include_instagram: bool) -> str:
    from video.social.service import save_social_connection

    _replace_single(company_id, "facebook_page")
    save_social_connection(
        company_id=company_id, platform="facebook_page", account_id=page["id"], account_name=page["name"],
        access_token=page["access_token"], scopes=",".join(META_SCOPES),
    )
    msg = f"Facebook Page {page['name']} connected."
    if include_instagram and page.get("ig_id"):
        _replace_single(company_id, "instagram_reels")
        # A Page token can act for the Instagram professional account linked to that Page.
        save_social_connection(
            company_id=company_id, platform="instagram_reels", account_id=page["ig_id"],
            account_name=f"@{page['ig_username']}" if page.get("ig_username") else page["name"],
            access_token=page["access_token"], scopes=",".join(META_SCOPES),
        )
        msg += f" Instagram {('@' + page['ig_username']) if page.get('ig_username') else 'account'} connected too."
    elif not page.get("ig_id"):
        msg += " This Page has no linked Instagram professional account, so Instagram stays unconnected."
    return msg


# --- pending choices (page pickers) ----------------------------------------------------------

def save_pending(company_id: int, app: str, candidates: list[dict[str, Any]]) -> None:
    with db.session() as conn:
        conn.execute(
            """
            INSERT INTO oauth_pending (company_id, app, payload_enc, created_at) VALUES (?, ?, ?, ?)
            ON CONFLICT(company_id, app) DO UPDATE SET payload_enc = excluded.payload_enc, created_at = excluded.created_at
            """,
            (company_id, app, encrypt_token(json.dumps(candidates)), _now().isoformat(timespec="seconds")),
        )


def _load_pending(company_id: int, app: str) -> list[dict[str, Any]]:
    with db.session() as conn:
        row = conn.execute(
            "SELECT payload_enc, created_at FROM oauth_pending WHERE company_id = ? AND app = ?", (company_id, app)
        ).fetchone()
    if row is None:
        return []
    created = _parse_iso(row["created_at"])
    if created is None or (_now() - created).total_seconds() > PENDING_TTL_SECONDS:
        clear_pending(company_id, app)
        return []
    try:
        data = json.loads(decrypt_token(str(row["payload_enc"])))
    except (ValueError, json.JSONDecodeError):
        clear_pending(company_id, app)
        return []
    return data if isinstance(data, list) else []


def clear_pending(company_id: int, app: str) -> None:
    with db.session() as conn:
        conn.execute("DELETE FROM oauth_pending WHERE company_id = ? AND app = ?", (company_id, app))


def pending_choices(company_id: int) -> dict[str, list[dict[str, str]]]:
    """Page pickers to show on the Accounts page — names and ids only, never tokens."""
    out: dict[str, list[dict[str, str]]] = {}
    for app in ("meta", "linkedin"):
        items = _load_pending(company_id, app)
        if items:
            out[app] = [
                {"id": str(i.get("id")), "name": str(i.get("name")), "ig_username": str(i.get("ig_username") or ""),
                 "has_instagram": "1" if i.get("ig_id") else ""}
                for i in items
            ]
    return out


def choose_pending(company_id: int, app: str, choice_id: str, *, include_instagram: bool = True) -> str:
    items = _load_pending(company_id, app)
    chosen = next((i for i in items if str(i.get("id")) == str(choice_id)), None)
    if chosen is None:
        raise OAuthFlowError("That choice has expired. Please click Connect again.")
    if app == "meta":
        msg = save_meta_page(company_id, chosen, include_instagram=include_instagram)
    elif app == "linkedin":
        _save_linkedin_org(company_id, chosen)
        msg = f"LinkedIn Page {chosen['name']} connected."
    else:
        raise OAuthFlowError("Unknown platform.")
    clear_pending(company_id, app)
    return msg


# --- refresh before publishing ---------------------------------------------------------------

def _needs_refresh(expires_at: Any) -> bool:
    exp = _parse_iso(expires_at)
    return exp is not None and exp - REFRESH_MARGIN <= _now()


def _mark_needs_reconnect(connection_id: int, message: str) -> None:
    with db.session() as conn:
        conn.execute(
            "UPDATE social_connections SET status = 'needs_reconnect', status_message = ?, updated_at = ? WHERE id = ?",
            (message[:500], _now().isoformat(timespec="seconds"), connection_id),
        )


def mark_platform_needs_reconnect(company_id: int, platform: str, message: str) -> None:
    if platform == "linkedin_personal":
        db.mark_linkedin_needs_reconnect(company_id, message)
        return
    with db.session() as conn:
        conn.execute(
            "UPDATE social_connections SET status = 'needs_reconnect', status_message = ?, updated_at = ? "
            "WHERE company_id = ? AND platform = ?",
            (message[:500], _now().isoformat(timespec="seconds"), company_id, platform),
        )


def fresh_social_token(row: dict[str, Any], access_token: str) -> str:
    """Given a social_connections row (+ its decrypted token), return a usable access token.

    Refreshes it when it expires within 5 minutes. Raises SocialAuthError (and flags the connection
    'needs_reconnect') when it is expired and can't be refreshed."""
    platform = str(row["platform"])
    display = PLATFORM_CAPABILITIES[platform].display_name if platform in PLATFORM_CAPABILITIES else platform
    reconnect = f"{display} needs to be reconnected. Open Social Accounts and click Connect."
    if str(row.get("status") or "connected") == "needs_reconnect":
        raise SocialAuthError(reconnect)
    if not _needs_refresh(row.get("expires_at")):
        return access_token
    enc = str(row.get("refresh_token_enc") or "")
    app = apps.PLATFORM_APP.get(platform)
    creds = apps.get_credentials(app) if app else None
    refresh = ""
    if enc:
        try:
            refresh = decrypt_token(enc)
        except ValueError:
            refresh = ""
    if not refresh or creds is None or app not in ("linkedin", "tiktok", "x"):
        _mark_needs_reconnect(int(row["id"]), "The access token expired.")
        raise SocialAuthError(reconnect)
    try:
        tokens = refresh_tokens(app, creds, refresh)
    except SocialAuthError as exc:
        logger.warning("Token refresh failed for %s (connection %s): %s", platform, row.get("id"), exc)
        _mark_needs_reconnect(int(row["id"]), str(exc))
        raise SocialAuthError(reconnect) from exc
    except httpx.HTTPError as exc:
        # Network trouble is not the token's fault: don't flag the connection, just fail this attempt.
        raise SocialAuthError(f"Couldn't reach {display} to refresh the sign-in. Try again in a minute.") from exc
    with db.session() as conn:
        conn.execute(
            """
            UPDATE social_connections
            SET access_token_enc = ?, refresh_token_enc = COALESCE(?, refresh_token_enc), expires_at = ?,
                refresh_expires_at = COALESCE(?, refresh_expires_at), status = 'connected', status_message = NULL,
                updated_at = ?
            WHERE id = ?
            """,
            (
                encrypt_token(tokens.access_token),
                encrypt_token(tokens.refresh_token) if tokens.refresh_token else None,  # TikTok/X rotate it
                tokens.expires_at,
                tokens.refresh_expires_at,
                _now().isoformat(timespec="seconds"),
                int(row["id"]),
            ),
        )
    return tokens.access_token


def fresh_linkedin_token(company_id: int, li: dict[str, Any]) -> str:
    """Same as fresh_social_token for the LinkedIn personal connection (linkedin_connections table)."""
    reconnect = "LinkedIn needs to be reconnected. Open Social Accounts and click Connect."
    if str(li.get("status") or "connected") == "needs_reconnect":
        raise SocialAuthError(reconnect)
    if not _needs_refresh(li.get("expires_at")):
        return str(li["access_token"])
    creds = apps.get_credentials("linkedin")
    refresh = str(li.get("refresh_token") or "")
    if not refresh or creds is None:
        db.mark_linkedin_needs_reconnect(company_id, "The access token expired.")
        raise SocialAuthError(reconnect)
    try:
        tokens = refresh_tokens("linkedin", creds, refresh)
    except SocialAuthError as exc:
        db.mark_linkedin_needs_reconnect(company_id, str(exc))
        raise SocialAuthError(reconnect) from exc
    except httpx.HTTPError as exc:
        raise SocialAuthError("Couldn't reach LinkedIn to refresh the sign-in. Try again in a minute.") from exc
    db.update_linkedin_tokens(
        company_id,
        access_token=tokens.access_token,
        refresh_token=tokens.refresh_token,
        expires_at=tokens.expires_at,
        refresh_expires_at=tokens.refresh_expires_at,
    )
    return tokens.access_token


# --- Accounts page model ---------------------------------------------------------------------

CARD_ORDER: tuple[tuple[str, str, str], ...] = (
    # (platform, label, what it posts)
    ("linkedin_personal", "LinkedIn", "Image and video posts"),
    ("linkedin_organization", "LinkedIn Page", "Posts as your company Page"),
    ("facebook_page", "Facebook Page", "Video posts and Reels"),
    ("instagram_reels", "Instagram", "Reels"),
    ("tiktok", "TikTok", "Videos"),
    ("twitter_x", "X (Twitter)", "Video posts"),
)


def account_cards(company_id: int) -> list[dict[str, Any]]:
    """One card per platform with a plain status for the Accounts page. Only this company's rows."""
    with db.session() as conn:
        rows = conn.execute(
            "SELECT platform, account_id, account_name, status, status_message, expires_at, refresh_token_enc "
            "FROM social_connections WHERE company_id = ? ORDER BY id DESC",
            (company_id,),
        ).fetchall()
    by_platform: dict[str, dict[str, Any]] = {}
    for r in rows:
        by_platform.setdefault(str(r["platform"]), dict(r))
    li = db.get_linkedin(company_id)
    configured = {app: apps.is_configured(app) for app in apps.APP_KEYS}
    li_creds = apps.get_credentials("linkedin") if configured["linkedin"] else None
    org_enabled = bool(li_creds and li_creds.extra.get("org_pages"))

    cards: list[dict[str, Any]] = []
    for platform, label, posts in CARD_ORDER:
        if platform == "linkedin_organization" and not org_enabled and platform not in by_platform:
            continue
        app = apps.PLATFORM_APP[platform]
        if platform == "linkedin_personal":
            rec = (
                {"account_name": li.get("display_name") or "your LinkedIn profile", "status": li.get("status"),
                 "expires_at": li.get("expires_at"), "refresh_token_enc": li.get("refresh_token")}
                if li and li.get("access_token") and li.get("member_sub") else None
            )
        else:
            rec = by_platform.get(platform)
        if rec is not None:
            expired = _needs_refresh(rec.get("expires_at")) and not rec.get("refresh_token_enc")
            # A token that expired with nothing to refresh it is effectively disconnected.
            status = "needs_reconnect" if (rec.get("status") == "needs_reconnect" or expired) else "connected"
        else:
            status = "not_connected" if configured[app] else "not_set_up"
        connect_url = "/auth/linkedin?next=/accounts" if app == "linkedin" else f"/auth/{app}/connect"
        cards.append(
            {
                "platform": platform,
                "app": app,
                "label": label,
                "posts": posts,
                "status": status,
                "account_name": (rec or {}).get("account_name") or "",
                "connect_url": connect_url,
                "app_configured": configured[app],
                "manual_allowed": platform != "linkedin_personal",
            }
        )
    return cards
