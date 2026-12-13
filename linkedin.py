from __future__ import annotations

import asyncio
import os
import urllib.parse
from typing import Any

import httpx

SCOPES = "openid profile w_member_social"


class LinkedInError(Exception):
    pass


class LinkedInUnconfirmedError(LinkedInError):
    """The create-post call was sent but no answer came back (timeout / dropped connection / gateway error).
    The post MAY be live, so callers must not blindly retry (that is how duplicate posts happen)."""


def _version() -> str:
    # LinkedIn versions are supported for about one year after release. Override in .env when it is retired.
    return os.getenv("LINKEDIN_API_VERSION", "202603").strip() or "202603"


def _raise_for(response: httpx.Response, prefix: str) -> None:
    text = response.text[:600]
    low = text.lower()
    if response.status_code == 426 or "nonexistent_version" in low or ("version" in low and "not supported" in low):
        raise LinkedInError(
            f"LinkedIn no longer accepts API version {_version()}. Set LINKEDIN_API_VERSION in .env to a "
            "current YYYYMM version (see LinkedIn's Marketing API versioning page) and restart the server."
        )
    if response.status_code == 401:
        raise LinkedInError("LinkedIn access expired or was revoked. Disconnect and connect LinkedIn again.")
    if response.status_code == 403:
        raise LinkedInError(
            "LinkedIn refused the request (403). Check that the app has the 'Share on LinkedIn' product "
            "and the w_member_social scope, then reconnect."
        )
    if response.status_code == 429:
        raise LinkedInError("LinkedIn rate limit reached. Wait a few minutes and try again.")
    raise LinkedInError(f"{prefix}: {text}")


def _credentials():
    """App credentials: the admin's Platform setup page (database) first, LINKEDIN_* env vars as fallback."""
    from video.social.apps import get_credentials

    return get_credentials("linkedin")


def _client_id() -> str:
    creds = _credentials()
    return creds.client_id if creds else ""


def _client_secret() -> str:
    creds = _credentials()
    return creds.client_secret if creds else ""


def redirect_uri() -> str:
    creds = _credentials()
    if creds:
        return creds.redirect_uri
    return os.getenv("LINKEDIN_REDIRECT_URI", "http://localhost:8000/auth/callback").strip()


def configured() -> bool:
    return _credentials() is not None


def authorization_url(state: str) -> str:
    creds = _credentials()
    if creds is None:
        raise LinkedInError("LinkedIn isn't set up yet. An admin can add it under Platform setup.")
    from video.social.oauth import linkedin_scopes

    params = {
        "response_type": "code",
        "client_id": creds.client_id,
        "redirect_uri": creds.redirect_uri,
        "state": state,
        "scope": " ".join(linkedin_scopes(creds)),
    }
    return "https://www.linkedin.com/oauth/v2/authorization?" + urllib.parse.urlencode(params)


def _headers(token: str, *, json_body: bool = True) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {token}",
        "LinkedIn-Version": _version(),
        "X-Restli-Protocol-Version": "2.0.0",
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


async def exchange_code(code: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://www.linkedin.com/oauth/v2/accessToken",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri(),
                "client_id": _client_id(),
                "client_secret": _client_secret(),
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    if response.status_code != 200:
        if "invalid_client" in response.text:
            raise LinkedInError(
                "LinkedIn rejected client authentication (invalid_client). An admin should check the LinkedIn "
                "Client ID and Client Secret under Platform setup."
            )
        raise LinkedInError(response.text[:400])
    payload = response.json()
    if not payload.get("access_token"):
        raise LinkedInError("LinkedIn did not return an access token")
    return payload


async def fetch_userinfo(access_token: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(
            "https://api.linkedin.com/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
    if response.status_code != 200:
        raise LinkedInError(f"LinkedIn profile failed: {response.text[:400]}")
    return response.json()


async def _initialize_upload(client: httpx.AsyncClient, token: str, owner: str) -> tuple[str, str]:
    response = await client.post(
        "https://api.linkedin.com/rest/images?action=initializeUpload",
        headers=_headers(token),
        json={"initializeUploadRequest": {"owner": owner}},
    )
    if response.status_code not in (200, 201):
        _raise_for(response, "Image upload failed")
    value = (response.json() or {}).get("value") or {}
    upload_url = value.get("uploadUrl")
    image_urn = value.get("image")
    if not upload_url or not image_urn:
        raise LinkedInError("LinkedIn did not return an upload URL")
    return upload_url, image_urn


async def _put_bytes(client: httpx.AsyncClient, token: str, upload_url: str, image_bytes: bytes) -> None:
    response = await client.put(
        upload_url,
        content=image_bytes,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "image/png",
        },
    )
    if response.status_code not in (200, 201):
        raise LinkedInError(f"Image transfer failed: {response.text[:500]}")


def _post_body(owner: str, caption: str, image_urn: str, alt_text: str) -> dict[str, Any]:
    return {
        "author": owner,
        "commentary": caption,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "content": {
            "media": {
                "id": image_urn,
                "altText": (alt_text or "Company post image")[:300],
            }
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }


def _not_ready(response: httpx.Response) -> bool:
    text = response.text.lower()
    return any(word in text for word in ("processing", "not ready", "not available", "wait"))


async def publish_image_post(
    *,
    access_token: str,
    member_sub: str,
    caption: str,
    image_bytes: bytes,
    alt_text: str,
) -> str | None:
    # member_sub may be stored either bare ("abc123") or already as a URN.
    owner = member_sub if member_sub.startswith("urn:li:person:") else f"urn:li:person:{member_sub}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as client:
        # Failures before the create-post call are safe to retry: nothing is visible on LinkedIn yet.
        try:
            upload_url, image_urn = await _initialize_upload(client, access_token, owner)
            await _put_bytes(client, access_token, upload_url, image_bytes)
        except httpx.HTTPError as exc:
            raise LinkedInError(f"Could not reach LinkedIn to upload the image: {exc}") from exc
        body = _post_body(owner, caption, image_urn, alt_text)

        async def _create() -> httpx.Response:
            try:
                return await client.post(
                    "https://api.linkedin.com/rest/posts",
                    headers=_headers(access_token),
                    json=body,
                )
            except httpx.ConnectError as exc:
                # Never connected: the post was not created.
                raise LinkedInError(f"Could not reach LinkedIn: {exc}") from exc
            except httpx.HTTPError as exc:
                raise LinkedInUnconfirmedError(f"No response from LinkedIn after sending the post: {exc}") from exc

        response = await _create()
        if response.status_code not in (200, 201) and response.status_code < 500 and _not_ready(response):
            # Image still processing: LinkedIn rejected (did not create) the post, so one retry is safe.
            await asyncio.sleep(3)
            response = await _create()
    if response.status_code in (502, 503, 504):
        raise LinkedInUnconfirmedError(f"LinkedIn gateway error {response.status_code} while creating the post.")
    if response.status_code not in (200, 201):
        _raise_for(response, "LinkedIn rejected the post")
    return response.headers.get("x-restli-id") or response.headers.get("X-Restli-Id")
