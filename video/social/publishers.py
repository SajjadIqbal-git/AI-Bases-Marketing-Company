"""Platform-specific social video publishers implementing verified API workflows."""

from __future__ import annotations

import logging
import time
import urllib.parse
from typing import Any

import httpx

from video.social.base import (
    SocialAuthError,
    SocialPublishRequest,
    SocialPublishResult,
    SocialPublishingError,
)

logger = logging.getLogger("postroom.video.social")


def _graph() -> str:
    from video.social.oauth import graph_version  # one Graph API version for login and publishing

    return graph_version()


def _raise_for_http(resp: httpx.Response, platform: str) -> None:
    if 200 <= resp.status_code < 300:
        return
    snippet = resp.text[:350]
    if resp.status_code in (401, 403):
        raise SocialAuthError(f"{platform} authorization failed ({resp.status_code}): {snippet}")
    if resp.status_code == 429:
        raise SocialPublishingError(
            f"{platform} rate limit exceeded (429).",
            retryable=True,
            code="rate_limit",
        )
    if resp.status_code >= 500:
        raise SocialPublishingError(
            f"{platform} server error ({resp.status_code}): {snippet}",
            retryable=True,
            code="server_error",
        )
    raise SocialPublishingError(
        f"{platform} rejected request ({resp.status_code}): {snippet}",
        retryable=False,
        code="api_error",
    )


LINKEDIN_PROCESSING_POLLS = 40
LINKEDIN_PROCESSING_POLL_SECONDS = 3


class LinkedInVideoPublisher:
    """Publishes MP4 videos to LinkedIn personal profiles or organization pages via /rest/videos."""

    def __init__(self, platform: str = "linkedin_personal", sleep_fn: Any = time.sleep) -> None:
        self.platform = platform
        self._sleep = sleep_fn

    def _headers(self, token: str, *, json_body: bool = True) -> dict[str, str]:
        from linkedin import _version  # one source for the LinkedIn-Version header (image + video posts)

        version = _version()
        h = {
            "Authorization": f"Bearer {token}",
            "LinkedIn-Version": version,
            "X-Restli-Protocol-Version": "2.0.0",
        }
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult:
        account = str(req.account_id or "").strip()
        if account.startswith("urn:li:"):
            owner = account  # already a full URN (some OAuth flows store it that way)
        elif self.platform == "linkedin_organization":
            owner = f"urn:li:organization:{account}"
        else:
            owner = f"urn:li:person:{account}"
        video_bytes = req.video_path.read_bytes()
        size = len(video_bytes)

        with httpx.Client(timeout=90.0) as client:
            init_resp = client.post(
                "https://api.linkedin.com/rest/videos?action=initializeUpload",
                headers=self._headers(req.access_token),
                json={
                    "initializeUploadRequest": {
                        "owner": owner,
                        "fileSizeBytes": size,
                        "uploadCaptions": False,
                        "uploadThumbnail": False,
                    }
                },
            )
            _raise_for_http(init_resp, "LinkedIn")
            val = (init_resp.json() or {}).get("value") or {}
            video_urn = val.get("video")
            upload_token = val.get("uploadToken", "")
            instructions = val.get("uploadInstructions") or []
            if not video_urn or not instructions:
                raise SocialPublishingError("LinkedIn did not return video upload instructions.")

            etags: list[str] = []
            for part in instructions:
                start = int(part.get("firstByte", 0))
                end = int(part.get("lastByte", size - 1))
                chunk = video_bytes[start : end + 1]
                put_resp = client.put(
                    part["uploadUrl"],
                    content=chunk,
                    headers={
                        "Authorization": f"Bearer {req.access_token}",
                        "Content-Type": "application/octet-stream",
                    },
                )
                _raise_for_http(put_resp, "LinkedIn chunk upload")
                etag = put_resp.headers.get("etag") or put_resp.headers.get("ETag") or ""
                if etag:
                    etags.append(etag.strip('"'))

            fin_resp = client.post(
                "https://api.linkedin.com/rest/videos?action=finalizeUpload",
                headers=self._headers(req.access_token),
                json={
                    "finalizeUploadRequest": {
                        "video": video_urn,
                        "uploadToken": upload_token,
                        "uploadedPartIds": etags,
                    }
                },
            )
            _raise_for_http(fin_resp, "LinkedIn finalizeUpload")

            encoded_urn = urllib.parse.quote(str(video_urn), safe="")
            # LinkedIn transcodes server-side; a 30-60 s clip usually needs 20-90 s to become AVAILABLE.
            for _ in range(LINKEDIN_PROCESSING_POLLS):
                st_resp = client.get(
                    f"https://api.linkedin.com/rest/videos/{encoded_urn}",
                    headers=self._headers(req.access_token, json_body=False),
                )
                _raise_for_http(st_resp, "LinkedIn video status")
                st_data = st_resp.json() or {}
                status = str(st_data.get("status") or "").upper()
                if status == "AVAILABLE":
                    break
                if status in ("PROCESSING_FAILED", "FAILED"):
                    raise SocialPublishingError("LinkedIn video processing failed.")
                self._sleep(LINKEDIN_PROCESSING_POLL_SECONDS)
            else:
                raise SocialPublishingError("LinkedIn video processing timed out.", retryable=True)

            post_resp = client.post(
                "https://api.linkedin.com/rest/posts",
                headers=self._headers(req.access_token),
                json={
                    "author": owner,
                    "commentary": req.caption[:3000],
                    "visibility": "PUBLIC",
                    "distribution": {
                        "feedDistribution": "MAIN_FEED",
                        "targetEntities": [],
                        "thirdPartyDistributionChannels": [],
                    },
                    "content": {
                        "media": {
                            "id": video_urn,
                            "title": (req.title or "Video post")[:200],
                        }
                    },
                    "lifecycleState": "PUBLISHED",
                    "isReshareDisabledByAuthor": False,
                },
            )
            _raise_for_http(post_resp, "LinkedIn post")
            post_id = post_resp.headers.get("x-restli-id") or post_resp.headers.get("X-Restli-Id") or str(video_urn)
            return SocialPublishResult(
                platform=self.platform,
                status="PUBLISHED",
                platform_post_id=post_id,
                platform_post_url=f"https://www.linkedin.com/feed/update/{post_id}/" if post_id.startswith("urn:") else "",
            )


class FacebookPageVideoPublisher:
    """Publishes Reels/videos to a Facebook Page via the Graph API (version: META_GRAPH_API_VERSION)."""

    platform = "facebook_page"

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult:
        video_bytes = req.video_path.read_bytes()
        with httpx.Client(timeout=120.0) as client:
            start_resp = client.post(
                f"https://graph.facebook.com/{_graph()}/{req.account_id}/video_reels",
                data={"upload_phase": "start", "access_token": req.access_token},
            )
            _raise_for_http(start_resp, "Facebook Page")
            start_data = start_resp.json() or {}
            video_id = start_data.get("video_id")
            upload_url = start_data.get("upload_url") or f"https://rupload.facebook.com/video-upload/{_graph()}/{video_id}"
            if not video_id:
                raise SocialPublishingError("Facebook Page did not return a video_id.")

            up_resp = client.post(
                upload_url,
                content=video_bytes,
                headers={
                    "Authorization": f"OAuth {req.access_token}",
                    "offset": "0",
                    "file_size": str(len(video_bytes)),
                    "Content-Type": "application/octet-stream",
                },
            )
            _raise_for_http(up_resp, "Facebook upload")

            fin_resp = client.post(
                f"https://graph.facebook.com/{_graph()}/{req.account_id}/video_reels",
                data={
                    "upload_phase": "finish",
                    "video_id": str(video_id),
                    "video_state": "PUBLISHED",
                    "description": req.caption[:2200],
                    "access_token": req.access_token,
                },
            )
            _raise_for_http(fin_resp, "Facebook publish")
            return SocialPublishResult(
                platform=self.platform,
                status="PUBLISHED",
                platform_post_id=str(video_id),
                platform_post_url=f"https://www.facebook.com/reel/{video_id}",
            )


class InstagramReelsPublisher:
    """Publishes Instagram Reels via Graph API (requires publicly accessible HTTPS video_url)."""

    platform = "instagram_reels"

    def __init__(self, sleep_fn: Any = time.sleep) -> None:
        self._sleep = sleep_fn

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult:
        if not req.public_video_url or not req.public_video_url.startswith("https://"):
            raise SocialPublishingError(
                "Instagram Reels API requires a publicly accessible HTTPS video_url."
            )
        with httpx.Client(timeout=60.0) as client:
            c_resp = client.post(
                f"https://graph.facebook.com/{_graph()}/{req.account_id}/media",
                data={
                    "media_type": "REELS",
                    "video_url": req.public_video_url,
                    "caption": req.caption[:2200],
                    "share_to_feed": "true",
                    "access_token": req.access_token,
                },
            )
            _raise_for_http(c_resp, "Instagram container")
            container_id = (c_resp.json() or {}).get("id")
            if not container_id:
                raise SocialPublishingError("Instagram did not return a container id.")

            for _ in range(15):
                st_resp = client.get(
                    f"https://graph.facebook.com/{_graph()}/{container_id}",
                    params={"fields": "status_code", "access_token": req.access_token},
                )
                _raise_for_http(st_resp, "Instagram status")
                code = str((st_resp.json() or {}).get("status_code") or "").upper()
                if code == "FINISHED":
                    break
                if code == "ERROR":
                    raise SocialPublishingError("Instagram video container processing failed.")
                self._sleep(2)
            else:
                raise SocialPublishingError("Instagram container processing timed out.", retryable=True)

            pub_resp = client.post(
                f"https://graph.facebook.com/{_graph()}/{req.account_id}/media_publish",
                data={"creation_id": str(container_id), "access_token": req.access_token},
            )
            _raise_for_http(pub_resp, "Instagram publish")
            media_id = str((pub_resp.json() or {}).get("id") or container_id)
            return SocialPublishResult(
                platform=self.platform,
                status="PUBLISHED",
                platform_post_id=media_id,
            )


class TikTokVideoPublisher:
    """Publishes videos via TikTok Content Posting API v2 (FILE_UPLOAD)."""

    platform = "tiktok"

    def __init__(self, sleep_fn: Any = time.sleep) -> None:
        self._sleep = sleep_fn

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult:
        video_bytes = req.video_path.read_bytes()
        size = len(video_bytes)
        headers = {
            "Authorization": f"Bearer {req.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }
        with httpx.Client(timeout=120.0) as client:
            c_resp = client.post(
                "https://open.tiktokapis.com/v2/post/publish/creator_info/query/",
                headers=headers,
                json={},
            )
            _raise_for_http(c_resp, "TikTok creator_info")
            privacy_opts = ((c_resp.json() or {}).get("data") or {}).get("privacy_level_options") or ["SELF_ONLY"]
            privacy = "PUBLIC_TO_EVERYONE" if "PUBLIC_TO_EVERYONE" in privacy_opts else privacy_opts[0]

            init_resp = client.post(
                "https://open.tiktokapis.com/v2/post/publish/video/init/",
                headers=headers,
                json={
                    "post_info": {
                        "title": req.caption[:150],
                        "privacy_level": privacy,
                    },
                    "source_info": {
                        "source": "FILE_UPLOAD",
                        "video_size": size,
                        "chunk_size": size,
                        "total_chunk_count": 1,
                    },
                },
            )
            _raise_for_http(init_resp, "TikTok init")
            data = (init_resp.json() or {}).get("data") or {}
            publish_id = data.get("publish_id")
            upload_url = data.get("upload_url")
            if not publish_id or not upload_url:
                raise SocialPublishingError("TikTok did not return publish_id and upload_url.")

            put_resp = client.put(
                upload_url,
                content=video_bytes,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Range": f"bytes 0-{size - 1}/{size}",
                    "Content-Length": str(size),
                },
            )
            _raise_for_http(put_resp, "TikTok file upload")

            for _ in range(15):
                st_resp = client.post(
                    "https://open.tiktokapis.com/v2/post/publish/status/fetch/",
                    headers=headers,
                    json={"publish_id": publish_id},
                )
                _raise_for_http(st_resp, "TikTok status")
                st_val = str(((st_resp.json() or {}).get("data") or {}).get("status") or "").upper()
                if st_val == "PUBLISH_COMPLETE":
                    break
                if st_val in ("FAILED", "PUBLISH_FAILED"):
                    raise SocialPublishingError("TikTok publishing failed.")
                self._sleep(2)
            else:
                # The upload was accepted; TikTok may still finish publishing it. Retrying would duplicate.
                raise SocialPublishingError(
                    "TikTok accepted the upload but did not confirm publishing in time. Check the TikTok app "
                    "before posting again.",
                    retryable=False,
                    code="unconfirmed",
                )

            warnings: tuple[str, ...] = ()
            if privacy == "SELF_ONLY":
                warnings = ("TikTok app is unaudited or restricted; published with SELF_ONLY visibility.",)
            return SocialPublishResult(
                platform=self.platform,
                status="PUBLISHED",
                platform_post_id=str(publish_id),
                warnings=warnings,
            )


def _x_data(resp: httpx.Response) -> dict[str, Any]:
    """X v2 media responses wrap the payload in "data"; older responses were flat."""
    body = resp.json() or {}
    inner = body.get("data")
    return inner if isinstance(inner, dict) else body


class TwitterXVideoPublisher:
    """Publishes videos via X API v2 chunked media upload + POST /2/tweets.

    The command=INIT/APPEND/FINALIZE form of /2/media/upload is retired; the dedicated
    initialize / {id}/append / {id}/finalize endpoints replace it (STATUS is still a GET on /2/media/upload).
    Docs: https://docs.x.com/x-api/media/quickstart/media-upload-chunked
    """

    platform = "twitter_x"

    def __init__(self, sleep_fn: Any = time.sleep) -> None:
        self._sleep = sleep_fn

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult:
        video_bytes = req.video_path.read_bytes()
        size = len(video_bytes)
        auth_header = {"Authorization": f"Bearer {req.access_token}"}
        chunk_size = 4 * 1024 * 1024
        base = "https://api.x.com/2/media/upload"

        with httpx.Client(timeout=120.0) as client:
            init_resp = client.post(
                f"{base}/initialize",
                headers={**auth_header, "Content-Type": "application/json"},
                json={"media_type": "video/mp4", "total_bytes": size, "media_category": "tweet_video"},
            )
            _raise_for_http(init_resp, "X media initialize")
            init_json = _x_data(init_resp)
            media_id = str(init_json.get("id") or init_json.get("media_id_string") or init_json.get("media_id") or "")
            if not media_id:
                raise SocialPublishingError("X media initialize did not return a media id.")

            for idx, offset in enumerate(range(0, size, chunk_size)):
                part = video_bytes[offset : offset + chunk_size]
                app_resp = client.post(
                    f"{base}/{media_id}/append",
                    headers=auth_header,
                    data={"segment_index": str(idx)},
                    files={"media": ("chunk.mp4", part, "application/octet-stream")},
                )
                _raise_for_http(app_resp, "X media append")

            fin_resp = client.post(f"{base}/{media_id}/finalize", headers=auth_header)
            _raise_for_http(fin_resp, "X media finalize")
            proc_info = _x_data(fin_resp).get("processing_info") or {}
            state = str(proc_info.get("state") or "succeeded").lower()

            for _ in range(15):
                if state == "succeeded":
                    break
                if state == "failed":
                    raise SocialPublishingError("X video processing failed.")
                wait_s = min(5, max(1, int(proc_info.get("check_after_secs", 2))))
                self._sleep(wait_s)
                st_resp = client.get(
                    "https://api.x.com/2/media/upload",
                    headers=auth_header,
                    params={"command": "STATUS", "media_id": media_id},
                )
                _raise_for_http(st_resp, "X media STATUS")
                proc_info = _x_data(st_resp).get("processing_info") or {}
                state = str(proc_info.get("state") or "").lower()
            else:
                raise SocialPublishingError("X video processing timed out.", retryable=True)

            tw_resp = client.post(
                "https://api.x.com/2/tweets",
                headers={**auth_header, "Content-Type": "application/json"},
                json={"text": req.caption[:280], "media": {"media_ids": [media_id]}},
            )
            _raise_for_http(tw_resp, "X tweet")
            tweet_id = str(((tw_resp.json() or {}).get("data") or {}).get("id") or media_id)
            return SocialPublishResult(
                platform=self.platform,
                status="PUBLISHED",
                platform_post_id=tweet_id,
                platform_post_url=f"https://x.com/i/web/status/{tweet_id}",
            )


class SnapchatManualPublisher:
    """Snapchat has no public headless organic publishing API; provides manual fallback."""

    platform = "snapchat"

    def publish_video(self, req: SocialPublishRequest) -> SocialPublishResult:
        return SocialPublishResult(
            platform=self.platform,
            status="MANUAL_REQUIRED",
            manual_instructions=(
                "Snapchat does not offer a public headless organic publishing API (Marketing API is Ads-only "
                "and Creative Kit requires interactive mobile app confirmation). Download the MP4 from Video Studio "
                "and upload it manually via Snapchat Public Profile / Web Creator Studio."
            ),
        )


def get_publisher(platform: str) -> Any:
    if platform in ("linkedin_personal", "linkedin_organization"):
        return LinkedInVideoPublisher(platform=platform)
    if platform == "facebook_page":
        return FacebookPageVideoPublisher()
    if platform == "instagram_reels":
        return InstagramReelsPublisher()
    if platform == "tiktok":
        return TikTokVideoPublisher()
    if platform == "twitter_x":
        return TwitterXVideoPublisher()
    if platform == "snapchat":
        return SnapchatManualPublisher()
    raise SocialPublishingError(f"Unsupported platform: {platform}")
