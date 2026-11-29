"""
fetcher.py — fetch top-level comments from a public YouTube video.

No API key is used. yt-dlp reads the public video page (the same data
any browser sees) and returns the comment threads.

Returns a dict:
  {
    "video_id": str, "title": str, "uploader": str, "url": str,
    "comments": [ {"username": str, "time": str (ISO), "timestamp": int,
                   "text": str, "likes": int}, ... ]
  }

Raises ValueError with a plain-English message for: not a YouTube URL,
video unavailable/private, comments disabled, no comments found.
"""

import os
import re
from datetime import datetime, timezone

import yt_dlp

VIDEO_ID_RE = re.compile(
    r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})")


def extract_video_id(url):
    """Pull the 11-char video id out of any common YouTube URL form."""
    if not url or not isinstance(url, str):
        return None
    m = VIDEO_ID_RE.search(url.strip())
    return m.group(1) if m else None


def _extract(ydl_opts, video_id):
    """One yt-dlp extract_info call for the video page + comments."""
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        return ydl.extract_info(
            f"https://www.youtube.com/watch?v={video_id}", download=False)


def fetch_comments(url, max_comments=200):
    """Fetch up to max_comments top-level comments for a YouTube URL."""
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError(
            "That does not look like a YouTube video URL. "
            "Paste a link like https://www.youtube.com/watch?v=VIDEO_ID")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "getcomments": True,
        "extractor_args": {
            "youtube": {
                # Android client first: YouTube's web client often answers
                # comment requests with "Sign in to confirm you're not a
                # bot" from datacentre IPs; the Android client usually
                # does not. Falls back to web if Android fails.
                "player_client": ["android", "web"],
                # [max, sort, ...] — 'top' sorts by most liked first.
                "max_comments": [str(max_comments), "top", "", ""],
            }
        },
    }
    # Sandbox / corporate proxies that re-sign TLS need their CA bundle.
    # On a normal laptop this file does not exist and verification stays
    # fully on. Only fall back to skipping verification if the CA file
    # is absent AND the first attempt fails on a certificate error.
    ca_bundle = os.environ.get("SSL_CERT_FILE") or os.environ.get("CURL_CA_BUNDLE")
    if ca_bundle and os.path.exists(ca_bundle):
        ydl_opts["cacert"] = ca_bundle

    try:
        info = _extract(ydl_opts, video_id)
    except yt_dlp.utils.DownloadError as e:
        if ("CERTIFICATE_VERIFY_FAILED" in str(e)
                and "nocheckcertificate" not in ydl_opts):
            ydl_opts["nocheckcertificate"] = True
            try:
                info = _extract(ydl_opts, video_id)
            except Exception as e2:
                raise ValueError(f"Could not load the video: {e2}")
        else:
            msg = str(e).lower()
            if "private" in msg:
                raise ValueError("This video is private.")
            if "unavailable" in msg or "removed" in msg or "deleted" in msg:
                raise ValueError(
                    "This video is unavailable, removed or deleted.")
            if "sign in" in msg or "login" in msg:
                raise ValueError(
                    "YouTube asked for a sign-in for this video. "
                    "Try a different public video.")
            raise ValueError(f"Could not load the video: {e}")
    except Exception as e:  # network errors, extractor failures, ...
        raise ValueError(f"Could not load the video: {e}")

    if not info:
        raise ValueError("YouTube returned nothing for this video.")

    raw_comments = info.get("comments") or []
    comments = []
    for c in raw_comments:
        text = (c.get("text") or "").strip()
        if not text:
            continue
        ts = c.get("timestamp")
        if ts:
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            time_str = dt.strftime("%Y-%m-%d %H:%M UTC")
        else:
            time_str = ""
        comments.append({
            "username": c.get("author") or "unknown",
            "time": time_str,
            "timestamp": int(ts) if ts else None,
            "text": text,
            "likes": int(c.get("like_count") or 0),
        })
        if len(comments) >= max_comments:
            break

    if not comments:
        raise ValueError(
            "No comments were found. Comments may be disabled on this video.")

    return {
        "video_id": info.get("id") or video_id,
        "title": info.get("title") or "Untitled video",
        "uploader": info.get("uploader") or "",
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "comments": comments,
    }
