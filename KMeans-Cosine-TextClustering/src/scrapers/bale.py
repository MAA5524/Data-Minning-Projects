"""Async scraper for public Bale channels (https://ble.ir/{channel_id})."""

from __future__ import annotations

import re

import httpx
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fa-IR,fa;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _clean_channel_id(channel_id: str) -> str:
    cleaned = channel_id.strip().lstrip("@")
    cleaned = re.sub(r"^https?://(?:www\.)?ble\.ir/", "", cleaned, flags=re.I)
    cleaned = cleaned.split("/")[0].split("?")[0].strip()
    if not cleaned:
        raise ValueError("شناسه کانال بله نامعتبر است.")
    return cleaned


async def scrape_bale_channel(
    channel_id: str,
    limit: int = 30,
    timeout: float = 15.0,
) -> list[str]:
    """Fetch recent text posts from a public Bale channel web preview.

    Args:
        channel_id: Public channel username (e.g. ``iribnews`` or ``@iribnews``).
        limit: Maximum number of text posts to return.
        timeout: HTTP request timeout in seconds.

    Returns:
        List of extracted Persian/English post texts.

    Raises:
        ValueError: For invalid channel IDs.
        RuntimeError: When the channel cannot be reached or parsed.
    """
    channel = _clean_channel_id(channel_id)
    url = f"https://ble.ir/{channel}"

    try:
        async with httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
            timeout=timeout,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise RuntimeError(
            f"مهلت اتصال به کانال بله ({channel}) به پایان رسید."
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"کانال بله ({channel}) با خطای HTTP {exc.response.status_code} مواجه شد."
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"خطا در برقراری ارتباط با بله برای کانال ({channel}): {exc}"
        ) from exc

    soup = BeautifulSoup(response.text, "html.parser")
    selectors = [
        "[class*='message_text']",
        "[class*='post-text']",
        "[class*='MessageText']",
        ".text-content",
        "article p",
    ]

    posts: list[str] = []
    seen: set[str] = set()
    for selector in selectors:
        elements = soup.select(selector)
        if not elements:
            continue
        for el in elements:
            text = el.get_text(separator=" ", strip=True)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) >= 15 and text not in seen:
                seen.add(text)
                posts.append(text)
        if posts:
            break

    if not posts:
        raise RuntimeError(
            f"هیچ پست متنی عمومی از کانال بله ({channel}) یافت نشد. "
            "ممکن است کانال خصوصی باشد، صفحه با جاوااسکریپت رندر شود یا دسترسی محدود باشد."
        )

    return posts[-limit:] if len(posts) > limit else posts
