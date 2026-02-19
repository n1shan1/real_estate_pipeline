from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import requests
from bs4 import BeautifulSoup

LOGGER = logging.getLogger(__name__)

DEFAULT_URL_TEMPLATE = "https://www.realtor.com/realestateandhomes-search/New-York_NY/pg-{page}"


@dataclass
class ListingRaw:
    location: str | None
    price: float | None
    area_sqft: float | None
    bedrooms: float | None
    bathrooms: float | None
    source_url: str


class PageCache:
    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> str | None:
        if not self.enabled:
            return None
        path = self.cache_dir / f"{key}.html"
        if path.exists():
            return path.read_text(encoding="utf-8", errors="ignore")
        return None

    def set(self, key: str, content: str) -> None:
        if not self.enabled:
            return
        path = self.cache_dir / f"{key}.html"
        path.write_text(content, encoding="utf-8")


def _sanitize_number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^0-9.]", "", value)
        if cleaned:
            try:
                return float(cleaned)
            except ValueError:
                return None
    return None


def _safe_get(mapping: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def _extract_location(item: dict[str, Any]) -> str | None:
    address = _safe_get(item, ["address", "location"])
    if isinstance(address, dict):
        parts = []
        for key in ("streetAddress", "addressLocality", "addressRegion", "postalCode"):
            val = address.get(key)
            if val:
                parts.append(str(val))
        if parts:
            return ", ".join(parts)
    if isinstance(address, str):
        return address

    for key in ("city", "state", "postal_code", "line", "address"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _listing_candidate(item: dict[str, Any]) -> bool:
    keys = set(item.keys())
    price_like = {"price", "list_price", "unformattedPrice"}
    size_like = {"sqft", "lot_sqft", "area", "livingArea"}
    room_like = {"beds", "bedrooms", "baths", "bathrooms"}
    return bool(keys & price_like) and bool(keys & (size_like | room_like))


def _normalize_candidate(item: dict[str, Any], source_url: str) -> ListingRaw | None:
    price = _sanitize_number(_safe_get(item, ["price", "list_price", "unformattedPrice"]))
    area = _sanitize_number(_safe_get(item, ["sqft", "livingArea", "area", "building_size"]))
    beds = _sanitize_number(_safe_get(item, ["beds", "bedrooms"]))
    baths = _sanitize_number(_safe_get(item, ["baths", "bathrooms"]))
    location = _extract_location(item)

    if all(v is None for v in (price, area, beds, baths)):
        return None

    return ListingRaw(
        location=location,
        price=price,
        area_sqft=area,
        bedrooms=beds,
        bathrooms=baths,
        source_url=source_url,
    )


def _walk_json(node: Any) -> Iterable[dict[str, Any]]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_json(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_json(value)


def extract_listings_from_html(html: str, source_url: str) -> list[ListingRaw]:
    soup = BeautifulSoup(html, "html.parser")
    listings: list[ListingRaw] = []
    seen: set[tuple[str | None, float | None, float | None, float | None, float | None]] = set()

    for script in soup.find_all("script"):
        raw = script.string or script.text
        if not raw:
            continue

        candidates: list[Any] = []
        if "application/ld+json" in (script.get("type") or ""):
            candidates.append(raw)
        elif "__NEXT_DATA__" in raw or "list_price" in raw or "unformattedPrice" in raw:
            matches = re.findall(r"\{.*\}", raw, flags=re.DOTALL)
            if matches:
                candidates.extend(matches[-3:])
            else:
                candidates.append(raw)

        for blob in candidates:
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                continue

            for obj in _walk_json(parsed):
                if not _listing_candidate(obj):
                    continue
                listing = _normalize_candidate(obj, source_url)
                if listing is None:
                    continue
                dedupe_key = (
                    listing.location,
                    listing.price,
                    listing.area_sqft,
                    listing.bedrooms,
                    listing.bathrooms,
                )
                if dedupe_key not in seen:
                    seen.add(dedupe_key)
                    listings.append(listing)

    return listings


def fetch_page(session: requests.Session, url: str, timeout: int, retries: int) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/121.0.0.0 Safari/537.36"
        )
    }
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, timeout=timeout, headers=headers)
            response.raise_for_status()
            return response.text
        except Exception as exc:
            last_error = exc
            backoff = 1.0 * attempt
            LOGGER.warning("Request failed (attempt %d/%d) for %s: %s", attempt, retries, url, exc)
            time.sleep(backoff)

    raise RuntimeError(f"Failed to fetch {url} after {retries} retries") from last_error


def scrape_listings(
    url_template: str,
    max_pages: int,
    min_listings: int,
    timeout: int,
    retries: int,
    cache_dir: Path,
    use_cache: bool,
    throttle_sec: float,
) -> list[ListingRaw]:
    cache = PageCache(cache_dir=cache_dir, enabled=use_cache)
    listings: list[ListingRaw] = []

    with requests.Session() as session:
        for page in range(1, max_pages + 1):
            url = url_template.format(page=page)
            cache_key = f"page_{page}"
            html = cache.get(cache_key)
            if html is None:
                LOGGER.info("Fetching page %d: %s", page, url)
                try:
                    html = fetch_page(session, url, timeout=timeout, retries=retries)
                except Exception:
                    LOGGER.exception("Skipping page %d due to repeated failures", page)
                    continue
                cache.set(cache_key, html)
                if throttle_sec > 0:
                    time.sleep(throttle_sec)
            else:
                LOGGER.info("Loaded page %d from cache", page)

            page_listings = extract_listings_from_html(html, source_url=url)
            listings.extend(page_listings)
            LOGGER.info(
                "Page %d extracted %d listings; total=%d",
                page,
                len(page_listings),
                len(listings),
            )

            if len(listings) >= min_listings:
                break

    return listings[:min_listings] if len(listings) > min_listings else listings


def save_raw_json(listings: list[ListingRaw], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(item) for item in listings]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Saved %d raw listings to %s", len(payload), output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scrape real estate listings into raw JSON")
    parser.add_argument("--url-template", default=DEFAULT_URL_TEMPLATE)
    parser.add_argument("--max-pages", type=int, default=80)
    parser.add_argument("--min-listings", type=int, default=500)
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--throttle-sec", type=float, default=0.2)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/cache"))
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/raw_listings.json"))
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--profile", action="store_true", help="Enable cProfile")
    return parser


def run(args: argparse.Namespace) -> None:
    listings = scrape_listings(
        url_template=args.url_template,
        max_pages=args.max_pages,
        min_listings=args.min_listings,
        timeout=args.timeout,
        retries=args.retries,
        cache_dir=args.cache_dir,
        use_cache=not args.disable_cache,
        throttle_sec=args.throttle_sec,
    )
    if len(listings) < args.min_listings:
        LOGGER.warning(
            "Collected %d listings, below requested minimum %d. Increase max-pages or adjust selector/source.",
            len(listings),
            args.min_listings,
        )
    save_raw_json(listings, args.output)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    if args.profile:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
        run(args)
        profiler.disable()
        profiler.dump_stats("artifacts/scraper.profile")
        LOGGER.info("Saved profile to artifacts/scraper.profile")
    else:
        run(args)


if __name__ == "__main__":
    main()
