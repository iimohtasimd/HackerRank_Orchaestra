# setup_corpus.py
# Run this ONCE before main.py to scrape and build your corpus
# Usage: python setup_corpus.py

import os
import time
import trafilatura
from trafilatura.sitemaps import sitemap_search
from trafilatura.spider import focused_crawler

# ─────────────────────────────────────────────────────────────
# TARGET SITES
# ─────────────────────────────────────────────────────────────
SITES = {
    "hackerrank": [
        "https://support.hackerrank.com/hc/en-us",
    ],
    "claude": [
        "https://support.claude.com/en/",
    ],
    "visa": [
        "https://www.visa.co.in/support.html",
        "https://www.visa.co.in/support/consumer/security.html",
        "https://www.visa.co.in/support/consumer/visa-card-benefits.html",
    ],
}

CORPUS_DIR = "data/corpus"
os.makedirs(CORPUS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# SCRAPER
# ─────────────────────────────────────────────────────────────
def scrape_url(url: str) -> str:
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return ""
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
        return text or ""
    except Exception as e:
        print(f"    ⚠️  Failed to scrape {url}: {e}")
        return ""


def discover_urls(base_url: str, max_urls: int = 30) -> list:
    """Try sitemap first, then crawl."""
    try:
        urls = sitemap_search(base_url)
        if urls:
            print(f"    📍 Found {len(urls)} URLs via sitemap")
            return list(urls)[:max_urls]
    except Exception:
        pass

    try:
        to_visit, visited = focused_crawler(base_url, max_seen_urls=max_urls)
        all_urls = list(to_visit) + list(visited)
        print(f"    🕷️  Crawled {len(all_urls)} URLs")
        return all_urls[:max_urls]
    except Exception:
        pass

    return [base_url]


def scrape_site(domain: str, seed_urls: list):
    print(f"\n🌐  Scraping: {domain}")
    all_text = []

    for seed in seed_urls:
        print(f"  🔍  Discovering from: {seed}")
        urls = discover_urls(seed, max_urls=40)

        for url in urls:
            print(f"    ↳ {url[:80]}")
            text = scrape_url(url)
            if text and len(text.strip()) > 100:
                all_text.append(f"[SOURCE: {url}]\n{text}")
            time.sleep(0.5)   # be polite

    if all_text:
        combined = "\n\n" + "="*60 + "\n\n".join(all_text)
        out_path = os.path.join(CORPUS_DIR, f"{domain}.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(combined)
        print(f"  ✅  Saved {len(all_text)} pages → {out_path}")
    else:
        print(f"  ❌  No content scraped for {domain}")


# ─────────────────────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀  Starting corpus scrape...\n")
    for domain, urls in SITES.items():
        scrape_site(domain, urls)

    files = os.listdir(CORPUS_DIR)
    print(f"\n🎉  Done! {len(files)} corpus files in {CORPUS_DIR}/")
    for f in files:
        size = os.path.getsize(os.path.join(CORPUS_DIR, f))
        print(f"   {f}  ({size // 1024} KB)")