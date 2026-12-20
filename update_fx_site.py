import datetime as dt
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo

JST = ZoneInfo("Asia/Tokyo")
# update_fx_site.py をリポジトリ直下に配置する前提（scripts/ 配下なら .parent.parent に変更）
ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
HISTORY_DIR = DOCS / "history"

PAIRS = ["USD/JPY", "EUR/JPY", "EUR/USD", "GBP/JPY"]
RSS_FEEDS = [
    ("Investing.com", "https://www.investing.com/rss/news_1.rss"),
    ("ActionForex", "https://www.actionforex.com/feed"),
    ("ForexCrunch", "https://www.forexcrunch.com/feed"),
]

HIGH_IMPACT_KEYWORDS = [
    "fomc", "fed", "powell", "cpi", "nfp", "nonfarm", "payroll",
    "boj", "ueda", "ecb", "lagarde", "rate hike", "rate cut",
    "intervention", "geopolitical", "war", "sanction", "emergency",
]
CAUTION_KEYWORDS = [
    "inflation", "gdp", "pmi", "retail sales", "treasury", "yield",
    "volatility", "tariff", "speech", "hawkish", "dovish",
]


def fetch_rss_items(limit_per_feed: int = 8) -> list[dict]:
    items = []
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; FXNewsBot/1.0; +https://github.com/)",
        "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    }
    for source, url in RSS_FEEDS:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            for elem in root.findall(".//item")[:limit_per_feed]:
                title = (elem.findtext("title") or "").strip()
                link = (elem.findtext("link") or "").strip()
                pub = (elem.findtext("pubDate") or "").strip()
                if title:
                    items.append({"source": source, "title": title, "link": link, "pub": pub})
        except Exception as e:
            print(f"[WARN] RSS fetch failed ({source}): {e}")
    return items


def list_gemini_models(api_key: str) -> list[str]:
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = []
        for m in data.get("models", []):
            methods = m.get("supportedGenerationMethods", [])
            name = m.get("name", "").replace("models/", "")
            if "generateContent" in methods and "gemini" in name:
                models.append(name)
        return models
    except Exception as e:
        print(f"[WARN] ListModels failed: {e}")
        return []


def call_gemini_with_retry(prompt: str, max_retries: int = 3) -> dict | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    candidates = [m for m in [env_model, "gemini-2.5-flash", "gemini-2.0-flash"] if m]
    for m in list_gemini_models(api_key):
        if m not in candidates:
            candidates.append(m)

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    body = json.dumps(payload).encode("utf-8")

    for model in candidates[:4]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    parsed["_model"] = model
                    return parsed
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    print(f"[WARN] Gemini 404 for model={model}, trying next candidate")
                    break
                wait = 2 ** attempt
                print(f
