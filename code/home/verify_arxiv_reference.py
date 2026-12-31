from __future__ import annotations

import json
import ssl
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


ARXIV_ID = "2609.08818"
OUTPUT = Path(__file__).resolve().parent / "arxiv_2609_08818.json"
ATOM = "{http://www.w3.org/2005/Atom}"


def main():
    url = f"https://export.arxiv.org/api/query?id_list={ARXIV_ID}"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "mmADL-reference-audit/1.0"},
    )
    with urllib.request.urlopen(
        request,
        timeout=45,
        context=ssl.create_default_context(),
    ) as response:
        payload = response.read()
    root = ET.fromstring(payload)
    entry = root.find(f"{ATOM}entry")
    if entry is None:
        raise ValueError("arXiv response contains no entry")
    title = " ".join(entry.findtext(f"{ATOM}title", "").split())
    authors = [
        " ".join(author.findtext(f"{ATOM}name", "").split())
        for author in entry.findall(f"{ATOM}author")
    ]
    report = {
        "arxiv_id": ARXIV_ID,
        "title": title,
        "authors": authors,
        "published": entry.findtext(f"{ATOM}published", ""),
        "updated": entry.findtext(f"{ATOM}updated", ""),
        "arxiv_url": f"https://arxiv.org/abs/{ARXIV_ID}",
        "doi": f"10.48550/arXiv.{ARXIV_ID}",
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
