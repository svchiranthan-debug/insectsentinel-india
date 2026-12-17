#!/usr/bin/env python3
"""
scripts/curate_vespa_pinned_specimens.py

Find authentic, properly licensed Vespa velutina photographs specifically matching:
- pinned/dead specimens
- dorsal/planar view
- horizontally spread wings
- light/white/beige/neutral background
- full insect visible
"""

import urllib.request
import json
import ssl
import certifi
import re

ctx = ssl.create_default_context(cafile=certifi.where())

def search_wikimedia():
    print("=== Searching Wikimedia Commons ===")
    url = "https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch=Vespa+velutina&gsrnamespace=6&gsrlimit=50&prop=imageinfo&iiprop=url|extmetadata&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "InsectSentinelResearch/1.0"})
    with urllib.request.urlopen(req, context=ctx) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    results = []
    for pid, page in pages.items():
        title = page.get("title", "")
        ii = page.get("imageinfo", [{}])[0]
        iurl = ii.get("url")
        meta = ii.get("extmetadata", {})
        license_name = meta.get("LicenseShortName", {}).get("value", "Unknown")
        artist = meta.get("Artist", {}).get("value", "Unknown")
        desc = meta.get("ImageDescription", {}).get("value", "")
        if iurl and any(ext in iurl.lower() for ext in [".jpg", ".jpeg", ".png"]):
            results.append({
                "title": title,
                "url": iurl,
                "license": license_name,
                "artist": artist,
                "desc": desc
            })
    print(f"Retrieved {len(results)} candidate files from Wikimedia Commons.")
    return results

def search_inaturalist():
    print("\n=== Searching iNaturalist Open Data ===")
    # Search iNaturalist API for Vespa velutina observations
    # taxon_id for Vespa velutina is 119019
    # We look for photos with term_id or keywords like dead, specimen, white background
    url = "https://api.inaturalist.org/v1/observations?taxon_id=119019&quality_grade=research&photos=true&per_page=100&order_by=votes"
    req = urllib.request.Request(url, headers={"User-Agent": "InsectSentinelResearch/1.0"})
    with urllib.request.urlopen(req, context=ctx) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    obs = data.get("results", [])
    print(f"Retrieved {len(obs)} research-grade Vespa velutina observations from iNaturalist.")
    candidates = []
    for o in obs:
        desc = (o.get("description") or "").lower()
        photos = o.get("photos", [])
        user = o.get("user", {}).get("login", "Unknown")
        license_code = o.get("license_code", "cc-by")
        for p in photos:
            purl = p.get("url", "")
            # convert square/medium to large or original
            large_url = purl.replace("square.", "large.").replace("medium.", "large.")
            candidates.append({
                "obs_id": o.get("id"),
                "url": large_url,
                "license": license_code,
                "user": user,
                "desc": desc
            })
    print(f"Extracted {len(candidates)} photo candidates from iNaturalist.")
    return candidates

if __name__ == "__main__":
    wm_res = search_wikimedia()
    for r in wm_res:
        t = r["title"].lower()
        d = r["desc"].lower()
        if any(k in t or k in d for k in ["dorsal", "pinned", "specimen", "museum", "descouens", "collection", "velutina"]):
            print("WM MATCH:", r["title"], "| License:", r["license"], "| URL:", r["url"])
            
    inat_res = search_inaturalist()
    for c in inat_res[:20]:
        print("INAT:", c["obs_id"], c["user"], c["license"], c["url"])
