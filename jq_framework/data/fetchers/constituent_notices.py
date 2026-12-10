"""Archive public CSI announcements as evidence for historical membership research."""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import tempfile
from contextlib import nullcontext
from datetime import date
from itertools import chain
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import requests

from jq_framework.data.fetchers.constituent_history import CSI_INDEX_CODES

CSI_SEARCH_URL = "https://www.csindex.com.cn/csindex-home/search/search-content"
CSI_NOTICE_URL = "https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById"
INDEX_NAMES = {"csi300": "沪深300", "csi500": "中证500", "csi1000": "中证1000"}


def search_notices(index_name, session):
    """Include joint periodic reviews whose headlines omit the target index."""
    rows = {}
    for term in (INDEX_NAMES[index_name], "沪深300和中证香港100"):
        page = 1
        while True:
            response = session.get(CSI_SEARCH_URL, params={
                "lang": "cn", "searchInput": term, "pageNum": page, "pageSize": 100,
                "sortField": "date", "dateRange": "all", "contentType": "announcement",
            }, timeout=30)
            response.raise_for_status()
            payload = response.json()
            batch = payload["data"]
            for row in batch:
                title = re.sub(r"<[^>]+>", "", row["headline"])
                if "调整" in title and ("样本" in title or "定期调整结果" in title):
                    rows[int(row["id"])] = row
            if page * 100 >= int(payload["total"]):
                break
            if not batch:
                raise ValueError(f"中证公告搜索分页不完整: {term}, page={page}")
            page += 1
    return [rows[key] for key in sorted(rows)]


def _implementation(content):
    text = re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", " ", content or "")))
    match = re.search(
        r"(?:自|于)(\d{4})年(\d{1,2})月(\d{1,2})日(收市后|收盘后|盘后)?"
        r"(?:起|正式生效|生效|调整)", text)
    if not match:
        return None, None
    y, m, d, close = match.groups()
    return date(int(y), int(m), int(d)), "after_close" if close else "on_date"


def extract_attachment_urls(detail):
    urls = [e["fileUrl"] for e in detail.get("enclosureList") or [] if e.get("fileUrl")]
    urls += re.findall(r"""href=["']([^"']+)["']""", html.unescape(detail.get("content") or ""),
                       flags=re.IGNORECASE)
    return list(dict.fromkeys(urljoin("https://www.csindex.com.cn/", u) for u in urls
                              if unquote(urlsplit(u).path).lower().endswith((".xls", ".xlsx", ".pdf"))))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _store(directory, chunks, suffix):
    """Content-addressed, atomic no-clobber publication on the same filesystem."""
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        try:
            for chunk in chunks:
                tmp.write(chunk)
                digest.update(chunk)
            tmp.flush()
            path = directory / (digest.hexdigest() + suffix)
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                if _sha256(path) != digest.hexdigest():
                    raise ValueError(f"已归档文件哈希异常: {path}")
        finally:
            os.unlink(tmp.name)
    return path


def _store_json(directory, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True).encode()
    return _store(directory, (data,), ".json")


def _attachment(session, directory, url):
    suffix = Path(unquote(urlsplit(url).path)).suffix.lower()
    signatures = {".pdf": b"%PDF-", ".xls": bytes.fromhex("d0cf11e0"), ".xlsx": b"PK\x03\x04"}
    with session.get(url, timeout=45, stream=True) as response:
        response.raise_for_status()
        chunks = response.iter_content(64 * 1024)
        first = next(chunks, b"")
        if not first.startswith(signatures[suffix]):
            raise ValueError(f"附件内容与 {suffix} 格式不匹配")
        return _store(directory, chain([first], chunks), suffix)


def download_notices(index_name, output_dir, start=None, end=None, session=None, metadata_only=False):
    """Archive candidates by publication date, including withdrawals and failed attachments."""
    if start and end and start > end:
        raise ValueError("公告日期起点晚于终点")
    root = Path(output_dir) / index_name / "official_notices"
    # Earlier archives store their file paths relative to the original working directory.
    old_manifest = root / "manifest.json"
    archived = {}
    if old_manifest.is_file() and not metadata_only:
        for row in json.loads(old_manifest.read_text(encoding="utf-8")):
            for entry in row["files"]:
                path = root / str(int(row["notice_id"])) / Path(entry["path"]).name
                archived[(row["notice_id"], entry["url"])] = (path, entry["sha256"])
    records = []
    with requests.Session() if session is None else nullcontext(session) as client:
        for row in search_notices(index_name, client):
            published = row["itemDate"]
            if (start and published < start) or (end and published > end):
                continue
            notice_id = int(row["id"])
            directory = root / str(notice_id)
            record = {"notice_id": notice_id, "published_date": published, "files": [],
                      "detail_url": f"{CSI_NOTICE_URL}?id={notice_id}",
                      "title": re.sub(r"<[^>]+>", "", row["headline"])}
            records.append(record)
            try:
                response = client.get(CSI_NOTICE_URL, params={"id": notice_id}, timeout=30)
                response.raise_for_status()
                detail = response.json()["data"]
                if not isinstance(detail, dict) or not {"title", "content"} <= detail.keys():
                    raise ValueError(f"公告正文缺失: {notice_id}")
                path = _store_json(directory, detail)
            except (requests.RequestException, KeyError, ValueError) as exc:
                candidates = list(directory.glob("*.json"))
                if len(candidates) != 1:
                    record["error"] = str(exc)
                    continue
                path = candidates[0]
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != path.stem:
                    raise ValueError(f"已归档正文哈希异常: {path}")
                detail = json.loads(data)
                record["detail_fetch_error"] = str(exc)
            stated_date, timing = _implementation(detail["content"])
            record.update(title=detail["title"], detail_path=str(path.relative_to(root)),
                          stated_date=str(stated_date) if stated_date else None, timing=timing)
            for url in extract_attachment_urls(detail):
                entry = {"url": url}
                if not metadata_only:
                    try:
                        path = _attachment(client, directory, url)
                        entry.update(path=str(path.relative_to(root)), sha256=path.stem)
                    except (requests.RequestException, ValueError) as exc:
                        saved = archived.get((str(notice_id), url))
                        if saved and saved[0].is_file():
                            path, expected = saved
                            if _sha256(path) != expected:
                                raise ValueError(f"已归档文件哈希异常: {path}")
                            entry.update(path=str(path.relative_to(root)), sha256=expected,
                                         fetch_error=str(exc), source="archived_copy")
                        else:
                            entry["error"] = str(exc)
                record["files"].append(entry)
    manifest = _store_json(root / "manifests", {"index_code": CSI_INDEX_CODES[index_name],
                           "publication_start": start, "publication_end": end,
                           "metadata_only": metadata_only, "notices": records})
    return records, manifest
