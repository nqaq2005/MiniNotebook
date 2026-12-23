import ipaddress
import logging
import re
import socket
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from src import __version__
from src.config import settings
from src.models.schemas import PaperMetadata

logger = logging.getLogger(__name__)


class ArxivFetcher:
    """
    Fetches research paper metadata and PDFs from ArXiv, OpenAlex, and Semantic Scholar.
    Includes automatic multi-source fallback: if export.arxiv.org rate-limits (HTTP 429/503),
    transparently falls back to OpenAlex API and then Semantic Scholar API.
    """

    OPENALEX_API_URL = "https://api.openalex.org/works"
    OPENALEX_MAILTO = "research-assistant@example.org"
    SEMANTIC_SCHOLAR_API_URL = "https://api.semanticscholar.org/graph/v1/paper"
    ARXIV_ID_REGEX = re.compile(
        r"^(?:(?:https?://(?:(?:export|ar5iv(?:\.labs)?)\.)?arxiv\.org/(?:abs|pdf|html)/)|(?:https?://ar5iv\.org/(?:abs|pdf|html)/)|(?:arxiv:))?((?:\d{4}\.\d{4,5})|(?:[a-zA-Z\-]+(?:\.[a-zA-Z]{2})?/\d{7}))(?:v\d+)?(?:\.pdf|\.html)?$",
        re.IGNORECASE,
    )
    USER_AGENT = f"MiniNotebook/{__version__} (mailto:research-assistant@example.org)"

    def __init__(self, download_dir: Optional[Path] = None):
        self._explicit_download_dir = download_dir
        self._oa_fallbacks: Dict[str, str] = {}
        self.download_dir.mkdir(parents=True, exist_ok=True)

    @property
    def download_dir(self) -> Path:
        p = self._explicit_download_dir or settings.raw_pdf_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @staticmethod
    def normalize_arxiv_id(raw_id: str) -> str:
        """Strip URL prefix and version suffix (e.g., 'https://arxiv.org/abs/2305.14314v2' -> '2305.14314', 'hep-th/9901001v1' -> 'hep-th/9901001')."""
        cleaned = raw_id.strip()
        cleaned = re.sub(
            r"^(?:https?://(?:(?:export|ar5iv(?:\.labs)?)\.)?arxiv\.org/(?:abs|pdf|html)/|https?://ar5iv\.org/(?:abs|pdf|html)/|arxiv:)",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        lower = cleaned.lower()
        if lower.endswith(".pdf"):
            cleaned = cleaned[:-4]
        elif lower.endswith(".html"):
            cleaned = cleaned[:-5]
        cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    @classmethod
    def extract_arxiv_id_from_work(cls, work: Dict) -> Optional[str]:
        """Extract normalized ArXiv ID from an OpenAlex work record if available."""
        doi = (work.get("doi") or "").strip()
        if "10.48550/arxiv." in doi.lower():
            raw_id = doi.lower().split("10.48550/arxiv.")[-1]
            return cls.normalize_arxiv_id(raw_id)

        ids_dict = work.get("ids") or {}
        for val in ids_dict.values():
            if isinstance(val, str) and "arxiv.org" in val:
                return cls.normalize_arxiv_id(val)

        for loc in work.get("locations") or []:
            landing = (loc.get("landing_page_url") or "")
            pdf_u = (loc.get("pdf_url") or "")
            for url_candidate in (landing, pdf_u):
                if "arxiv.org/" in url_candidate:
                    return cls.normalize_arxiv_id(url_candidate)
        return None

    @staticmethod
    def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
        """Reconstruct plain-text abstract from OpenAlex abstract_inverted_index."""
        if not inverted_index:
            return ""
        pos_to_word: Dict[int, str] = {}
        for word, positions in inverted_index.items():
            for pos in positions:
                pos_to_word[pos] = word
        if not pos_to_word:
            return ""
        return " ".join(pos_to_word[idx] for idx in sorted(pos_to_word.keys()))

    def search_papers(self, query: str, max_results: int = 5) -> List[PaperMetadata]:
        """
        Search ArXiv for papers matching the query.
        1. Sets page_size = max_results (instead of default 100) to avoid ArXiv HTTP 429 rate-limiting.
        2. Automatically falls back to OpenAlex API if export.arxiv.org returns HTTP 429 or 503.
        """
        import arxiv

        cleaned_query = query.strip()
        id_match = self.ARXIV_ID_REGEX.match(cleaned_query)

        # Keep page_size small and retries low so rate-limited IPs (e.g. Colab) fall back fast
        client = arxiv.Client(
            page_size=max(min(max_results, 10), 1),
            delay_seconds=3.0,
            num_retries=1,
        )

        if id_match:
            search = arxiv.Search(id_list=[id_match.group(1)], max_results=1)
        else:
            search = arxiv.Search(
                query=cleaned_query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )

        papers: List[PaperMetadata] = []
        try:
            for result in client.results(search):
                paper_id = self.normalize_arxiv_id(result.entry_id)
                papers.append(
                    PaperMetadata(
                        paper_id=paper_id,
                        title=result.title.replace("\n", " ").strip(),
                        authors=[a.name for a in result.authors],
                        published_date=result.published.date() if result.published else None,
                        abstract=result.summary.replace("\n", " ").strip(),
                        categories=list(result.categories),
                        pdf_url=result.pdf_url,
                    )
                )
            if papers:
                return papers
        except Exception as exc:
            logger.warning("ArXiv API search failed for '%s': %s. Trying OpenAlex fallback.", cleaned_query, exc)

        papers = self.search_papers_openalex_fallback(query=cleaned_query, max_results=max_results)
        if papers:
            return papers

        return self.search_papers_semantic_scholar_fallback(query=cleaned_query, max_results=max_results)

    @classmethod
    def _work_to_paper(cls, work: Dict, fallback_arxiv_id: Optional[str] = None) -> Optional[PaperMetadata]:
        arxiv_id = cls.extract_arxiv_id_from_work(work) or fallback_arxiv_id
        if not arxiv_id:
            return None

        pub_date_str = work.get("publication_date")
        pub_date = None
        if pub_date_str:
            try:
                pub_date = date.fromisoformat(pub_date_str)
            except ValueError:
                pub_date = None

        authors = [
            (auth.get("author") or {}).get("display_name", "")
            for auth in (work.get("authorships") or [])
            if (auth.get("author") or {}).get("display_name")
        ]
        abstract = cls.reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        referenced_works = work.get("referenced_works") or []
        wid = (work.get("id") or "").split("/")[-1]
        openalex_id = wid if wid.startswith("W") else None

        return PaperMetadata(
            paper_id=arxiv_id,
            title=(work.get("title") or f"Paper {arxiv_id}").strip(),
            authors=authors,
            published_date=pub_date,
            abstract=abstract,
            categories=["arXiv"],
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            citation_count=int(work.get("cited_by_count") or 0),
            references=[w.split("/")[-1] for w in referenced_works[:50]],
            openalex_id=openalex_id,
        )

    def search_papers_openalex_fallback(self, query: str, max_results: int = 5) -> List[PaperMetadata]:
        """
        Fallback search via OpenAlex API when export.arxiv.org returns HTTP 429 / 503.
        Supports both direct ArXiv ID lookup and keyword search with `indexed_in:arxiv`.
        """
        cleaned_query = query.strip()
        headers = {"User-Agent": self.USER_AGENT}
        papers: List[PaperMetadata] = []
        id_match = self.ARXIV_ID_REGEX.match(cleaned_query)

        try:
            with httpx.Client(timeout=20.0, headers=headers) as client:
                if id_match:
                    aid = id_match.group(1)
                    resp = client.get(
                        f"{self.OPENALEX_API_URL}/https://doi.org/10.48550/arXiv.{aid}",
                        params={"mailto": self.OPENALEX_MAILTO},
                    )
                    if resp.status_code == 200:
                        paper = self._work_to_paper(resp.json(), fallback_arxiv_id=aid)
                        if paper is not None and self.normalize_arxiv_id(paper.paper_id) == self.normalize_arxiv_id(aid):
                            return [paper]
                    # Do not fall through to keyword search for an exact arXiv ID lookup;
                    # let search_papers proceed to Semantic Scholar exact lookup.
                    return []

                for flt in ("indexed_in:arxiv", "locations.source.id:S4306400194"):
                    resp = client.get(
                        self.OPENALEX_API_URL,
                        params={
                            "search": cleaned_query,
                            "filter": flt,
                            "per-page": max(max_results * 3, 10),
                            "mailto": self.OPENALEX_MAILTO,
                        },
                    )
                    if resp.status_code == 200:
                        candidate_results = resp.json().get("results", [])
                        batch: List[PaperMetadata] = []
                        for work in candidate_results:
                            paper = self._work_to_paper(work)
                            if paper is None:
                                continue
                            batch.append(paper)
                            if len(batch) >= max_results:
                                break
                        if batch:
                            papers = batch
                            break
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("OpenAlex fallback search failed for '%s': %s", cleaned_query, exc)

        return papers

    def search_papers_semantic_scholar_fallback(self, query: str, max_results: int = 5) -> List[PaperMetadata]:
        """
        Secondary fallback search via Semantic Scholar Academic Graph API.
        """
        cleaned_query = query.strip()
        fields = "title,authors,abstract,publicationDate,citationCount,externalIds,openAccessPdf"
        headers = {"User-Agent": self.USER_AGENT}
        papers: List[PaperMetadata] = []
        id_match = self.ARXIV_ID_REGEX.match(cleaned_query)

        try:
            with httpx.Client(timeout=20.0, headers=headers) as client:
                if id_match:
                    aid = id_match.group(1)
                    resp = client.get(
                        f"{self.SEMANTIC_SCHOLAR_API_URL}/ARXIV:{aid}",
                        params={"fields": fields},
                    )
                    resp.raise_for_status()
                    items = [resp.json()]
                else:
                    resp = client.get(
                        f"{self.SEMANTIC_SCHOLAR_API_URL}/search",
                        params={
                            "query": cleaned_query,
                            "limit": max(max_results * 3, 10),
                            "fields": fields,
                        },
                    )
                    resp.raise_for_status()
                    items = resp.json().get("data", [])

                for item in items:
                    if not isinstance(item, dict):
                        continue
                    ext_ids = item.get("externalIds") or {}
                    raw_arxiv = ext_ids.get("ArXiv")
                    oa_pdf = (item.get("openAccessPdf") or {}).get("url")
                    if not raw_arxiv and not oa_pdf:
                        continue

                    paper_id = (
                        self.normalize_arxiv_id(str(raw_arxiv))
                        if raw_arxiv
                        else re.sub(
                            r"[^A-Za-z0-9_.\-]+",
                            "_",
                            str(item.get("paperId") or item.get("title") or "paper"),
                        )
                    )
                    pdf_url = str(oa_pdf) if (oa_pdf and not raw_arxiv) else f"https://arxiv.org/pdf/{paper_id}.pdf"
                    # Preserve openAccessPdf as a secondary download candidate when arXiv PDF endpoints fail
                    if raw_arxiv and oa_pdf and str(oa_pdf) != pdf_url:
                        if len(self._oa_fallbacks) >= 256 and paper_id not in self._oa_fallbacks:
                            self._oa_fallbacks.pop(next(iter(self._oa_fallbacks)))
                        self._oa_fallbacks[paper_id] = str(oa_pdf)

                    pub_date_str = item.get("publicationDate")
                    pub_date = None
                    if pub_date_str:
                        try:
                            pub_date = date.fromisoformat(pub_date_str)
                        except ValueError:
                            pub_date = None

                    authors = [
                        str(a.get("name")).strip()
                        for a in (item.get("authors") or [])
                        if isinstance(a, dict) and a.get("name")
                    ]
                    papers.append(
                        PaperMetadata(
                            paper_id=paper_id,
                            title=str(item.get("title") or f"Paper {paper_id}").strip(),
                            authors=authors,
                            published_date=pub_date,
                            abstract=str(item.get("abstract") or "").strip(),
                            categories=["arXiv"] if raw_arxiv else ["SemanticScholar"],
                            pdf_url=pdf_url,
                            citation_count=int(item.get("citationCount") or 0),
                        )
                    )
                    if len(papers) >= max_results:
                        break
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Semantic Scholar fallback search failed for '%s': %s", cleaned_query, exc)

        return papers

    MAX_REDIRECTS = 5
    MAX_PDF_BYTES = 100 * 1024 * 1024  # 100 MB
    _TRUSTED_ARXIV_HOSTS = {"arxiv.org", "export.arxiv.org"}

    @classmethod
    def _assert_public_http_url(cls, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid PDF URL '{url}': only http:// and https:// URLs are allowed.")
        host = parsed.hostname.lower()
        if host in cls._TRUSTED_ARXIV_HOSTS:
            return
        if host in ("metadata.google.internal", "metadata") or host.endswith(".internal"):
            raise ValueError(f"Forbidden PDF host '{host}'.")

        cgnat_net = ipaddress.ip_network("100.64.0.0/10")

        def _check_public_ip(ip_obj) -> None:
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                ip_obj = ip_obj.ipv4_mapped
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_unspecified
                or ip_obj.is_reserved
                or (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in cgnat_net)
            ):
                raise ValueError(f"Forbidden non-public IP address for PDF URL: {ip_obj}")

        literal_ip = None
        try:
            literal_ip = ipaddress.ip_address(host)
        except ValueError:
            try:
                literal_ip = ipaddress.IPv4Address(socket.inet_aton(host))
            except OSError:
                literal_ip = None

        if literal_ip is not None:
            _check_public_ip(literal_ip)
            return

        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"Cannot resolve PDF host '{host}'.") from exc
        for info in infos:
            _check_public_ip(ipaddress.ip_address(info[4][0]))

    def _fetch_pdf_bytes(self, client: httpx.Client, url: str) -> Tuple[int, Optional[bytes]]:
        for _ in range(self.MAX_REDIRECTS + 1):
            self._assert_public_http_url(url)
            with client.stream("GET", url) as resp:
                if resp.is_redirect and resp.headers.get("location"):
                    url = str(resp.url.join(resp.headers["location"]))
                    continue
                if resp.status_code == 429:
                    return 429, None
                resp.raise_for_status()
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf += chunk
                    if len(buf) > self.MAX_PDF_BYTES:
                        raise ValueError(f"PDF exceeds maximum allowed size ({self.MAX_PDF_BYTES} bytes).")
                return resp.status_code, bytes(buf)
        raise ValueError(f"Too many redirects (>{self.MAX_REDIRECTS}) while downloading PDF.")

    def download_pdf(self, paper: PaperMetadata) -> Path:
        """Download the PDF for a paper with per-hop SSRF validation, size cap, `%PDF-` check, and retry."""
        safe_filename = paper.paper_id.replace("/", "_")
        target_path = self.download_dir / f"{safe_filename}.pdf"
        if target_path.exists() and target_path.stat().st_size > 0:
            try:
                with target_path.open("rb") as fh:
                    header = fh.read(5)
                if header == b"%PDF-":
                    paper.local_pdf_path = str(target_path)
                    return target_path
                logger.warning("Cached file %s is not a valid PDF; re-downloading.", target_path)
                target_path.unlink(missing_ok=True)
            except OSError:
                pass

        oa_fallback = self._oa_fallbacks.get(paper.paper_id)
        raw_candidates = [
            paper.pdf_url,
            f"https://arxiv.org/pdf/{paper.paper_id}.pdf",
            f"https://arxiv.org/pdf/{paper.paper_id}",
            f"https://export.arxiv.org/pdf/{paper.paper_id}.pdf",
            oa_fallback,
        ]
        candidate_urls = list(dict.fromkeys(u for u in raw_candidates if u))
        headers = {"User-Agent": self.USER_AGENT}

        last_err: Optional[Exception] = None
        for url in candidate_urls:
            for attempt in range(2):
                try:
                    with httpx.Client(follow_redirects=False, timeout=60.0, headers=headers) as client:
                        status, content = self._fetch_pdf_bytes(client, url)
                        if status == 429 or content is None:
                            last_err = RuntimeError(f"HTTP 429 Too Many Requests from {url}")
                            time.sleep(2.5 * (attempt + 1))
                            continue
                        if not content.startswith(b"%PDF-"):
                            logger.warning("Non-PDF payload returned from %s (likely rate-limit/HTML page).", url)
                            last_err = ValueError(f"Non-PDF response from {url}")
                            break
                        target_path.write_bytes(content)
                        paper.local_pdf_path = str(target_path)
                        return target_path
                except ValueError as exc:
                    last_err = exc
                    break
                except httpx.HTTPStatusError as exc:
                    last_err = exc
                    if exc.response is not None and exc.response.status_code == 404:
                        break
                    time.sleep(1.5)
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5)

        raise RuntimeError(f"Failed to download PDF for {paper.paper_id}: {last_err}")

    def enrich_citations_openalex(self, paper: PaperMetadata) -> PaperMetadata:
        """Enrich paper metadata with citation count and referenced works from OpenAlex."""
        if paper.references and paper.citation_count > 0 and getattr(paper, "openalex_id", None):
            return paper

        url = f"{self.OPENALEX_API_URL}/https://doi.org/10.48550/arXiv.{paper.paper_id}"
        headers = {"User-Agent": self.USER_AGENT}
        try:
            with httpx.Client(timeout=15.0, headers=headers) as client:
                resp = client.get(url, params={"mailto": self.OPENALEX_MAILTO})
                if resp.status_code == 200:
                    data = resp.json()
                    wid = (data.get("id") or "").split("/")[-1]
                    if wid.startswith("W"):
                        paper.openalex_id = wid
                    paper.citation_count = int(data.get("cited_by_count") or 0)
                    referenced_works = data.get("referenced_works", [])
                    paper.references = [w.split("/")[-1] for w in referenced_works[:50]]
        except (httpx.HTTPError, ValueError):
            pass
        return paper
