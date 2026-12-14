from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.chunker import SectionAwareChunker
from src.models.schemas import PaperMetadata


def test_normalize_arxiv_id():
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/abs/2305.14314v2") == "2305.14314"
    assert ArxivFetcher.normalize_arxiv_id("2401.00001v1") == "2401.00001"
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/pdf/2305.14314v1.pdf") == "2305.14314"


def test_openalex_fallback_helpers():
    mock_work = {
        "doi": "https://doi.org/10.48550/arXiv.2305.14314",
        "abstract_inverted_index": {"We": [0], "present": [1], "QLoRA.": [2]},
    }
    assert ArxivFetcher.extract_arxiv_id_from_work(mock_work) == "2305.14314"
    assert ArxivFetcher.reconstruct_openalex_abstract(mock_work["abstract_inverted_index"]) == "We present QLoRA."


def test_section_aware_chunker_splits_sections_and_skips_references():
    paper = PaperMetadata(
        paper_id="2305.14314",
        title="QLoRA: Efficient Finetuning of Quantized LLMs",
        authors=["Tim Dettmers"],
        abstract="We present QLoRA, an efficient finetuning approach.",
    )
    pages_data = [
        {
            "page": 1,
            "text": "# 1 Introduction\nFinetuning large language models is expensive.\n\n## 2 Methodology\nWe introduce 4-bit NormalFloat quantization.",
        },
        {
            "page": 2,
            "text": "# 3 Experiments\nWe evaluate on MMLU benchmark.\n\n# References\n[1] Hu et al., LoRA 2021.",
        },
    ]

    chunker = SectionAwareChunker(max_chars=500, overlap_chars=50, skip_references=True)
    chunks = chunker.chunk_paper(paper, pages_data)

    section_titles = [c.section_title for c in chunks]
    assert "Abstract" in section_titles
    assert "1 Introduction" in section_titles
    assert "2 Methodology" in section_titles
    assert "3 Experiments" in section_titles
    assert "References" not in section_titles


def test_openalex_fallback_uses_lowercase_filter_and_direct_id_lookup(monkeypatch, tmp_path):
    import httpx

    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "/https://doi.org/10.48550/arXiv.2305.14314" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "doi": "https://doi.org/10.48550/arXiv.2305.14314",
                    "title": "QLoRA",
                    "publication_date": "2023-05-23",
                    "authorships": [{"author": {"display_name": "Tim Dettmers"}}],
                    "abstract_inverted_index": {"Efficient": [0], "finetuning.": [1]},
                    "cited_by_count": 100,
                    "referenced_works": [],
                },
            )
        assert "Indexed_in" not in str(request.url)
        assert "indexed_in%3Aarxiv" in str(request.url) or "indexed_in:arxiv" in str(request.url)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "doi": "https://doi.org/10.48550/arXiv.2305.14314",
                        "title": "QLoRA",
                        "publication_date": "2023-05-23",
                        "authorships": [],
                        "abstract_inverted_index": {"QLoRA": [0]},
                        "cited_by_count": 50,
                        "referenced_works": [],
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))

    fetcher = ArxivFetcher(download_dir=tmp_path)
    id_res = fetcher.search_papers_openalex_fallback("2305.14314", max_results=1)
    assert len(id_res) == 1
    assert id_res[0].paper_id == "2305.14314"
    assert any("/https://doi.org/10.48550/arXiv.2305.14314" in u for u in seen_urls)

    kw_res = fetcher.search_papers_openalex_fallback("QLoRA", max_results=2)
    assert len(kw_res) == 1
    assert kw_res[0].title == "QLoRA"
    assert any("indexed_in" in u for u in seen_urls)


def test_semantic_scholar_fallback_parses_arxiv_and_open_access_pdf(monkeypatch, tmp_path):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "paperId": "abc123",
                        "title": "3D Gaussian Splatting",
                        "abstract": "Real-time radiance field rendering.",
                        "publicationDate": "2023-08-01",
                        "citationCount": 420,
                        "authors": [{"name": "Bernhard Kerbl"}],
                        "externalIds": {"ArXiv": "2308.04079"},
                        "openAccessPdf": {"url": "https://arxiv.org/pdf/2308.04079.pdf"},
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))

    fetcher = ArxivFetcher(download_dir=tmp_path)
    papers = fetcher.search_papers_semantic_scholar_fallback("3D Gaussian Splatting", max_results=2)
    assert len(papers) == 1
    assert papers[0].paper_id == "2308.04079"
    assert papers[0].authors == ["Bernhard Kerbl"]
    assert papers[0].pdf_url == "https://arxiv.org/pdf/2308.04079.pdf"


def test_download_pdf_rejects_html_and_falls_back_to_valid_pdf(monkeypatch, tmp_path):
    import httpx

    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "export.arxiv.org" in str(request.url):
            return httpx.Response(200, content=b"%PDF-1.4 real pdf bytes")
        return httpx.Response(200, content=b"<html><body>Rate limited</body></html>")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))

    fetcher = ArxivFetcher(download_dir=tmp_path)
    paper = PaperMetadata(
        paper_id="2305.14314",
        title="QLoRA",
        pdf_url="https://arxiv.org/pdf/2305.14314.pdf",
    )
    out_path = fetcher.download_pdf(paper)
    assert out_path.exists()
    assert out_path.read_bytes().startswith(b"%PDF-")
    assert len(seen_urls) >= 2
    assert "arxiv.org/pdf/2305.14314" in seen_urls[0]
    assert any("export.arxiv.org" in u for u in seen_urls[1:])
