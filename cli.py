import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from src.agent.nodes import LLMClient
from src.config import settings
from src.evaluation.eval_pipeline import RAGEvaluator, build_dynamic_benchmark
from src.indexing.citation_graph import CitationGraphStore
from src.ingestion.arxiv_html_parser import is_arxiv_paper_id
from src.ingestion.pipeline import allocate_local_paper_ids, sanitize_local_paper_id
from src.models.schemas import PaperMetadata
from src.rag_engines.lightrag_engine import VALID_LIGHTRAG_MODES, LightRAGEngine
from src.storage.drive_sync import DriveSync
from src.storage.notebook_manager import DEFAULT_NOTEBOOK_ID, NotebookManager, validate_notebook_id


@contextmanager
def _open_lightrag(notebook_id: str = DEFAULT_NOTEBOOK_ID) -> Iterator[LightRAGEngine]:
    nb_id = validate_notebook_id(notebook_id)
    if nb_id == DEFAULT_NOTEBOOK_ID:
        engine = LightRAGEngine()
        try:
            yield engine
        finally:
            engine.close()
        return

    nm = NotebookManager()
    try:
        ws = nm.get_workspace(nb_id)
    except KeyError as exc:
        raise SystemExit(f"Error: {exc}") from None
    try:
        yield ws.engine
    finally:
        nm.close_all()


def _resolve_existing_arxiv_id_for_pdf(pdf_path: Path, citation_graph: CitationGraphStore) -> Optional[str]:
    """Match a downloaded PDF filename (e.g. '2305.14314.pdf' or 'hep-th_9901001.pdf') to an ingested ArXiv ID."""
    stem = pdf_path.stem
    ingested_ids = citation_graph.get_ingested_paper_ids()
    candidates = [stem]
    if "_" in stem:
        candidates.append(stem.replace("_", "/", 1))
    for cand in candidates:
        if not is_arxiv_paper_id(cand) or cand not in ingested_ids:
            continue
        node = citation_graph.get_paper_node(cand) or {}
        cats = [str(c).lower() for c in (node.get("categories") or [])]
        if "local-pdf" in cats:
            continue
        return cand
    return None


def _sync_local_pdfs(engine: LightRAGEngine, citation_graph: CitationGraphStore) -> List[Tuple[str, str]]:
    pdf_dir = getattr(getattr(engine, "fetcher", None), "download_dir", None) or settings.raw_pdf_dir
    ingested_ids = citation_graph.get_ingested_paper_ids()
    all_pdfs = sorted(pdf_dir.glob("*.pdf"))
    sidecar = getattr(engine, "_sidecar", None)
    src_map = dict(getattr(sidecar, "source_files_by_paper", {}) or {})
    for pid in ingested_ids:
        if pid not in src_map:
            node = citation_graph.get_paper_node(pid) or {}
            lpath = node.get("local_pdf_path")
            if isinstance(lpath, str) and lpath.strip():
                src_map[pid] = lpath.strip()
    id_map = allocate_local_paper_ids(all_pdfs, existing_ids=ingested_ids, source_files_by_paper=src_map)
    candidates = [
        (p, id_map[p])
        for p in all_pdfs
        if _resolve_existing_arxiv_id_for_pdf(p, citation_graph) is None
        and id_map[p] not in ingested_ids
    ]
    if not candidates:
        print(f"[*] All local PDFs in {pdf_dir} are already indexed in LightRAG!")
        return []
    print(f"[*] Found {len(candidates)} unindexed PDF files. Syncing to LightRAG...")
    total_chunks, ok_count, skipped_count, failed = 0, 0, 0, []
    for pdf, pid in candidates:
        print(f"  -> Indexing '{pdf.name}'...")
        try:
            res = (
                engine.ingest_local_pdf(pdf, paper_id_override=pid)
                if pid != sanitize_local_paper_id(pdf.stem)
                else engine.ingest_local_pdf(pdf)
            )
            if res.get("skipped"):
                skipped_count += 1
                print(f"     • Skipped {res['paper_id']} (already indexed)")
            else:
                n_chunks = int(res.get("chunks_indexed", 0) or 0)
                total_chunks += n_chunks
                ok_count += 1
                print(f"     ✓ Added {res['paper_id']} ({n_chunks} chunks)")
        except Exception as exc:
            failed.append((pdf.name, str(exc)))
            print(f"     ✗ Failed '{pdf.name}': {exc}")
    print(f"[+] Indexed {ok_count}/{len(candidates)} papers ({total_chunks} chunks, {skipped_count} skipped) into LightRAG!")
    if failed:
        print(f"[!] {len(failed)} file(s) failed: {', '.join(name for name, _ in failed)}")
    return failed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniNotebook CLI — AI Literature Review & Multimodal Graph-RAG Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Search ArXiv, download, parse, and index papers")
    p_ing.add_argument("--query", "-q", required=True, help="ArXiv search query or ID")
    p_ing.add_argument("--max-papers", "-n", type=int, default=2, help="Number of papers to ingest")
    p_ing.add_argument("--notebook", "-N", default=DEFAULT_NOTEBOOK_ID, help="Target notebook ID")

    p_re = sub.add_parser("reindex", help="Re-ingest all local PDFs into LightRAG")
    p_re.add_argument("--notebook", "-N", default=DEFAULT_NOTEBOOK_ID, help="Target notebook ID")

    p_sl = sub.add_parser("sync-local", help="Scan raw_pdfs and ingest all unindexed PDF files")
    p_sl.add_argument("--notebook", "-N", default=DEFAULT_NOTEBOOK_ID, help="Target notebook ID")

    p_ask = sub.add_parser("ask", help="Ask a literature review question")
    p_ask.add_argument("--question", "-q", required=True, help="Research question to ask")
    p_ask.add_argument("--mode", choices=list(VALID_LIGHTRAG_MODES), default="hybrid")
    p_ask.add_argument("--provider", choices=["gemini", "openai", "deepseek", "groq", "openrouter", "ollama", "together", "mistral", "custom"], default=None)
    p_ask.add_argument("--base-url", default=None)
    p_ask.add_argument("--model", default=None)
    p_ask.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "off"])
    p_ask.add_argument("--language", default="vi", choices=["vi", "en"])
    p_ask.add_argument("--notebook", "-N", default=DEFAULT_NOTEBOOK_ID, help="Target notebook ID")

    p_st = sub.add_parser("stats", help="Show LightRAG and Citation Graph statistics")
    p_st.add_argument("--notebook", "-N", default=DEFAULT_NOTEBOOK_ID, help="Target notebook ID")

    p_ev = sub.add_parser("eval", help="Run LightRAG retrieval mode evaluation & ablation benchmark")
    p_ev.add_argument("--notebook", "-N", default=DEFAULT_NOTEBOOK_ID, help="Target notebook ID")

    p_nb = sub.add_parser("notebooks", help="Manage isolated research notebooks")
    nb_sub = p_nb.add_subparsers(dest="nb_action", required=True)
    nb_sub.add_parser("list", help="List all notebooks")
    nb_create = nb_sub.add_parser("create", help="Create a new notebook")
    nb_create.add_argument("--title", "-t", required=True, help="Notebook title")
    nb_create.add_argument("--id", default=None, help="Optional notebook slug ID")
    nb_rename = nb_sub.add_parser("rename", help="Rename a notebook")
    nb_rename.add_argument("--id", required=True, help="Notebook ID")
    nb_rename.add_argument("--title", "-t", required=True, help="New notebook title")
    nb_del = nb_sub.add_parser("delete", help="Delete a non-default notebook")
    nb_del.add_argument("--id", required=True, help="Notebook ID")

    p_sync = sub.add_parser("sync", help="Sync local storage with Google Drive")
    p_sync.add_argument("sync_action", choices=["pull", "push", "status"])
    p_sync.add_argument("--allow-delete", action="store_true", help="Allow tracked remote deletions on push")
    return parser


def main():
    args = _build_parser().parse_args()
    drive_sync = DriveSync.from_settings()

    if args.command == "sync":
        if drive_sync is None:
            print(json.dumps({"error": "DriveSync is disabled (set DRIVE_SYNC_DIR)."}, indent=2))
            raise SystemExit(1)
        if args.sync_action == "status":
            print(json.dumps(drive_sync.status(), indent=2))
            return
        rep = drive_sync.pull() if args.sync_action == "pull" else drive_sync.push(allow_delete=bool(args.allow_delete))
        print(json.dumps(asdict(rep), indent=2))
        if not rep.ok:
            raise SystemExit(1)
        return

    if drive_sync is not None:
        pull_rep = drive_sync.pull()
        if not pull_rep.ok:
            print(
                f"[Warning] DriveSync restore reported errors: {'; '.join(pull_rep.errors)}",
                file=sys.stderr,
            )

    def _flush_drive_or_exit(ds: Optional[DriveSync]) -> None:
        if ds is None:
            return
        rep = ds.flush()
        if not rep.ok:
            print(
                f"[Error] DriveSync backup failed (local changes were saved): {'; '.join(rep.errors)}",
                file=sys.stderr,
            )
            raise SystemExit(1)

    if args.command == "notebooks":
        nm = NotebookManager()
        try:
            if args.nb_action == "list":
                print(json.dumps({"notebooks": nm.list_notebooks()}, ensure_ascii=False, indent=2))
                return
            if args.nb_action == "create":
                res = nm.create_notebook(title=args.title, notebook_id=args.id)
            elif args.nb_action == "rename":
                res = nm.rename_notebook(notebook_id=args.id, title=args.title)
            else:
                res = nm.delete_notebook(notebook_id=args.id)
        except (ValueError, KeyError, OSError) as exc:
            raise SystemExit(f"Error: {exc}") from None
        print(json.dumps(res, ensure_ascii=False, indent=2))
        _flush_drive_or_exit(drive_sync)
        return

    notebook_id = getattr(args, "notebook", DEFAULT_NOTEBOOK_ID)

    if args.command == "ingest":
        print(f"[*] Ingesting up to {args.max_papers} papers for query: '{args.query}' (notebook={notebook_id})...")
        with _open_lightrag(notebook_id) as engine:
            res = engine.ingest_topic(query=args.query, max_papers=args.max_papers)
        print(json.dumps(res, indent=2))
        _flush_drive_or_exit(drive_sync)

    elif args.command == "reindex":
        print(f"[*] Re-ingesting papers into LightRAG (notebook={notebook_id})...")
        with _open_lightrag(notebook_id) as engine:
            pdf_dir = getattr(getattr(engine, "fetcher", None), "download_dir", None) or settings.raw_pdf_dir
            pdfs = sorted(pdf_dir.glob("*.pdf"))
            local_pdfs = [p for p in pdfs if _resolve_existing_arxiv_id_for_pdf(p, engine.citation_graph) is None]
            sidecar = getattr(engine, "_sidecar", None)
            src_map = dict(getattr(sidecar, "source_files_by_paper", {}) or {})
            for p_id in engine.citation_graph.get_ingested_paper_ids():
                if p_id not in src_map:
                    node = engine.citation_graph.get_paper_node(p_id) or {}
                    lp = node.get("local_pdf_path")
                    if isinstance(lp, str) and lp.strip():
                        src_map[p_id] = lp.strip()
            local_id_map = allocate_local_paper_ids(
                local_pdfs, existing_ids=engine.citation_graph.get_ingested_paper_ids(), source_files_by_paper=src_map
            )
            total_chunks, ok_count, failed = 0, 0, []
            reindexed_ids = set()
            for pdf in pdfs:
                try:
                    existing_aid = _resolve_existing_arxiv_id_for_pdf(pdf, engine.citation_graph)
                    if existing_aid is not None:
                        reindexed_ids.add(existing_aid)
                        node = engine.citation_graph.get_paper_node(existing_aid) or {}
                        with engine.citation_graph._lock:
                            refs = (
                                [str(v) for _, v in engine.citation_graph.graph.out_edges(existing_aid)]
                                if engine.citation_graph.graph.has_node(existing_aid)
                                else []
                            )
                        raw_pub = node.get("published_date")
                        pub_date: Optional[date] = None
                        if isinstance(raw_pub, str) and raw_pub.strip():
                            try:
                                pub_date = date.fromisoformat(raw_pub.strip()[:10])
                            except ValueError:
                                pub_date = None
                        with engine._lock:
                            existing_abs = next(
                                (
                                    c.content
                                    for c in engine.chunks_by_id.values()
                                    if c.paper_id == existing_aid and c.section_title.lower() == "abstract"
                                ),
                                "",
                            )
                        paper = PaperMetadata(
                            paper_id=existing_aid,
                            title=str(node.get("title") or existing_aid),
                            authors=list(node.get("authors") or []),
                            published_date=pub_date,
                            abstract=existing_abs,
                            pdf_url=None,
                            categories=list(node.get("categories") or ["arXiv"]),
                            citation_count=int(node.get("citation_count") or 0),
                            references=refs,
                            local_pdf_path=str(pdf),
                            openalex_id=node.get("openalex_id"),
                        )
                        total_chunks += int(engine.reindex_paper_pdf(paper=paper, pdf_path=pdf))
                    else:
                        pid = local_id_map[pdf]
                        reindexed_ids.add(pid)
                        total_chunks += int(
                            (
                                engine.ingest_local_pdf(pdf, force=True, paper_id_override=pid)
                                if pid != sanitize_local_paper_id(pdf.stem)
                                else engine.ingest_local_pdf(pdf, force=True)
                            ).get("chunks_indexed", 0)
                            or 0
                        )
                    ok_count += 1
                except Exception as exc:
                    failed.append((pdf.name, str(exc)))
                    print(f"  ✗ Failed '{pdf.name}': {exc}")

            # Also reindex HTML-only ArXiv papers recorded in the citation graph (never send missing local PDFs to ArXiv)
            ingested_ids = sorted(engine.citation_graph.get_ingested_paper_ids() - reindexed_ids)
            for pid in ingested_ids:
                try:
                    node = engine.citation_graph.get_paper_node(pid) or {}
                    cats = list(node.get("categories") or [])
                    if "local-pdf" in cats or not is_arxiv_paper_id(pid):
                        msg = f"Local PDF for '{pid}' is missing on disk; skipped."
                        failed.append((pid, msg))
                        print(f"  ✗ {msg}")
                        continue
                    with engine.citation_graph._lock:
                        refs = (
                            [str(v) for _, v in engine.citation_graph.graph.out_edges(pid)]
                            if engine.citation_graph.graph.has_node(pid)
                            else []
                        )
                    raw_pub = node.get("published_date")
                    pub_date = None
                    if isinstance(raw_pub, str) and raw_pub.strip():
                        try:
                            pub_date = date.fromisoformat(raw_pub.strip()[:10])
                        except ValueError:
                            pub_date = None
                    with engine._lock:
                        existing_abs = next(
                            (
                                c.content
                                for c in engine.chunks_by_id.values()
                                if c.paper_id == pid and c.section_title.lower() == "abstract"
                            ),
                            "",
                        )
                    paper = PaperMetadata(
                        paper_id=pid,
                        title=str(node.get("title") or pid),
                        authors=list(node.get("authors") or []),
                        published_date=pub_date,
                        abstract=existing_abs,
                        pdf_url=None,
                        categories=cats or ["arXiv"],
                        citation_count=int(node.get("citation_count") or 0),
                        references=refs,
                        openalex_id=node.get("openalex_id"),
                    )
                    total_chunks += int(engine.ingest_single_paper(paper, force=True))
                    ok_count += 1
                except Exception as exc:
                    failed.append((pid, str(exc)))
                    print(f"  ✗ Failed '{pid}': {exc}")

            total_targets = len(pdfs) + len(ingested_ids)
            print(f"[+] Re-indexed {ok_count}/{total_targets} paper(s) ({total_chunks} chunks) into LightRAG!")
            if failed:
                print(f"[!] {len(failed)} paper(s) failed: {', '.join(name for name, _ in failed)}")
        _flush_drive_or_exit(drive_sync)
        if failed:
            raise SystemExit(1)

    elif args.command == "sync-local":
        with _open_lightrag(notebook_id) as engine:
            sync_failed = _sync_local_pdfs(engine, engine.citation_graph)
        _flush_drive_or_exit(drive_sync)
        if sync_failed:
            raise SystemExit(1)

    elif args.command == "ask":
        lang = getattr(args, "language", "vi")
        llm_kw = dict(provider=args.provider, base_url=args.base_url, model_name=args.model, reasoning_effort=args.reasoning_effort)
        try:
            client = LLMClient(**llm_kw)
            with _open_lightrag(notebook_id) as engine:
                response = engine.run(args.question, language=lang, mode=args.mode, llm_client=client)
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}") from None
        print("\n=== DECOMPOSED SUB-QUERIES ===")
        for sq in response.sub_queries:
            print(f" - {sq}")
        print("\n=== SYNTHESIZED LITERATURE REVIEW ===")
        print(response.answer)
        print(f"\nGrounded Check: {response.is_grounded} | Citations used: {len(response.citations)}")

    elif args.command == "stats":
        with _open_lightrag(notebook_id) as engine:
            print(json.dumps(engine.get_stats(), indent=2))

    elif args.command == "eval":
        evaluator = RAGEvaluator()
        with _open_lightrag(notebook_id) as engine:
            samples = build_dynamic_benchmark(engine)
            print(f"[*] Running LightRAG ablation across {len(samples)} questions (notebook={notebook_id})...")
            ablation = evaluator.run_ablation_study(engine=engine, samples=samples)
        print("\n=== LIGHTRAG ABLATION BENCHMARK SUMMARY ===")
        header = f"{'Mode':<10} | {'Ctx Precision':<14} | {'Ctx Recall':<12} | {'Faithfulness':<14} | {'Ans Relevance':<14}"
        print(header + "\n" + "-" * len(header))
        for m_name, m in ablation.items():
            mean_cp = float(m["mean_context_precision"])  # type: ignore[arg-type]
            mean_cr = float(m["mean_context_recall"])  # type: ignore[arg-type]
            mean_cf = float(m["mean_citation_faithfulness"])  # type: ignore[arg-type]
            mean_ar = float(m["mean_answer_relevance"])  # type: ignore[arg-type]
            print(f"{m_name:<10} | {mean_cp:<14.3f} | {mean_cr:<12.3f} | {mean_cf:<14.3f} | {mean_ar:<14.3f}")


if __name__ == "__main__":
    main()
