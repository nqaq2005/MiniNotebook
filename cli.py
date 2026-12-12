import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json

from src.agent.nodes import LLMClient
from src.config import settings
from src.evaluation.eval_pipeline import RAGEvaluator, build_dynamic_benchmark
from src.indexing.citation_graph import CitationGraphStore
from src.ingestion.pipeline import sanitize_local_paper_id
from src.rag_engines.lightrag_engine import VALID_LIGHTRAG_MODES, LightRAGEngine
from src.storage.drive_sync import DriveSync


@contextmanager
def _open_lightrag():
    engine = LightRAGEngine()
    try:
        yield engine
    finally:
        engine.close()


def _sync_local_pdfs(engine: LightRAGEngine, citation_graph: CitationGraphStore) -> None:
    pdf_dir = settings.raw_pdf_dir
    ingested_ids = {n for n, attr in citation_graph.graph.nodes(data=True) if attr.get("ingested")}
    candidates = [p for p in sorted(pdf_dir.glob("*.pdf")) if sanitize_local_paper_id(p.stem) not in ingested_ids]
    if not candidates:
        print(f"[*] All local PDFs in {pdf_dir} are already indexed in LightRAG!")
        return
    print(f"[*] Found {len(candidates)} unindexed PDF files. Syncing to LightRAG...")
    total_chunks, ok_count, failed = 0, 0, []
    for pdf in candidates:
        print(f"  -> Indexing '{pdf.name}'...")
        try:
            res = engine.ingest_local_pdf(pdf)
            n_chunks = int(res.get("chunks_indexed", 0))
            total_chunks += n_chunks
            ok_count += 1
            print(f"     ✓ Added {res['paper_id']} ({n_chunks} chunks)")
        except Exception as exc:
            failed.append((pdf.name, str(exc)))
            print(f"     ✗ Failed '{pdf.name}': {exc}")
    print(f"[+] Indexed {ok_count}/{len(candidates)} papers ({total_chunks} chunks) into LightRAG!")
    if failed:
        print(f"[!] {len(failed)} file(s) failed: {', '.join(name for name, _ in failed)}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniNotebook CLI — AI Literature Review & Multimodal Graph-RAG Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Search ArXiv, download, parse, and index papers")
    p_ing.add_argument("--query", "-q", required=True, help="ArXiv search query or ID")
    p_ing.add_argument("--max-papers", "-n", type=int, default=2, help="Number of papers to ingest")

    sub.add_parser("reindex", help="Re-ingest all local PDFs into LightRAG")
    sub.add_parser("sync-local", help="Scan data/raw_pdfs and ingest all unindexed PDF files")

    p_ask = sub.add_parser("ask", help="Ask a literature review question")
    p_ask.add_argument("--question", "-q", required=True, help="Research question to ask")
    p_ask.add_argument("--mode", choices=list(VALID_LIGHTRAG_MODES), default="hybrid")
    p_ask.add_argument("--provider", choices=["gemini", "openai", "deepseek", "groq", "openrouter", "ollama", "together", "mistral", "custom"], default=None)
    p_ask.add_argument("--base-url", default=None)
    p_ask.add_argument("--model", default=None)
    p_ask.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "off"])
    p_ask.add_argument("--language", default="vi", choices=["vi", "en"])

    sub.add_parser("stats", help="Show LightRAG and Citation Graph statistics")
    sub.add_parser("eval", help="Run LightRAG retrieval mode evaluation & ablation benchmark")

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
        drive_sync.pull()

    if args.command == "ingest":
        print(f"[*] Ingesting up to {args.max_papers} papers for query: '{args.query}' (LightRAG)...")
        with _open_lightrag() as engine:
            res = engine.ingest_topic(query=args.query, max_papers=args.max_papers)
        if drive_sync is not None:
            drive_sync.flush()
        print(json.dumps(res, indent=2))

    elif args.command == "reindex":
        print("[*] Re-ingesting local PDFs into LightRAG...")
        with _open_lightrag() as engine:
            pdfs = sorted(settings.raw_pdf_dir.glob("*.pdf"))
            total_chunks, ok_count, failed = 0, 0, []
            for pdf in pdfs:
                try:
                    total_chunks += int(engine.ingest_local_pdf(pdf).get("chunks_indexed", 0))
                    ok_count += 1
                except Exception as exc:
                    failed.append((pdf.name, str(exc)))
                    print(f"  ✗ Failed '{pdf.name}': {exc}")
            print(f"[+] Re-indexed {ok_count}/{len(pdfs)} PDF(s) ({total_chunks} chunks) into LightRAG!")
            if failed:
                print(f"[!] {len(failed)} file(s) failed: {', '.join(name for name, _ in failed)}")
        if drive_sync is not None:
            drive_sync.flush()

    elif args.command == "sync-local":
        with _open_lightrag() as engine:
            _sync_local_pdfs(engine, engine.citation_graph)
        if drive_sync is not None:
            drive_sync.flush()

    elif args.command == "ask":
        lang = getattr(args, "language", "vi")
        llm_kw = dict(provider=args.provider, base_url=args.base_url, model_name=args.model, reasoning_effort=args.reasoning_effort)
        try:
            client = LLMClient(**llm_kw)
            with _open_lightrag() as engine:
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
        with _open_lightrag() as engine:
            print(json.dumps(engine.get_stats(), indent=2))

    elif args.command == "eval":
        evaluator = RAGEvaluator()
        with _open_lightrag() as engine:
            samples = build_dynamic_benchmark(engine)
            print(f"[*] Running LightRAG ablation across {len(samples)} questions...")
            ablation = evaluator.run_ablation_study(engine=engine, samples=samples)
        print("\n=== LIGHTRAG ABLATION BENCHMARK SUMMARY ===")
        header = f"{'Mode':<10} | {'Ctx Precision':<14} | {'Ctx Recall':<12} | {'Faithfulness':<14} | {'Ans Relevance':<14}"
        print(header + "\n" + "-" * len(header))
        for m_name, m in ablation.items():
            print(f"{m_name:<10} | {m['mean_context_precision']:<14.3f} | {m['mean_context_recall']:<12.3f} | {m['mean_citation_faithfulness']:<14.3f} | {m['mean_answer_relevance']:<14.3f}")


if __name__ == "__main__":
    main()
