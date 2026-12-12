import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from typing import Optional

from src.agent.nodes import LLMClient
from src.agent.workflow import LiteratureReviewAgent
from src.config import settings
from src.evaluation.eval_pipeline import RAGEvaluator, build_dynamic_benchmark
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HybridVectorStore
from src.ingestion.pipeline import IngestionPipeline, sanitize_local_paper_id
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.storage.drive_sync import DriveSync


def build_components(
    search_mode: str = "hybrid",
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
):
    vector_store = HybridVectorStore()
    citation_graph = CitationGraphStore()
    retriever = HybridGraphRetriever(vector_store=vector_store, citation_graph=citation_graph, search_mode=search_mode)
    pipeline = IngestionPipeline(vector_store=vector_store, citation_graph=citation_graph)
    llm_client = LLMClient(provider=provider, base_url=base_url, model_name=model_name, reasoning_effort=reasoning_effort)
    return vector_store, citation_graph, pipeline, LiteratureReviewAgent(retriever=retriever, llm_client=llm_client)


@contextmanager
def _open_lightrag():
    engine = LightRAGEngine()
    try:
        yield engine
    finally:
        engine.close()


def _sync_local_pdfs(ingestor, citation_graph: CitationGraphStore, label: str) -> None:
    pdf_dir = settings.raw_pdf_dir
    ingested_ids = {n for n, attr in citation_graph.graph.nodes(data=True) if attr.get("ingested")}
    candidates = [p for p in sorted(pdf_dir.glob("*.pdf")) if sanitize_local_paper_id(p.stem) not in ingested_ids]
    if not candidates:
        print(f"[*] All local PDFs in {pdf_dir} are already indexed in {label}!")
        return
    print(f"[*] Found {len(candidates)} unindexed PDF files. Syncing to {label}...")
    total_chunks = 0
    for pdf in candidates:
        print(f"  -> Indexing '{pdf.name}'...")
        res = ingestor.ingest_local_pdf(pdf)
        n_chunks = res.get("chunks_indexed", 0)
        total_chunks += n_chunks
        print(f"     ✓ Added {res['paper_id']} ({n_chunks} chunks)")
    print(f"[+] Successfully indexed {len(candidates)} papers ({total_chunks} chunks) into {label}!")


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--engine", choices=["hybrid", "lightrag"], default=None, help="Override RAG engine")
    parser = argparse.ArgumentParser(description="MiniNotebook CLI — AI Literature Review & Research Assistant", parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", parents=[common], help="Search ArXiv, download, parse, and index papers")
    p_ing.add_argument("--query", "-q", required=True, help="ArXiv search query or ID")
    p_ing.add_argument("--max-papers", "-n", type=int, default=2, help="Number of papers to ingest")

    sub.add_parser("reindex", parents=[common], help="Re-embed all existing chunks with the active embedding model")
    sub.add_parser("sync-local", parents=[common], help="Scan data/raw_pdfs and ingest all unindexed PDF files")

    p_ask = sub.add_parser("ask", parents=[common], help="Ask a literature review question")
    p_ask.add_argument("--question", "-q", required=True, help="Research question to ask")
    p_ask.add_argument("--mode", choices=["hybrid", "dense", "sparse", "local", "global", "mix", "naive"], default="hybrid")
    p_ask.add_argument("--provider", choices=["gemini", "openai", "deepseek", "groq", "openrouter", "ollama", "together", "mistral", "custom"], default=None)
    p_ask.add_argument("--base-url", default=None)
    p_ask.add_argument("--model", default=None)
    p_ask.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "off"])
    p_ask.add_argument("--language", default="vi", choices=["vi", "en"])

    sub.add_parser("stats", parents=[common], help="Show Vector DB and Citation Graph statistics")
    sub.add_parser("eval", parents=[common], help="Run RAG evaluation & ablation benchmark")

    p_sync = sub.add_parser("sync", parents=[common], help="Sync local storage with Google Drive")
    p_sync.add_argument("sync_action", choices=["pull", "push", "status"])
    p_sync.add_argument("--allow-delete", action="store_true", help="Allow tracked remote deletions on push")
    return parser


def main():
    args = _build_parser().parse_args()
    engine_choice = (args.engine or settings.rag_engine or "hybrid").strip().lower()
    if engine_choice not in ("hybrid", "lightrag"):
        engine_choice = "hybrid"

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
        print(f"[*] Ingesting up to {args.max_papers} papers for query: '{args.query}' (engine={engine_choice})...")
        if engine_choice == "lightrag":
            with _open_lightrag() as engine:
                res = engine.ingest_topic(query=args.query, max_papers=args.max_papers)
        else:
            res = IngestionPipeline(HybridVectorStore(), CitationGraphStore()).ingest_topic(query=args.query, max_papers=args.max_papers)
        if drive_sync is not None:
            drive_sync.flush()
        print(json.dumps(res, indent=2))

    elif args.command == "reindex":
        if engine_choice == "lightrag":
            print("[*] Re-ingesting local PDFs into LightRAG...")
            with _open_lightrag() as engine:
                pdfs = sorted(settings.raw_pdf_dir.glob("*.pdf"))
                total_chunks = sum(int(engine.ingest_local_pdf(pdf).get("chunks_indexed", 0)) for pdf in pdfs)
                print(f"[+] Re-indexed {len(pdfs)} PDF(s) ({total_chunks} chunks) into LightRAG!")
        else:
            vs = HybridVectorStore()
            print(f"[*] Re-embedding all stored chunks using {type(vs.embedder).__name__} ({getattr(vs.embedder, 'model_name', 'default')})...")
            print(f"[+] Successfully re-embedded {vs.reindex_all()} chunks!")
        if drive_sync is not None:
            drive_sync.flush()

    elif args.command == "sync-local":
        if engine_choice == "lightrag":
            with _open_lightrag() as engine:
                _sync_local_pdfs(engine, engine.citation_graph, "LightRAG")
        else:
            cg = CitationGraphStore()
            _sync_local_pdfs(IngestionPipeline(HybridVectorStore(), cg), cg, "Qdrant & Citation Graph")
        if drive_sync is not None:
            drive_sync.flush()

    elif args.command == "ask":
        lang = getattr(args, "language", "vi")
        llm_kw = dict(provider=args.provider, base_url=args.base_url, model_name=args.model, reasoning_effort=args.reasoning_effort)
        try:
            if engine_choice == "lightrag":
                client = LLMClient(**llm_kw)
                with _open_lightrag() as engine:
                    response = engine.run(args.question, language=lang, mode=args.mode, llm_client=client)
            else:
                _, _, _, agent = build_components(search_mode=args.mode, **llm_kw)
                response = agent.run(args.question, language=lang)
        except ValueError as exc:
            raise SystemExit(f"Error: {exc}") from None
        print("\n=== DECOMPOSED SUB-QUERIES ===")
        for sq in response.sub_queries:
            print(f" - {sq}")
        print("\n=== SYNTHESIZED LITERATURE REVIEW ===")
        print(response.answer)
        print(f"\nGrounded Check: {response.is_grounded} | Citations used: {len(response.citations)}")

    elif args.command == "stats":
        if engine_choice == "lightrag":
            with _open_lightrag() as engine:
                stats = engine.get_stats()
        else:
            vs, cg = HybridVectorStore(), CitationGraphStore()
            stats = {**cg.get_stats(), "engine": "hybrid", "indexed_chunks": len(vs.chunks_by_id), "embedder": type(vs.embedder).__name__}
        print(json.dumps(stats, indent=2))

    elif args.command == "eval":
        evaluator = RAGEvaluator()
        vs = HybridVectorStore()
        samples = build_dynamic_benchmark(vs)
        if engine_choice == "lightrag":
            with _open_lightrag() as engine:
                print(f"[*] Running LightRAG evaluation across {len(samples)} questions...")
                ablation = {"lightrag": evaluator.run_benchmark(agent=engine, samples=samples)}
        else:
            print(f"[*] Running Dynamic Ablation Study across {len(samples)} questions...")
            ablation = evaluator.run_ablation_study(vector_store=vs, citation_graph=CitationGraphStore(), samples=samples)
        print("\n=== ABLATION BENCHMARK SUMMARY ===")
        header = f"{'Mode':<10} | {'Ctx Precision':<14} | {'Ctx Recall':<12} | {'Faithfulness':<14} | {'Ans Relevance':<14}"
        print(header + "\n" + "-" * len(header))
        for m_name, m in ablation.items():
            print(f"{m_name:<10} | {m['mean_context_precision']:<14.3f} | {m['mean_context_recall']:<12.3f} | {m['mean_citation_faithfulness']:<14.3f} | {m['mean_answer_relevance']:<14.3f}")


if __name__ == "__main__":
    main()
