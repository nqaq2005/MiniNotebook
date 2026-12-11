import argparse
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
    retriever = HybridGraphRetriever(
        vector_store=vector_store,
        citation_graph=citation_graph,
        search_mode=search_mode,
    )
    pipeline = IngestionPipeline(
        vector_store=vector_store,
        citation_graph=citation_graph,
    )
    llm_client = LLMClient(
        provider=provider,
        base_url=base_url,
        model_name=model_name,
        reasoning_effort=reasoning_effort,
    )
    agent = LiteratureReviewAgent(retriever=retriever, llm_client=llm_client)
    return vector_store, citation_graph, pipeline, agent


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--engine",
        choices=["hybrid", "lightrag"],
        default=None,
        help="Override RAG engine ('hybrid' or 'lightrag'; defaults to RAG_ENGINE setting)",
    )

    parser = argparse.ArgumentParser(
        description="MiniNotebook CLI — AI Literature Review & Research Assistant",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", parents=[common], help="Search ArXiv, download, parse, and index papers")
    ingest_parser.add_argument("--query", "-q", required=True, help="ArXiv search query or ID")
    ingest_parser.add_argument("--max-papers", "-n", type=int, default=2, help="Number of papers to ingest")

    subparsers.add_parser(
        "reindex",
        parents=[common],
        help="Re-embed all existing chunks in Qdrant with the active neural BGE Embedding model",
    )
    subparsers.add_parser(
        "sync-local",
        parents=[common],
        help="Scan data/raw_pdfs and automatically ingest all unindexed PDF files into Qdrant & Citation Graph",
    )

    ask_parser = subparsers.add_parser("ask", parents=[common], help="Ask a literature review question")
    ask_parser.add_argument("--question", "-q", required=True, help="Research question to ask")
    ask_parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "sparse", "local", "global", "mix", "naive"],
        default="hybrid",
        help="Retrieval mode (default: hybrid)",
    )
    ask_parser.add_argument(
        "--provider",
        choices=["gemini", "custom"],
        default=None,
        help="LLM provider: 'gemini' or 'custom' (OpenAI-compatible endpoint)",
    )
    ask_parser.add_argument(
        "--base-url",
        default=None,
        help="Custom LLM base URL (e.g. http://localhost:11434/v1 or custom proxy URL)",
    )
    ask_parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model name (e.g. gemini-2.5-flash, qwen2.5:7b)",
    )
    ask_parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high", "off"],
        help="Reasoning/thinking effort level (default: off)",
    )
    ask_parser.add_argument(
        "--language",
        default="vi",
        choices=["vi", "en"],
        help="Response language: 'vi' (Tiếng Việt) or 'en' (English)",
    )

    subparsers.add_parser("stats", parents=[common], help="Show Vector DB and Citation Graph statistics")
    subparsers.add_parser("eval", parents=[common], help="Run RAG evaluation & ablation benchmark (Dense vs BM25 vs Hybrid)")

    sync_parser = subparsers.add_parser("sync", parents=[common], help="Sync local storage with Google Drive (requires DRIVE_SYNC_DIR)")
    sync_parser.add_argument("sync_action", choices=["pull", "push", "status"], help="DriveSync action")
    sync_parser.add_argument("--allow-delete", action="store_true", help="Allow tracked remote deletions on push")

    args = parser.parse_args()
    engine_choice = (args.engine or settings.rag_engine or "hybrid").strip().lower()
    if engine_choice not in ("hybrid", "lightrag"):
        engine_choice = "hybrid"
    mode = getattr(args, "mode", "hybrid")
    provider = getattr(args, "provider", None)
    base_url = getattr(args, "base_url", None)
    model_name = getattr(args, "model", None)
    reasoning_effort = getattr(args, "reasoning_effort", None)

    if args.command == "sync":
        drive_sync = DriveSync.from_settings()
        if drive_sync is None:
            print(json.dumps({"error": "DriveSync is disabled (set DRIVE_SYNC_DIR)."}, indent=2))
            raise SystemExit(1)
        if args.sync_action == "pull":
            rep = drive_sync.pull()
            print(json.dumps(asdict(rep), indent=2))
            if not rep.ok:
                raise SystemExit(1)
        elif args.sync_action == "push":
            rep = drive_sync.push(allow_delete=bool(args.allow_delete))
            print(json.dumps(asdict(rep), indent=2))
            if not rep.ok:
                raise SystemExit(1)
        elif args.sync_action == "status":
            print(json.dumps(drive_sync.status(), indent=2))
        return

    drive_sync = DriveSync.from_settings()
    if drive_sync is not None and args.command in ("ingest", "reindex", "sync-local", "ask", "stats", "eval"):
        drive_sync.pull()

    if args.command == "ingest":
        print(f"[*] Ingesting up to {args.max_papers} papers for query: '{args.query}' (engine={engine_choice})...")
        if engine_choice == "lightrag":
            engine = LightRAGEngine()
            try:
                res = engine.ingest_topic(query=args.query, max_papers=args.max_papers)
            finally:
                engine.close()
        else:
            vector_store = HybridVectorStore()
            citation_graph = CitationGraphStore()
            pipeline = IngestionPipeline(vector_store=vector_store, citation_graph=citation_graph)
            res = pipeline.ingest_topic(query=args.query, max_papers=args.max_papers)
        if drive_sync is not None:
            drive_sync.flush()
        print(json.dumps(res, indent=2))

    elif args.command == "reindex":
        if engine_choice == "lightrag":
            print("[*] LightRAG manages its own knowledge-graph/vector index. Re-ingesting local PDFs into LightRAG...")
            engine = LightRAGEngine()
            try:
                pdfs = sorted(settings.raw_pdf_dir.glob("*.pdf"))
                total_chunks = 0
                for pdf in pdfs:
                    res = engine.ingest_local_pdf(pdf)
                    total_chunks += int(res.get("chunks_indexed", 0))
                print(f"[+] Re-indexed {len(pdfs)} PDF(s) ({total_chunks} chunks) into LightRAG!")
            finally:
                engine.close()
        else:
            vector_store = HybridVectorStore()
            embedder_name = type(vector_store.embedder).__name__
            print(f"[*] Re-embedding all stored chunks using {embedder_name} ({getattr(vector_store.embedder, 'model_name', 'default')})...")
            count = vector_store.reindex_all()
            print(f"[+] Successfully re-embedded {count} chunks!")
        if drive_sync is not None:
            drive_sync.flush()

    elif args.command == "sync-local":
        pdf_dir = settings.raw_pdf_dir
        if engine_choice == "lightrag":
            engine = LightRAGEngine()
            try:
                ingested_ids = {
                    n for n, attr in engine.citation_graph.graph.nodes(data=True) if attr.get("ingested")
                }
                candidates = [
                    p for p in sorted(pdf_dir.glob("*.pdf"))
                    if sanitize_local_paper_id(p.stem) not in ingested_ids
                ]
                if not candidates:
                    print(f"[*] All local PDFs in {pdf_dir} are already indexed in LightRAG!")
                else:
                    print(f"[*] Found {len(candidates)} unindexed PDF files. Syncing to LightRAG...")
                    total_chunks = 0
                    for pdf in candidates:
                        print(f"  -> Indexing '{pdf.name}'...")
                        res = engine.ingest_local_pdf(pdf)
                        n_chunks = res.get("chunks_indexed", 0)
                        total_chunks += n_chunks
                        print(f"     ✓ Added {res['paper_id']} ({n_chunks} chunks)")
                    print(f"[+] Successfully indexed {len(candidates)} papers ({total_chunks} chunks) into LightRAG!")
            finally:
                engine.close()
        else:
            vector_store = HybridVectorStore()
            citation_graph = CitationGraphStore()
            pipeline = IngestionPipeline(vector_store=vector_store, citation_graph=citation_graph)
            ingested_ids = {
                n for n, attr in citation_graph.graph.nodes(data=True) if attr.get("ingested")
            }
            candidates = [
                p for p in sorted(pdf_dir.glob("*.pdf"))
                if sanitize_local_paper_id(p.stem) not in ingested_ids
            ]
            if not candidates:
                print(f"[*] All local PDFs in {pdf_dir} are already indexed in Qdrant & Citation Graph!")
            else:
                print(f"[*] Found {len(candidates)} unindexed PDF files. Syncing to Qdrant...")
                total_chunks = 0
                for pdf in candidates:
                    print(f"  -> Indexing '{pdf.name}'...")
                    res = pipeline.ingest_local_pdf(pdf)
                    n_chunks = res.get("chunks_indexed", 0)
                    total_chunks += n_chunks
                    print(f"     ✓ Added {res['paper_id']} ({n_chunks} chunks)")
                print(f"[+] Successfully indexed {len(candidates)} papers ({total_chunks} chunks) into Qdrant!")
        if drive_sync is not None:
            drive_sync.flush()

    elif args.command == "ask":
        lang = getattr(args, "language", "vi")
        if engine_choice == "lightrag":
            engine = LightRAGEngine()
            try:
                llm_client = LLMClient(
                    provider=provider,
                    base_url=base_url,
                    model_name=model_name,
                    reasoning_effort=reasoning_effort,
                )
                response = engine.run(
                    args.question,
                    language=lang,
                    mode=mode,
                    llm_client=llm_client,
                )
            finally:
                engine.close()
        else:
            vector_store, citation_graph, _, agent = build_components(
                search_mode=mode,
                provider=provider,
                base_url=base_url,
                model_name=model_name,
                reasoning_effort=reasoning_effort,
            )
            response = agent.run(args.question, language=lang)
        print("\n=== DECOMPOSED SUB-QUERIES ===")
        for sq in response.sub_queries:
            print(f" - {sq}")
        print("\n=== SYNTHESIZED LITERATURE REVIEW ===")
        print(response.answer)
        print(f"\nGrounded Check: {response.is_grounded} | Citations used: {len(response.citations)}")

    elif args.command == "stats":
        if engine_choice == "lightrag":
            engine = LightRAGEngine()
            try:
                stats = engine.get_stats()
            finally:
                engine.close()
        else:
            vector_store = HybridVectorStore()
            citation_graph = CitationGraphStore()
            stats = citation_graph.get_stats()
            stats["engine"] = "hybrid"
            stats["indexed_chunks"] = len(vector_store.chunks_by_id)
            stats["embedder"] = type(vector_store.embedder).__name__
        print(json.dumps(stats, indent=2))

    elif args.command == "eval":
        evaluator = RAGEvaluator()
        if engine_choice == "lightrag":
            engine = LightRAGEngine()
            try:
                vector_store = HybridVectorStore()
                dynamic_samples = build_dynamic_benchmark(vector_store)
                print(f"[*] Running LightRAG evaluation across {len(dynamic_samples)} questions...")
                ablation = {"lightrag": evaluator.run_benchmark(agent=engine, samples=dynamic_samples)}
            finally:
                engine.close()
        else:
            vector_store = HybridVectorStore()
            citation_graph = CitationGraphStore()
            dynamic_samples = build_dynamic_benchmark(vector_store)
            print(f"[*] Running Dynamic Ablation Study across {len(dynamic_samples)} questions from your ingested papers...")
            ablation = evaluator.run_ablation_study(
                vector_store=vector_store,
                citation_graph=citation_graph,
                samples=dynamic_samples,
            )
        print("\n=== ABLATION BENCHMARK SUMMARY ===")
        header = f"{'Mode':<10} | {'Ctx Precision':<14} | {'Ctx Recall':<12} | {'Faithfulness':<14} | {'Ans Relevance':<14}"
        print(header)
        print("-" * len(header))
        for m_name, metrics in ablation.items():
            print(
                f"{m_name:<10} | "
                f"{metrics['mean_context_precision']:<14.3f} | "
                f"{metrics['mean_context_recall']:<12.3f} | "
                f"{metrics['mean_citation_faithfulness']:<14.3f} | "
                f"{metrics['mean_answer_relevance']:<14.3f}"
            )


if __name__ == "__main__":
    main()
