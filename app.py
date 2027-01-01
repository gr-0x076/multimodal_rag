"""
ContextMesh — Multimodal RAG Application
Interactive Streamlit Interface and CLI Grounded Answering Tool.

Usage:
    streamlit run app.py                      # Launch interactive UI
    python app.py                             # Run default query via CLI
    python app.py "Your custom query here"    # Run a custom query via CLI
"""

import glob
import html
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

root_dir = str(Path(__file__).resolve().parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from knowledge.schema import Evidence, GroundedAnswer, format_timestamp, format_timestamp_range
from knowledge.relationships import RelationshipStatus, get_relationship_record, get_relationship_status
from retrieval.grounding import REFUSAL_PHRASE, build_grounded_answer
from retrieval.search import ContextMeshRetriever, load_evidence_file
from llm.groq_client import GroqClient
from pipeline.ingest import ingest_all


def _format_evidence_location(ev: Evidence) -> str:
    start = ev.start_s if ev.start_s is not None else ev.timestamp
    if start is not None:
        if ev.metadata.get("timestamp"):
            return str(ev.metadata["timestamp"])
        if ev.end_s is not None and ev.end_s > start:
            return format_timestamp_range(start, ev.end_s)
        return format_timestamp(start)
    if ev.page is not None:
        return f"p. {ev.page}"
    return ev.modality


def _format_edge_summary(ev: Evidence) -> str:
    candidate_ids = sorted(
        set(ev.relationships) | set(ev.metadata.get("edge_records", {}).keys())
    )
    parts: List[str] = []
    for nid in candidate_ids:
        rec = get_relationship_record(ev, nid)
        if rec is None:
            continue
        status = rec.get("status", RelationshipStatus.POSSIBLE)
        sigs = rec.get("signals", {})
        sig_labels: List[str] = []
        if sigs.get("temporal_proximity"):
            sig_labels.append("temporal")
        if sigs.get("entity_overlap"):
            shared = ",".join(sigs.get("shared_entities", []))
            sig_labels.append(f"entity:{shared}" if shared else "entity")
        if sigs.get("semantic_similarity") is not None:
            sig_labels.append(f"semantic:{sigs['semantic_similarity']:.2f}")
        if sigs.get("explicit_reference"):
            sig_labels.append("explicit_ref")
        detail = ",".join(sig_labels) if sig_labels else "unspecified"
        parts.append(f"{nid} [{status}: {detail}]")
    return "; ".join(parts)

DEFAULT_QUERY = "What architecture was proposed to reduce database load, and what visual/document evidence supports it?"
EVIDENCE_PATH = os.path.join(root_dir, "data", "processed", "evidence.json")


def _resolve_asset_path(ev: Evidence) -> Optional[str]:
    """Resolve an image/frame/video asset across data/raw/, data/, and metadata."""
    if ev.modality == "video_frame":
        fp = ev.metadata.get("frame_path")
        if fp and os.path.exists(fp):
            return fp
    elif ev.modality == "image":
        ip = ev.metadata.get("image_path")
        if ip and os.path.exists(ip):
            return ip
        for candidate in (
            os.path.join(root_dir, "data", "raw", ev.source),
            os.path.join(root_dir, "data", ev.source),
        ):
            if os.path.exists(candidate):
                return candidate
    elif ev.modality == "audio":
        for candidate in (
            os.path.join(root_dir, "data", "raw", ev.source),
            os.path.join(root_dir, "data", ev.source),
        ):
            if os.path.exists(candidate):
                return candidate
    return None


def _load_or_ingest(verbose: bool = False) -> List[Evidence]:
    if not os.path.exists(EVIDENCE_PATH):
        if verbose:
            print("evidence.json not found. Running multimodal ingestion...")
        ingest_all(
            data_dir=os.path.join(root_dir, "data"),
            processed_dir=os.path.join(root_dir, "data", "processed"),
        )
    return load_evidence_file(EVIDENCE_PATH)


def ask(
    question: str,
    top_k: int = 5,
    use_graph: bool = True,
    use_visual: bool = False,
    use_dense: bool = True,
    verbose: bool = False,
    retriever: Optional[ContextMeshRetriever] = None,
) -> GroundedAnswer:
    """
    Execute the ContextMesh pipeline:
      1. Hybrid retrieval (BM25 + dense + RRF) with optional SigLIP visual arm.
      2. Optional re-scored 1-hop graph expansion.
      3. Objective multi-modal abstention cutoff.
      4. Grounded Groq synthesis + citation verification (no mock answers).
    """
    if retriever is None:
        all_evidence = _load_or_ingest(verbose=verbose)
        retriever = ContextMeshRetriever(evidence=all_evidence, use_dense=use_dense)

    ret = retriever.retrieve_with_scores(
        question,
        top_k=top_k,
        use_graph=use_graph,
        use_visual=use_visual,
        enforce_abstention=True,
    )
    if verbose:
        print(
            f"[Retrieval] abstained={ret.abstained} "
            f"max_bm25={ret.max_bm25:.3f} max_dense={ret.max_dense:.3f} "
            f"max_visual={ret.max_visual:.3f}"
        )
        print(f"[Seeds]: {ret.seed_ids}")
        if ret.expanded_ids:
            print(f"[Graph-added]: {ret.expanded_ids}")

    base_meta = {
        "seed_ids": ret.seed_ids,
        "expanded_ids": ret.expanded_ids,
        "expanded_relationship_statuses": ret.expanded_relationship_statuses,
        "top_k": top_k,
        "use_graph": use_graph,
        "use_visual": use_visual,
        "max_bm25": round(ret.max_bm25, 4),
        "max_dense": round(ret.max_dense, 4),
        "max_visual": round(ret.max_visual, 4),
    }

    if ret.abstained or not ret.evidence:
        return build_grounded_answer(
            query=question,
            answer_text=REFUSAL_PHRASE,
            cited_evidence=[],
            engine="abstention-cutoff",
            citations=[],
            refused=True,
            metadata=base_meta,
        )

    client = GroqClient(temperature=0.0)
    grounded = client.answer(question, ret.evidence)
    grounded.metadata.update(base_meta)
    return grounded


def print_cli_result(result: GroundedAnswer) -> None:
    print("\n" + "=" * 70)
    print("  ContextMesh — Multimodal RAG Grounded Answer")
    print("=" * 70)
    print(f"\nQuestion: {result.query}\n")
    print("-" * 70)
    print(f"\n{result.answer}\n")
    print("-" * 70)
    print("\nMetadata:")
    print(f"  engine       : {result.metadata.get('engine', 'unknown')}")
    print(f"  refused      : {result.refused}")
    print(f"  citations    : {result.citations}")
    print(f"  seed_ids     : {result.metadata.get('seed_ids', [])}")
    print(f"  graph_added  : {result.metadata.get('expanded_ids', [])}")
    if result.metadata.get("expanded_relationship_statuses"):
        print(f"  edge_status  : {result.metadata.get('expanded_relationship_statuses')}")
    if result.metadata.get("claim_summary"):
        print(f"  claim_checks : {result.metadata['claim_summary'].get('counts', {})}")

    if result.cited_evidence:
        print(f"\nRetrieved Evidence ({len(result.cited_evidence)} items, modalities: {', '.join(result.modalities_used)}):")
        for ev in result.cited_evidence:
            loc = f" @ {_format_evidence_location(ev)}" if (ev.start_s is not None or ev.timestamp is not None or ev.page is not None) else ""
            print(f"  * {ev.source}{loc}  [{ev.modality}] ({ev.id})")
    print("=" * 70)


def run_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="ContextMesh — Multimodal RAG",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .main-header {
                font-size: 2.2rem;
                font-weight: 700;
                background: linear-gradient(90deg, #3B82F6, #8B5CF6);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 0.2rem;
            }
            .sub-header { color: #64748B; font-size: 1.02rem; margin-bottom: 1.2rem; }
            .answer-card {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 1.1rem 1.4rem;
                margin-bottom: 1.2rem;
            }
            .badge-ok { background: #DCFCE7; color: #166534; padding: 0.2rem 0.6rem; border-radius: 9999px; font-size: 0.8rem; font-weight: 600; }
            .badge-refuse { background: #FEE2E2; color: #991B1B; padding: 0.2rem 0.6rem; border-radius: 9999px; font-size: 0.8rem; font-weight: 600; }
            .modality-badge { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 6px; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; }
            .mod-audio { background: #E0E7FF; color: #3730A3; }
            .mod-video { background: #FCE7F3; color: #9D174D; }
            .mod-pdf { background: #FEF08A; color: #854D0E; }
            .mod-image { background: #CCFBF1; color: #115E59; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner="Loading retrieval index...")
    def get_retriever(evidence_mtime: float) -> ContextMeshRetriever:
        _ = evidence_mtime
        return ContextMeshRetriever(evidence=_load_or_ingest(verbose=False), use_dense=True)

    with st.sidebar:
        st.markdown("### ContextMesh Pipeline")
        st.caption("Hybrid BM25 + Dense + RRF + Optional Graph")
        st.markdown("---")
        ev_count = len(load_evidence_file(EVIDENCE_PATH)) if os.path.exists(EVIDENCE_PATH) else 0
        st.write(f"Indexed Evidence Nodes: **{ev_count}**")

        top_k = st.slider("Top-K Evidence", min_value=2, max_value=10, value=5)
        use_graph = st.toggle("Enable 1-hop Graph Expansion", value=True)
        use_visual = st.toggle("Enable SigLIP Visual Arm", value=False, help="Downloads google/siglip-base-patch16-224 on first run.")

        if st.button("Re-run Ingestion Pipeline", width="stretch"):
            with st.spinner("Ingesting videos, audio, PDFs, and images..."):
                ingest_all(
                    data_dir=os.path.join(root_dir, "data"),
                    processed_dir=os.path.join(root_dir, "data", "processed"),
                )
                st.cache_resource.clear()
                st.rerun()

        st.markdown("---")
        st.subheader("Groq API Key")
        custom_key = st.text_input("GROQ_API_KEY (Optional override)", type="password")
        if custom_key:
            os.environ["GROQ_API_KEY"] = custom_key.strip()

    st.markdown('<div class="main-header">ContextMesh — Multimodal RAG</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Hybrid Retrieval, Cross-Modal Graph Linking, Timestamped Citation Verification & Abstention</div>',
        unsafe_allow_html=True,
    )

    if "jump_video" not in st.session_state:
        st.session_state["jump_video"] = None

    user_query = st.text_input(
        "Ask a multimodal question:",
        value=DEFAULT_QUERY,
        placeholder="e.g. What architecture was proposed to reduce database load?",
    )

    if user_query:
        mtime = os.path.getmtime(EVIDENCE_PATH) if os.path.exists(EVIDENCE_PATH) else 0.0
        retriever = get_retriever(mtime)

        ret = retriever.retrieve_with_scores(
            user_query,
            top_k=top_k,
            use_graph=use_graph,
            use_visual=use_visual,
            enforce_abstention=True,
        )

        grounded_ans: Optional[GroundedAnswer] = None
        llm_error: Optional[str] = None
        if ret.abstained or not ret.evidence:
            grounded_ans = build_grounded_answer(
                query=user_query,
                answer_text=REFUSAL_PHRASE,
                cited_evidence=[],
                engine="abstention-cutoff",
                citations=[],
                refused=True,
            )
        else:
            try:
                grounded_ans = GroqClient(temperature=0.0).answer(user_query, ret.evidence)
            except Exception as e:
                llm_error = str(e)

        st.markdown("### Grounded Answer")
        if grounded_ans is not None:
            badge_html = (
                '<span class="badge-refuse">Abstained (Insufficient Evidence)</span>'
                if grounded_ans.refused
                else f'<span class="badge-ok">Verified ({html.escape(grounded_ans.metadata.get("engine", "groq"))})</span>'
            )
            st.markdown(
                f"""
                <div class="answer-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.6rem;">
                        <strong>Response</strong>{badge_html}
                    </div>
                    <div style="font-size:1.05rem;line-height:1.6;">{html.escape(grounded_ans.answer)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if grounded_ans.citations:
                st.caption(f"Verified citations: {'  '.join(grounded_ans.citations)}")
            claim_results = grounded_ans.metadata.get("claim_results") or []
            if claim_results:
                counts = (grounded_ans.metadata.get("claim_summary") or {}).get("counts", {})
                with st.expander(
                    f"Claim Verification Details (supported={counts.get('supported', 0)}, "
                    f"uncertain={counts.get('uncertain', 0)}, "
                    f"unsupported={counts.get('unsupported', 0)}, "
                    f"invalid_ref={counts.get('invalid_reference', 0)}, "
                    f"missing_ref={counts.get('unsubstantiated_due_to_missing_reference', 0)})"
                ):
                    st.dataframe([
                        {
                            "Claim": cr.get("claim", ""),
                            "Status": cr.get("status", ""),
                            "Evidence IDs": ", ".join(cr.get("evidence_ids", [])),
                            "Ref Valid": cr.get("reference_valid", False),
                            "Rel Valid": cr.get("relationship_valid", False),
                            "Semantic": cr.get("semantic_status") or "-",
                            "Reasons": "; ".join(cr.get("reasons", [])),
                        }
                        for cr in claim_results
                    ], width="stretch")
        else:
            st.error(f"LLM generation failed (no mock fallback): {llm_error}")
            st.info("Retrieved evidence is shown below so you can inspect sources directly.")

        # Signal diagnostics
        st.caption(
            f"Retrieval signals — max BM25: `{ret.max_bm25:.3f}` | "
            f"max Dense: `{ret.max_dense:.3f}` | max Visual: `{ret.max_visual:.3f}` | "
            f"graph-added: `{ret.expanded_ids}` | "
            f"edge-statuses: `{ret.expanded_relationship_statuses}`"
        )
        if any(s == RelationshipStatus.POSSIBLE for s in ret.expanded_relationship_statuses.values()):
            st.warning(
                "One or more graph-expanded items are linked only by `possible` (unverified) relationships."
            )

        # Jump-to-timestamp video player
        if st.session_state["jump_video"]:
            v_path, v_start, v_label = st.session_state["jump_video"]
            if os.path.exists(v_path):
                st.markdown(f"#### Video Preview — {v_label}")
                st.video(v_path, start_time=int(v_start))

        shown_evidence = ret.evidence
        st.markdown(f"### Supporting Evidence ({len(shown_evidence)} items)")
        tab1, tab2 = st.tabs(["Evidence Cards", "Relationship Graph"])

        with tab1:
            col_l, col_r = st.columns(2)
            audio_items = [e for e in shown_evidence if e.modality == "audio"]
            pdf_items = [e for e in shown_evidence if e.modality == "pdf"]
            frame_items = [e for e in shown_evidence if e.modality == "video_frame"]
            image_items = [e for e in shown_evidence if e.modality == "image"]

            with col_l:
                for ev in audio_items:
                    span = ev.metadata.get("timestamp") or format_timestamp(ev.timestamp or 0.0)
                    with st.expander(f"[{span}] {ev.source} ({ev.id})", expanded=True):
                        st.markdown('<span class="modality-badge mod-audio">AUDIO</span>', unsafe_allow_html=True)
                        st.write(ev.content)
                        v_path = _resolve_asset_path(ev)
                        if v_path and os.path.exists(v_path):
                            if st.button(f"Jump to {format_timestamp(ev.timestamp or 0.0)}", key=f"jump_{ev.id}"):
                                st.session_state["jump_video"] = (v_path, ev.timestamp or 0.0, f"{ev.source} @ {span}")
                                st.rerun()
                        if ev.relationships:
                            st.caption(f"Connected: {_format_edge_summary(ev)}")

                for ev in pdf_items:
                    with st.expander(f"[p. {ev.page}] {ev.source} ({ev.id})", expanded=True):
                        st.markdown('<span class="modality-badge mod-pdf">PDF</span>', unsafe_allow_html=True)
                        st.write(ev.content)
                        if ev.relationships:
                            st.caption(f"Connected: {_format_edge_summary(ev)}")

            with col_r:
                for ev in frame_items:
                    ts_fmt = _format_evidence_location(ev)
                    with st.expander(f"[{ts_fmt}] {ev.source} ({ev.id})", expanded=True):
                        st.markdown('<span class="modality-badge mod-video">VIDEO FRAME</span>', unsafe_allow_html=True)
                        f_path = _resolve_asset_path(ev)
                        if f_path:
                            st.image(f_path, caption=f"{ev.source} @ {ts_fmt}", width="stretch")
                        st.write(ev.content)
                        v_candidate = os.path.join(root_dir, "data", "raw", ev.source)
                        if os.path.exists(v_candidate):
                            jump_ts = ev.start_s if ev.start_s is not None else (ev.timestamp or 0.0)
                            if st.button(f"Jump to {ts_fmt}", key=f"jump_{ev.id}"):
                                st.session_state["jump_video"] = (v_candidate, jump_ts, f"{ev.source} @ {ts_fmt}")
                                st.rerun()
                        if ev.relationships:
                            st.caption(f"Connected: {_format_edge_summary(ev)}")

                for ev in image_items:
                    with st.expander(f"{ev.source} ({ev.id})", expanded=True):
                        st.markdown('<span class="modality-badge mod-image">IMAGE</span>', unsafe_allow_html=True)
                        img_path = _resolve_asset_path(ev)
                        if img_path:
                            st.image(img_path, caption=ev.source, width="stretch")
                        st.write(ev.content)
                        if ev.relationships:
                            st.caption(f"Connected: {_format_edge_summary(ev)}")

        with tab2:
            rows = []
            for ev in shown_evidence:
                loc = _format_evidence_location(ev)
                edge_ids = sorted(
                    set(ev.relationships) | set(ev.metadata.get("edge_records", {}).keys())
                )
                statuses = sorted({
                    get_relationship_status(ev, nid) or RelationshipStatus.POSSIBLE
                    for nid in edge_ids
                })
                rows.append({
                    "Node ID": ev.id,
                    "Modality": ev.modality,
                    "Source": ev.source,
                    "Location": loc,
                    "Confidence": ev.confidence if ev.confidence is not None else "-",
                    "Entities": ", ".join(ev.entities),
                    "Relationship Status": ", ".join(statuses) if statuses else "-",
                    "Edges & Signals": _format_edge_summary(ev) or "-",
                })
            st.dataframe(rows, width="stretch")

    with st.expander("Explore Dataset Files"):
        raw_files = sorted(glob.glob(os.path.join(root_dir, "data", "raw", "*")))
        root_files = sorted(
            f for f in glob.glob(os.path.join(root_dir, "data", "*"))
            if os.path.isfile(f) and not f.endswith(".gitkeep")
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**`data/raw/`**")
            st.code("\n".join(os.path.basename(f) for f in raw_files) or "(empty — add talk .mp4, PDFs, diagrams)")
        with c2:
            st.markdown("**`data/`**")
            st.code("\n".join(os.path.basename(f) for f in root_files) or "(empty)")


if __name__ == "__main__":
    is_streamlit = any("streamlit" in arg for arg in sys.argv) or ("STREAMLIT_SERVER_PORT" in os.environ)
    if not is_streamlit:
        try:
            import inspect

            is_streamlit = any("streamlit" in frame.filename for frame in inspect.stack())
        except Exception:
            pass

    if is_streamlit:
        run_streamlit_app()
    else:
        q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_QUERY
        result = ask(q, verbose=True)
        print_cli_result(result)
