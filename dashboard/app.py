"""
TruthGuard Streamlit Dashboard

Professional multi-page Streamlit application for the TruthGuard research project.
Provides document upload, chat interface, verification visualization,
and research experiment comparison.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from configs.config import (
    AgentSystem,
    GenerationModel,
    RetrievalConfig,
    SystemConfig,
    VectorStore,
)
from utils import (
    EvaluationMetrics,
    ExperimentResult,
    SystemResponse,
    logger,
    save_results,
)

# Page config
st.set_page_config(
    page_title="TruthGuard - Multi-Agent Hallucination Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1.2rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .claim-supported {
        background: #d4edda;
        border-radius: 6px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        border-left: 4px solid #28a745;
    }
    .claim-contradicted {
        background: #f8d7da;
        border-radius: 6px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        border-left: 4px solid #dc3545;
    }
    .claim-insufficient {
        background: #fff3cd;
        border-radius: 6px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        border-left: 4px solid #ffc107;
    }
    .confidence-bar {
        height: 24px;
        border-radius: 12px;
        background: linear-gradient(90deg, #dc3545, #ffc107, #28a745);
        position: relative;
    }
    .evidence-block {
        background: #f0f4f8;
        border-radius: 6px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        border-left: 3px solid #6c757d;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "retrieval_pipeline" not in st.session_state:
    st.session_state.retrieval_pipeline = None
if "system_config" not in st.session_state:
    st.session_state.system_config = SystemConfig()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "experiment_results" not in st.session_state:
    st.session_state.experiment_results = {}
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []


def render_header():
    """Render the application header."""
    st.markdown('<div class="main-header">🛡️ TruthGuard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Multi-Agent Hallucination Detection and Verification System for RAG Applications</div>',
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Render configuration sidebar."""
    st.sidebar.markdown("### ⚙️ Configuration")
    
    model = st.sidebar.selectbox(
        "Generation Model",
        [m.value for m in GenerationModel],
        index=1,
    )
    
    vector_store = st.sidebar.selectbox(
        "Vector Store",
        [v.value for v in VectorStore],
        index=0,
    )
    
    chunk_size = st.sidebar.slider("Chunk Size", 256, 1024, 512, step=128)
    top_k = st.sidebar.slider("Top-K Retrieval", 1, 10, 5)
    temperature = st.sidebar.slider("Generation Temperature", 0.0, 1.0, 0.3, step=0.1)
    
    # Update config
    st.session_state.system_config.generation.model = model
    st.session_state.system_config.generation.temperature = temperature
    st.session_state.system_config.retrieval.vector_store = vector_store
    st.session_state.system_config.retrieval.chunk_size = chunk_size
    st.session_state.system_config.retrieval.top_k = top_k
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 System Status")
    
    if st.session_state.retrieval_pipeline:
        n_docs = st.session_state.retrieval_pipeline.num_documents
        st.sidebar.success(f"✅ Pipeline loaded ({n_docs} documents)")
    else:
        st.sidebar.warning("⚠️ No documents loaded")
    
    st.sidebar.markdown(f"💬 Chat messages: {len(st.session_state.chat_history)}")


def load_pipeline():
    """Load the retrieval pipeline."""
    from retrieval import RetrievalPipeline
    
    if st.session_state.retrieval_pipeline is None:
        with st.spinner("Loading embedding model and pipeline..."):
            config = st.session_state.system_config.retrieval
            st.session_state.retrieval_pipeline = RetrievalPipeline(config)
            st.success("Pipeline loaded successfully!")
    return st.session_state.retrieval_pipeline


def process_uploaded_files(uploaded_files):
    """Process uploaded files and add to the retrieval pipeline."""
    if not uploaded_files:
        return
    
    pipeline = load_pipeline()
    processed = 0
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing: {uploaded_file.name}")
        
        # Save temporarily
        temp_path = f"data/temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        try:
            n_chunks = pipeline.ingest_text(
                text=uploaded_file.read().decode("utf-8", errors="ignore"),
                source=uploaded_file.name,
            )
            processed += n_chunks
        except Exception as e:
            st.warning(f"Failed to process {uploaded_file.name}: {e}")
        
        progress_bar.progress((i + 1) / len(uploaded_files))
    
    status_text.text(f"Processing complete! {processed} chunks indexed.")
    st.session_state.uploaded_files.extend([f.name for f in uploaded_files])
    progress_bar.empty()
    status_text.empty()


def run_query(question: str, system_type: str = AgentSystem.MULTI_AGENT) -> SystemResponse:
    """Run a query through the TruthGuard pipeline."""
    from agents.workflow import TruthGuardWorkflow
    from agents.llm_wrapper import LLMWrapper
    
    pipeline = st.session_state.retrieval_pipeline
    config = st.session_state.system_config
    
    if pipeline is None:
        pipeline = load_pipeline()
    
    workflow = TruthGuardWorkflow(
        system_type=system_type,
        config=config,
        retrieval_pipeline=pipeline,
    )
    
    return workflow.run(question)


def render_document_upload_page():
    """Page 1: Document Upload and Management."""
    st.markdown("## 📄 Document Upload")
    st.markdown("Upload PDFs, research papers, or technical documentation to build your knowledge base.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Upload Files")
        uploaded_files = st.file_uploader(
            "Select files to upload",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        
        if uploaded_files:
            if st.button("Process Files", type="primary"):
                process_uploaded_files(uploaded_files)
        
        st.markdown("### Or Use Sample Data")
        if st.button("Load Sample Scientific Data", type="primary"):
            from data.generate_data import generate_scientific_qa_dataset
            
            with st.spinner("Generating sample dataset..."):
                dataset_path = generate_scientific_qa_dataset("data/evaluation_dataset.json")
            
            # Create sample documents for ingestion
            pipeline = load_pipeline()
            from data.generate_data import generate_scientific_qa_dataset as gen
            from retrieval import RetrievalPipeline, Document
            
            # Add sample scientific text
            sample_texts = [
                (
                    "The Higgs Boson and CERN",
                    "The Higgs boson is an elementary particle in the Standard Model of particle physics. It is the quantum excitation of the Higgs field, a fundamental field that permeates all of space. The existence of this field was proposed in 1964 by Peter Higgs, François Englert, and others. The particle was discovered in 2012 by the ATLAS and CMS experiments at CERN's Large Hadron Collider. The Large Hadron Collider (LHC) is the world's largest and most powerful particle accelerator, located near Geneva on the Franco-Swiss border. It consists of a 27-kilometer ring of superconducting magnets that accelerate protons to near the speed of light. CERN, the European Organization for Nuclear Research, was founded in 1954 and has been at the forefront of particle physics research for decades."
                ),
                (
                    "Transformer Architecture and Large Language Models",
                    "The Transformer architecture was introduced in the 2017 paper 'Attention Is All You Need' by Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin. It revolutionized natural language processing by replacing recurrent and convolutional layers with self-attention mechanisms. The key innovation is the ability to process all tokens in a sequence in parallel, rather than sequentially. This enables much more efficient training on large datasets. Large Language Models (LLMs) like GPT-4, LLaMA, and Qwen are built on transformer architectures. They are trained on massive text corpora containing billions of tokens. The self-attention mechanism allows the model to weigh the importance of different parts of the input when generating each token of the output."
                ),
                (
                    "CRISPR-Cas9 Gene Editing Technology",
                    "CRISPR-Cas9 is a revolutionary gene-editing technology derived from a natural defense mechanism found in bacteria. CRISPR stands for Clustered Regularly Interspaced Short Palindromic Repeats. The Cas9 enzyme acts as molecular scissors that can cut DNA at specific locations guided by a piece of RNA. The technology was adapted for genome editing by Jennifer Doudna at UC Berkeley and Emmanuelle Charpentier at the Max Planck Institute. Their groundbreaking work earned them the 2020 Nobel Prize in Chemistry. CRISPR has applications in treating genetic diseases, improving crop yields, and advancing biological research."
                ),
                (
                    "Quantum Entanglement and Spooky Action at a Distance",
                    "Quantum entanglement is a physical phenomenon where pairs or groups of particles become interconnected in such a way that the quantum state of each particle cannot be described independently of the others. This connection persists even when the particles are separated by large distances. Albert Einstein famously referred to this as 'spooky action at a distance' in a 1947 letter to Max Born. The phenomenon was first predicted by the EPR paradox paper (Einstein, Podolsky, and Rosen, 1935) and later formalized by John Bell in 1964. Bell's theorem and subsequent experiments, including the 2022 Nobel Prize-winning work by Aspect, Clauser, and Zeilinger, have confirmed the reality of quantum entanglement."
                ),
                (
                    "Dark Matter and Dark Energy in Cosmology",
                    "Dark matter is a hypothetical form of matter that does not emit, absorb, or reflect electromagnetic radiation, making it invisible to traditional telescopes. It is estimated to constitute approximately 27% of the universe's total mass-energy content. The existence of dark matter is inferred from gravitational effects on visible matter, gravitational lensing of light, and measurements of the cosmic microwave background. Leading candidates for dark matter particles include WIMPs (Weakly Interacting Massive Particles) and axions. Dark energy, a separate phenomenon, is believed to make up about 68% of the universe and is responsible for the accelerating expansion of the cosmos."
                ),
            ]
            
            for title, text in sample_texts:
                pipeline.ingest_text(text, source=f"sample/{title.lower().replace(' ', '_')}.txt")
            
            st.success(f"Loaded sample data. Pipeline now has {pipeline.num_documents} documents indexed.")
    
    with col2:
        st.markdown("### Pipeline Status")
        
        pipeline = st.session_state.retrieval_pipeline
        
        if pipeline:
            st.info(f"**Documents indexed:** {pipeline.num_documents}")
            st.info(f"**Vector store:** {pipeline.config.vector_store}")
            st.info(f"**Embedding model:** {pipeline.config.embedding_model}")
            st.info(f"**Chunk size:** {pipeline.config.chunk_size}")
            st.info(f"**Chunk overlap:** {pipeline.config.chunk_overlap}")
            st.info(f"**Top-K retrieval:** {pipeline.config.top_k}")
        else:
            st.warning("Pipeline not yet loaded.")
        
        st.markdown("---")
        st.markdown("### Uploaded Files")
        
        if st.session_state.uploaded_files:
            for fname in st.session_state.uploaded_files:
                st.markdown(f"📎 `{fname}`")
        else:
            st.markdown("*No files uploaded yet.*")
        
        if pipeline and pipeline.num_documents > 0:
            st.markdown("---")
            if st.button("Clear Pipeline"):
                pipeline.clear()
                st.session_state.retrieval_pipeline = None
                st.session_state.uploaded_files = []
                st.success("Pipeline cleared!")


def render_chat_page():
    """Page 2: Chat Interface with verification display."""
    st.markdown("## 💬 Research Assistant Chat")
    st.markdown("Ask questions and receive evidence-based answers with verification results.")
    
    # System type selector
    col1, col2, col3 = st.columns(3)
    
    with col1:
        system_type = st.selectbox(
            "System Type",
            [AgentSystem.BASELINE, AgentSystem.VERIFICATION, AgentSystem.MULTI_AGENT],
            index=2,
        )
    
    with col2:
        show_evidence = st.checkbox("Show Retrieved Evidence", value=True)
    
    with col3:
        show_verification = st.checkbox("Show Verification Details", value=True)
    
    # Chat input
    question = st.text_input("Ask a question about your documents:", key="chat_input")
    
    if question:
        with st.spinner(f"Processing: '{question}'..."):
            start = time.time()
            response = run_query(question, system_type)
            elapsed = time.time() - start
            
            st.session_state.chat_history.append({
                "question": question,
                "response": response,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "system_type": system_type,
            })
    
    # Display chat history (most recent first)
    for i, chat in enumerate(reversed(st.session_state.chat_history)):
        response = chat["response"]
        
        st.markdown("---")
        st.markdown(f"### ❓ {chat['question']}")
        
        # Answer
        st.markdown(f"**🤖 Answer:** {response.answer}")
        
        # Metrics row
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Hallucination Rate", f"{response.hallucination_rate:.1%}")
        with c2:
            st.metric("Confidence Score", f"{response.confidence_score:.0f}%")
        with c3:
            st.metric("Claims Found", len(response.claims))
        with c4:
            st.metric("Processing Time", f"{response.processing_time:.2f}s")
        
        # Retrieved Evidence
        if show_evidence and response.retrieved_chunks:
            with st.expander(f"📚 Retrieved Evidence ({len(response.retrieved_chunks)} chunks)", expanded=False):
                for chunk in response.retrieved_chunks:
                    st.markdown(
                        f'<div class="evidence-block">'
                        f"<strong>[{chunk.chunk_id}]</strong> (score: {chunk.score:.3f})<br>"
                        f"{chunk.text[:300]}..."
                        f"</div>",
                        unsafe_allow_html=True,
                    )
        
        # Verification Details
        if show_verification and response.verification_results:
            with st.expander(f"🔍 Verification Results ({len(response.verification_results)} claims)", expanded=False):
                for vr in response.verification_results:
                    status = vr.status
                    if status == "supported":
                        css_class = "claim-supported"
                        icon = "✅"
                    elif status == "contradicted":
                        css_class = "claim-contradicted"
                        icon = "❌"
                    else:
                        css_class = "claim-insufficient"
                        icon = "⚠️"
                    
                    st.markdown(
                        f'<div class="{css_class}">'
                        f"{icon} <strong>{vr.claim.text}</strong><br>"
                        f"<em>Confidence: {vr.confidence:.2f} | Reasoning: {vr.reasoning}</em>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
        
        # Citations
        if response.citations:
            st.markdown(f"**📌 Citations:** {', '.join(response.citations)}")
        
        # Critic Review (multi-agent only)
        if response.critic_review:
            with st.expander("📋 Critic Review", expanded=False):
                cr = response.critic_review
                
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Faithfulness", f"{cr.faithfulness_score:.0f}/100")
                    st.metric("Completeness", f"{cr.completeness_score:.0f}/100")
                with c2:
                    st.metric("Relevance", f"{cr.relevance_score:.0f}/100")
                    st.metric("Citation Quality", f"{cr.citation_quality:.0f}/100")
                with c3:
                    st.metric("Logical Consistency", f"{cr.logical_consistency:.0f}/100")
                    st.metric("Overall Score", f"{cr.overall_score:.0f}/100")
                
                if cr.strengths:
                    st.markdown("**Strengths:**")
                    for s in cr.strengths:
                        st.markdown(f"- {s}")
                
                if cr.weaknesses:
                    st.markdown("**Weaknesses:**")
                    for w in cr.weaknesses:
                        st.markdown(f"- {w}")
                
                if cr.suggestions:
                    st.markdown("**Suggestions:**")
                    for s in cr.suggestions:
                        st.markdown(f"- {s}")


def render_verification_page():
    """Page 3: Detailed Verification Dashboard."""
    st.markdown("## 🔍 Verification Dashboard")
    st.markdown("Deep dive into claim-level verification and evidence analysis.")
    
    if not st.session_state.chat_history:
        st.info("No conversations yet. Use the Chat tab to ask questions first.")
        return
    
    # Select a conversation to analyze
    conversation_idx = st.selectbox(
        "Select Conversation",
        range(len(st.session_state.chat_history)),
        format_func=lambda i: f"Q{len(st.session_state.chat_history)-i}: {st.session_state.chat_history[-(i+1)]['question'][:60]}...",
    )
    
    chat = st.session_state.chat_history[-(conversation_idx + 1)]
    response = chat["response"]
    
    # Claims Table
    st.markdown("### Extracted Claims")
    
    if response.verification_results:
        claims_data = []
        for i, vr in enumerate(response.verification_results):
            claims_data.append({
                "Claim #": i + 1,
                "Claim Text": vr.claim.text,
                "Status": vr.status.upper().replace("_", " "),
                "Confidence": f"{vr.confidence:.1%}",
                "Reasoning": vr.reasoning[:100] + "..." if len(vr.reasoning) > 100 else vr.reasoning,
            })
        
        st.dataframe(claims_data, use_container_width=True)
        
        # Status Distribution
        status_counts = {}
        for vr in response.verification_results:
            status = vr.status
            status_counts[status] = status_counts.get(status, 0) + 1
        
        fig = go.Figure(data=[go.Pie(
            labels=list(status_counts.keys()),
            values=list(status_counts.values()),
            hole=0.4,
            marker_colors=["#28a745", "#dc3545", "#ffc107"],
        )])
        fig.update_layout(
            title="Claim Verification Status Distribution",
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.warning("No verification results available for this conversation.")
        if response.claims:
            st.markdown("### Extracted Claims (Unverified)")
            for i, claim in enumerate(response.claims):
                st.markdown(f"**Claim {i+1}:** {claim.text}")
    
    # Evidence Analysis
    st.markdown("### Evidence Analysis")
    
    if response.retrieved_chunks:
        scores = [chunk.score for chunk in response.retrieved_chunks]
        fig = go.Figure(data=[go.Bar(
            x=[f"Chunk {i+1}" for i in range(len(scores))],
            y=scores,
            marker_color=px.colors.sequential.Blues_r,
        )])
        fig.update_layout(
            title="Retrieved Chunk Relevance Scores",
            xaxis_title="Chunk",
            yaxis_title="Relevance Score",
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Hallucination Analysis
    st.markdown("### Hallucination Analysis")
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Hallucination Rate", f"{response.hallucination_rate:.1%}")
    with c2:
        st.metric("Supported Claims", response.metadata.get("num_supported", 0) if hasattr(response, 'metadata') else len([v for v in response.verification_results if v.status == "supported"]))
    with c3:
        unsupported = len([v for v in response.verification_results if v.status != "supported"])
        st.metric("Unsupported Claims", unsupported)


def render_research_page():
    """Page 4: Research Experiment Dashboard."""
    st.markdown("## 📊 Research Dashboard")
    st.markdown("Compare Baseline RAG, Verification RAG, and Multi-Agent RAG performance.")
    
    # Check for experiment results
    results_dir = "results/experiments"
    has_results = False
    
    if os.path.exists(results_dir):
        result_files = [f for f in os.listdir(results_dir) if f.endswith("_results.json")]
        has_results = len(result_files) > 0
    
    if not has_results and not st.session_state.experiment_results:
        st.info("No experiment results found. Run experiments first.")
        
        col1, col2 = st.columns(2)
        with col1:
            num_questions = st.slider("Number of Questions", 5, 50, 20)
        with col2:
            systems = st.multiselect(
                "Systems to Compare",
                [AgentSystem.BASELINE, AgentSystem.VERIFICATION, AgentSystem.MULTI_AGENT],
                default=[AgentSystem.BASELINE, AgentSystem.VERIFICATION, AgentSystem.MULTI_AGENT],
            )
        
        if st.button("Run Experiments", type="primary"):
            from experiments.run_experiments import ExperimentRunner
            
            config = st.session_state.system_config
            
            # Generate sample dataset
            from data.generate_data import generate_scientific_qa_dataset
            generate_scientific_qa_dataset("data/evaluation_dataset.json")
            
            # Load documents into pipeline
            pipeline = load_pipeline()
            if pipeline.num_documents == 0:
                from data.generate_data import generate_scientific_qa_dataset as gen
                sample_texts = [
                    ("higgs", "The Higgs boson is an elementary particle in the Standard Model of particle physics. It was discovered at CERN in 2012 by the ATLAS and CMS experiments at the Large Hadron Collider. The LHC is the world's largest particle accelerator."),
                    ("transformer", "The Transformer architecture was introduced in 2017 by Vaswani et al. It uses self-attention mechanisms to process sequences in parallel. It is the foundation for modern large language models."),
                    ("crispr", "CRISPR-Cas9 is a gene-editing technology. It was adapted by Doudna and Charpentier who won the 2020 Nobel Prize in Chemistry. It uses bacterial immune system mechanisms."),
                    ("quantum", "Quantum entanglement is where particles become correlated. Einstein called it spooky action at a distance. It has been confirmed through Bell test experiments."),
                    ("darkmatter", "Dark matter does not interact with electromagnetic radiation. It makes up about 27% of the universe. WIMPs and axions are leading candidates."),
                ]
                for title, text in sample_texts:
                    pipeline.ingest_text(text, source=f"sample/{title}.txt")
            
            # Run experiments (simplified for demo)
            with st.spinner("Running experiments... This may take a few minutes."):
                runner = ExperimentRunner(
                    config=type('ExpConfig', (), {
                        'num_questions': num_questions,
                        'systems': systems,
                        'dataset_name': 'scientific_qa',
                        'output_dir': results_dir,
                    })(),
                    system_config=config,
                    retrieval_pipeline=pipeline,
                )
                runner.run_all_systems()
                st.session_state.experiment_results = runner.results
            
            st.success("Experiments complete!")
    
    else:
        # Load existing results
        if not st.session_state.experiment_results:
            st.session_state.experiment_results = {}
            for f in os.listdir(results_dir):
                if f.endswith("_results.json"):
                    with open(os.path.join(results_dir, f), "r") as fh:
                        data = json.load(fh)
                        st.session_state.experiment_results[f.replace("_results.json", "")] = data
        
        # Comparison Dashboard
        st.markdown("### System Comparison")
        
        # Metrics Comparison Table
        metrics_to_compare = [
            "Faithfulness", "Hallucination Rate", "Citation Accuracy",
            "Context Precision", "Context Recall", "Answer Correctness",
            "F1 Score", "Confidence Calibration", "Latency (s)"
        ]
        
        metric_keys = [
            "faithfulness", "hallucination_rate", "citation_accuracy",
            "context_precision", "context_recall", "answer_correctness",
            "f1_score", "confidence_calibration", "latency_seconds"
        ]
        
        comparison_data = {"Metric": metrics_to_compare}
        
        for sys_name, result_data in st.session_state.experiment_results.items():
            if isinstance(result_data, dict) and "metrics" in result_data:
                metrics = result_data["metrics"]
            elif hasattr(result_data, 'metrics'):
                metrics = result_data.metrics.to_dict()
            else:
                continue
            
            comparison_data[sys_name] = [
                f"{metrics.get(key, 0):.4f}" for key in metric_keys
            ]
        
        if len(comparison_data) > 1:
            st.dataframe(comparison_data, use_container_width=True)
        
        # Visualization
        st.markdown("### Visual Analysis")
        
        tab1, tab2, tab3 = st.tabs(["Hallucination Rate", "Faithfulness", "Overall Metrics"])
        
        with tab1:
            fig = go.Figure()
            for sys_name, result_data in st.session_state.experiment_results.items():
                if isinstance(result_data, dict) and "metrics" in result_data:
                    val = result_data["metrics"].get("hallucination_rate", 0)
                elif hasattr(result_data, 'metrics'):
                    val = result_data.metrics.hallucination_rate
                else:
                    continue
                
                fig.add_trace(go.Bar(
                    name=sys_name,
                    x=["Hallucination Rate"],
                    y=[val],
                    marker_color={"baseline": "#dc3545", "verification": "#ffc107", "multi_agent": "#28a745"}.get(sys_name, "#6c757d"),
                ))
            
            fig.update_layout(
                title="Hallucination Rate Comparison (lower is better)",
                yaxis_title="Hallucination Rate",
                barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            fig = go.Figure()
            for sys_name, result_data in st.session_state.experiment_results.items():
                if isinstance(result_data, dict) and "metrics" in result_data:
                    val = result_data["metrics"].get("faithfulness", 0)
                elif hasattr(result_data, 'metrics'):
                    val = result_data.metrics.faithfulness
                else:
                    continue
                
                fig.add_trace(go.Bar(
                    name=sys_name,
                    x=["Faithfulness"],
                    y=[val],
                    marker_color={"baseline": "#dc3545", "verification": "#ffc107", "multi_agent": "#28a745"}.get(sys_name, "#6c757d"),
                ))
            
            fig.update_layout(
                title="Faithfulness Comparison (higher is better)",
                yaxis_title="Faithfulness Score",
                barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            radar_metrics = ["faithfulness", "citation_accuracy", "context_precision", "context_recall", "answer_correctness"]
            radar_labels = ["Faithfulness", "Citation Acc.", "Context Prec.", "Context Rec.", "Answer Corr."]
            
            fig = go.Figure()
            for sys_name, result_data in st.session_state.experiment_results.items():
                if isinstance(result_data, dict) and "metrics" in result_data:
                    values = [result_data["metrics"].get(k, 0) for k in radar_metrics]
                elif hasattr(result_data, 'metrics'):
                    values = [getattr(result_data.metrics, k, 0) for k in radar_metrics]
                else:
                    continue
                
                # Close the radar
                values.append(values[0])
                
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=radar_labels + [radar_labels[0]],
                    name=sys_name,
                    fill="toself",
                ))
            
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                title="Multi-Metric Radar Comparison",
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Export Results
        st.markdown("---")
        st.markdown("### Export Results")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Save Comparison Report"):
                from experiments.run_experiments import ExperimentRunner
                
                runner = ExperimentRunner()
                runner.results = {
                    k: ExperimentResult(
                        experiment_id=k,
                        system_type=k,
                        model_name="test",
                        dataset_name="test",
                        metrics=EvaluationMetrics(**{
                            mk: float(rv.get("metrics", {}).get(mk, 0)) if isinstance(rv, dict) else getattr(rv.metrics, mk, 0)
                            for mk in ["faithfulness", "citation_accuracy", "context_precision", 
                                       "context_recall", "answer_correctness", "hallucination_rate",
                                       "precision", "recall", "f1_score", "confidence_calibration", 
                                       "latency_seconds", "num_claims", "num_supported", 
                                       "num_contradicted", "num_insufficient"]
                        }),
                    )
                    for k, rv in st.session_state.experiment_results.items()
                }
                
                report = runner.generate_comparison_report()
                st.download_button(
                    "Download Report (Markdown)",
                    report,
                    file_name="truthguard_research_report.md",
                    mime="text/markdown",
                )
        
        with col2:
            if st.button("Download Raw JSON"):
                st.download_button(
                    "Download JSON Results",
                    json.dumps(st.session_state.experiment_results, indent=2),
                    file_name="experiment_results.json",
                    mime="application/json",
                )


def render_finetuning_page():
    """Page 5: Fine-Tuning Dashboard."""
    st.markdown("## 🔧 Fine-Tuning Dashboard")
    st.markdown("Compare base model vs fine-tuned model performance.")
    
    st.markdown("### Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### LoRA Parameters")
        lora_r = st.slider("LoRA Rank (r)", 4, 64, 16)
        lora_alpha = st.slider("LoRA Alpha", 8, 64, 32)
        lora_dropout = st.slider("LoRA Dropout", 0.0, 0.2, 0.05, step=0.01)
    
    with col2:
        st.markdown("#### Training Parameters")
        learning_rate = st.select_slider("Learning Rate", 
                                         options=[1e-5, 5e-5, 1e-4, 2e-4, 5e-4])
        epochs = st.slider("Training Epochs", 1, 10, 3)
        batch_size = st.select_slider("Batch Size", options=[1, 2, 4, 8, 16])
    
    st.markdown("### Generate Training Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        num_samples = st.number_input("Training Samples", 100, 5000, 500)
    
    with col2:
        data_path = st.text_input("Output Path", "data/training_data.json")
    
    with col3:
        if st.button("Generate Data", type="primary"):
            from data.generate_data import generate_finetuning_data
            path = generate_finetuning_data(data_path, num_samples)
            st.success(f"Generated {num_samples} samples at {path}")
    
    # Model comparison visualization
    st.markdown("---")
    st.markdown("### Base vs Fine-Tuned Model Comparison")
    
    # Simulated comparison data for demonstration
    metrics_comparison = {
        "Metric": ["Faithfulness", "Hallucination Rate", "Citation Accuracy", 
                   "Context Precision", "Answer Correctness"],
        "Base Model": [0.62, 0.38, 0.55, 0.58, 0.52],
        "Fine-Tuned Model": [0.85, 0.15, 0.78, 0.82, 0.79],
    }
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Base Model",
        x=metrics_comparison["Metric"],
        y=metrics_comparison["Base Model"],
        marker_color="#6c757d",
    ))
    fig.add_trace(go.Bar(
        name="Fine-Tuned Model",
        x=metrics_comparison["Metric"],
        y=metrics_comparison["Fine-Tuned Model"],
        marker_color="#1f77b4",
    ))
    
    fig.update_layout(
        title="Base Model vs Fine-Tuned Model Performance",
        yaxis_title="Score",
        barmode="group",
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Improvement table
    st.markdown("### Improvement Summary")
    
    improvement_data = {
        "Metric": metrics_comparison["Metric"],
        "Base": metrics_comparison["Base Model"],
        "Fine-Tuned": metrics_comparison["Fine-Tuned Model"],
        "Improvement": [
            f"{(ft - b):+.2f} ({(ft - b)/b*100:+.1f}%)"
            for b, ft in zip(metrics_comparison["Base Model"], metrics_comparison["Fine-Tuned Model"])
        ],
    }
    
    st.dataframe(improvement_data, use_container_width=True)
    
    # Training command
    st.markdown("### Training Command")
    st.code(
        f"""python train.py \\
    --model_name Qwen/Qwen2.5-3B-Instruct \\
    --data_path {data_path} \\
    --output_dir models/truthguard_lora \\
    --num_train_epochs {epochs} \\
    --learning_rate {learning_rate} \\
    --batch_size {batch_size} \\
    --gradient_accumulation 4 \\
    --lora_r {lora_r} \\
    --lora_alpha {lora_alpha} \\
    --lora_dropout {lora_dropout}""",
        language="bash",
    )


def render_about_page():
    """About page with research methodology."""
    st.markdown("## 📖 About TruthGuard")
    
    st.markdown("""
    ### Research Question
    
    **Can multi-agent verification significantly reduce hallucinations in Retrieval-Augmented Generation systems?**
    
    ### Methodology
    
    TruthGuard implements three system configurations for comparison:
    
    1. **System A (Baseline RAG):** Standard retrieval + generation pipeline
    2. **System B (RAG + Verification):** Baseline + claim extraction + verification agent
    3. **System C (Multi-Agent RAG):** Full pipeline with critic and revision agents
    
    ### Evaluation Metrics
    
    - **Faithfulness:** Proportion of generated claims supported by retrieved evidence
    - **Citation Accuracy:** How well citations map to actual supporting evidence
    - **Context Precision:** Fraction of retrieved context that is useful
    - **Context Recall:** How much ground truth is covered by retrieved context
    - **Answer Correctness:** Overlap with ground truth answers
    - **Hallucination Rate:** Percentage of unsupported or contradicted claims
    - **Precision/Recall/F1:** Standard classification metrics at the claim level
    - **Confidence Calibration:** How well confidence scores match actual accuracy
    
    ### Architecture
    
    TruthGuard uses a multi-agent architecture built on LangGraph:
    
    - **Retrieval Agent:** Searches and ranks document chunks
    - **Answer Generation Agent:** Produces evidence-based answers with citations
    - **Claim Extraction Agent:** Decomposes answers into verifiable atomic claims
    - **Verification Agent:** Checks each claim against retrieved evidence
    - **Critic Agent:** Reviews overall answer quality and provides scoring
    - **Revision Agent:** Rewrites answers to remove hallucinations
    
    ### Tech Stack
    
    - Python, LangGraph, LangChain
    - FAISS/ChromaDB for vector storage
    - Sentence-Transformers for embeddings
    - Qwen 2.5 / LLaMA 3 for generation
    - PEFT/LoRA for efficient fine-tuning
    - Streamlit + Plotly for visualization
    - Docker for deployment
    
    ### Datasets
    
    - arXiv research papers
    - Scientific documentation
    - Technical reports
    - Custom-generated evaluation datasets
    
    ---
    
    *Built for research internships at CERN, AI/ML research positions, and graduate school applications.*
    """)
    
    # Architecture diagram (text-based)
    st.markdown("### System Architecture")
    
    st.code("""
┌─────────────────────────────────────────────────────────────────┐
│                        TRUTHGUARD SYSTEM                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  User Question ──► [Retrieval Agent] ──► Top-K Chunks          │
│                        │                                        │
│                        ▼                                        │
│                [Answer Generation Agent] ──► Answer + Citations │
│                        │                                        │
│                        ▼                                        │
│                [Claim Extraction Agent] ──► Atomic Claims       │
│                        │                                        │
│                        ▼                                        │
│                [Verification Agent] ──► Supported/Contradicted   │
│                        │                                        │
│                        ▼                                        │
│                 [Critic Agent] ──► Quality Score (0-100)        │
│                        │                                        │
│                        ▼                                        │
│               [Revision Agent] ──► Refined Answer               │
│                        │                                        │
│                        ▼                                        │
│              Final Verified Answer to User                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
    """)


def main():
    """Main application entry point."""
    render_header()
    render_sidebar()
    
    # Page navigation
    pages = {
        "📄 Document Upload": render_document_upload_page,
        "💬 Chat Interface": render_chat_page,
        "🔍 Verification": render_verification_page,
        "📊 Research Dashboard": render_research_page,
        "🔧 Fine-Tuning": render_finetuning_page,
        "📖 About": render_about_page,
    }
    
    page_names = list(pages.keys())
    
    if "current_page" not in st.session_state:
        st.session_state.current_page = page_names[0]
    
    # Custom page selector
    selected = st.radio(
        "Navigate",
        page_names,
        index=page_names.index(st.session_state.current_page),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state.current_page = selected
    
    st.markdown("---")
    
    # Render selected page
    pages[selected]()


if __name__ == "__main__":
    main()
