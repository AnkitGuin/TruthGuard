"""
Tests for TruthGuard Retrieval Module.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from retrieval import DocumentProcessor, FAISSVectorStore, EmbeddingModel, RetrievalPipeline
from configs.config import RetrievalConfig
from utils import RetrievalResult


class TestDocumentProcessor:
    """Tests for DocumentProcessor class."""

    def setup_method(self):
        self.config = RetrievalConfig(chunk_size=100, chunk_overlap=20)
        self.processor = DocumentProcessor(self.config)

    def test_chunk_document(self):
        """Test document chunking."""
        doc_text = "This is sentence one. This is sentence two. " * 50
        from retrieval import Document
        doc = Document(
            doc_id="test_doc",
            text=doc_text,
            source="test.txt",
        )
        chunks = self.processor.chunk_document(doc)
        assert len(chunks) > 0
        assert all(len(c.text) > 0 for c in chunks)
        assert all(c.source == "test.txt" for c in chunks)

    def test_chunk_document_metadata(self):
        """Test that chunk metadata is correct."""
        doc_text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        from retrieval import Document
        doc = Document(
            doc_id="test_meta",
            text=doc_text,
            source="meta.txt",
        )
        chunks = self.processor.chunk_document(doc)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "parent_doc_id" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_load_text_file(self):
        """Test loading plain text files."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello, this is a test document about physics.")
            temp_path = f.name

        try:
            doc = self.processor.load_text(temp_path)
            assert "physics" in doc.text
            assert doc.source == temp_path
            assert doc.doc_id == Path(temp_path).stem
        finally:
            os.unlink(temp_path)


class TestFAISSVectorStore:
    """Tests for FAISSVectorStore class."""

    def setup_method(self):
        self.embedding_model = EmbeddingModel(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.store = FAISSVectorStore(self.embedding_model)

    def test_add_and_search(self):
        """Test adding documents and searching."""
        from retrieval import Document
        
        docs = [
            Document(doc_id="d1", text="The Higgs boson was discovered at CERN in 2012.", source="test"),
            Document(doc_id="d2", text="The LHC is a particle accelerator with a 27km ring.", source="test"),
            Document(doc_id="d3", text="Quantum mechanics describes the behavior of subatomic particles.", source="test"),
        ]
        embeddings = self.embedding_model.encode([d.text for d in docs])
        self.store.add_documents(docs, embeddings)

        assert self.store.size == 3

        query_embedding = self.embedding_model.encode("What is the Higgs boson?")
        results = self.store.search(query_embedding, top_k=2)

        assert len(results) == 2
        assert results[0][0].doc_id == "d1"

    def test_save_and_load(self):
        """Test saving and loading the vector store."""
        from retrieval import Document
        
        docs = [Document(doc_id="d1", text="Test document about science.", source="test")]
        embeddings = self.embedding_model.encode(["Test document about science."])
        self.store.add_documents(docs, embeddings)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_store")
            self.store.save(save_path)
            
            new_store = FAISSVectorStore(self.embedding_model)
            new_store.load(save_path)
            
            assert new_store.size == 1

    def test_clear(self):
        """Test clearing the store."""
        from retrieval import Document
        
        docs = [Document(doc_id="d1", text="Test text.", source="test")]
        embeddings = self.embedding_model.encode(["Test text."])
        self.store.add_documents(docs, embeddings)
        assert self.store.size == 1
        
        self.store.clear()
        assert self.store.size == 0


class TestRetrievalPipeline:
    """Integration tests for RetrievalPipeline."""

    def setup_method(self):
        self.config = RetrievalConfig(
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            vector_store="faiss",
            chunk_size=256,
            chunk_overlap=64,
            top_k=3,
        )
        self.pipeline = RetrievalPipeline(self.config)

    def test_ingest_text(self):
        """Test ingesting raw text."""
        text = "The Higgs boson is an elementary particle in the Standard Model. It was discovered at CERN in 2012."
        n_chunks = self.pipeline.ingest_text(text, source="test_higgs")
        assert n_chunks >= 1
        assert self.pipeline.num_documents >= 1

    def test_search(self):
        """Test search functionality."""
        text = (
            "The Higgs boson is an elementary particle in the Standard Model of particle physics. "
            "It was discovered in 2012 at CERN by the ATLAS and CMS experiments. "
            "The Large Hadron Collider (LHC) is the particle accelerator used. "
            "The LHC has a 27-kilometer circumference ring of superconducting magnets."
        )
        self.pipeline.ingest_text(text, source="test_physics")

        results = self.pipeline.search("What was discovered at CERN in 2012?")
        assert len(results) > 0
        assert isinstance(results[0], RetrievalResult)
        assert results[0].score > 0

    def test_multiple_ingest(self):
        """Test ingesting multiple texts."""
        texts = [
            "The Higgs boson was discovered at CERN in 2012.",
            "Quantum entanglement is a phenomenon in quantum mechanics.",
            "CRISPR-Cas9 is a gene-editing technology.",
        ]
        for i, text in enumerate(texts):
            self.pipeline.ingest_text(text, source=f"test_{i}")

        assert self.pipeline.num_documents >= len(texts)

    def test_save_and_load_pipeline(self):
        """Test saving and loading the entire pipeline."""
        self.pipeline.ingest_text("Test content for pipeline saving.", source="test")
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "pipeline")
            self.pipeline.save(save_path)
            assert os.path.exists(os.path.join(save_path, "pipeline_config.json"))
            assert os.path.exists(os.path.join(save_path, "faiss.index"))


class TestEmbeddingModel:
    """Tests for EmbeddingModel wrapper."""

    def test_encode_single(self):
        """Test encoding a single text."""
        model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
        embedding = model.encode("Hello world")
        assert embedding.ndim == 1
        assert embedding.shape[0] == model.dimension

    def test_encode_batch(self):
        """Test encoding multiple texts."""
        model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
        texts = ["Hello world", "Machine learning is great", "Quantum physics"]
        embeddings = model.encode(texts)
        assert embeddings.shape == (3, model.dimension)

    def test_dimension(self):
        """Test that dimension is correctly reported."""
        model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
        assert model.dimension == 384
