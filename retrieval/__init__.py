"""
TruthGuard Retrieval Module

Handles document ingestion, chunking, embedding, and vector store operations.
Supports FAISS and ChromaDB backends with sentence-transformer embeddings.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from tqdm import tqdm

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        class RecursiveCharacterTextSplitter:
            """Fallback recursive text splitter matching LangChain's interface."""
            def __init__(
                self,
                chunk_size: int = 512,
                chunk_overlap: int = 128,
                length_function: Any = len,
                separators: Optional[List[str]] = None,
                **kwargs: Any,
            ):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
                self.length_function = length_function or len
                self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

            def split_text(self, text: str) -> List[str]:
                if not text:
                    return []
                return self._split(text, self.separators)

            def _split(self, text: str, separators: List[str]) -> List[str]:
                final_chunks: List[str] = []
                separator = separators[-1]
                new_separators = []
                for i, _s in enumerate(separators):
                    if _s == "":
                        separator = _s
                        break
                    if _s in text:
                        separator = _s
                        new_separators = separators[i + 1:]
                        break

                splits = text.split(separator) if separator else list(text)
                good_splits: List[str] = []
                _sep = separator if separator else ""
                for s in splits:
                    if self.length_function(s) < self.chunk_size:
                        good_splits.append(s)
                    else:
                        if good_splits:
                            final_chunks.extend(self._merge_splits(good_splits, _sep))
                            good_splits = []
                        if not new_separators:
                            final_chunks.append(s)
                        else:
                            final_chunks.extend(self._split(s, new_separators))
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits, _sep))
                return [c for c in final_chunks if c.strip()]

            def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
                docs: List[str] = []
                current_doc: List[str] = []
                total = 0
                for s in splits:
                    _len = self.length_function(s)
                    if current_doc and total + _len + (self.length_function(separator) if current_doc else 0) > self.chunk_size:
                        docs.append(separator.join(current_doc))
                        while current_doc and total > self.chunk_overlap:
                            popped = current_doc.pop(0)
                            total -= self.length_function(popped) + (self.length_function(separator) if current_doc else 0)
                    current_doc.append(s)
                    total += _len + (self.length_function(separator) if len(current_doc) > 1 else 0)
                if current_doc:
                    docs.append(separator.join(current_doc))
                return docs

from configs.config import RetrievalConfig, SystemConfig
from utils import RetrievalResult, logger

logger = logging.getLogger("truthguard.retrieval")


@dataclass
class Document:
    """Represents an ingested document."""
    doc_id: str
    text: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class EmbeddingModel:
    """Wrapper around sentence-transformers for CPU-friendly embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str = "cpu"):
        """
        Initialize embedding model.
        
        Args:
            model_name: HuggingFace model name for sentence-transformers.
            device: Device to run inference on ('cpu' or 'cuda').
        """
        self.model_name = model_name
        self.device = device
        self._model = None
        self._dimension = 384

    def _load_model(self):
        """Lazy-load the embedding model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device=self.device)
                self._dimension = self._model.get_sentence_embedding_dimension()
                logger.info(f"Loaded embedding model: {self.model_name} (dim={self._dimension})")
            except ImportError:
                logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
                raise
        return self._model

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        if self._model is None:
            self._load_model()
        return self._dimension

    def encode(self, texts: Union[str, List[str]], **kwargs) -> np.ndarray:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Single text string or list of text strings.
            **kwargs: Additional arguments passed to model.encode().
        
        Returns:
            Numpy array of embeddings.
        """
        model = self._load_model()
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]
        embeddings = model.encode(texts, show_progress_bar=False, **kwargs)
        if is_single and embeddings.ndim == 2 and embeddings.shape[0] == 1:
            return embeddings[0]
        return embeddings

    def encode_queries(self, queries: Union[str, List[str]], **kwargs) -> np.ndarray:
        """Encode queries with the query prompt for asymmetric retrieval."""
        if "e5" in self.model_name.lower():
            if isinstance(queries, str):
                queries = [f"query: {queries}"]
            else:
                queries = [f"query: {q}" for q in queries]
        return self.encode(queries, **kwargs)

    def encode_documents(self, documents: Union[str, List[str]], **kwargs) -> np.ndarray:
        """Encode documents with the doc prompt for asymmetric retrieval."""
        if "e5" in self.model_name.lower():
            if isinstance(documents, str):
                documents = [f"passage: {documents}"]
            else:
                documents = [f"passage: {d}" for d in documents]
        return self.encode(documents, **kwargs)


class VectorStore(ABC):
    """Abstract base class for vector store implementations."""

    @abstractmethod
    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        """Add documents with their embeddings to the store."""
        pass

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Search for similar documents."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the vector store to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load the vector store from disk."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all documents from the store."""
        pass

    @property
    @abstractmethod
    def size(self) -> int:
        """Return number of documents in the store."""
        pass


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store optimized for CPU usage with automatic NumPy fallback."""

    def __init__(self, embedding_model: EmbeddingModel):
        """
        Initialize FAISS vector store.
        
        Args:
            embedding_model: The embedding model to use.
        """
        self.embedding_model = embedding_model
        self._index = None
        self._numpy_embeddings: Optional[np.ndarray] = None
        self._documents: List[Document] = []
        self._initialized = False
        self._has_faiss = False
        try:
            import faiss
            self._has_faiss = True
        except ImportError:
            self._has_faiss = False

    def _ensure_index(self, dimension: int) -> None:
        """Create FAISS index if not already created."""
        if self._index is None and self._has_faiss:
            import faiss
            self._index = faiss.IndexFlatIP(dimension)
            self._initialized = True
            logger.info(f"Created FAISS index with dimension {dimension}")
        elif not self._has_faiss:
            self._initialized = True

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        """
        Add documents to the index.
        
        Args:
            documents: List of Document objects.
            embeddings: Numpy array of embeddings (shape: n_docs x dim).
        """
        if len(documents) == 0:
            return

        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        dimension = embeddings.shape[1]
        self._ensure_index(int(dimension))

        # Normalize L2
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized_embeddings = (embeddings / norms).astype(np.float32)

        if self._has_faiss:
            import faiss
            self._index.add(normalized_embeddings)
        else:
            if self._numpy_embeddings is None:
                self._numpy_embeddings = normalized_embeddings
            else:
                self._numpy_embeddings = np.vstack([self._numpy_embeddings, normalized_embeddings])

        self._documents.extend(documents)
        logger.info(f"Added {len(documents)} documents to vector store (total: {self.size})")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.
        
        Args:
            query_embedding: The query embedding vector.
            top_k: Number of results to return.
        
        Returns:
            List of (Document, score) tuples.
        """
        if self.size == 0:
            return []

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        q_norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        query_norm = (query_embedding / q_norm).astype(np.float32)

        top_k = min(top_k, self.size)

        if self._has_faiss and self._index is not None:
            scores_raw, indices_raw = self._index.search(query_norm, top_k)
            scores = scores_raw[0]
            indices = indices_raw[0]
        else:
            sims = np.dot(self._numpy_embeddings, query_norm.T).flatten()
            indices = np.argsort(-sims)[:top_k]
            scores = sims[indices]

        results = []
        for score, idx in zip(scores, indices):
            if 0 <= idx < len(self._documents):
                results.append((self._documents[idx], float(score)))

        return results

    def save(self, path: str) -> None:
        """
        Save index and documents to disk.
        
        Args:
            path: Base path (will create .index/.index.npy and .docs files).
        """
        if self._has_faiss and self._index is not None:
            import faiss
            faiss.write_index(self._index, f"{path}.index")
        else:
            if self._numpy_embeddings is not None:
                np.save(f"{path}.index.npy", self._numpy_embeddings)
            # Create .index file for path compatibility
            Path(f"{path}.index").touch()

        docs_path = f"{path}.docs"
        docs_data = [
            {
                "doc_id": d.doc_id,
                "text": d.text,
                "source": d.source,
                "metadata": d.metadata
            }
            for d in self._documents
        ]
        with open(docs_path, "w") as f:
            json.dump(docs_data, f)
        logger.info(f"Saved store to {path} and {path}.docs")

    def load(self, path: str) -> None:
        """
        Load index and documents from disk.
        
        Args:
            path: Base path for .index/.index.npy and .docs files.
        """
        if self._has_faiss and os.path.exists(f"{path}.index"):
            import faiss
            self._index = faiss.read_index(f"{path}.index")
        elif os.path.exists(f"{path}.index.npy"):
            self._numpy_embeddings = np.load(f"{path}.index.npy")

        if os.path.exists(f"{path}.docs"):
            with open(f"{path}.docs", "r") as f:
                docs_data = json.load(f)
            self._documents = [
                Document(
                    doc_id=d["doc_id"],
                    text=d["text"],
                    source=d["source"],
                    metadata=d.get("metadata", {})
                )
                for d in docs_data
            ]
        logger.info(f"Loaded store from {path}")

    def clear(self) -> None:
        """Clear all documents and reset the index."""
        self._index = None
        self._numpy_embeddings = None
        self._documents = []
        self._initialized = False

    @property
    def size(self) -> int:
        """Return number of documents in the store."""
        if self._has_faiss and self._index is not None:
            return self._index.ntotal
        elif self._numpy_embeddings is not None:
            return len(self._numpy_embeddings)
        return len(self._documents)


class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store."""

    def __init__(self, embedding_model: EmbeddingModel, collection_name: str = "truthguard"):
        """
        Initialize ChromaDB vector store.
        
        Args:
            embedding_model: The embedding model to use.
            collection_name: Name of the ChromaDB collection.
        """
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self._client = None
        self._collection = None

    def _ensure_client(self):
        """Lazy-initialize ChromaDB client."""
        if self._client is None:
            import chromadb
            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Initialized ChromaDB collection: {self.collection_name}")

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        """Add documents to ChromaDB collection."""
        if len(documents) == 0:
            return

        self._ensure_client()
        ids = [f"doc_{i}" for i in range(len(documents))]
        texts = [d.text for d in documents]
        metadatas = [
            {
                "doc_id": d.doc_id,
                "source": d.source,
                **{f"meta_{k}": str(v) for k, v in d.metadata.items()}
            }
            for d in documents
        ]

        self._collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )
        logger.info(f"Added {len(documents)} documents to ChromaDB")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        """Search ChromaDB for similar documents."""
        if self._collection is None:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved = []
        if results["documents"] and results["documents"][0]:
            for i, (text, metadata, distance) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )):
                doc = Document(
                    doc_id=metadata.get("doc_id", f"unknown_{i}"),
                    text=text,
                    source=metadata.get("source", "unknown"),
                    metadata=metadata
                )
                score = 1.0 - distance
                retrieved.append((doc, score))

        return retrieved

    def save(self, path: str) -> None:
        """ChromaDB persistence is handled internally."""
        logger.info(f"ChromaDB store persists automatically. Path hint: {path}")

    def load(self, path: str) -> None:
        """ChromaDB loads automatically on client creation."""
        self._ensure_client()

    def clear(self) -> None:
        """Clear the ChromaDB collection."""
        if self._client is not None:
            self._client.delete_collection(self.collection_name)
            self._client = None
            self._collection = None

    @property
    def size(self) -> int:
        """Return number of documents in ChromaDB."""
        if self._collection is not None:
            return self._collection.count()
        return 0


class DocumentProcessor:
    """Handles document ingestion and chunking."""

    def __init__(self, config: RetrievalConfig):
        """
        Initialize document processor.
        
        Args:
            config: Retrieval configuration.
        """
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_pdf(self, file_path: str) -> Document:
        """
        Load a PDF file and extract text.
        
        Args:
            file_path: Path to the PDF file.
        
        Returns:
            Document object with extracted text.
        """
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        text_parts = []
        metadata = {}

        if reader.metadata:
            metadata = dict(reader.metadata)

        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"[Page {i+1}] {page_text}")

        full_text = "\n\n".join(text_parts)
        doc_id = Path(file_path).stem

        return Document(
            doc_id=doc_id,
            text=full_text,
            source=file_path,
            metadata={**metadata, "num_pages": len(reader.pages)}
        )

    def load_text(self, file_path: str) -> Document:
        """
        Load a plain text file.
        
        Args:
            file_path: Path to the text file.
        
        Returns:
            Document object.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        return Document(
            doc_id=Path(file_path).stem,
            text=text,
            source=file_path,
            metadata={}
        )

    def chunk_document(self, document: Document) -> List[Document]:
        """
        Split a document into chunks.
        
        Args:
            document: The document to chunk.
        
        Returns:
            List of Document objects, each representing a chunk.
        """
        chunks = self.text_splitter.split_text(document.text)
        chunk_docs = []

        for i, chunk_text in enumerate(chunks):
            chunk_doc = Document(
                doc_id=f"{document.doc_id}_chunk_{i}",
                text=chunk_text,
                source=document.source,
                metadata={
                    "parent_doc_id": document.doc_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    **document.metadata
                }
            )
            chunk_docs.append(chunk_doc)

        logger.info(f"Split document '{document.doc_id}' into {len(chunk_docs)} chunks")
        return chunk_docs

    def ingest_file(self, file_path: str) -> Document:
        """
        Load a file based on its extension.
        
        Args:
            file_path: Path to the file.
        
        Returns:
            Document object.
        """
        ext = Path(file_path).suffix.lower()
        if ext == ".pdf":
            return self.load_pdf(file_path)
        elif ext in (".txt", ".md", ".rst"):
            return self.load_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")


class RetrievalPipeline:
    """
    Complete retrieval pipeline combining document processing, 
    embedding, and vector search.
    """

    def __init__(self, config: RetrievalConfig = None):
        """
        Initialize the retrieval pipeline.
        
        Args:
            config: Retrieval configuration. If None, uses defaults.
        """
        self.config = config or RetrievalConfig()
        self.document_processor = DocumentProcessor(self.config)
        self.embedding_model = EmbeddingModel(self.config.embedding_model)
        self.vector_store = self._create_vector_store()

    def _create_vector_store(self) -> VectorStore:
        """Create the configured vector store backend."""
        if self.config.vector_store == "faiss":
            return FAISSVectorStore(self.embedding_model)
        elif self.config.vector_store == "chroma":
            return ChromaVectorStore(self.embedding_model)
        else:
            raise ValueError(f"Unknown vector store: {self.config.vector_store}")

    def ingest_files(self, file_paths: List[str]) -> int:
        """
        Ingest multiple files into the retrieval pipeline.
        
        Args:
            file_paths: List of file paths to ingest.
        
        Returns:
            Total number of chunks ingested.
        """
        total_chunks = 0

        for file_path in tqdm(file_paths, desc="Ingesting files"):
            try:
                document = self.document_processor.ingest_file(file_path)
                chunks = self.document_processor.chunk_document(document)

                if not chunks:
                    logger.warning(f"No chunks extracted from {file_path}")
                    continue

                embeddings = self.embedding_model.encode_documents([c.text for c in chunks])
                self.vector_store.add_documents(chunks, embeddings)
                total_chunks += len(chunks)

            except Exception as e:
                logger.error(f"Failed to ingest {file_path}: {e}")

        logger.info(f"Total chunks ingested: {total_chunks}")
        return total_chunks

    def ingest_text(self, text: str, source: str = "inline") -> int:
        """
        Ingest raw text directly.
        
        Args:
            text: The text content to ingest.
            source: Source identifier.
        
        Returns:
            Number of chunks created.
        """
        doc = Document(
            doc_id=f"inline_{hash(text) % 10000}",
            text=text,
            source=source,
            metadata={}
        )
        chunks = self.document_processor.chunk_document(doc)
        embeddings = self.embedding_model.encode_documents([c.text for c in chunks])
        self.vector_store.add_documents(chunks, embeddings)
        return len(chunks)

    def search(self, query: str, top_k: int = None) -> List[RetrievalResult]:
        """
        Search for relevant chunks given a query.
        
        Args:
            query: The search query.
            top_k: Number of results to return. Uses config default if None.
        
        Returns:
            List of RetrievalResult objects sorted by relevance.
        """
        top_k = top_k or self.config.top_k

        query_embedding = self.embedding_model.encode_queries(query)
        results = self.vector_store.search(query_embedding, top_k)

        retrieval_results = []
        for doc, score in results:
            retrieval_results.append(RetrievalResult(
                chunk_id=doc.doc_id,
                text=doc.text,
                source=doc.source,
                score=score,
                metadata=doc.metadata
            ))

        return retrieval_results

    def save(self, path: str) -> None:
        """
        Save the vector store to disk.
        
        Args:
            path: Directory path for saving.
        """
        os.makedirs(path, exist_ok=True)
        store_path = os.path.join(path, "faiss") if self.config.vector_store == "faiss" else os.path.join(path, "chroma")
        self.vector_store.save(store_path)

        config_path = os.path.join(path, "pipeline_config.json")
        config_data = {
            "embedding_model": self.config.embedding_model,
            "vector_store": self.config.vector_store,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "top_k": self.config.top_k,
        }
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)

        logger.info(f"Pipeline saved to {path}")

    def load(self, path: str) -> None:
        """
        Load the vector store from disk.
        
        Args:
            path: Directory path for loading.
        """
        store_path = os.path.join(path, "faiss") if self.config.vector_store == "faiss" else os.path.join(path, "chroma")
        self.vector_store.load(store_path)
        logger.info(f"Pipeline loaded from {path}")

    def clear(self) -> None:
        """Clear all data from the pipeline."""
        self.vector_store.clear()
        logger.info("Pipeline cleared")

    @property
    def num_documents(self) -> int:
        """Return the number of documents in the vector store."""
        return self.vector_store.size
