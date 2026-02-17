"""
CartSage: An Instacart FAQ Chatbot (LangChain + LLM, RAG)

What it does
------------
CartSage is a Retrieval-Augmented Generation (RAG) chatbot for the Instacart grocery delivery service.

It answers two broad categories of questions:
1) "How do I...?" customer-support style questions (account, orders, refunds, substitutions, membership)
   -> grounded in official Instacart Help Center articles (URLs you provide / defaults included).
2) Product/catalog questions (ex., "What aisle is greek yogurt in?", "Show me organic pasta products")
   -> grounded in an open dataset (Kaggle: Instacart Market Basket Analysis files).

Architecture
------------
- Ingest (Help Center articles + Kaggle CSVs)
- Chunk -> Embed -> Store in a vector database (Chroma default, optional FAISS)
- Retrieve top-k chunks per question
- LLM generates answers ONLY from retrieved context + prints sources

Author: Christine Conklin
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory


# -----------------------------
# Default Instacart Help Center URLs
# -----------------------------
DEFAULT_HELP_URLS = [
    # Order management
    "https://www.instacart.com/help/section/3252458959/4103669891",  # Cancel or reschedule your order
    "https://www.instacart.com/help/section/2114054412",            # Order changes
    # Refunds/returns
    "https://www.instacart.com/help/article/returns-policy",        # Refunds and returns
    # Substitutions/replacements
    "https://www.instacart.com/help/section/360007902831/360039162252",  # Replacement instructions
    # Account
    "https://www.instacart.com/help/section/507104353/473708665",   # Account deletion and deactivation (also links to other account topics)
    "https://www.instacart.com/forgot-password",                    # Password reset page
    # Membership
    "https://www.instacart.com/help/section/360007797952/4408784716820",  # Manage Instacart+ membership
]

# Kaggle Instacart Market Basket Analysis commonly includes these CSVs
DEFAULT_DATA_FILES = {
    "products": "products.csv",
    "aisles": "aisles.csv",
    "departments": "departments.csv",
    # Optional, larger relational files (not required for a basic catalog chatbot)
    # "orders": "orders.csv",
    # "order_products__prior": "order_products__prior.csv",
    # "order_products__train": "order_products__train.csv",
}


@dataclass
class BuildStats:
    num_source_docs: int
    num_chunks: int
    vector_store: str
    persist_dir: str


# -----------------------------
# Helpers
# -----------------------------

def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


# -----------------------------
# Loaders
# -----------------------------

def load_instacart_help_articles(urls: List[str], timeout: int = 20) -> List[Document]:
    """
    Fetch and parse Instacart Help Center pages.
    NOTE: HTML structure can change; we use simple heuristics.
    """
    docs: List[Document] = []
    headers = {"User-Agent": "Mozilla/5.0 (CartSageBot/1.0)"}

    for url in urls:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
        except Exception as e:
            print(f"[WARN] Failed to fetch {url}: {e}")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")

        # Try to capture the main article-like content
        main = soup.find("main") or soup.find("article") or soup.find("body")
        text = main.get_text("\n") if main else soup.get_text("\n")
        text = _clean_whitespace(text)

        # Guard against uselessly short parses
        if len(text) < 200:
            print(f"[WARN] Parsed very short content from {url}. Skipping.")
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={"source": url, "source_type": "instacart_help_center"},
            )
        )

    return docs


def load_instacart_catalog_docs(data_dir: str) -> List[Document]:
    """
    Build retrieval-friendly documents from the Kaggle Instacart Market Basket Analysis dataset.

    Required files:
      - products.csv (product_id, product_name, aisle_id, department_id)
      - aisles.csv (aisle_id, aisle)
      - departments.csv (department_id, department)

    Produces:
      - One document per product with joined aisle + department names.
      - Small "schema" documents describing each table (helps the LLM answer dataset questions).
    """
    products_path = os.path.join(data_dir, DEFAULT_DATA_FILES["products"])
    aisles_path = os.path.join(data_dir, DEFAULT_DATA_FILES["aisles"])
    departments_path = os.path.join(data_dir, DEFAULT_DATA_FILES["departments"])

    products = _read_csv(products_path)
    aisles = _read_csv(aisles_path)
    departments = _read_csv(departments_path)

    # Normalize columns
    products.columns = [c.strip().lower() for c in products.columns]
    aisles.columns = [c.strip().lower() for c in aisles.columns]
    departments.columns = [c.strip().lower() for c in departments.columns]

    required_products = {"product_id", "product_name", "aisle_id", "department_id"}
    if not required_products.issubset(set(products.columns)):
        raise ValueError(
            f"products.csv must include {sorted(required_products)}; found {list(products.columns)}"
        )

    # Join lookup tables
    products = products.merge(aisles, how="left", on="aisle_id")
    products = products.merge(departments, how="left", on="department_id")

    docs: List[Document] = []

    # Table schema docs (helps users ask "what columns are in products.csv?")
    docs.append(
        Document(
            page_content=(
                "Dataset table: products.csv\n"
                "Columns: product_id (int), product_name (str), aisle_id (int), department_id (int)\n"
                "Meaning: each row is a product; aisle_id and department_id reference lookup tables."
            ),
            metadata={"source": os.path.abspath(products_path), "source_type": "kaggle_schema"},
        )
    )
    docs.append(
        Document(
            page_content=(
                "Dataset table: aisles.csv\n"
                "Columns: aisle_id (int), aisle (str)\n"
                "Meaning: maps aisle_id to aisle name."
            ),
            metadata={"source": os.path.abspath(aisles_path), "source_type": "kaggle_schema"},
        )
    )
    docs.append(
        Document(
            page_content=(
                "Dataset table: departments.csv\n"
                "Columns: department_id (int), department (str)\n"
                "Meaning: maps department_id to department name."
            ),
            metadata={"source": os.path.abspath(departments_path), "source_type": "kaggle_schema"},
        )
    )

    # Product docs
    for _, row in products.iterrows():
        prod_id = int(row["product_id"])
        name = str(row["product_name"]).strip()
        aisle = str(row.get("aisle", "")).strip()
        dept = str(row.get("department", "")).strip()

        text = "\n".join(
            [
                f"Product ID: {prod_id}",
                f"Product Name: {name}",
                f"Aisle: {aisle}",
                f"Department: {dept}",
            ]
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": os.path.abspath(products_path),
                    "source_type": "instacart_catalog_dataset",
                    "product_id": prod_id,
                    "product_name": name,
                    "aisle": aisle,
                    "department": dept,
                },
            )
        )

    return docs


# -----------------------------
# Chunking + Vector store
# -----------------------------

def chunk_documents(docs: List[Document], chunk_size: int = 900, chunk_overlap: int = 120) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def build_vectorstore(
    chunks: List[Document],
    embeddings: OpenAIEmbeddings,
    persist_dir: str,
    store_type: str = "chroma",
) -> Tuple[object, BuildStats]:
    os.makedirs(persist_dir, exist_ok=True)

    if store_type.lower() == "faiss":
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(persist_dir)
        stats = BuildStats(num_source_docs=0, num_chunks=len(chunks), vector_store="faiss", persist_dir=persist_dir)
        return vs, stats

    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="cartsage_rag",
    )
    stats = BuildStats(num_source_docs=0, num_chunks=len(chunks), vector_store="chroma", persist_dir=persist_dir)
    return vs, stats


def load_vectorstore(embeddings: OpenAIEmbeddings, persist_dir: str, store_type: str = "chroma"):
    if store_type.lower() == "faiss":
        return FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)

    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name="cartsage_rag",
    )


# -----------------------------
# Chain
# -----------------------------

def build_chain(vectorstore, model_name: str, temperature: float = 0.2, k: int = 4):
    llm = ChatOpenAI(model=model_name, temperature=temperature)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You are CartSage, a helpful FAQ assistant for the Instacart grocery delivery service.\n"
             "Answer ONLY using the provided context (retrieved documents).\n"
             "If the answer is not in the context, say you don't know and suggest what to check next.\n"
             "Always provide short, practical steps when giving instructions.\n"
             "Cite sources by listing their URLs or file paths from metadata.\n"),
            MessagesPlaceholder("chat_history"),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": k}),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain


def print_sources(source_docs: List[Document]) -> None:
    seen = set()
    sources = []
    for d in source_docs:
        src = d.metadata.get("source")
        if src and src not in seen:
            seen.add(src)
            sources.append(src)

    if sources:
        print("\nSources:")
        for s in sources[:10]:
            print(f" - {s}")
        if len(sources) > 10:
            print(f" - ... ({len(sources) - 10} more)")
    else:
        print("\nSources: (none returned)")


# -----------------------------
# CLI
# -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="CartSage: Instacart FAQ Chatbot (LangChain + LLM, RAG)")
    parser.add_argument("--data-dir", type=str, default="data_instacart", help="Folder containing Kaggle CSVs")
    parser.add_argument("--persist-dir", type=str, default="vector_store_instacart", help="Folder to store/reuse vector index")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of the vector index")
    parser.add_argument("--store", type=str, default="chroma", choices=["chroma", "faiss"], help="Vector store backend")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI chat model name")
    parser.add_argument("--embed-model", type=str, default="text-embedding-3-small", help="OpenAI embedding model name")
    parser.add_argument("--k", type=int, default=4, help="Number of retrieved chunks")
    parser.add_argument("--help-url", action="append", default=[], help="Add an Instacart Help Center URL (repeatable)")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.")
        print("Example (bash): export OPENAI_API_KEY='sk-...'\n")
        sys.exit(1)

    # Validate Kaggle data files exist
    required_paths = [os.path.join(args.data_dir, fn) for fn in DEFAULT_DATA_FILES.values()]
    missing = [p for p in required_paths if not os.path.exists(p)]
    if missing:
        print("ERROR: Missing required Kaggle files in data directory:")
        for p in missing:
            print(f" - {p}")
        print("\nDownload the Kaggle dataset 'Instacart Market Basket Analysis' and place these CSVs into the folder:")
        print(f" - {args.data_dir}/products.csv")
        print(f" - {args.data_dir}/aisles.csv")
        print(f" - {args.data_dir}/departments.csv")
        sys.exit(1)

    embeddings = OpenAIEmbeddings(model=args.embed_model)

    persist_dir = args.persist_dir
    should_rebuild = args.rebuild or (not os.path.exists(persist_dir)) or (not os.listdir(persist_dir))

    help_urls = DEFAULT_HELP_URLS.copy()
    if args.help_url:
        help_urls.extend(args.help_url)

    if should_rebuild:
        print("[INFO] Building vector store...")

        catalog_docs = load_instacart_catalog_docs(args.data_dir)
        help_docs = load_instacart_help_articles(help_urls)
        all_docs = catalog_docs + help_docs

        chunks = chunk_documents(all_docs)
        vectorstore, stats = build_vectorstore(chunks, embeddings, persist_dir=persist_dir, store_type=args.store)

        print(f"[INFO] Built {stats.vector_store} store with {len(all_docs)} source docs -> {stats.num_chunks} chunks.")
    else:
        print("[INFO] Loading existing vector store...")
        vectorstore = load_vectorstore(embeddings, persist_dir=persist_dir, store_type=args.store)

    chain = build_chain(vectorstore, model_name=args.model, k=args.k)

    print("\nCartSage is ready. Ask about Instacart help topics OR search products by name/aisle/department.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        start = time.time()
        result = chain.invoke({"question": q})
        answer = (result.get("answer") or "").strip()
        src_docs = result.get("source_documents") or []

        print("\nCartSage:", answer)
        print_sources(src_docs)
        print(f"\n(Answered in {time.time() - start:.2f}s)\n")


if __name__ == "__main__":
    main()
