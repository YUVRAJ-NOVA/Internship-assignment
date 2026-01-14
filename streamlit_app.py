import os
import time
import json
from typing import List, Dict, Any

import streamlit as st
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient


EMBED_MODEL_PATH = "models/fine_tuned_embedder"
FAISS_INDEX_PATH = "models/faiss_index.bin"
METADATA_PATH = "models/quote_metadata.pkl"

LLM_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
HF_TOKEN = os.getenv("HF_TOKEN")  # set in environment


CUSTOM_CSS = """
<style>
    .quote-card {
        background-color: #f8f9fa;
        border-left: 4px solid #4CAF50;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .quote-text {
        font-size: 1.1rem;
        font-style: italic;
        color: #2c3e50;
        line-height: 1.6;
    }
    .quote-author {
        font-weight: 600;
        color: #34495e;
        margin-top: 0.5rem;
    }
    .score-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .tag-badge {
        background-color: #e3f2fd;
        color: #1976d2;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.8rem;
        margin: 0.2rem;
        display: inline-block;
    }
</style>
"""
class QuoteRAGPipeline:
    def __init__(
        self,
        embed_model: SentenceTransformer,
        index: faiss.Index,
        metadata: List[Dict[str, Any]],
        llm_client: InferenceClient,
        llm_model_id: str,
    ):
        self.embed_model = embed_model
        self.index = index
        self.metadata = metadata
        self.llm_client = llm_client
        self.llm_model_id = llm_model_id

    @staticmethod
    def _ensure_list(x):
        if isinstance(x, list):
            return x
        try:
            return list(x)
        except Exception:
            return [str(x)]

    def retrieve(self, query: str, top_k: int = 5):
        t0 = time.time()
        q_emb = self.embed_model.encode([query], convert_to_numpy=True)
        dists, ids = self.index.search(q_emb, top_k)

        results = []
        for dist, idx in zip(dists[0], ids[0]):
            item = self.metadata[int(idx)]
            score = 1.0 / (1.0 + float(dist))
            results.append(
                {
                    "quote": item["quote"],
                    "author": item["author"],
                    "tags": self._ensure_list(item["tags"]),
                    "score": float(score),
                }
            )

        return results, (time.time() - t0) * 1000.0

    def generate(self, query: str, retrieved: List[Dict[str, Any]]):
        t0 = time.time()

        context_lines = []
        for i, q in enumerate(retrieved, start=1):
            context_lines.append(f'{i}. "{q["quote"][:200]}..." - {q["author"]}')
        context = "\n".join(context_lines)

        system_msg = {
            "role": "system",
            "content": (
                "You are a helpful quote assistant. "
                "Answer ONLY using the provided quotes. "
                "Do not invent new quotes, years, or works. "
                "Cite authors naturally."
            ),
        }
        user_msg = {
            "role": "user",
            "content": (
                f"User query: {query}\n\n"
                f"Relevant quotes:\n{context}\n\n"
                "Summarize the key ideas from these quotes for the user."
            ),
        }

        resp = self.llm_client.chat_completion(
            model=self.llm_model_id,
            messages=[system_msg, user_msg],
            max_tokens=350,
            temperature=0.2,
        )
        summary = resp.choices[0].message.content.strip()
        return summary, (time.time() - t0) * 1000.0

    def query(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        retrieved, t_retr = self.retrieve(query, top_k=top_k)
        summary, t_gen = self.generate(query, retrieved)
        return {
            "query": query,
            "summary": summary,
            "quotes": retrieved,
            "metadata": {
                "retrieval_time_ms": t_retr,
                "generation_time_ms": t_gen,
                "total_time_ms": t_retr + t_gen,
            },
        }


@st.cache_resource(show_spinner=True)
def load_pipeline() -> QuoteRAGPipeline:
    if HF_TOKEN is None:
        raise RuntimeError("HF_TOKEN environment variable is not set.")

    st.write("Loading models and index...")
    embed_model = SentenceTransformer(EMBED_MODEL_PATH)
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    llm_client = InferenceClient(token=HF_TOKEN)

    return QuoteRAGPipeline(
        embed_model=embed_model,
        index=index,
        metadata=metadata,
        llm_client=llm_client,
        llm_model_id=LLM_MODEL,
    )


def main():
    st.set_page_config(
        page_title="Quote Search AI",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Header
    st.title("💬 Semantic Quote Search")
    st.markdown(
        "Search through **2,508 curated quotes** using AI-powered semantic understanding. "
        "Find quotes by meaning, author, or theme."
    )
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        top_k = st.slider(
            "Number of results",
            min_value=3,
            max_value=10,
            value=5,
            help="How many quotes to retrieve"
        )

        st.markdown("---")
        st.subheader("💡 Try These Examples")
        examples = [
            "Quotes about insanity by Einstein",
            "Motivational quotes about accomplishment",
            "Oscar Wilde humor quotes",
            "Quotes about courage by women authors",
            "Life and love quotes",
        ]
        for ex in examples:
            if st.button(ex, key=ex, use_container_width=True):
                st.session_state["query_input"] = ex

        st.markdown("---")
        st.caption("Powered by Fine-tuned MiniLM + FAISS + Llama-3")

    # Main search interface
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "🔍 Search for quotes:",
            key="query_input",
            placeholder="e.g., 'quotes about never giving up' or 'Einstein universe quotes'",
            label_visibility="collapsed"
        )
    with col2:
        search_btn = st.button("🔎 Search", type="primary", use_container_width=True)

    if search_btn and query.strip():
        pipeline = load_pipeline()

        with st.spinner("🔍 Searching quotes..."):
            result = pipeline.query(query.strip(), top_k=top_k)

        # Display results
        st.success(f"✅ Found {len(result['quotes'])} relevant quotes")

        # Summary section
        with st.expander("📝 AI Summary", expanded=True):
            st.markdown(result["summary"])

        st.markdown("---")
        st.subheader("📚 Retrieved Quotes")

        # Display quotes in clean cards
        for i, q in enumerate(result["quotes"], start=1):
            score_color = "🟢" if q['score'] > 0.6 else "🟡" if q['score'] > 0.5 else "🟠"
            
            with st.container():
                col_rank, col_content = st.columns([0.5, 9.5])
                
                with col_rank:
                    st.markdown(f"### {i}")
                
                with col_content:
                    # Score badge
                    st.markdown(
                        f'<span class="score-badge">{score_color} Relevance: {q["score"]:.2%}</span>',
                        unsafe_allow_html=True
                    )
                    
                    # Quote text
                    st.markdown(
                        f'<div class="quote-text">{q["quote"]}</div>',
                        unsafe_allow_html=True
                    )
                    
                    # Author
                    st.markdown(
                        f'<div class="quote-author">— {q["author"]}</div>',
                        unsafe_allow_html=True
                    )
                    
                    # Tags
                    if q["tags"]:
                        tags_html = " ".join(
                            [f'<span class="tag-badge">{tag}</span>' for tag in q["tags"][:6]]
                        )
                        st.markdown(tags_html, unsafe_allow_html=True)
                
                st.markdown("")

        # Expandable sections for advanced users
        with st.expander("⏱️ Performance Metrics"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Retrieval Time", f"{result['metadata']['retrieval_time_ms']:.0f} ms")
            with col2:
                st.metric("Generation Time", f"{result['metadata']['generation_time_ms']:.0f} ms")
            with col3:
                st.metric("Total Time", f"{result['metadata']['total_time_ms']:.0f} ms")

        with st.expander("📄 Download Results as JSON"):
            json_bytes = json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download JSON",
                data=json_bytes,
                file_name=f"quotes_{query[:30].replace(' ', '_')}.json",
                mime="application/json",
                use_container_width=True
            )
            st.code(json.dumps(result, indent=2, ensure_ascii=False)[:500] + "...", language="json")


if __name__ == "__main__":
    main()


