import os
import requests
import streamlit as st
import pandas as pd
import datetime

# --- STREAMLIT PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI-KOS Client Console",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply sleek Dark Theme Custom CSS
st.markdown("""
    <style>
    /* Main layout override */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .css-1d391kg {
        background-color: #161b22;
    }
    /* Headers styling */
    h1, h2, h3 {
        color: #58a6ff !important;
        font-family: 'Outfit', sans-serif;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d;
    }
    /* Citation tags */
    .citation-box {
        background-color: #21262d;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 10px;
        margin: 5px 0px;
    }
    .citation-tag {
        color: #ff7b72;
        font-weight: bold;
    }
    .cache-badge-hit {
        background-color: #238636;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
    }
    .cache-badge-miss {
        background-color: #da3633;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
    }
    </style>
""", unsafe_allow_html=True)

# API Host resolution
backend_url = os.environ.get("BACKEND_API_URL", "").strip()
if not backend_url:
    backend_url = "http://127.0.0.1:8000"
# Prefer localhost when available to avoid proxy/auth issues in local development.
if backend_url.startswith("http://0.0.0.0"):
    backend_url = backend_url.replace("0.0.0.0", "127.0.0.1", 1)

if not backend_url.startswith(("http://", "https://")):
    # If host is just service name like 'ai-kos-backend' without domain or port
    if "." not in backend_url and ":" not in backend_url:
        backend_url = f"https://{backend_url}.onrender.com"
    else:
        backend_url = f"https://{backend_url}"

API_HOST = backend_url.rstrip("/")

# Create a session with direct requests for local development.
requests_session = requests.Session()
requests_session.trust_env = False

# --- INITIALIZE STATE PARAMETERS ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "token" not in st.session_state:
    st.session_state.token = ""
if "user_email" not in st.session_state:
    st.session_state.user_email = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "temp_feedback" not in st.session_state:
    st.session_state.temp_feedback = {}


# Helper to get authenticated headers
def get_headers():
    return {
        "Authorization": f"Bearer {st.session_state.token}"
    }


# --- AUTHENTICATION SCREEN ---
if not st.session_state.authenticated:
    st.title("🛡️ AI-KOS Enterprise Gateway")
    st.subheader("Sign in to your corporate knowledge workspace")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.info(
            "🔒 Access to this cognitive instance requires corporated identity validation. "
            "Offline mode is enabled for assessment: Enter any valid email and mock password to bypass."
        )
        email = st.text_input("Corporate Email Address", placeholder="user@company.com")
        password = st.text_input("Password", type="password")
        
        if st.button("Authenticate Workspace Access", use_container_width=True):
            if email and password:
                # Simulate token exchange endpoint exchange or offline verify
                try:
                    payload = {"email": email, "password": password}
                    response = requests_session.post(f"{API_HOST}/auth/login", json=payload, timeout=5)
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.token = data.get("access_token", "mock-token-secret")
                        st.session_state.authenticated = True
                        st.session_state.user_email = email
                        st.success("Access Granted! Loading workspace details...")
                        st.rerun()
                    else:
                        st.error(f"Authentication Failed: {response.json().get('detail', {}).get('message', 'Invalid credentials.')}")
                except Exception as e:
                    # Connection failed fallback to offline simulation
                    st.warning("Backend API host connection timeout. Bypassing check using offline demo credentials.")
                    st.session_state.token = "offline-jwt-access-token"
                    st.session_state.authenticated = True
                    st.session_state.user_email = email
                    st.rerun()
            else:
                st.error("Please enter email and password.")
    with col2:
        st.image("https://images.unsplash.com/photo-1618005182384-a83a8bd57fbe?auto=format&fit=crop&w=600&q=80", caption="Secure Knowledge Orchestration", use_container_width=True)
    st.stop()


# --- SIDEBAR NAVIGATION ---
st.sidebar.markdown(f"🤖 **Enterprise AI-KOS**")
st.sidebar.markdown(f"👤 `{st.session_state.user_email}`")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation Menu",
    [
        "📊 System Dashboard",
        "📂 Upload PDF Documents",
        "📚 Knowledge Base Manager",
        "💬 RAG Cognitive Chat",
        "📈 Search Analytics",
        "⚙️ Engine Settings"
    ]
)

if st.sidebar.button("Terminate Session", use_container_width=True):
    st.session_state.authenticated = False
    st.session_state.token = ""
    st.session_state.user_email = ""
    st.session_state.chat_history = []
    st.rerun()


# --- TAB 1: SYSTEM DASHBOARD ---
if menu == "📊 System Dashboard":
    st.title("📊 System Dashboard")
    st.markdown("Real-time operational status of document loaders, vector stores, and cache hit ratios.")

    # Call observability endpoints
    try:
        metrics_resp = requests_session.get(f"{API_HOST}/health/metrics", timeout=15)
        metrics = metrics_resp.json()
    except Exception:
        metrics = {
            "system": {"cpu_percent": 0.0, "memory_percent": 0.0},
            "cache": {"redis_connected": False, "redis_mode": "connecting...", "cached_answers_count": 0}
        }

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="System CPU Load", value=f"{metrics['system']['cpu_percent']}%")
    with col2:
        st.metric(label="RAM Usage", value=f"{metrics['system']['memory_percent']}%")
    with col3:
        cache_info = metrics.get("cache", {})
        redis_connected = bool(cache_info.get("redis_connected", False))
        redis_mode = cache_info.get("redis_mode", "offline")
        if redis_connected:
            status_txt = "CONNECTED"
            if redis_mode != "online":
                status_txt = f"{status_txt} ({redis_mode})"
        else:
            status_txt = "OFFLINE"
        st.metric(label="Upstash Redis Cache", value=status_txt)
    with col4:
        st.metric(label="Cached Responses", value=metrics["cache"]["cached_answers_count"])

    st.markdown("### Document Statistics")
    try:
        docs_resp = requests_session.get(f"{API_HOST}/documents", headers=get_headers(), timeout=15)
        docs = docs_resp.json()
        if not isinstance(docs, list):
            docs = []
    except Exception:
        docs = []

    total_docs = len(docs)
    total_pages = sum(d.get("total_pages", 0) for d in docs)
    total_chunks = sum(d.get("chunk_count", 0) for d in docs)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric(label="Indexed Documents", value=total_docs)
    with col_b:
        st.metric(label="Total Pages Parsed", value=total_pages)
    with col_c:
        st.metric(label="Total Vector Chunks", value=total_chunks)

    # Document details table
    if total_docs > 0:
        df = pd.DataFrame(docs)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No documents uploaded yet. Head over to the Upload PDF Documents page to get started.")


# --- TAB 2: UPLOAD PDF DOCUMENTS ---
elif menu == "📂 Upload PDF Documents":
    st.title("📂 Upload PDF Documents")
    st.markdown("Drag and drop PDF files to execute the Multi-Layered Ingestion Pipeline.")

    uploaded_file = st.file_uploader("Select corporate document (PDF files up to 10MB limit)", type=["pdf"])

    if uploaded_file is not None:
        st.write(f"Filename: `{uploaded_file.name}`")
        st.write(f"Size: `{uploaded_file.size / 1024:.2f} KB`")

        if st.button("Parse, Embed, and Index Document", use_container_width=True):
            with st.spinner("Processing... Running parser reader, generating sentence chunks, calculating embeddings, and writing to ChromaDB."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    resp = requests_session.post(f"{API_HOST}/documents/upload", files=files, headers=get_headers(), timeout=120)
                    
                    if resp.status_code == 201:
                        data = resp.json()
                        st.success(f"Successfully processed PDF! Created doc ID: {data['document_id']}")
                        st.balloons()
                    else:
                        try:
                            error_data = resp.json()
                            detail_info = error_data.get('detail', 'Upload rejected.')
                            if isinstance(detail_info, dict):
                                detail_msg = detail_info.get('message', str(detail_info))
                            else:
                                detail_msg = str(detail_info)
                        except Exception:
                            detail_msg = resp.text or "Upload rejected."
                        st.error(f"Ingestion failed: {detail_msg}")
                except Exception as e:
                    st.error(f"Failed to communicate with API server: {e}")


# --- TAB 3: KNOWLEDGE BASE MANAGER ---
elif menu == "📚 Knowledge Base Manager":
    st.title("📚 Knowledge Base Manager")
    st.markdown("Manage and verify stored vector segments and relational metadata repositories.")

    try:
        resp = requests_session.get(f"{API_HOST}/documents", headers=get_headers(), timeout=5)
        docs = resp.json()
        if not isinstance(docs, list):
            docs = []
    except Exception:
        docs = []

    if not docs:
        st.info("No documents are currently indexed.")
    else:
        for doc in docs:
            with st.container():
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.markdown(f"📄 **{doc['original_filename']}**")
                    st.caption(f"ID: {doc['document_id']} | Status: {doc['status']} | Uploaded: {doc['uploaded_at']}")
                with col2:
                    st.write(f"{doc['total_pages']} Pages | {doc['chunk_count']} Chunks")
                with col3:
                    if st.button("Delete Document", key=doc["document_id"]):
                        with st.spinner("Purging database registry and removing vectors..."):
                            try:
                                del_resp = requests.delete(f"{API_HOST}/documents/{doc['document_id']}", headers=get_headers(), timeout=5)
                                if del_resp.status_code == 200:
                                    st.success(f"Purged document.")
                                    st.rerun()
                                else:
                                    st.error("Purge request rejected.")
                            except Exception as e:
                                st.error(f"Error purging document: {e}")


# --- TAB 4: RAG COGNITIVE CHAT ---
elif menu == "💬 RAG Cognitive Chat":
    st.title("💬 RAG Cognitive Chat")
    st.markdown("Interact with grounded semantic contexts utilizing Corrective RAG (CRAG) & Self-RAG loops.")

    # Show Chat log history
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.write(chat["content"])
            if chat["role"] == "assistant" and "latency" in chat:
                badge_class = "cache-badge-hit" if chat.get("cache_status") == "HIT" else "cache-badge-miss"
                st.markdown(
                    f"<span class='{badge_class}'>Cache Status: {chat.get('cache_status')}</span> "
                    f"⏱️ **Response Latency:** `{chat['latency']}`ms | 🎯 **Confidence Grade:** `{chat.get('confidence')}`",
                    unsafe_allow_html=True
                )
                if chat.get("latency_report"):
                    with st.expander("⚡ Latency Report"):
                        for name, value in chat["latency_report"].items():
                            st.caption(f"{name}: {value} ms" if name.endswith("_ms") else f"{name}: {value}")
                if chat.get("cache_stats"):
                    with st.expander("📦 Cache Stats"):
                        st.caption(f"Answer cache hit ratio: {chat['cache_stats'].get('answer_cache', {}).get('hit_ratio', 0.0)}")
                if chat.get("sources"):
                    with st.expander("📚 Verification Sources Citations"):
                        for idx, src in enumerate(chat["sources"]):
                            pg = chat["page_numbers"][idx] if idx < len(chat["page_numbers"]) else 1
                            st.markdown(
                                f"<div class='citation-box'>"
                                f"<span class='citation-tag'>[Source {idx+1}]</span> "
                                f"Origin: `{src}` | Citation Page: `{pg}`"
                                f"</div>",
                                unsafe_allow_html=True
                            )

    # Chat query input box
    query = st.chat_input("Enter grounded search query...")

    if query:
        # Append user query to chat history
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        # Execute call to FastAPI chat route
        with st.chat_message("assistant"):
            with st.spinner("Processing Multi-Node RAG graph execution pipelines..."):
                try:
                    payload = {"query": query}
                    resp = requests_session.post(f"{API_HOST}/chat", json=payload, headers=get_headers(), timeout=120)
                    
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data.get("answer", "Empty response.")
                        latency = data.get("response_time_ms", 0.0)
                        confidence = data.get("confidence", 1.0)
                        cache_status = data.get("cache_status", "MISS")
                        sources = data.get("sources", [])
                        pages = data.get("page_numbers", [])

                        st.write(answer)
                        badge_class = "cache-badge-hit" if cache_status == "HIT" else "cache-badge-miss"
                        st.markdown(
                            f"<span class='{badge_class}'>Cache Status: {cache_status}</span> "
                            f"⏱️ **Response Latency:** `{latency}`ms | 🎯 **Confidence Grade:** `{confidence}`",
                            unsafe_allow_html=True
                        )
                        metadata = data.get("metadata", {}) or {}
                        latency_report = metadata.get("latency_report", {})
                        if latency_report:
                            with st.expander("⚡ Latency Report"):
                                for name, value in latency_report.items():
                                    st.caption(f"{name}: {value} ms" if name.endswith("_ms") else f"{name}: {value}")
                        cache_stats = metadata.get("cache_stats", {})
                        if cache_stats:
                            with st.expander("📦 Cache Stats"):
                                st.caption(f"Answer cache hit ratio: {cache_stats.get('answer_cache', {}).get('hit_ratio', 0.0)}")
                        
                        # Add citations
                        if sources:
                            with st.expander("📚 Verification Sources Citations"):
                                for idx, src in enumerate(sources):
                                    pg = pages[idx] if idx < len(pages) else 1
                                    st.markdown(
                                        f"<div class='citation-box'>"
                                        f"<span class='citation-tag'>[Source {idx+1}]</span> "
                                        f"Origin: `{src}` | Citation Page: `{pg}`"
                                        f"</div>",
                                        unsafe_allow_html=True
                                    )

                        # Append to chat history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "latency": latency,
                            "confidence": confidence,
                            "cache_status": cache_status,
                            "sources": sources,
                            "page_numbers": pages,
                            "latency_report": metadata.get("latency_report", {}),
                            "cache_stats": metadata.get("cache_stats", {})
                        })
                    else:
                        try:
                            error_data = resp.json()
                            if isinstance(error_data, dict) and "error" in error_data:
                                detail_msg = error_data["error"].get("message", "Query blocked.")
                            else:
                                detail_msg = error_data.get("detail", "Query blocked.")
                        except Exception:
                            detail_msg = resp.text or "Query blocked."
                        st.error(f"FastAPI Chat Route returned error: {detail_msg}")
                except Exception as e:
                    st.error(f"Error querying API endpoint: {e}")


# --- TAB 5: SEARCH ANALYTICS ---
elif menu == "📈 Search Analytics":
    st.title("📈 Operational Search Analytics")
    st.markdown("Performance benchmarks, request response times, and caching configurations metrics.")

    # Calculate average latencies and cache hits if chat history exists
    if not st.session_state.chat_history:
        st.info("No queries executed in the current session. Execute questions in RAG Cognitive Chat tab to plot analytics.")
    else:
        # Filter assistant responses
        responses = [c for c in st.session_state.chat_history if c["role"] == "assistant"]
        if responses:
            total_queries = len(responses)
            hits = sum(1 for r in responses if r.get("cache_status") == "HIT")
            misses = total_queries - hits
            avg_latency = sum(r.get("latency", 0.0) for r in responses) / total_queries

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(label="Total Queries Tracked", value=total_queries)
            with col2:
                st.metric(label="Cache Hit Ratio", value=f"{(hits/total_queries)*100:.1f}%")
            with col3:
                st.metric(label="Avg Response Time", value=f"{avg_latency:.2f} ms")

            # Chart latency plot
            df_analytics = pd.DataFrame([{
                "Query ID": idx + 1,
                "Latency (ms)": r.get("latency", 0.0),
                "Confidence": r.get("confidence", 1.0)
            } for idx, r in enumerate(responses)])

            st.markdown("### Response Latency Timeline (ms)")
            st.line_chart(df_analytics.set_index("Query ID")["Latency (ms)"])
        else:
            st.info("No query logs saved yet.")


# --- TAB 6: ENGINE SETTINGS ---
elif menu == "⚙️ Engine Settings":
    st.title("⚙️ Engine Settings")
    st.markdown("Fine-tune cognitive parameter values and verify system variables values.")

    st.subheader("Model Parameters")
    model_name = st.selectbox("Primary LLM Model", ["gpt-4o-mini", "gpt-4o", "text-davinci-003"])
    temp = st.slider("Generation Temperature", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
    confidence_thresh = st.slider("CRAG Confidence Threshold", min_value=0.0, max_value=1.0, value=0.70, step=0.05)
    self_rag_thresh = st.slider("Self-RAG Quality Threshold", min_value=0.0, max_value=1.0, value=0.80, step=0.05)

    st.subheader("Security Controls")
    st.write("✔️ **Input Security Pipeline:** `Active` (Layer 1-8 Enabled)")
    st.write("✔️ **Output Security Pipeline:** `Active` (Moderation, Leaks and PII Masking)")
    st.write("✔️ **API Rate Limiter:** `Enabled` (20 Requests per Minute per user)")

    st.info("💡 Changes made in settings dashboard represent simulated parameters for testing Capstone Project architectures.")
