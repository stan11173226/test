# =====================================================================================
# 東吳大學 RAG 2.0 智慧問答系統 - macOS 風格整合版 (支援來源網址)
# =====================================================================================
from dotenv import load_dotenv
load_dotenv()

import logging
import time
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from sentence_transformers import CrossEncoder
import torch
import os
from datetime import datetime
from huggingface_hub import snapshot_download
import streamlit as st
from rank_bm25 import BM25Okapi
import jieba
from collections import defaultdict
import pickle
import uuid

# --- Gemini 相關函式庫 ---
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI

# --- LangChain 相關導入 ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

# 配置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('super_rag_system.log')
    ]
)

# =====================================================================================
# 1. 後端邏輯 (保持原本邏輯不變)
# =====================================================================================

@dataclass
class SearchResult:
    document: Document
    score: float
    source: str
    rank: int

class ModelManager:
    MODELS_CONFIG = {
        'embedding': {
            'name': 'BAAI/bge-large-zh-v1.5',
            'local_dir': './bge-large-zh-v1.5'
        },
        'reranker_large': {
            'name': 'BAAI/bge-reranker-large',
            'local_dir': './bge-reranker-large'
        }
    }
    
    @classmethod
    def download_model(cls, model_key: str) -> bool:
        config = cls.MODELS_CONFIG[model_key]
        if cls._is_model_complete(config['local_dir']):
            return True
        try:
            print(f"正在下載 {model_key} 模型 '{config['name']}',請稍候...")
            snapshot_download(repo_id=config['name'], local_dir=config['local_dir'], resume_download=True, local_dir_use_symlinks=False)
            return cls._is_model_complete(config['local_dir'])
        except Exception as e:
            logging.error(f"下載模型 {model_key} 時發生錯誤: {e}")
            return False
    
    @classmethod
    def _is_model_complete(cls, local_dir: str) -> bool:
        if not os.path.exists(local_dir): return False
        files = os.listdir(local_dir)
        return any(f in files for f in ['pytorch_model.bin', 'model.safetensors']) and 'config.json' in files

class QueryProcessor:
    def __init__(self, llm):
        self.llm = llm
    
    def rewrite_query(self, query: str, conversation_history: List[Dict]) -> str:
        if not conversation_history: return query
        recent_history = conversation_history[-3:]
        context = "\n".join([f"Q: {c['user_input']}\nA: {c['system_response'][:100]}..." for c in recent_history])
        prompt = f"你是一位查詢重寫專家。根據對話歷史,將「當前查詢」改寫成一個更清晰、稱立的問題,以便於搜尋。直接輸出改寫後的問題,不要解釋。\n\n對話歷史:\n{context}\n\n當前查詢: {query}\n\n改寫後的問題:"
        try:
            response_obj = self.llm.invoke(prompt)
            rewritten = response_obj.content.strip()
            logging.info(f"查詢重寫: '{query}' -> '{rewritten}'")
            return rewritten if rewritten else query
        except Exception as e:
            logging.error(f"查詢重寫時發生錯誤: {e}")
            return query

class HybridRetriever:
    def __init__(self, vector_store: FAISS):
        self.vector_store = vector_store
        self.documents, self.bm25 = self._init_bm25()
    
    def _init_bm25(self) -> tuple[List[Document], BM25Okapi | None]:
        bm25_file = "bm25_index.pkl"
        if os.path.exists(bm25_file):
            with open(bm25_file, 'rb') as f:
                bm25_data = pickle.load(f)
            doc_contents = bm25_data['document_contents']
            doc_metadata = bm25_data['document_metadata']
            documents = [Document(page_content=c, metadata=m) for c, m in zip(doc_contents, doc_metadata)]
            bm25_index = bm25_data['bm25_index']
            return documents, bm25_index
        else:
            logging.warning("未找到 bm25_index.pkl,BM25 功能將被禁用。")
            return [], None
    
    def bm25_search(self, query: str, k: int = 50) -> List[SearchResult]:
        if not self.bm25: return []
        query_tokens = list(jieba.cut(query))
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        return [SearchResult(document=self.documents[idx], score=float(scores[idx]), source='bm25', rank=rank + 1) for rank, idx in enumerate(top_indices) if scores[idx] > 0]
    
    def vector_search(self, query: str, k: int = 50) -> List[SearchResult]:
        results = self.vector_store.similarity_search_with_relevance_scores(query=query, k=k)
        return [SearchResult(document=doc, score=score, source='vector', rank=rank+1) for rank, (doc, score) in enumerate(results)]
    
    def reciprocal_rank_fusion(self, result_lists: List[List[SearchResult]]) -> List[SearchResult]:
        rrf_scores = defaultdict(float)
        doc_map = {}
        for results in result_lists:
            for res in results:
            # 將 metadata 轉換為可 hash 的格式
                metadata_items = []
                for k, v in res.document.metadata.items():
                    if isinstance(v, list):
                    # 將列表轉換為 tuple
                        metadata_items.append((k, tuple(v)))
                    else:
                        metadata_items.append((k, v))
            
                doc_id = (res.document.page_content, tuple(metadata_items))
                rrf_scores[doc_id] += 1.0 / (60 + res.rank)
                doc_map[doc_id] = res.document
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [SearchResult(document=doc_map[doc_id], score=score, source='hybrid', rank=rank+1) for rank, (doc_id, score) in enumerate(sorted_docs)]
    
    def hybrid_search(self, query: str, k: int = 50) -> List[SearchResult]:
        bm25_results = self.bm25_search(query, k)
        vector_results = self.vector_search(query, k)
        unique_results = self.reciprocal_rank_fusion([bm25_results, vector_results])
        return unique_results[:k]

class CrossEncoderReranker:
    def __init__(self):
        local_path = ModelManager.MODELS_CONFIG['reranker_large']['local_dir']
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = CrossEncoder(local_path, device=device)
        print(f"✅ CrossEncoder 已在 {device.upper()} 上成功載入")
    
    def rerank(self, query: str, results: List[SearchResult], top_k: int = 5) -> List[SearchResult]:
        if not results: return []
        pairs = [[query, res.document.page_content] for res in results]
        scores = self.model.predict(pairs, show_progress_bar=False, convert_to_tensor=True)
        for res, score in zip(results, scores):
            res.score = float(score)
            res.source = 'reranked'
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

class ConversationMemory:
    def __init__(self):
        if 'sessions' not in st.session_state:
            st.session_state.sessions = []
        if 'active_session_id' not in st.session_state:
            self.create_new_session()

    def create_new_session(self):
        new_id = str(uuid.uuid4())
        new_session = {
            'id': new_id,
            'title': '新對話',
            'messages': [],
            'history_for_rag': []
        }
        st.session_state.sessions.insert(0, new_session)
        st.session_state.active_session_id = new_id
        return new_id

    def get_active_session(self):
        active_id = st.session_state.active_session_id
        for session in st.session_state.sessions:
            if session['id'] == active_id:
                return session
        return self.get_session_by_id(self.create_new_session())

    def get_session_by_id(self, session_id):
        for session in st.session_state.sessions:
            if session['id'] == session_id:
                return session
        return None

    def switch_session(self, session_id):
        st.session_state.active_session_id = session_id

    def delete_session(self, session_id):
        st.session_state.sessions = [s for s in st.session_state.sessions if s['id'] != session_id]
        if st.session_state.active_session_id == session_id:
            if st.session_state.sessions:
                st.session_state.active_session_id = st.session_state.sessions[0]['id']
            else:
                self.create_new_session()

    def clear_all_sessions(self):
        st.session_state.sessions = []
        self.create_new_session()

    def add_exchange(self, user_input: str, system_response: str, metadata: Dict):
        session = self.get_active_session()
        
        if not session['messages']:
            title = user_input[:10] + "..." if len(user_input) > 10 else user_input
            session['title'] = title

        session['messages'].append({'role': 'user', 'content': user_input})
        session['messages'].append({'role': 'assistant', 'content': system_response, 'metadata': metadata})
        
        session['history_for_rag'].append({'user_input': user_input, 'system_response': system_response})
        session['history_for_rag'] = session['history_for_rag'][-10:]

@st.cache_resource
def get_super_rag_system():
    print("Initializing SuperRAGSystem with Gemini API...")
    return SuperRAGSystem()

class SuperRAGSystem:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self._download_models()
        self.embeddings = self._init_embeddings()
        
        try:
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                st.error("錯誤:請設定 GOOGLE_API_KEY 環境變數!")
                st.stop()
            
            genai.configure(api_key=api_key)
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash-lite",
                temperature=0.7,
                convert_system_message_to_human=True
            )
            print("✅ Google Gemini API 初始化成功")

        except Exception as e:
            st.error(f"初始化 Google Gemini API 失敗: {e}")
            st.stop()

        self.vector_store = self._init_vector_store()
        self.retriever = HybridRetriever(self.vector_store)
        self.reranker = CrossEncoderReranker()
        self.query_processor = QueryProcessor(self.llm)
        self.memory = ConversationMemory()
    
    def _download_models(self):
        for model in ['embedding', 'reranker_large']:
            if not ModelManager.download_model(model): 
                st.error(f"模型 {model} 下載失敗!")
                st.stop()
    
    def _init_embeddings(self) -> HuggingFaceEmbeddings:
        return HuggingFaceEmbeddings(
            model_name=ModelManager.MODELS_CONFIG['embedding']['local_dir'], 
            model_kwargs={'device': self.device}
        )
    
    def _init_vector_store(self) -> FAISS:
        index_path = "faiss_index"
        if not os.path.exists(index_path):
            st.error(f"找不到 '{index_path}' 索引目錄。")
            st.stop()
        return FAISS.load_local(index_path, self.embeddings, allow_dangerous_deserialization=True)

    def generate_response(self, query: str, results: List[SearchResult]) -> tuple[str, List[str]]:
        """生成回答並返回來源網址列表"""
        context = "\n\n".join([f"參考資料 {i+1} (相關性: {res.score:.4f}):\n{res.document.page_content}" for i, res in enumerate(results)])
        
        prompt = f"""你是一位名為「東吳AI助理」的智慧助理。你的任務是協助東吳大學的師生與訪客。
請根據以下提供的參考資料,以清晰、友好且準確的方式回答使用者的問題。
回答時請善用 Markdown 語法(如列點、粗體)讓版面易讀。

**重要規則：**
1. 不要在回答中提及「參考資料」、「根據資料」等字眼
2. 不要在回答末尾添加任何「資料來源」、「參考連結」或相關的內容
3. 不要使用 📚、🔗 等表示來源的 emoji
4. 直接回答問題即可，系統會自動在回答下方添加來源連結

### 參考資料:
{context}

### 使用者問題:
{query}

### 你的回答:
"""
        try:
            response_obj = self.llm.invoke(prompt)
            answer = response_obj.content.strip()
            
            # 移除 AI 可能自己添加的來源相關文字
            # 移除常見的來源標記模式
            import re
            # 移除「📚 資料來源:」及其後的內容
            answer = re.sub(r'📚\s*資料來源[:：].*', '', answer, flags=re.DOTALL)
            # 移除底線包圍的「來源 X」
            answer = re.sub(r'__來源\s*\d+__', '', answer)
            # 移除「參考資料」相關內容
            answer = re.sub(r'\n*參考資料[:：].*', '', answer, flags=re.DOTALL)
            answer = answer.strip()
            
            # 提取來源網址 (去重)
            source_urls = []
            seen_urls = set()
            
            # 除錯：檢查每個結果的 metadata
            logging.info(f"開始提取來源網址，共 {len(results)} 個結果")
            for i, res in enumerate(results):
                metadata = res.document.metadata
                logging.info(f"結果 {i+1} metadata: {metadata}")
                
                # 優先使用 'url' 欄位
                url = metadata.get('url', '')
                
                if url:
                    logging.info(f"找到 URL: {url}")
                    if url.startswith('http') and url not in seen_urls:
                        source_urls.append(url)
                        seen_urls.add(url)
                        logging.info(f"已添加 URL: {url}")
                else:
                    logging.warning(f"結果 {i+1} 沒有 URL 欄位")
            
            logging.info(f"最終提取到 {len(source_urls)} 個來源網址: {source_urls}")
            
            return answer, source_urls
            
        except Exception as e:
            logging.error(f"Gemini API Error: {e}")
            return "抱歉,系統暫時無法處理您的請求。", []

    def process_query(self, query: str) -> Dict[str, Any]:
        start_time = datetime.now()
        
        active_session = self.memory.get_active_session()
        history = active_session['history_for_rag']
        
        rewritten_query = self.query_processor.rewrite_query(query, history)
        retrieved_results = self.retriever.hybrid_search(rewritten_query, k=50)
        reranked_results = self.reranker.rerank(rewritten_query, retrieved_results)
        
        if not reranked_results or reranked_results[0].score < -5.0:
            response = "抱歉,我在資料庫中找不到與您問題高度相關的資訊。"
            source_urls = []
        else:
            response, source_urls = self.generate_response(rewritten_query, reranked_results)
        
        metadata = {
            'processing_time': (datetime.now() - start_time).total_seconds(),
            'original_query': query,
            'rewritten_query': rewritten_query,
            'top_score': reranked_results[0].score if reranked_results else None,
            'source_urls': source_urls  # 新增來源網址
        }
        
        self.memory.add_exchange(query, response, metadata)
        return {'response': response, 'metadata': metadata}

# =====================================================================================
# 2. 前端介面 (macOS 風格 + CSS 注入)
# =====================================================================================

def inject_custom_css():
    st.markdown("""
        <style>
        /* 全域設定 */
        .stApp {
            background-color: #FFFFFF;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        
        /* 隱藏預設元素 */
        [data-testid="stToolbar"] { display: none; }
        footer { visibility: hidden; }
        
        /* 側邊欄樣式 */
        [data-testid="stSidebar"] {
            background-color: #F5F5F7;
            border-right: 1px solid rgba(0,0,0,0.05);
        }
        
        /* 側邊欄按鈕 (新增對話) */
        .new-chat-btn {
            width: 100%;
            border: 1px solid #e1e1e1;
            background-color: white;
            color: #007AFF;
            padding: 10px;
            border-radius: 8px;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
            margin-bottom: 20px;
            font-weight: 500;
        }
        .new-chat-btn:hover {
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
            transform: translateY(-1px);
        }

        /* 歷史記錄項目 */
        .history-item {
            padding: 10px;
            border-radius: 8px;
            cursor: pointer;
            color: #333;
            font-size: 0.9rem;
            margin-bottom: 4px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .history-item:hover {
            background-color: rgba(0,0,0,0.05);
        }
        .history-item.active {
            background-color: #007AFF;
            color: white;
        }
        
        /* 對話氣泡 - 使用者 */
        .user-message {
            background: linear-gradient(135deg, #007AFF 0%, #0062CC 100%);
            color: white;
            padding: 12px 18px;
            border-radius: 20px 20px 4px 20px;
            max-width: 80%;
            float: right;
            margin-bottom: 20px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.1);
            animation: fadeSlideUp 0.3s ease forwards;
            clear: both;
        }
        
        /* 對話氣泡 - AI (一般) */
        .ai-message-container {
            display: flex;
            align-items: flex-start;
            margin-bottom: 20px;
            clear: both;
            animation: fadeSlideUp 0.3s ease forwards;
        }
        
        .ai-avatar {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background-color: #fff;
            border: 1px solid rgba(0,0,0,0.08);
            margin-right: 12px;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 4px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        }
        
        .ai-message {
            background-color: #F2F2F7;
            color: #1D1D1F;
            padding: 12px 18px;
            border-radius: 20px 20px 20px 4px;
            max-width: 85%;
            line-height: 1.6;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }
        
        /* 來源連結區塊 */
        .source-links {
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid rgba(0,0,0,0.08);
        }
        
        .source-link {
            display: inline-block;
            margin: 4px 8px 4px 0;
            padding: 6px 12px;
            background: white;
            border: 1px solid #007AFF;
            border-radius: 12px;
            color: #007AFF;
            text-decoration: none;
            font-size: 0.85rem;
            transition: all 0.2s;
        }
        
        .source-link:hover {
            background: #007AFF;
            color: white;
            transform: translateY(-1px);
            box-shadow: 0 2px 6px rgba(0,122,255,0.3);
        }
        
        /* AI 思考中的 Apple 風格光暈 */
        @keyframes appleAiGradient {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        
        .ai-thinking-glow {
            position: relative;
            background: #fff;
            padding: 12px 18px;
            border-radius: 20px 20px 20px 4px;
            z-index: 1;
            border: none;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        
        .ai-thinking-glow::before {
            content: '';
            position: absolute;
            top: -3px; left: -3px; right: -3px; bottom: -3px;
            background: linear-gradient(120deg, #33C3F0, #007AFF, #AF52DE, #FF2D55, #FF9500);
            background-size: 300% 300%;
            border-radius: 22px;
            z-index: -1;
            filter: blur(4px);
            opacity: 0.9;
            animation: appleAiGradient 2s linear infinite;
        }
        
        .ai-thinking-glow::after {
            content: '';
            position: absolute;
            top: -12px; left: -12px; right: -12px; bottom: -12px;
            background: linear-gradient(120deg, #33C3F0, #007AFF, #AF52DE, #FF2D55, #FF9500);
            background-size: 300% 300%;
            border-radius: 32px;
            z-index: -2;
            filter: blur(18px);
            opacity: 0.5;
            animation: appleAiGradient 2s linear infinite;
        }

        /* 進場動畫 */
        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* 建議卡片按鈕樣式 */
        .stButton > button {
            background: rgba(255, 255, 255, 0.8);
            border: 1px solid rgba(0, 0, 0, 0.08);
            border-radius: 12px;
            padding: 15px;
            color: #1D1D1F;
            font-weight: 500;
            transition: all 0.2s;
            box-shadow: 0 2px 8px rgba(0,0,0,0.02);
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            background: white;
            border-color: #007AFF;
        }

        </style>
    """, unsafe_allow_html=True)

def main():
    st.set_page_config(
        page_title="東吳校園智慧問答系統",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    inject_custom_css()

    # 初始化系統
    try:
        rag_system = get_super_rag_system()
        
        if "sessions" not in st.session_state:
            st.session_state.sessions = []
        if "active_session_id" not in st.session_state:
            rag_system.memory.create_new_session()
        
    except Exception as e:
        st.error("系統初始化失敗,請檢查 API Key 或模型路徑。")
        st.stop()

    # --- 側邊欄邏輯 ---
    with st.sidebar:
        st.markdown("### 東吳校園智慧問答系統")
        
        if st.button("+ 新增對話", key="new_chat", use_container_width=True):
            rag_system.memory.create_new_session()
            st.rerun()
            
        st.markdown("---")
        st.caption("歷史記錄")
        
        sessions = st.session_state.sessions
        active_id = st.session_state.active_session_id
        
        for session in sessions:
            col1, col2 = st.columns([0.8, 0.2])
            is_active = (session['id'] == active_id)
            
            with col1:
                if st.button(session['title'], key=f"sess_{session['id']}", use_container_width=True):
                    rag_system.memory.switch_session(session['id'])
                    st.rerun()
            
            with col2:
                if st.button("🗑️", key=f"del_{session['id']}"):
                    rag_system.memory.delete_session(session['id'])
                    st.rerun()

        st.markdown("---")
        if st.button("清除所有對話", use_container_width=True):
            rag_system.memory.clear_all_sessions()
            st.rerun()

    # --- 主聊天介面 ---
    
    active_session = rag_system.memory.get_active_session()
    messages = active_session['messages']

    # 顯示歡迎畫面
    if not messages:
        st.markdown("""
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; margin-top: 50px; animation: fadeSlideUp 0.6s ease forwards;">
            <img src="https://upload.wikimedia.org/wikipedia/zh/thumb/1/12/Soochow_University_logo.svg/200px-Soochow_University_logo.svg.png" width="100" style="margin-bottom: 20px;">
            <h2 style="color: #1D1D1F;">早安,歡迎來到東吳智慧問答</h2>
            <p style="color: #86868B;">我可以協助您查詢校園資訊、課務或行政支援。</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        suggestions = ["📅 114學年度什麼時候開學", "🗺️ 學校地址在哪", "📄 如何申請成績單", "🎓 如何申請獎學金"]
        
        for i, text in enumerate(suggestions):
            with (col1 if i % 2 == 0 else col2):
                if st.button(text, key=f"suggestion_{i}", use_container_width=True):
                    st.session_state.selected_suggestion = text
                    st.rerun()

    # 顯示歷史訊息
    chat_container = st.container()
    with chat_container:
        for msg in messages:
            if msg['role'] == 'user':
                st.markdown(f"""
                <div class="user-message">
                    {msg['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                # 提取來源網址
                source_urls = msg.get('metadata', {}).get('source_urls', [])
                
                # 提取處理時間
                processing_time = msg.get('metadata', {}).get('processing_time', 0)
                
                # 除錯：在終端顯示提取到的 URLs
                if source_urls:
                    logging.info(f"準備顯示 {len(source_urls)} 個來源連結:")
                    for idx, url in enumerate(source_urls, 1):
                        logging.info(f"  來源 {idx}: {url}")
                
                # 創建帶有頭像的容器
                col_avatar, col_content = st.columns([0.06, 0.94])
                
                with col_avatar:
                    st.markdown("""
                    <div style="width: 36px; height: 36px; border-radius: 50%; background: white; border: 1px solid rgba(0,0,0,0.08); padding: 4px; display: flex; align-items: center; justify-content: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                        <img src="https://upload.wikimedia.org/wikipedia/zh/thumb/1/12/Soochow_University_logo.svg/200px-Soochow_University_logo.svg.png" style="width: 100%; height: 100%; object-fit: contain;">
                    </div>
                    """, unsafe_allow_html=True)
                
                with col_content:
                    # 創建灰色背景容器
                    with st.container():
                        # 使用自定義 CSS 為這個容器添加樣式
                        st.markdown("""
                        <style>
                        .ai-response-box {
                            background-color: #F2F2F7;
                            padding: 12px 18px;
                            border-radius: 20px 20px 20px 4px;
                            margin-bottom: 20px;
                        }
                        </style>
                        <div class="ai-response-box">
                        """, unsafe_allow_html=True)
                        
                        # 顯示 AI 回答（支援 Markdown 格式）
                        st.markdown(msg['content'])
                        
                        # 顯示來源連結
                        if source_urls:
                            st.markdown("---")  # 分隔線
                            st.caption("📚 資料來源:")
                            
                            # 使用 Streamlit 原生的 link_button（最可靠的方法）
                            link_cols = st.columns(min(len(source_urls), 5))
                            for idx, url in enumerate(source_urls[:5]):
                                with link_cols[idx]:
                                    st.link_button(f"來源 {idx+1}", url, use_container_width=True)
                        
                        # 處理時間
                        st.caption(f"⏱️ {processing_time:.2f}s")
                        
                        st.markdown('</div>', unsafe_allow_html=True)

    # --- 輸入區域 ---
    if 'selected_suggestion' in st.session_state and st.session_state.selected_suggestion:
        prompt = st.session_state.selected_suggestion
        st.session_state.selected_suggestion = None
    else:
        prompt = st.chat_input("請輸入您的問題...")
    
    if prompt:
        # 1. 立即顯示使用者輸入
        with chat_container:
            st.markdown(f"""
            <div class="user-message">
                {prompt}
            </div>
            """, unsafe_allow_html=True)
            
            # 2. 顯示 AI 思考中動畫
            thinking_placeholder = st.empty()
            thinking_placeholder.markdown("""
            <div class="ai-message-container">
                <div class="ai-avatar">
                    <img src="https://upload.wikimedia.org/wikipedia/zh/thumb/1/12/Soochow_University_logo.svg/200px-Soochow_University_logo.svg.png" style="width: 100%; height: 100%; object-fit: contain;">
                </div>
                <div class="ai-thinking-glow">
                    <span style="font-weight: 500; color: #333;">正在思考中...</span>
                    <br><span style="font-size: 0.8rem; color: #666;">Searching database & generating answer</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # 3. 執行後端查詢
            result = rag_system.process_query(prompt)
            
            # 4. 清除思考動畫
            thinking_placeholder.empty()
            
        # 5. 重新渲染頁面顯示完整對話
        st.rerun()

if __name__ == "__main__":
    main()