# 超級 RAG 2.0 資料庫建構腳本 (頂級 GPU 配置版)
# 支援智慧硬體偵測、模型自動下載、效能優化、網址提取（支援多個URL）

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from huggingface_hub import snapshot_download
import os
import shutil
from tqdm import tqdm
import torch
import logging
from datetime import datetime
from typing import List, Tuple
import pickle
import re

# 配置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('rag_builder.log')
    ]
)

class SuperRAGBuilder:
    """超級RAG 2.0資料庫建構器"""
    
    MODELS_CONFIG = {
        'embedding': {
            'name': 'BAAI/bge-large-zh-v1.5',
            'local_dir': './bge-large-zh-v1.5',
            'description': '頂級中文嵌入模型 (BGE Large)'
        },
        'reranker_large': {
            'name': 'BAAI/bge-reranker-large',
            'local_dir': './bge-reranker-large',
            'description': 'BGE大型重排模型'
        }
    }
    
    def __init__(self, source_folder: str = 'test', db_directory: str = "faiss_index"):
        self.source_folder = source_folder
        self.db_directory = db_directory
        self.device = self._detect_device()
        
    def _detect_device(self) -> str:
        """智慧偵測計算設備"""
        if torch.cuda.is_available():
            device = 'cuda'
            print("🚀 偵測到 NVIDIA GPU,將使用 CUDA 加速")
        elif torch.backends.mps.is_available():
            device = 'mps'
            print("🚀 偵測到 Apple Silicon GPU,將使用 MPS 加速")
        else:
            device = 'cpu'
            print("💻 使用 CPU 處理(速度較慢)")
        return device
    
    def download_model(self, model_key: str) -> bool:
        """下載指定模型"""
        config = self.MODELS_CONFIG[model_key]
        model_name, local_dir, description = config['name'], config['local_dir'], config['description']
        
        if self._is_model_complete(local_dir):
            print(f"✅ {description} 已存在: {local_dir}")
            return True
        
        try:
            print(f"📥 開始下載 {description}: {model_name}")
            snapshot_download(repo_id=model_name, local_dir=local_dir, resume_download=True, local_dir_use_symlinks=False)
            if self._is_model_complete(local_dir):
                print(f"✅ {description} 下載完成")
                return True
            else:
                raise RuntimeError(f"{description} 下載不完整")
        except Exception as e:
            print(f"❌ {description} 下載失敗: {e}")
            return False
    
    def _is_model_complete(self, local_dir: str) -> bool:
        if not os.path.exists(local_dir): return False
        files = os.listdir(local_dir)
        return any(f in files for f in ['pytorch_model.bin', 'model.safetensors']) and 'config.json' in files
    
    def download_all_models(self) -> bool:
        """下載所有必需的模型"""
        print("🚀 開始下載超級RAG 2.0所需的所有頂級模型...")
        required_models = ['embedding', 'reranker_large']
        
        for model_key in required_models:
            if not self.download_model(model_key):
                return False
        return True
    
    def extract_url_from_content(self, content: str) -> Tuple[List[str], str]:
        """從文件內容中提取所有網址並移除網址行 - 支援多個URL"""
        lines = content.split('\n')
        urls_set = set()  # 改用集合自動去重
        lines_to_remove = []
    
      # 定義URL類型的優先順序和標籤
        url_types = {
            '===== Page URL (Article) =====': 'page',
            '===== Attachment URL =====': 'attachment',
            '來源網址': 'source',
            'URL:': 'general',
            '網址:': 'general',
            'Source URL': 'source'
        }
        
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            
            # 檢查是否為網址標記行
            found_marker = False
            for marker in url_types.keys():
                if marker in stripped:
                    found_marker = True
                    lines_to_remove.append(i)
                    
                    # 檢查下一行是否包含 URL
                    if i + 1 < len(lines):
                        next_line = lines[i + 1].strip()
                        url_match = re.search(r'https?://[^\s\u4e00-\u9fff\u3000]+', next_line)
                        if url_match:
                            url = url_match.group(0).rstrip('/')
                            urls_set.add(url)  # 加入集合自動去重
                            logging.info(f"✅ 提取到 {url_types[marker]} 網址: {url}")
                            lines_to_remove.append(i + 1)
                    break
            
            # 如果這一行直接以 http 開頭（沒有前綴標記）
            if not found_marker and stripped.startswith('http'):
                url_match = re.search(r'https?://[^\s\u4e00-\u9fff\u3000]+', stripped)
                if url_match:
                    url = url_match.group(0).rstrip('/')
                    urls_set.add(url)  # 加入集合自動去重
                    logging.info(f"✅ 直接提取到網址: {url}")
                    lines_to_remove.append(i)
            
            i += 1
        
        # 將集合轉換為列表
        urls = list(urls_set)
        
        if not urls:
            logging.debug(f"⚠️ 未找到網址")
        else:
            logging.info(f"📊 總共提取到 {len(urls)} 個不重複網址")
        
        # 移除標記行和 URL 行，同時移除分隔線、深度資訊和 Extracted Text 標記
        cleaned_lines = []
        for i, line in enumerate(lines):
            if i in lines_to_remove:
                continue
            stripped = line.strip()
            # 跳過空行、深度行、分隔線、Extracted Text 標記
            if stripped and \
               not stripped.startswith('深度') and \
               not stripped.startswith('深度:') and \
               not stripped.startswith('=====') and \
               not stripped == 'Extracted Text' and \
               stripped != '=' * 60:
                cleaned_lines.append(line)
        
        # 重組內容,移除開頭的空行
        cleaned_content = '\n'.join(cleaned_lines).strip()
        
        return urls, cleaned_content
    
    def load_documents_from_folder(self) -> List[Document]:
        """批次載入文件並提取網址"""
        print(f"📚 正在掃描文件資料夾: {self.source_folder}")
        all_documents = []
        text_files = [os.path.join(root, filename) for root, _, files in os.walk(self.source_folder) for filename in files if filename.endswith('.txt')]
        
        if not text_files: 
            raise ValueError(f"在 {self.source_folder} 中沒有找到任何 .txt 檔案")
        
        print(f"📖 發現 {len(text_files)} 個文件檔案")
        
        for file_path in tqdm(text_files, desc="載入文件"):
            try:
                # 讀取原始內容
                with open(file_path, 'r', encoding='utf-8') as f:
                    raw_content = f.read()
                
                # 提取網址並清理內容（現在返回URL列表）
                urls, cleaned_content = self.extract_url_from_content(raw_content)
                
                # 如果內容為空,跳過
                if not cleaned_content:
                    logging.warning(f"檔案內容為空,跳過: {file_path}")
                    continue
                
                # 建立 Document,將所有網址存入 metadata
                metadata = {'source': file_path}
                if urls:
                    # 將URL列表存入metadata
                    metadata['urls'] = urls
                    # 同時保留第一個URL作為主要URL（向後兼容）
                    metadata['url'] = urls[0]
                
                doc = Document(
                    page_content=cleaned_content,
                    metadata=metadata
                )
                all_documents.append(doc)
                
            except Exception as e:
                logging.error(f"讀取檔案失敗: {file_path} - {e}")

        print(f"✅ 成功載入 {len(all_documents)} 份文件")
        
        # 統計有網址的文件數量
        docs_with_url = sum(1 for doc in all_documents if 'urls' in doc.metadata)
        total_urls = sum(len(doc.metadata.get('urls', [])) for doc in all_documents)
        print(f"📊 其中 {docs_with_url} 份文件包含網址資訊")
        print(f"📊 總共提取到 {total_urls} 個網址")
        
        return all_documents

    def intelligent_text_splitting(self, documents: List[Document]) -> List[Document]:
        """智慧文本分割 (保留 metadata)"""
        print("✂️ 開始智慧文本分割...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        split_docs = text_splitter.split_documents(documents)
        
        print(f"✅ 文件分割完成: {len(documents)} 份原始文件 → {len(split_docs)} 個文字區塊")
        
        # 驗證 metadata 是否保留
        splits_with_url = sum(1 for doc in split_docs if 'urls' in doc.metadata)
        total_urls = sum(len(doc.metadata.get('urls', [])) for doc in split_docs)
        print(f"📊 分割後 {splits_with_url} 個區塊保留了網址資訊")
        print(f"📊 分割後總共保留 {total_urls} 個網址")
        
        return split_docs
    
    def create_enhanced_vectorstore(self, documents: List[Document]) -> None:
        """建立基於 FAISS-GPU 的頂級向量資料庫"""
        print("🏗️ 建立基於 FAISS-GPU 的頂級向量資料庫...")
        try:
            print("🔧 初始化頂級嵌入模型...")
            embeddings = HuggingFaceEmbeddings(
                model_name=self.MODELS_CONFIG['embedding']['local_dir'],
                model_kwargs={'device': self.device},
                encode_kwargs={'normalize_embeddings': True, 'batch_size': 128}
            )
            print("✅ 嵌入模型初始化完成")
        except Exception as e:
            logging.error(f"嵌入模型初始化失敗: {e}")
            raise
        
        if os.path.exists(self.db_directory):
            print(f"ℹ️ 發現舊的索引 '{self.db_directory}',將其刪除...")
            shutil.rmtree(self.db_directory)
        
        print(f"📦 開始將 {len(documents)} 個文件區塊嵌入 FAISS 索引 (這一步會使用GPU)...")
        vectorstore = FAISS.from_documents(documents, embeddings)
        vectorstore.save_local(self.db_directory)
        print(f"🎉 FAISS-GPU 向量資料庫建立完成!儲存位置: {self.db_directory}")
    
    def create_bm25_index(self, documents: List[Document]) -> None:
        """建立BM25索引檔 (保留完整 metadata)"""
        print("🔍 建立BM25搜尋索引...")
        try:
            import jieba
            from rank_bm25 import BM25Okapi
            
            doc_contents = [doc.page_content for doc in documents]
            doc_metadata = [doc.metadata for doc in documents]
            
            tokenized_docs = [list(jieba.cut(content)) for content in tqdm(doc_contents, desc="BM25分詞")]
            bm25 = BM25Okapi(tokenized_docs)
            
            bm25_data = {
                'bm25_index': bm25,
                'document_contents': doc_contents,
                'document_metadata': doc_metadata,
            }
            with open("bm25_index.pkl", 'wb') as f:
                pickle.dump(bm25_data, f)
            print(f"✅ BM25索引建立完成: bm25_index.pkl")
        except Exception as e:
            print(f"⚠️ BM25索引建立失敗: {e}")
    
    def generate_system_report(self, original_docs: int, split_docs: int) -> None:
        """產生系統建構報告"""
        report = f"""
🚀 超級RAG 2.0系統建構報告 (頂級配置版 + 多網址支援)
{'='*50}
📊 資料統計:
  • 原始文件數量: {original_docs:,}
  • 分割後文字區塊: {split_docs:,}
  • 計算設備: {self.device.upper()}
🛠️ 已建立組件:
  ✅ 向量資料庫 (FAISS-GPU)
  ✅ 嵌入模型 (bge-large-zh-v1.5)
  ✅ 重排模型 (bge-reranker-large)
  {'✅ BM25索引' if os.path.exists('bm25_index.pkl') else '⚠️ BM25索引建立失敗'}
  ✅ 多網址提取與保存 (Page URL + Attachment URL)
🎯 下一步:
  執行超級RAG 2.0問答系統: streamlit run test2.py
"""
        print(report)
        with open('build_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
    
    def build(self) -> bool:
        """建構完整的超級RAG 2.0系統"""
        start_time = datetime.now()
        try:
            if not self.download_all_models():
                return False
            
            documents = self.load_documents_from_folder()
            split_documents = self.intelligent_text_splitting(documents)
            self.create_enhanced_vectorstore(split_documents)
            self.create_bm25_index(split_documents)
            self.generate_system_report(len(documents), len(split_documents))
            
            print(f"\n🎉 超級RAG 2.0系統建構完成!總耗時: {datetime.now() - start_time}")
            return True
        except Exception as e:
            logging.error(f"系統建構失敗: {e}", exc_info=True)
            print(f"\n❌ 系統建構失敗: {e}")
            return False

def main():
    builder = SuperRAGBuilder()
    if builder.build():
        print("\n✨ 恭喜!您的超級RAG 2.0 (頂配版 + 多網址支援) 系統已經準備就緒")
    else:
        print("\n💔 建構失敗,請檢查錯誤訊息並重試")

if __name__ == "__main__":
    main()
