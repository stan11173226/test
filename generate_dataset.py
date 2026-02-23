# RAG 2.0 Dataset Generation Script
# Phase 1: Generate High-Quality Q&A Triplets using Gemini API
# Uses existing documents and vector store logic to create a synthetic dataset.

import os
import json
import time
import logging
from tqdm import tqdm
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('dataset_generation.log')
    ]
)

class DatasetGenerator:
    """Generates synthetic Q&A dataset using Gemini API as a teacher model."""

    def __init__(self, source_folder: str = 'test', output_file: str = 'rag_dataset.jsonl'):
        self.source_folder = source_folder
        self.output_file = output_file

        # Initialize Gemini API
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logging.warning("⚠️ GOOGLE_API_KEY not found in environment variables. Generation will be mocked.")
            self.mock_mode = True
        else:
            try:
                genai.configure(api_key=api_key)
                self.model = genai.GenerativeModel('gemini-2.0-flash') # Using a fast model
                self.mock_mode = False
                logging.info("✅ Gemini API initialized successfully.")
            except Exception as e:
                logging.error(f"Failed to initialize Gemini API: {e}")
                self.mock_mode = True

    def load_and_split_documents(self):
        """Loads documents from the source folder and splits them into chunks."""
        if not os.path.exists(self.source_folder):
            logging.error(f"Source folder '{self.source_folder}' does not exist.")
            return []

        logging.info(f"📚 Loading documents from '{self.source_folder}'...")
        loader = DirectoryLoader(self.source_folder, glob="**/*.txt", loader_cls=TextLoader)
        documents = loader.load()

        if not documents:
            logging.warning("No documents found.")
            return []

        logging.info(f"📖 Loaded {len(documents)} documents. Splitting...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        split_docs = text_splitter.split_documents(documents)
        logging.info(f"✅ Split into {len(split_docs)} chunks.")
        return split_docs

    def generate_qa_pair(self, context: str):
        """Generates a Q&A pair for a given context using Gemini."""
        if self.mock_mode:
            return {
                "query": "Mock Query based on context",
                "answer": "Mock Answer based on context"
            }

        prompt = f"""
        You are an expert at creating training data for Question Answering systems.
        Given the following text context, generate a high-quality question and answer pair based ONLY on the information provided in the context.

        Context:
        {context}

        Format the output as a valid JSON object with keys "query" and "answer".
        Do not include markdown formatting (like ```json). Just the JSON string.
        """

        try:
            response = self.model.generate_content(prompt)
            # Simple cleaning in case the model adds markdown
            text = response.text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.endswith("```"):
                text = text[:-3]
            return json.loads(text)
        except Exception as e:
            logging.error(f"Error generating QA pair: {e}")
            return None

    def generate_dataset(self, num_samples: int = 1000):
        """Main method to generate the dataset."""
        chunks = self.load_and_split_documents()
        if not chunks:
            return

        # Limit the number of chunks to process if we want a specific dataset size
        # Or cycle through them if we need more samples than chunks (though duplicates aren't ideal)
        # For this task, we process each chunk once to get high quality data.

        with open(self.output_file, 'w', encoding='utf-8') as f:
            count = 0
            for i, chunk in enumerate(tqdm(chunks, desc="Generating QA pairs")):
                if count >= num_samples:
                    break

                qa_pair = self.generate_qa_pair(chunk.page_content)
                if qa_pair and 'query' in qa_pair and 'answer' in qa_pair:
                    entry = {
                        "query": qa_pair['query'],
                        "context": chunk.page_content,
                        "answer": qa_pair['answer'],
                        "source": chunk.metadata.get('source', 'unknown')
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    count += 1
                    # Rate limiting protection
                    if not self.mock_mode:
                        time.sleep(1)

        logging.info(f"🎉 Dataset generation complete! Saved {count} samples to '{self.output_file}'.")

if __name__ == "__main__":
    generator = DatasetGenerator()
    generator.generate_dataset()
