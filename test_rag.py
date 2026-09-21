import unittest
import re

class TestRAGFunctions(unittest.TestCase):
    def extract_url_from_content(self, content: str):
        """從文件內容中提取所有網址並移除網址行 - 支援多個URL"""
        lines = content.split('\n')
        urls_set = set()
        lines_to_remove = []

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

            found_marker = False
            for marker in url_types.keys():
                if marker in stripped:
                    found_marker = True
                    lines_to_remove.append(i)

                    if i + 1 < len(lines):
                        next_line = lines[i + 1].strip()
                        url_match = re.search(r'https?://[^\s\u4e00-\u9fff\u3000]+', next_line)
                        if url_match:
                            url = url_match.group(0).rstrip('/')
                            urls_set.add(url)
                            lines_to_remove.append(i + 1)
                    break

            if not found_marker and stripped.startswith('http'):
                url_match = re.search(r'https?://[^\s\u4e00-\u9fff\u3000]+', stripped)
                if url_match:
                    url = url_match.group(0).rstrip('/')
                    urls_set.add(url)
                    lines_to_remove.append(i)

            i += 1

        urls = list(urls_set)

        cleaned_lines = []
        for i, line in enumerate(lines):
            if i in lines_to_remove:
                continue
            stripped = line.strip()
            if stripped and \
               not stripped.startswith('深度') and \
               not stripped.startswith('深度:') and \
               not stripped.startswith('=====') and \
               not stripped == 'Extracted Text' and \
               stripped != '=' * 60:
                cleaned_lines.append(line)

        cleaned_content = '\n'.join(cleaned_lines).strip()
        return urls, cleaned_content

    def test_extract_url_from_content(self):
        sample_text = """
===== Page URL (Article) =====
https://example.com/article/1
Extracted Text
============================================================
這是文章標題
來源網址
https://example.com/source/2
這是內文內容...
"""
        urls, cleaned_content = self.extract_url_from_content(sample_text)
        self.assertIn("https://example.com/article/1", urls)
        self.assertIn("https://example.com/source/2", urls)
        self.assertIn("這是文章標題", cleaned_content)
        self.assertIn("這是內文內容...", cleaned_content)

    def test_metadata_url_extraction(self):
        metadata = {"urls": ["https://a.com", "https://b.com"], "url": "https://a.com"}
        candidate_urls = []
        if 'urls' in metadata and isinstance(metadata['urls'], list):
            candidate_urls.extend(metadata['urls'])
        if 'url' in metadata and metadata['url']:
            candidate_urls.append(metadata['url'])

        seen_urls = set()
        source_urls = []
        for url in candidate_urls:
            if isinstance(url, str) and url.startswith('http') and url not in seen_urls:
                source_urls.append(url)
                seen_urls.add(url)

        self.assertEqual(source_urls, ["https://a.com", "https://b.com"])

def run_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestRAGFunctions)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    assert result.wasSuccessful(), "Tests failed"

if __name__ == "__main__":
    run_tests()
