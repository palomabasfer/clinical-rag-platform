from typing import List, Dict, Any

class SemanticChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, doc_text: str, doc_id: str) -> List[Dict[str, Any]]:
        words = doc_text.split()
        chunks = []
        start = 0
        chunk_idx = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_content = " ".join(words[start:end])
            chunks.append({
                'chunk_id': f"{doc_id}_c{chunk_idx}",
                'doc_id': doc_id,
                'text': chunk_content,
                'start_word': start,
                'end_word': end
            })
            if end >= len(words):
                break
            start += (self.chunk_size - self.overlap)
            chunk_idx += 1

        return chunks
