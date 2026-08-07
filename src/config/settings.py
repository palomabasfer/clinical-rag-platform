import yaml
from pathlib import Path
from typing import Dict, Any

class RAGSettings:
    def __init__(self, config_path: str = 'configs/rag_config.yaml'):
        p = Path(config_path)
        if p.exists():
            with open(p, 'r') as f:
                self._cfg = yaml.safe_load(f)
        else:
            self._cfg = self._default()

    def _default(self) -> Dict[str, Any]:
        return {
            'retrieval': {
                'dense_weight': 0.7,
                'sparse_weight': 0.3,
                'top_k': 10,
                'rerank_top_k': 3,
                'embedding_model': 'BAAI/bge-m3'
            },
            'chunking': {
                'chunk_size': 512,
                'chunk_overlap': 64
            }
        }

    @property
    def retrieval_config(self) -> Dict[str, Any]:
        return self._cfg.get('retrieval', {})
