"""NFCorpus (BEIR version): 3,633 nutrition and medical abstracts, graded relevance labels.

Queries are NutritionFacts.org video titles and questions; a document is relevant (grade 1 or 2)
when the video cites it directly (2) or through a linked article (1). Source:
https://github.com/beir-cellar/beir (data from Boteva et al., ECIR 2016, for research use).
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
# Recorded when the archive was first downloaded; the publisher gives no checksum.
SHA256 = "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b"


@dataclass
class NFCorpus:
    ids: list[str]
    titles: list[str]
    texts: list[str]
    query_ids: list[str]
    queries: list[str]
    qrels: dict[str, dict[str, int]]

    def __len__(self) -> int:
        return len(self.ids)

    def document(self, index: int) -> str:
        title = self.titles[index]
        return f"{title}. {self.texts[index]}" if title else self.texts[index]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_nfcorpus(root: str | Path) -> Path:
    root = Path(root)
    target = root / "nfcorpus"
    if (target / "corpus.jsonl").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "nfcorpus.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(archive)
    if _sha256(archive) != SHA256:
        raise RuntimeError(f"Checksum mismatch for {archive}; delete it and download again.")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(root)
    return target


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_nfcorpus(root: str | Path, split: str = "test") -> NFCorpus:
    """Corpus plus the queries that have judgements in `split`."""
    base = download_nfcorpus(root)
    docs = _jsonl(base / "corpus.jsonl")
    qrels: dict[str, dict[str, int]] = {}
    with open(base / "qrels" / f"{split}.tsv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    queries = [q for q in _jsonl(base / "queries.jsonl") if q["_id"] in qrels]
    return NFCorpus(
        ids=[d["_id"] for d in docs],
        titles=[d.get("title", "") for d in docs],
        texts=[d.get("text", "") for d in docs],
        query_ids=[q["_id"] for q in queries],
        queries=[q["text"] for q in queries],
        qrels=qrels,
    )
