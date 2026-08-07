from typing import List

class HyDEQueryExpander:
    def expand_query(self, query: str) -> List[str]:
        return [
            query,
            f"Clinical evidence for {query}",
            f"Treatment guidelines regarding {query}"
        ]
