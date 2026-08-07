class VectorCache:
    def __init__(self):
        self._cache = {}
    def get(self, key: str):
        return self._cache.get(key)
    def put(self, key: str, val):
        self._cache[key] = val
