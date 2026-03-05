import httpx
import numpy as np
from typing import List

class LlamaEmbeddingClient:
    def __init__(self, embeddings_url: str, model: str = "local", timeout: float = 60.0):
        self.url = embeddings_url
        self.model = model
        self.timeout = timeout

    async def embed(self, texts: List[str]) -> np.ndarray:
        # OpenAI 호환 embeddings는 보통 input에 문자열 또는 문자열 배열 허용
        payload = {"model": self.model, "input": texts if len(texts) > 1 else texts[0]}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(self.url, json=payload)
            r.raise_for_status()
            data = r.json()

        embs = [np.array(d["embedding"], dtype=np.float32) for d in data["data"]]
        X = np.stack(embs, axis=0)

        # 코사인 검색을 위해 L2 정규화
        X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        return X

