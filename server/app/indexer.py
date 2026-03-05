from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import faiss


@dataclass
class TemplateItem:
    template_id: str
    category: str
    prompt_template: str


class BaseEmbedder:
    dim: int

    async def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class LlamaHttpEmbedder(BaseEmbedder):
    def __init__(self, embeddings_url: str, model: str = "local", timeout: float = 60.0):
        import httpx
        self.httpx = httpx
        self.embeddings_url = embeddings_url
        self.model = model
        self.timeout = timeout
        self.dim = 0

    async def embed(self, texts: List[str]) -> np.ndarray:
        payload = {"model": self.model, "input": texts}
        async with self.httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(self.embeddings_url, json=payload)
            r.raise_for_status()
            data = r.json()
        vecs = [d["embedding"] for d in data["data"]]
        arr = np.array(vecs, dtype=np.float32)
        if self.dim == 0:
            self.dim = arr.shape[1]
        return arr


class KoSimCSEEmbedder(BaseEmbedder):
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.device = device
        self.batch_size = batch_size
        self.model.to(device)
        # best-effort dim
        self.dim = int(getattr(self.model.config, "hidden_size", 768))

    async def embed(self, texts: List[str]) -> np.ndarray:
        torch = self.torch
        vecs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                inputs = self.tokenizer(
                    batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                out = self.model(**inputs)
                # mean pooling
                last = out.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                summed = (last * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1.0)
                emb = summed / counts
                emb = emb.detach().cpu().numpy().astype(np.float32)
                vecs.append(emb)
        arr = np.vstack(vecs) if vecs else np.zeros((0, self.dim), dtype=np.float32)
        # normalize for cosine via inner product
        faiss.normalize_L2(arr)
        return arr


class TemplateIndex:
    def __init__(self, embedder: BaseEmbedder):
        self.embedder = embedder
        self.index: Optional[faiss.Index] = None
        self.templates: List[TemplateItem] = []
        self._id_map: List[int] = []
        self.categories: List[Dict[str, Any]] = []  # categories 정보 저장
        self._category_id_map: Dict[str, str] = {}  # category_name -> category_id 역매핑
        self.examples_index: Optional[faiss.Index] = None  # categories examples를 위한 별도 인덱스
        self._examples_category_map: List[str] = []  # example 인덱스 위치 -> category_id 매핑

    def load_templates(self, templates_path: str) -> List[TemplateItem]:
        with open(templates_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        
        # categories 정보 저장
        self.categories = raw.get("categories", [])
        
        # categories에서 category_id -> category_name 매핑 생성
        category_map: Dict[str, str] = {}
        # category_name -> category_id 역매핑 생성 (save 시 사용)
        self._category_id_map = {}
        if self.categories:
            for cat in self.categories:
                category_map[cat["category_id"]] = cat["category_name"]
                self._category_id_map[cat["category_name"]] = cat["category_id"]
        
        out: List[TemplateItem] = []
        
        # templates 배열 처리
        templates_list = raw.get("templates", [])
        if not templates_list and not self.categories:
            # 기존 형식 호환성: 루트가 배열인 경우
            templates_list = raw if isinstance(raw, list) else []
        
        for x in templates_list:
            # category_id가 있으면 category_name으로 변환, 없으면 기존 category 사용 (호환성)
            category_id = x.get("category_id", "")
            if category_id and category_id in category_map:
                category_name = category_map[category_id]
            else:
                # 기존 형식 호환성: category 필드 직접 사용
                category_name = x.get("category", "")
            
            out.append(
                TemplateItem(
                    template_id=x["template_id"],
                    category=category_name,
                    prompt_template=x.get("prompt_template", ""),
                )
            )
        self.templates = out
        return out

    async def build(self, templates: List[TemplateItem]) -> None:
        self.templates = templates
        texts = [f"{t.category}\n{t.prompt_template}" for t in templates]
        embs = await self.embedder.embed(texts)
        dim = embs.shape[1]
        # cosine similarity with normalized vectors => inner product
        index = faiss.IndexFlatIP(dim)
        index.add(embs)
        self.index = index
        self._id_map = list(range(len(templates)))
        
        # examples 인덱스도 함께 구축
        await self.build_examples_index()

    async def build_examples_index(self) -> None:
        """categories의 examples를 임베딩해서 별도 FAISS 인덱스 구축"""
        if not self.categories:
            return
        
        examples_list = []
        self._examples_category_map = []
        
        # 모든 categories의 examples를 수집하고 category_id 매핑 생성
        for cat in self.categories:
            category_id = cat.get("category_id", "")
            examples = cat.get("examples", [])
            for example in examples:
                examples_list.append(example)
                self._examples_category_map.append(category_id)
        
        if not examples_list:
            return
        
        # examples 임베딩
        embs = await self.embedder.embed(examples_list)
        dim = embs.shape[1]
        
        # cosine similarity with normalized vectors => inner product
        index = faiss.IndexFlatIP(dim)
        index.add(embs)
        self.examples_index = index

    async def search_by_examples(self, query: str, top_k: int = 1) -> Optional[Tuple[float, str]]:
        """사용자 메시지와 categories examples를 비교하여 가장 유사한 category_id 반환"""
        if self.examples_index is None or not self._examples_category_map:
            return None
        
        # 사용자 메시지 임베딩
        q = await self.embedder.embed([query])
        
        # FAISS 검색
        D, I = self.examples_index.search(q, top_k)
        
        if len(D[0]) == 0 or I[0][0] < 0:
            return None
        
        best_score = float(D[0][0])
        best_idx = int(I[0][0])
        
        if best_idx >= len(self._examples_category_map):
            return None
        
        category_id = self._examples_category_map[best_idx]
        return (best_score, category_id)

    async def search(self, query: str, top_k: int = 5) -> List[Tuple[float, TemplateItem]]:
        if self.index is None:
            raise RuntimeError("Index not built")
        q = await self.embedder.embed([query])
        D, I = self.index.search(q, top_k)
        scores = D[0].tolist()
        ids = I[0].tolist()
        out: List[Tuple[float, TemplateItem]] = []
        for s, idx in zip(scores, ids):
            if idx < 0 or idx >= len(self.templates):
                continue
            out.append((float(s), self.templates[idx]))
        return out

    def save(self, index_dir: str, index_file: str, meta_file: str) -> None:
        os.makedirs(index_dir, exist_ok=True)
        if self.index is None:
            raise RuntimeError("Index not built")
        faiss.write_index(self.index, os.path.join(index_dir, index_file))
        
        # examples 인덱스도 저장
        if self.examples_index is not None:
            examples_index_file = index_file.replace(".faiss", ".examples.faiss")
            faiss.write_index(self.examples_index, os.path.join(index_dir, examples_index_file))
        
        # 새 형식으로 저장: categories와 templates 모두 저장
        # templates에는 category_id를 저장 (category_name -> category_id 역변환)
        templates_data = []
        for t in self.templates:
            template_dict = {
                "template_id": t.template_id,
                "category_id": self._category_id_map.get(t.category, ""),
                "prompt_template": t.prompt_template,
            }
            templates_data.append(template_dict)
        
        meta = {
            "categories": self.categories,
            "templates": templates_data,
            "examples_category_map": self._examples_category_map,  # examples 인덱스 매핑 저장
        }
        with open(os.path.join(index_dir, meta_file), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def load(self, index_dir: str, index_file: str, meta_file: str) -> bool:
        ipath = os.path.join(index_dir, index_file)
        mpath = os.path.join(index_dir, meta_file)
        if not (os.path.exists(ipath) and os.path.exists(mpath)):
            return False
        
        # FAISS 인덱스 로드
        self.index = faiss.read_index(ipath)
        
        # examples 인덱스 로드 시도
        examples_index_file = index_file.replace(".faiss", ".examples.faiss")
        examples_ipath = os.path.join(index_dir, examples_index_file)
        if os.path.exists(examples_ipath):
            self.examples_index = faiss.read_index(examples_ipath)
        
        # 메타 파일 로드
        with open(mpath, "r", encoding="utf-8") as f:
            meta = json.load(f)
        
        # categories 정보 로드
        self.categories = meta.get("categories", [])
        
        # examples_category_map 로드
        self._examples_category_map = meta.get("examples_category_map", [])
        
        # category_id -> category_name 매핑 및 역매핑 생성
        category_map: Dict[str, str] = {}
        self._category_id_map = {}
        if self.categories:
            for cat in self.categories:
                category_map[cat["category_id"]] = cat["category_name"]
                self._category_id_map[cat["category_name"]] = cat["category_id"]
        
        # templates 배열 처리
        templates_list = meta.get("templates", [])
        if templates_list:
            # 새 형식: category_id를 category_name으로 변환하여 TemplateItem 생성
            self.templates = []
            for t in templates_list:
                category_id = t.get("category_id", "")
                category_name = category_map.get(category_id, t.get("category", ""))
                self.templates.append(
                    TemplateItem(
                        template_id=t["template_id"],
                        category=category_name,
                        prompt_template=t.get("prompt_template", ""),
                    )
                )
        else:
            # 기존 형식 호환성: 루트가 배열이거나 category 필드 직접 사용
            if isinstance(meta, list):
                self.templates = [TemplateItem(**t) for t in meta]
            else:
                self.templates = []
        
        # FAISS 인덱스의 벡터 개수와 템플릿 개수 일치 여부 검증
        if self.index.ntotal != len(self.templates):
            # 불일치 시 False 반환하여 재빌드 유도
            self.index = None
            self.templates = []
            self.categories = []
            self._category_id_map = {}
            self.examples_index = None
            self._examples_category_map = []
            return False
        
        # examples 인덱스가 없으면 재구축 시도
        if self.examples_index is None and self.categories:
            # 비동기 함수이므로 여기서는 호출하지 않고, 나중에 build_examples_index 호출 필요
            pass
        
        return True
