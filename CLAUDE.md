# CLAUDE.md

## 프로젝트 개요

건설현장 AI 안전관리 챗봇 (FAISS 벡터 검색 + llama.cpp LLM).

프로젝트 구조와 아키텍처에 대한 상세 문서는 `docs/PROJECT.md`를 참고하세요.

## 주요 경로

- `server/app/` - FastAPI 백엔드 (main.py, router.py, indexer.py, llama_client.py, schemas.py, settings.py)
- `server/templates.json` - 카테고리/템플릿 정의
- `index.html` - 프론트엔드 (단일 파일 SPA)

## 서버 실행

```bash
cd server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

llama.cpp 서버가 `http://127.0.0.1:5005`에서 실행 중이어야 합니다.
