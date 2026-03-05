# Safe Agent MCP - 건설현장 AI 안전관리 챗봇

## 프로젝트 개요

건설현장 안전관리를 위한 템플릿 기반 라우팅 AI 챗봇 시스템. 사용자의 질문을 FAISS 벡터 검색으로 적절한 안전 카테고리에 라우팅하고, llama.cpp 기반 LLM이 맥락에 맞는 답변을 생성한다.

## 기술 스택

| 구분 | 기술 |
|------|------|
| Backend | FastAPI (Python) |
| LLM 추론 | llama.cpp (OpenAI 호환 API) |
| 임베딩 | KoSimCSE (`BM-K/KoSimCSE-roberta`) 또는 llama.cpp 임베딩 |
| 벡터 검색 | FAISS (Inner Product, 코사인 유사도) |
| Frontend | 단일 HTML (Vanilla JS, CSS Grid, SSE 스트리밍) |
| HTTP Client | httpx (비동기) |
| 설정 관리 | pydantic-settings (.env 지원) |

## 디렉토리 구조

```
safe-agent-mcp/
├── index.html                    # 프론트엔드 (단일 파일 SPA)
├── docs/
│   └── PROJECT.md                # 프로젝트 문서 (이 파일)
├── excel-file/                   # 참고 데이터 (Excel)
│   ├── AI챗봇 실시간 데이터 정의_20260211.xlsx
│   ├── API명세서_위험성평가(샘플)_20260213.xlsx
│   └── AI챗봇_예시 질문 작성_20260209_피드백.xlsx
└── server/
    ├── app/
    │   ├── main.py               # FastAPI 앱 진입점, API 엔드포인트 정의
    │   ├── router.py             # TemplateRouter - 라우팅 로직 (긴급/high/medium/mix/low)
    │   ├── indexer.py            # TemplateIndex - FAISS 인덱스 빌드/검색, 임베더 구현
    │   ├── llama_client.py       # LlamaClient - llama.cpp 서버와 통신 (chat/stream)
    │   ├── emb_client.py         # LlamaEmbeddingClient (레거시, indexer.py로 통합됨)
    │   ├── schemas.py            # Pydantic 요청/응답 스키마
    │   ├── settings.py           # 환경 설정 (Settings 클래스)
    │   └── log.txt               # 로그 파일
    ├── templates.json            # 카테고리 + 템플릿 정의 (프롬프트 포함)
    ├── requirements.txt          # Python 의존성
    ├── main.py.bak               # main.py 백업본
    ├── log.txt                   # 로그 파일
    └── .index_cache/             # FAISS 인덱스 캐시 (자동 생성)
        ├── templates.faiss           # 템플릿 벡터 인덱스
        ├── templates.examples.faiss  # 예시 질문 벡터 인덱스
        └── templates.meta.json       # 메타데이터 (카테고리/템플릿 매핑)
```

## 핵심 아키텍처

### 요청 처리 파이프라인

```
[사용자 질문]
    │
    ▼
[Query Rewrite] ─ 짧은 후속 질문이면 대화 맥락으로 독립 질문 재작성
    │
    ▼
[Emergency Check] ─ 긴급 키워드 감지 → 즉시 사고/비상 대응 템플릿 라우팅
    │
    ▼
[FAISS 벡터 검색] ─ 질문을 임베딩 → 템플릿과 코사인 유사도 비교 (top-k)
    │
    ▼
[Route Decision] ─ 점수 구간별 모드 결정
    │  ├─ emergency: 긴급 키워드 매칭
    │  ├─ high:      best_score >= 0.55
    │  ├─ medium:    0.35 <= best_score < 0.55 (확인 질문 생성)
    │  ├─ mix:       top1-top2 마진 < 0.06 (혼합 프롬프트)
    │  └─ low:       best_score < 0.35 (fallback)
    │
    ▼
[프롬프트 렌더링] ─ 공통 코어 + 카테고리별 슬롯 프롬프트 조립
    │
    ▼
[LLM 생성] ─ llama.cpp 서버로 chat completion (SSE 스트리밍 지원)
    │
    ▼
[응답 반환]
```

### 주요 컴포넌트

#### 1. TemplateIndex (`server/app/indexer.py`)
- `templates.json`에서 카테고리/템플릿 로드
- 임베딩 백엔드: `KoSimCSEEmbedder` (로컬 트랜스포머) 또는 `LlamaHttpEmbedder`
- 두 종류의 FAISS 인덱스 관리:
  - **templates 인덱스**: 템플릿 prompt_template 기반 벡터
  - **examples 인덱스**: 카테고리별 예시 질문 기반 벡터
- `.index_cache/` 디렉토리에 캐시, 시작 시 자동 로드/재빌드

#### 2. TemplateRouter (`server/app/router.py`)
- 긴급 상황 감지 (키워드 + 부정/예방/사건 단서 조합 휴리스틱)
- 점수 구간별 라우팅 모드 결정 (emergency/high/medium/mix/low)
- mix 모드: top1-top2 마진이 작으면 두 카테고리를 혼합한 프롬프트 생성
- LRU 캐시 (최대 256 엔트리)로 동일 질문 반복 검색 방지
- 프롬프트 렌더링: 공통 코어 + 카테고리 슬롯 조립

#### 3. LlamaClient (`server/app/llama_client.py`)
- llama.cpp 서버의 OpenAI 호환 API (`/v1/chat/completions`) 호출
- 동기 chat (단건 응답) 및 SSE 스트리밍 chat 지원
- httpx 비동기 클라이언트 사용

#### 4. FastAPI 앱 (`server/app/main.py`)
- Query Rewrite: 짧은 후속 질문을 대화 맥락 기반으로 독립 질문으로 재작성
- 최근 확인 질문 반복 방지 휴리스틱 (`_recently_asked_clarify`)
- medium 모드에서 확인 질문 프롬프트 생성 (`_build_clarify_prompt`)

## API 엔드포인트

| Method | Path | 설명 |
|--------|------|------|
| GET | `/health` | 헬스체크 |
| GET | `/categories` | 사용 가능한 카테고리 목록 반환 |
| GET | `/categories/{name}/template_id` | 카테고리명으로 template_id 조회 |
| POST | `/route` | 라우팅만 수행 (답변 생성 없이 매칭 결과 반환) |
| POST | `/answer` | 라우팅 + 답변 생성 (단건) |
| POST | `/answer_stream` | 라우팅 + 답변 생성 (SSE 스트리밍) |

### 주요 요청/응답 스키마

**AnswerRequest**
```json
{
  "user_message": "사용자 질문",
  "history": [{"role": "user", "content": "..."}, ...],
  "temperature": 0.2,
  "max_tokens": 512,
  "template_id": null  // 카테고리 고정 모드 시 직접 지정
}
```

**SSE 스트리밍 이벤트** (`/answer_stream`)
- `meta`: 라우팅 결과 (template_id, category, route_mode, top_k 등)
- `delta`: LLM 생성 텍스트 조각
- `done`: 생성 완료 + 타이밍 정보

## 카테고리 (templates.json)

| category_id | category_name | template_id |
|-------------|---------------|-------------|
| DAILY_SAFETY | 일일 안전점검 | DAILY_SAFETY_CHECK |
| RISK_ASSESSMENT | 위험성 평가 | RISK_ASSESSMENT |
| INCIDENT_EMERGENCY | 사고/비상 대응 | INCIDENT_EMERGENCY_RESPONSE |
| REGULATIONS_DOCUMENTS | 법규/서류 | REGULATIONS_AND_DOCUMENTS |
| EQUIPMENT_PPE | 장비/보호구관리 | EQUIPMENT_AND_PPE_MANAGEMENT |
| GENERAL_CONVERSATION | 일반대화/확인 | GENERAL_CONVERSATION |
| ETC | 기타 | ETC |
| GENERAL_FALLBACK | 일반/기타 | general_fallback |

각 카테고리에는 FAISS 검색용 예시 질문(`examples`)과 LLM에 전달할 프롬프트 템플릿(`prompt_template`)이 정의되어 있다.

## 프론트엔드 (`index.html`)

단일 HTML 파일에 CSS + JS가 모두 포함된 SPA 구조.

### 주요 기능
- **대화 관리**: 다중 대화 세션 생성/삭제/전환 (localStorage 저장)
- **SSE 스트리밍**: `/answer_stream` 엔드포인트로 실시간 응답 수신
- **타자 효과**: 응답 텍스트를 한 글자씩 표시 (토글 가능)
- **카테고리 모드**: 자동(AI 라우팅) / 고정(특정 카테고리 지정) 전환
- **메타 정보 패널**: 라우팅 결과 (route_mode, score, top_k) 토글 표시
- **카테고리 전환 패턴**: "카테고리 {name}로 전환" 입력 시 LLM 호출 없이 카테고리 전환
- **다크 테마** UI (CSS Grid 2컬럼 레이아웃: 사이드바 + 채팅 영역)

## 설정 (`server/app/settings.py`)

`.env` 파일 또는 환경변수로 설정 가능.

| 설정 | 기본값 | 설명 |
|------|--------|------|
| EMB_BACKEND | `kosimcse` | 임베딩 백엔드 (`kosimcse` / `llama`) |
| LLAMA_BASE_URL | `http://127.0.0.1:5005` | llama.cpp 서버 주소 |
| LLAMA_CHAT_MODEL | `local` | 모델명 |
| EMB_MODEL_NAME | `BM-K/KoSimCSE-roberta` | KoSimCSE 모델명 |
| EMB_DEVICE | `cpu` | 임베딩 디바이스 (`cpu` / `cuda`) |
| SCORE_THRESHOLD_HIGH | `0.55` | high 모드 진입 임계값 |
| SCORE_THRESHOLD_LOW | `0.35` | low 모드 진입 임계값 |
| TOP_K | `5` | FAISS 검색 결과 수 |
| REWRITE_ENABLED | `True` | 쿼리 재작성 활성화 |
| HISTORY_MAX_MESSAGES | `16` | 대화 이력 최대 메시지 수 |

## 실행 방법

```bash
# 1. llama.cpp 서버 실행 (별도)
# http://127.0.0.1:5005 에서 OpenAI 호환 API 제공

# 2. 백엔드 서버 실행
cd server
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 3. 프론트엔드
# index.html을 브라우저에서 열거나 정적 서버로 서빙
```

## 의존성 (`server/requirements.txt`)

- fastapi, uvicorn - 웹 프레임워크
- httpx - 비동기 HTTP 클라이언트
- pydantic, pydantic-settings - 데이터 검증/설정
- numpy, faiss-cpu - 벡터 검색
- sentence-transformers, torch - KoSimCSE 임베딩
