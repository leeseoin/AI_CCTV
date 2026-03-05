import json
import time
import re
from typing import List, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .settings import settings
from .schemas import (
    HealthResponse,
    RouteRequest,
    RouteResult,
    AnswerRequest,
    AnswerResponse,
    ChatMsg,
    CategoriesResponse,
    CategoryTemplateIdResponse,
)
from .indexer import TemplateIndex, LlamaHttpEmbedder, KoSimCSEEmbedder
from .router import TemplateRouter, RouteDecision
from .llama_client import LlamaClient


app = FastAPI(title="Template-Routed Safety Chatbot (FAISS + llama.cpp)")


tindex: TemplateIndex | None = None
trouter: TemplateRouter | None = None
llama: LlamaClient | None = None


def _history_to_messages(history: Optional[List[ChatMsg]], max_messages: int) -> List[Dict[str, str]]:
    if not history:
        return []
    h = history[-max_messages:]
    return [{"role": m.role, "content": m.content} for m in h if m.content and m.content.strip()]


def _should_rewrite(user_message: str, history: Optional[List[ChatMsg]]) -> bool:
    if not settings.REWRITE_ENABLED:
        return False
    if not history:
        return False
    q = (user_message or "").strip()
    if not q:
        return False
    # Heuristics: short follow-up, deictic references, or short question
    if len(q) <= 18:
        return True
    if len(q) <= 40 and q.endswith("?"):
        return True
    if re.search(r"(그거|이거|저거|그럼|아까|방금|이어서|계속|전에 말한|위에 말한)", q):
        return True
    return False


async def _rewrite_query(user_message: str, history: Optional[List[ChatMsg]]) -> str:
    assert llama is not None
    hist_msgs = _history_to_messages(history, settings.REWRITE_MAX_HISTORY)
    prompt = (
        "당신은 사용자의 마지막 질문을 '독립된 단일 질문'으로 재작성하는 도우미입니다.\n"
        "규칙:\n"
        "- 대화 맥락을 반영하되 새로운 정보를 발명하지 마십시오.\n"
        "- 지시대명사(그거/이거/그럼)를 구체 명사로 치환하십시오.\n"
        "- 출력은 재작성된 질문 1문장만(따옴표/설명 금지).\n"
        "\n"
        f"[사용자 마지막 질문]\n{user_message}\n"
    )
    messages = []
    # feed history as is (already user/assistant roles)
    messages.extend(hist_msgs)
    messages.append({"role": "user", "content": prompt})
    rewritten = (await llama.chat(messages, temperature=0.0, max_tokens=settings.REWRITE_MAX_TOKENS)).strip()
    # sanitize: take first line
    rewritten = rewritten.splitlines()[0].strip().strip('"').strip("'")
    return rewritten or user_message


def _recently_asked_clarify(history: Optional[List[ChatMsg]], lookback: int = 6) -> bool:
    """
    최근 대화에서 이미 확인 질문/선택 유도(1/2 등)를 던졌다면 True.
    과도한 확인 질문 반복을 방지하기 위한 간단한 휴리스틱.
    """
    if not history:
        return False
    h = history[-lookback:]
    text = "\n".join([m.content for m in h if m.content])
    if not text.strip():
        return False
    patterns = [
        r"확인\s*질문",
        r"어느\s*쪽",
        r"맞(나요|나요\?|습니까|으면)",
        r"\b1\s*/\s*2\b",
        r"선택(해|해주세요|하시면)",
    ]
    return any(re.search(p, text) for p in patterns)


def _build_clarify_prompt(user_message: str, top_k: list[dict], chosen_category: str) -> str:
    cand = top_k[:5] if isinstance(top_k, list) else []
    cand_lines: list[str] = []
    for i, c in enumerate(cand, 1):
        tid = c.get("template_id", "")
        cat = c.get("category", "")
        sc = c.get("score", "")
        try:
            sc = f"{float(sc):.3f}"
        except Exception:
            pass
        cand_lines.append(f"{i}) category={cat} template_id={tid} score={sc}")
    cand_block = "\n".join(cand_lines) if cand_lines else "(후보 없음)"

    return (
        "당신은 건설현장 안전가이드 도우미입니다.\n"
        "사용자 질문이 다의적이거나 현장조건이 부족할 때, 아래 후보 중 가장 적절한 1개를 먼저 선택하고,\n"
        "그 선택을 확정하기 위해 필요한 최소한의 확인 질문만 제시하십시오.\n\n"
        "규칙:\n"
        "- 안전을 해칠 수 있는 단정은 피하고, 위험 신호가 있으면 즉시 작업중지·통제·보고를 우선 안내합니다.\n"
        "- 후보 선택이 확실하면 확인 질문은 1개만(또는 0개)로 최소화합니다.\n"
        "- 후보 선택이 불확실하면 확인 질문 2~3개로 분기합니다(예/아니오 또는 단답 가능 형태).\n"
        "- 어떤 경우든 답변 지연을 막기 위해 '최소 안전 체크리스트'를 3~6개 제공합니다.\n"
        "- 사용자에게는 template_id 같은 내부 식별자를 노출하지 마십시오.\n\n"
        "[후보 카테고리/템플릿 TOP] (내부 참고용)\n"
        f"{cand_block}\n\n"
        "[기본 힌트] (내부 참고용)\n"
        f"가장 유력해 보이는 카테고리: {chosen_category}\n\n"
        "[사용자 메시지]\n"
        f"{user_message}\n\n"
        "[출력 형식]\n"
        "- 후보 선택: <카테고리명 1개만, 또는 '보류'>\n"
        "- 선택 근거: <1문장>\n"
        "- 확인 질문: (1) ... (2) ... (3) ...\n"
        "- 최소 안전 체크리스트: ...\n"
    )


@app.on_event("startup")
async def startup():
    global tindex, trouter, llama

    llama = LlamaClient(base_url=settings.LLAMA_BASE_URL, model=settings.LLAMA_CHAT_MODEL, timeout=120.0)

    emb_backend = getattr(settings, "EMB_BACKEND", "kosimcse")
    if emb_backend == "llama":
        embeddings_url = f"{settings.LLAMA_BASE_URL.rstrip('/')}/v1/embeddings"
        embedder = LlamaHttpEmbedder(embeddings_url=embeddings_url, model=settings.LLAMA_CHAT_MODEL, timeout=60.0)
    elif emb_backend == "kosimcse":
        embedder = KoSimCSEEmbedder(model_name=settings.EMB_MODEL_NAME, device=settings.EMB_DEVICE, batch_size=settings.EMB_BATCH_SIZE)
    else:
        raise RuntimeError(f"Unknown EMB_BACKEND: {emb_backend}")

    tindex = TemplateIndex(embedder=embedder)

    loaded = tindex.load(settings.INDEX_DIR, settings.INDEX_FILE, settings.META_FILE)
    if not loaded:
        templates = tindex.load_templates(settings.TEMPLATES_PATH)
        if not templates:
            raise RuntimeError("templates.json is empty")
        await tindex.build(templates)
        tindex.save(settings.INDEX_DIR, settings.INDEX_FILE, settings.META_FILE)
    else:
        # 로드 성공했지만 examples 인덱스가 없으면 재구축
        if tindex.examples_index is None and tindex.categories:
            await tindex.build_examples_index()
            tindex.save(settings.INDEX_DIR, settings.INDEX_FILE, settings.META_FILE)

    trouter = TemplateRouter(
        tindex=tindex,
        top_k=settings.TOP_K,
        threshold=settings.SCORE_THRESHOLD,
        threshold_high=settings.SCORE_THRESHOLD_HIGH,
        threshold_low=settings.SCORE_THRESHOLD_LOW,
        emergency_template_id=settings.EMERGENCY_TEMPLATE_ID,
        emergency_keywords=settings.EMERGENCY_KEYWORDS,
        emergency_always_keywords=settings.EMERGENCY_ALWAYS_KEYWORDS,
        emergency_incident_cues=settings.EMERGENCY_INCIDENT_CUES,
        emergency_prevention_cues=settings.EMERGENCY_PREVENTION_CUES,
        emergency_negation_cues=settings.EMERGENCY_NEGATION_CUES,
        fallback_ids=settings.FALLBACK_TEMPLATE_IDS,
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/categories", response_model=CategoriesResponse)
def get_categories():
    """사용 가능한 카테고리 목록을 반환합니다."""
    assert tindex is not None, "TemplateIndex not initialized"
    # 고유한 카테고리 목록 추출
    categories = sorted(set(t.category for t in tindex.templates if t.category))
    return CategoriesResponse(categories=categories)


@app.get("/categories/{category_name}/template_id", response_model=CategoryTemplateIdResponse)
def get_template_id_by_category(category_name: str):
    """카테고리명으로 템플릿 ID를 조회합니다."""
    assert tindex is not None, "TemplateIndex not initialized"
    # 카테고리명으로 첫 번째 매칭되는 템플릿 찾기
    for template in tindex.templates:
        if template.category == category_name:
            return CategoryTemplateIdResponse(category=category_name, template_id=template.template_id)
    raise HTTPException(status_code=404, detail=f"Category not found: {category_name}")


@app.post("/route", response_model=RouteResult)
async def route(req: RouteRequest):
    assert trouter is not None
    used_history = False
    rewritten = None
    query = req.user_message

    if _should_rewrite(req.user_message, req.history):
        rewritten = await _rewrite_query(req.user_message, req.history)
        query = rewritten
        used_history = True

    decision: RouteDecision = await trouter.route_decision_async(query)
    return {
        "chosen_template_id": decision.template.template_id,
        "chosen_category": decision.template.category,
        "best_score": decision.best_score,
        "top_k": decision.top_k,
        "route_mode": decision.route_mode,
        "reason": decision.reason,
        "rewritten_user_message": rewritten,
        "used_history": used_history,
    }


@app.post("/answer", response_model=AnswerResponse)
async def answer(req: AnswerRequest):
    assert tindex is not None and trouter is not None and llama is not None

    t0 = time.perf_counter()

    used_history = False
    rewritten = None
    route_query = req.user_message

    # forced template bypasses routing; rewrite not needed
    if not req.template_id and _should_rewrite(req.user_message, req.history):
        rewritten = await _rewrite_query(req.user_message, req.history)
        route_query = rewritten
        used_history = True

    t_route0 = time.perf_counter()
    if req.template_id:
        tpl = next((t for t in tindex.templates if t.template_id == req.template_id), None)
        if tpl is None:
            raise HTTPException(status_code=400, detail=f"Unknown template_id: {req.template_id}")
        best_score = 1.0
        top_k = [{"score": 1.0, "template_id": tpl.template_id, "category": tpl.category}]
        route_mode = "forced"
        reason = "forced_template_id"
    else:
        decision = await trouter.route_decision_async(route_query)
        tpl, best_score, top_k = decision.template, decision.best_score, decision.top_k
        route_mode, reason = decision.route_mode, decision.reason
    t_route1 = time.perf_counter()

    # Build prompt
    asked_recently = _recently_asked_clarify(req.history)

    if route_mode in ("medium", "mix"):
        # "불확실할 때만" 확인 질문.
        # 최근에 이미 확인 질문을 했으면 또 묻지 않고 혼합/선택된 템플릿으로 바로 진행.
        if (route_mode == "medium") and (not asked_recently):
            rendered_prompt = _build_clarify_prompt(req.user_message, top_k, tpl.category)
            max_tokens = min(req.max_tokens, 256)
        else:
            # mix 또는 medium이지만 최근에 이미 질문을 했다면 -> 혼합 프롬프트로 즉시 답변
            rendered_prompt = trouter.render_prompt(tpl, req.user_message, top_k=top_k, route_mode=route_mode)
            max_tokens = req.max_tokens
    else:
        rendered_prompt = trouter.render_prompt(tpl, req.user_message, top_k=top_k, route_mode=route_mode)
        max_tokens = req.max_tokens

    # Build messages: optional history + final user prompt
    messages = _history_to_messages(req.history, settings.HISTORY_MAX_MESSAGES)
    messages.append({"role": "user", "content": rendered_prompt})

    t_gen0 = time.perf_counter()
    assistant_message = await llama.chat(messages=messages, temperature=req.temperature, max_tokens=max_tokens)
    t_gen1 = time.perf_counter()

    t1 = time.perf_counter()
    timings_ms = {
        "route_total_ms": (t_route1 - t_route0) * 1000.0,
        "gen_total_ms": (t_gen1 - t_gen0) * 1000.0,
        "total_ms": (t1 - t0) * 1000.0,
    }

    return {
        "template_id": tpl.template_id,
        "category": tpl.category,
        "best_score": best_score,
        "rendered_prompt": rendered_prompt,
        "assistant_message": assistant_message,
        "top_k": top_k,
        "route_mode": route_mode,
        "reason": reason,
        "rewritten_user_message": rewritten,
        "used_history": used_history,
        "timings_ms": timings_ms,
    }


@app.post("/answer_stream")
async def answer_stream(req: AnswerRequest):
    assert tindex is not None and trouter is not None and llama is not None

    used_history = False
    rewritten = None
    route_query = req.user_message

    if not req.template_id and _should_rewrite(req.user_message, req.history):
        rewritten = await _rewrite_query(req.user_message, req.history)
        route_query = rewritten
        used_history = True

    t_route0 = time.perf_counter()
    if req.template_id:
        tpl = next((t for t in tindex.templates if t.template_id == req.template_id), None)
        if tpl is None:
            raise HTTPException(status_code=400, detail=f"Unknown template_id: {req.template_id}")
        best_score = 1.0
        top_k = [{"score": 1.0, "template_id": tpl.template_id, "category": tpl.category}]
        route_mode = "forced"
        reason = "forced_template_id"
    else:
        decision = await trouter.route_decision_async(route_query)
        tpl, best_score, top_k = decision.template, decision.best_score, decision.top_k
        route_mode, reason = decision.route_mode, decision.reason
    t_route1 = time.perf_counter()
    route_ms = (t_route1 - t_route0) * 1000.0

    asked_recently = _recently_asked_clarify(req.history)

    if route_mode in ("medium", "mix"):
        if (route_mode == "medium") and (not asked_recently):
            rendered_prompt = _build_clarify_prompt(req.user_message, top_k, tpl.category)
            max_tokens = min(req.max_tokens, 256)
        else:
            rendered_prompt = trouter.render_prompt(tpl, req.user_message, top_k=top_k, route_mode=route_mode)
            max_tokens = req.max_tokens
    else:
        rendered_prompt = trouter.render_prompt(tpl, req.user_message, top_k=top_k, route_mode=route_mode)
        max_tokens = req.max_tokens

    messages = _history_to_messages(req.history, settings.HISTORY_MAX_MESSAGES)
    messages.append({"role": "user", "content": rendered_prompt})

    async def event_gen():
        meta = {
            "type": "meta",
            "template_id": tpl.template_id,
            "category": tpl.category,
            "best_score": best_score,
            "route_mode": route_mode,
            "reason": reason,
            "route_ms": route_ms,
            "top_k": top_k,
            "rewritten_user_message": rewritten,
            "used_history": used_history,
        }
        yield f"data: {json.dumps(meta, ensure_ascii=False)}\n\n"

        t_gen0 = time.perf_counter()
        async for delta in llama.chat_stream(messages, temperature=req.temperature, max_tokens=max_tokens):
            chunk = {"type": "delta", "content": delta}
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        t_gen1 = time.perf_counter()
        done = {"type": "done", "gen_ms": (t_gen1 - t_gen0) * 1000.0}
        yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )

