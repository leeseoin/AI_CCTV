from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from collections import OrderedDict
import re

from .indexer import TemplateIndex, TemplateItem


@dataclass
class RouteOutput:
    template: TemplateItem
    best_score: float
    top_k: List[Dict[str, Any]]


@dataclass
class RouteDecision:
    template: TemplateItem
    best_score: float
    top_k: List[Dict[str, Any]]
    route_mode: str  # emergency | high | medium | low | forced
    reason: str


class LRUCache:
    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self._data: OrderedDict[str, RouteOutput] = OrderedDict()

    def get(self, key: str) -> Optional[RouteOutput]:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key: str, value: RouteOutput) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.max_size:
            self._data.popitem(last=False)


class TemplateRouter:
    def __init__(
        self,
        tindex: TemplateIndex,
        top_k: int = 5,
        threshold: float = 0.35,
        threshold_high: float | None = None,
        threshold_low: float | None = None,
        # --- (추가) mix 정책 파라미터 ---
        mix_margin: float = 0.06,           # top1-top2 마진이 이 값보다 작으면 mix
        mix_min_second: float | None = None,# 2등 점수가 너무 낮으면 mix 금지(기본=threshold_low)
        mix_primary_weight: float = 0.75,   # 혼합 시 1등 템플릿 우선 비중(프롬프트로만 반영)
        emergency_template_id: str = "INCIDENT_EMERGENCY_RESPONSE",
        emergency_keywords: tuple[str, ...] = (),
        emergency_always_keywords: tuple[str, ...] = ("심정지", "의식", "호흡", "출혈"),
        emergency_incident_cues: tuple[str, ...] = (),
        emergency_prevention_cues: tuple[str, ...] = (),
        emergency_negation_cues: tuple[str, ...] = (),
        fallback_ids: tuple[str, ...] = ("ETC", "general_fallback"),
        cache_size: int = 256,
    ):
        self.tindex = tindex
        self.top_k = top_k
        self.threshold = threshold
        self.threshold_high = threshold_high if threshold_high is not None else max(threshold, 0.55)
        self.threshold_low = threshold_low if threshold_low is not None else threshold
        if self.threshold_low > self.threshold_high:
            self.threshold_low, self.threshold_high = self.threshold_high, self.threshold_low

        self.mix_margin = float(mix_margin)
        self.mix_min_second = float(mix_min_second) if mix_min_second is not None else float(self.threshold_low)
        self.mix_primary_weight = float(mix_primary_weight)

        self.emergency_template_id = emergency_template_id
        self.emergency_keywords = tuple(k.strip() for k in emergency_keywords if k and k.strip())
        self.emergency_always_keywords = tuple(k.strip() for k in emergency_always_keywords if k and k.strip())
        self.emergency_incident_cues = tuple(k.strip() for k in emergency_incident_cues if k and k.strip())
        self.emergency_prevention_cues = tuple(k.strip() for k in emergency_prevention_cues if k and k.strip())
        self.emergency_negation_cues = tuple(k.strip() for k in emergency_negation_cues if k and k.strip())
        self.fallback_ids = fallback_ids
        self.cache = LRUCache(max_size=cache_size) if cache_size and cache_size > 0 else None

        self._re_negation = re.compile(r"(아니(야|에요|다|고|면)?|아닌|없(음|어|었|어요)?|무사|괜찮)")
        self._re_question = re.compile(r"(\?|인가요|인가\b|나요\b|까요\b|어떻게\b|해야\s*해\b)")

    def _fallback(self) -> TemplateItem:
        for tid in self.fallback_ids:
            for t in self.tindex.templates:
                if t.template_id == tid:
                    return t
        if not self.tindex.templates:
            raise RuntimeError("No templates loaded")
        return self.tindex.templates[0]

    def _get_template_by_id(self, template_id: str) -> Optional[TemplateItem]:
        for t in self.tindex.templates:
            if t.template_id == template_id:
                return t
        return None

    def _is_emergency(self, user_message: str) -> bool:
        msg = (user_message or "").strip().lower()
        if not msg:
            return False

        if any(k.lower() in msg for k in self.emergency_always_keywords):
            return True

        hit = [k for k in self.emergency_keywords if k.lower() in msg]
        if not hit:
            return False

        # negation => not emergency
        if self._re_negation.search(msg) or any(n.lower() in msg for n in self.emergency_negation_cues):
            return False

        # incident cues => emergency
        if any(c.lower() in msg for c in self.emergency_incident_cues):
            return True

        # high-risk-only terms should NOT trigger emergency without incident cues if guide/question-like
        high_risk_only = ("밀폐공간" in msg) or ("유해가스" in msg) or ("산소" in msg)
        if high_risk_only:
            if self._re_question.search(msg) or any(p.lower() in msg for p in self.emergency_prevention_cues):
                return False

        # prevention cues => likely non-emergency
        if any(p.lower() in msg for p in self.emergency_prevention_cues):
            return False

        # question-like without incident cues => suppress
        if self._re_question.search(msg):
            return False

        return True

    @staticmethod
    def _topk_payload(ranked: List[Tuple[float, TemplateItem]]) -> List[Dict[str, Any]]:
        return [{"score": float(s), "template_id": t.template_id, "category": t.category} for s, t in ranked]

    async def route_async(self, user_message: str) -> Tuple[TemplateItem, float, List[Dict[str, Any]]]:
        user_message = (user_message or "").strip()
        if not user_message:
            fb = self._fallback()
            return fb, 0.0, []

        if self.cache is not None:
            cached = self.cache.get(user_message)
            if cached is not None:
                return cached.template, cached.best_score, cached.top_k

        ranked = await self.tindex.search(user_message, top_k=self.top_k)
        top_k_payload = self._topk_payload(ranked)

        if not ranked:
            chosen = self._fallback()
            best_score = 0.0
        else:
            best_score, best_tpl = ranked[0]
            if float(best_score) < float(self.threshold):
                chosen = self._fallback()
            else:
                chosen = best_tpl

        if self.cache is not None:
            self.cache.set(
                user_message,
                RouteOutput(template=chosen, best_score=float(best_score), top_k=top_k_payload),
            )
        return chosen, float(best_score), top_k_payload


    async def route_decision_async(self, user_message: str) -> RouteDecision:
        user_message = (user_message or "").strip()
        if not user_message:
            fb = self._fallback()
            return RouteDecision(fb, 0.0, [], "low", "empty_message")

        if self._is_emergency(user_message):
            em = self._get_template_by_id(self.emergency_template_id) or self._fallback()
            ranked = await self.tindex.search(user_message, top_k=self.top_k)
            top_k_payload = self._topk_payload(ranked)
            best_score = float(ranked[0][0]) if ranked else 0.0
            return RouteDecision(em, best_score, top_k_payload, "emergency", "keyword_match")

        tpl, best_score, top_k = await self.route_async(user_message)

        # top2 기반 mix 여부 판단
        # top_k는 payload라 score만 다시 뽑음
        scores = [float(x.get("score", 0.0)) for x in (top_k or [])]
        top1 = scores[0] if len(scores) >= 1 else 0.0
        top2 = scores[1] if len(scores) >= 2 else 0.0
        margin = top1 - top2

        # mix 조건: 2등이 일정 수준 이상이고, 마진이 작다
        if (top1 >= self.threshold_low) and (top2 >= self.mix_min_second) and (margin > 0.0) and (margin < self.mix_margin):
            # tpl은 이미 top1 템플릿일 가능성이 높음
            return RouteDecision(tpl, float(top1), top_k, "mix", f"small_margin_{margin:.3f}")

        if best_score >= self.threshold_high:
            return RouteDecision(tpl, best_score, top_k, "high", "score_high")

        if best_score >= self.threshold_low:
            # 기존 로직은 다시 search를 수행했는데, 이제 route_async에서 top_k를 확보하므로 재검색 불필요
            return RouteDecision(tpl, best_score, top_k, "medium", "score_medium")

        fb = self._fallback()
        return RouteDecision(fb, best_score, top_k, "low", "score_low")

    def render_prompt(
        self,
        tpl: TemplateItem,
        user_message: str,
        top_k: Optional[List[Dict[str, Any]]] = None,
        route_mode: str = "high",
    ) -> str:
        """
        공통 코어 + (카테고리 슬롯) 형태로 프롬프트를 렌더링.
        route_mode == 'mix'면 top_k의 2등 템플릿 지침을 보조 슬롯으로 포함.
        """
        user_message = (user_message or "").strip()

        def _slot_prompt(t: TemplateItem) -> str:
            if "{user_message}" in t.prompt_template:
                return t.prompt_template.format(user_message=user_message)
            return t.prompt_template + "\n\n[사용자 메시지]\n" + user_message

        # 공통 코어(톤/출력 일관성 유지)
        core = (
            "당신은 건설현장 안전지원 AI입니다.\n"
            "규칙:\n"
            "- 안전을 해칠 수 있는 단정은 피하고, 즉시 위험 신호가 있으면 작업중지·통제·보고를 우선 안내합니다.\n"
            "- 현장에서 바로 쓰기 쉽게 간결한 목록/단계형으로 답변합니다.\n"
            "- 필요한 경우에만 확인 질문을 1문장(최대 1개)으로 제한합니다.\n"
            "\n"
        )

        # mix 모드: 1등 템플릿을 주로 따르되, 2등 템플릿은 '보조 슬롯'으로 최소 반영
        if route_mode == "mix" and top_k and len(top_k) >= 2:
            primary = tpl
            secondary_id = top_k[1].get("template_id", "")
            secondary = self._get_template_by_id(str(secondary_id)) if secondary_id else None

            # secondary가 없으면 일반 렌더
            if secondary is None:
                return core + _slot_prompt(primary)

            mix_policy = (
                f"[혼합 라우팅 정책]\n"
                f"- 기본은 1순위 카테고리({primary.category}) 형식을 따릅니다.\n"
                f"- 다만 사용자 의도가 2순위 카테고리({secondary.category})에 더 가깝다면, "
                f"답변 말미에 보조 섹션으로 3~6줄만 추가하거나, 확인 질문 1개로 분기하십시오.\n"
                f"- 불필요한 장황한 설명은 피하십시오.\n"
                "\n"
            )

            # 슬롯을 두 개로 구성(공통 코어 + 정책 + 1순위 슬롯 + 2순위 슬롯)
            # 모델이 과도하게 2순위로 흐르지 않도록 '보조'임을 명시
            return (
                core
                + mix_policy
                + "[1순위 답변 슬롯]\n"
                + _slot_prompt(primary)
                + "\n\n"
                + "[2순위 보조 슬롯(필요할 때만)]\n"
                + _slot_prompt(secondary)
            )

        # 기본: 공통 코어 + 단일 슬롯
        return core + _slot_prompt(tpl)

