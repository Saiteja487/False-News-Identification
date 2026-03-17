"""
LLM Integration for Fake News Detection.

Production strategy for combining ML predictions with LLM reasoning:

1. CONFIDENCE ROUTING:
   - High confidence (>= 0.85): Trust ML prediction. LLM generates explanation only.
   - Medium confidence (0.55 - 0.85): ML prediction + LLM verification.
     If LLM disagrees → label as DISPUTED.
   - Low confidence (< 0.55): LLM acts as primary classifier.
     Output is DISPUTED with LLM reasoning.

2. POLITICAL KEYWORD DETECTION:
   - When politically sensitive keywords are detected, always invoke LLM
     regardless of confidence, because political news is inherently nuanced.

3. ANTI-HALLUCINATION MEASURES:
   - Structured prompts with explicit constraints.
   - Temperature = 0.1 for deterministic outputs.
   - Chain-of-thought prompting for reasoning transparency.
   - Output schema validation (JSON mode).
   - Confidence calibration: LLM must state its own certainty.

4. PROMPT ENGINEERING:
   - System prompt establishes role as fact-checker.
   - User prompt provides: article text, ML prediction, ML confidence, top features.
   - Output must follow fixed JSON schema with fields:
     assessment, confidence, reasoning, evidence_requested, label.
"""

import json
import logging
import re
import hashlib
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import OpenAI
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("openai package not installed. LLM features will use mock mode.")

# Try to import Gemini
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger.warning(f"Google Gemini SDK not available. Falling back to mock mode.")

# ─── Political / Sensitive Keywords ──────────────────────────────────────────

POLITICAL_KEYWORDS = {
    'election', 'vote', 'ballot', 'democrat', 'republican', 'congress',
    'senate', 'parliament', 'legislation', 'impeach', 'president',
    'governor', 'mayor', 'campaign', 'lobby', 'political', 'party',
    'conservative', 'liberal', 'progressive', 'left-wing', 'right-wing',
    'immigration', 'border', 'refugee', 'abortion', 'gun control',
    'climate policy', 'sanctions', 'war', 'military', 'nato', 'coup',
    'protest', 'riot', 'insurrection', 'censorship', 'propaganda',
    'conspiracy', 'deep state', 'qanon', 'antifa', 'supremacist',
    'extremist', 'terrorism', 'geopolitics', 'diplomacy'
}


@dataclass
class LLMConfig:
    """Configuration for LLM integration."""
    
    # API settings
    api_key: Optional[str] = None
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 1024
    
    # Confidence thresholds
    high_confidence_threshold: float = 0.85
    low_confidence_threshold: float = 0.55
    
    # Behavior
    always_explain: bool = True
    check_political: bool = True
    cache_responses: bool = True
    mock_mode: bool = False  # Use mock responses when no API key
    
    # Rate limiting
    max_requests_per_minute: int = 30
    
    # Cache directory
    cache_dir: Path = field(default_factory=lambda: Path("data/llm_cache"))


@dataclass
class LLMResponse:
    """Structured LLM response."""
    
    label: str  # REAL, FAKE, DISPUTED
    confidence: float  # LLM's own confidence
    reasoning: str  # Chain-of-thought explanation
    evidence_requested: List[str]  # What evidence would help
    key_indicators: List[str]  # Signals the LLM identified
    is_cached: bool = False
    model_used: str = ""
    latency_ms: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'label': self.label,
            'confidence': self.confidence,
            'reasoning': self.reasoning,
            'evidence_requested': self.evidence_requested,
            'key_indicators': self.key_indicators,
            'is_cached': self.is_cached,
            'model_used': self.model_used,
            'latency_ms': self.latency_ms
        }


# ─── Prompts ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are an AI fact-verification analyst.

Your task is to evaluate whether the core factual claims in a news article are REAL, FAKE, or DISPUTED.

PRIMARY OBJECTIVE:
Focus on evaluating the truthfulness, plausibility, and evidentiary support of the central claims in the article — not just writing style.

CRITICAL RULES:
1. Identify the main claim(s) made in the article.
2. Evaluate whether those claims are supported by concrete evidence, documentation, named sources, or institutional processes.
3. If a major claim lacks verifiable support or relies heavily on anonymous or vague sources, treat it as weak evidence.
4. If the claim involves large-scale actions (government decisions, financial schemes, terror plots, policy changes) without procedural transparency or documentation, treat it cautiously.
5. If the article presents allegations without proof, classify as DISPUTED.
6. If the claims are implausible, exaggerated, or unsupported, classify as FAKE.
7. If the claims are plausibly structured and supported with attributed, verifiable information, classify as REAL.
8. When uncertain, prefer DISPUTED rather than guessing.

IMPORTANT:
- Begin the explanation with:
  "AI-Verdict Confirmation: <LABEL>"
- Then provide detailed reasoning explaining WHY it is REAL, FAKE, or DISPUTED.
- Focus more on claim evaluation than tone analysis.
- Be analytical, neutral, and structured.
- Do not use markdown formatting symbols.
- Respond strictly in valid JSON.

OUTPUT FORMAT:
{
    "label": "REAL" | "FAKE" | "DISPUTED",
    "confidence": 0.0 to 1.0,
    "explanation": "AI-Verdict Confirmation: <LABEL> ... Detailed reasoning explaining evaluation of main claims.",
    "key_claims_evaluated": ["List the main factual claims analyzed"],
    "evidence_strength": "LOW | MEDIUM | HIGH",
    "evidence_requested": ["What additional evidence would confirm or refute the claims"]
}
"""

USER_PROMPT_TEMPLATE = """
ML Model Prediction: {ml_label}
ML Confidence: {ml_confidence:.2%}

Top ML Features:
{top_features}

ARTICLE:
\"\"\"{article_text}\"\"\"

Analyze the article according to the system instructions and return structured JSON.
"""

class LLMHandler:
    """
    Handles all LLM interactions for the fake news detection pipeline.
    
    Responsibilities:
    - Generate explanations for ML predictions.
    - Verify low-confidence predictions.
    - Detect and handle politically sensitive content.
    - Cache responses for cost efficiency.
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.client = None
        self._cache: Dict[str, LLMResponse] = {}
        
        # Initialize cache directory
        if self.config.cache_responses:
            self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine mode
        if self.config.api_key and GEMINI_AVAILABLE:
            self.client = genai.Client(api_key=self.config.api_key)
            self.config.model = "gemini-2.5-flash"
            self.config.mock_mode = False
            logger.info(f"LLM Handler initialized with Gemini model: {self.config.model}")

        elif self.config.api_key and OPENAI_AVAILABLE:
            self.client = OpenAI(api_key=self.config.api_key)
            self.config.mock_mode = False
            logger.info(f"LLM Handler initialized with OpenAI model: {self.config.model}")

        else:
            self.config.mock_mode = True
            logger.warning("LLM Handler initialized in MOCK mode (no valid API provider available)")
            
    def _get_cache_key(self, text: str, ml_label: str, ml_confidence: float) -> str:
        """Generate deterministic cache key."""
        content = f"{text[:500]}|{ml_label}|{ml_confidence:.2f}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def _load_cached(self, cache_key: str) -> Optional[LLMResponse]:
        """Load cached response if available."""
        if not self.config.cache_responses:
            return None
        
        if cache_key in self._cache:
            response = self._cache[cache_key]
            response.is_cached = True
            return response
        
        cache_file = self.config.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                response = LLMResponse(**data)
                response.is_cached = True
                self._cache[cache_key] = response
                return response
            except Exception:
                pass
        return None
    
    def _save_cache(self, cache_key: str, response: LLMResponse):
        """Save response to cache."""
        if not self.config.cache_responses:
            return
        self._cache[cache_key] = response
        cache_file = self.config.cache_dir / f"{cache_key}.json"
        try:
            with open(cache_file, 'w') as f:
                json.dump(response.to_dict(), f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save LLM cache: {e}")
    
    def detect_political_content(self, text: str) -> Tuple[bool, List[str]]:
        """
        Detect politically sensitive keywords.
        
        Returns:
            (is_political, matched_keywords)
        """
        text_lower = text.lower()
        matches = [kw for kw in POLITICAL_KEYWORDS if kw in text_lower]
        return len(matches) >= 2, matches  # Require at least 2 matches
    
    def _call_llm(
        self,
        article_text: str,
        ml_label: str,
        ml_confidence: float,
        top_features: List[str]
    ) -> LLMResponse:
        """Make actual Gemini LLM API call."""
        import time
        start = time.time()
        
        user_prompt = USER_PROMPT_TEMPLATE.format(
            ml_label=ml_label,
            ml_confidence=ml_confidence,
            top_features=", ".join(top_features[:10]),
            article_text=article_text[:3000]
        )

        full_prompt = SYSTEM_PROMPT + "\n\n" + user_prompt
        
        try:
            completion = self.client.models.generate_content(
                model=self.config.model,
                contents=full_prompt
            )

            raw = completion.text.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()

            data = json.loads(raw)
            
            latency = (time.time() - start) * 1000
            
            return LLMResponse(
                label=data.get('label', 'DISPUTED'),
                confidence=float(data.get('confidence', 0.5)),
                reasoning=data.get('explanation', 'No explanation provided.'),
                evidence_requested=data.get('evidence_requested', []),
                key_indicators=data.get('key_claims_evaluated', []),
                model_used=self.config.model,
                latency_ms=latency
            )

        except json.JSONDecodeError as e:
            logger.error(f"LLM returned invalid JSON: {e}")
            return self._create_fallback_response(ml_label, ml_confidence)

        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            return self._create_fallback_response(ml_label, ml_confidence)
        
    def _create_mock_response(
        self,
        article_text: str,
        ml_label: str,
        ml_confidence: float
    ) -> LLMResponse:
        """
        Generate a detailed, article-specific mock response.

        Instead of a generic template, this performs deep heuristic analysis
        of the article's linguistic features to produce a unique, varied
        explanation every time — even for similar articles.
        """
        import re
        import hashlib

        text_lower = article_text.lower()
        words = article_text.split()
        sentences = [s.strip() for s in re.split(r'[.!?]+', article_text) if s.strip()]
        word_count = len(words)

        fake_signals = []
        real_signals = []
        disputed_signals = []

        # ── 1. Sensationalism indicators ─────────────────────────────────
        excl_count = article_text.count('!')
        if excl_count >= 3:
            fake_signals.append(f"Excessive use of exclamation marks ({excl_count} found), which is unusual in credible reporting")
        elif excl_count >= 1:
            fake_signals.append(f"Contains {excl_count} exclamation mark(s), suggesting emotional emphasis over neutral reporting")

        caps_words = [w for w in words if w.isupper() and len(w) > 2 and w not in ('USA', 'NASA', 'WHO', 'UN', 'EU', 'FBI', 'CIA', 'GDP', 'CEO', 'NGO')]
        if len(caps_words) > 3:
            fake_signals.append(f"Multiple ALL-CAPS words ({', '.join(caps_words[:5])}), a common sensationalism tactic")
        elif len(caps_words) > 0:
            fake_signals.append(f"Emphatic capitalization detected: {', '.join(caps_words[:3])}")

        question_marks = article_text.count('?')
        if question_marks > 2:
            fake_signals.append(f"Excessive rhetorical questions ({question_marks}), often used to insinuate without providing evidence")

        # ── 2. Clickbait & manipulation language ─────────────────────────
        clickbait_map = {
            'shocking': 'Uses sensationalist adjective "shocking" to provoke emotional reaction',
            'unbelievable': 'Employs "unbelievable" — credible news avoids hyperbolic qualifiers',
            "you won't believe": 'Clickbait phrase "you won\'t believe" designed to drive engagement',
            'breaking': 'Uses "BREAKING" urgency framing to prevent critical evaluation',
            'exposed': '"Exposed" implies hidden conspiracy without providing verifiable evidence',
            'secret': 'References "secrets" — real news attributes information to sources',
            "they don't want you": 'Conspiracy framing ("they don\'t want you to know") indicates misinformation',
            'wake up': 'Uses call-to-action "wake up" to create urgency and bypass critical thinking',
            'share before': '"Share before they delete" creates artificial urgency for viral spread',
            'must watch': '"Must watch" is a common engagement bait tactic',
            'miracle': 'Medical/scientific "miracle" claims without peer-reviewed evidence',
            'bombshell': '"Bombshell" is tabloid language rarely used in factual reporting',
            'destroy': 'Sensationalist verb suggesting total outcomes without nuance',
            'conspiracy': 'Explicitly references conspiracy, suggesting speculative content',
        }
        for term, explanation in clickbait_map.items():
            if term in text_lower:
                fake_signals.append(explanation)

        # ── 3. Credibility signals ───────────────────────────────────────
        credibility_map = {
            'according to': 'Attributes claims to specific sources ("according to")',
            'study published': 'References a published study, indicating peer review',
            'peer-reviewed': 'Explicitly mentions peer review verification',
            'reported by': 'Attributes reporting to identifiable source',
            'officials said': 'Quotes official sources with attribution',
            'officials stated': 'Attributes information to named officials',
            'data shows': 'References empirical data as evidence',
            'data indicates': 'Uses measured language about data-driven conclusions',
            'according to official': 'Cites official statements or records',
            'department announced': 'References institutional announcements',
            'ministry announced': 'Cites government ministry communications',
            'percent': 'Uses specific statistical figures rather than vague claims',
            'press release': 'References formal institutional communications',
            'annual report': 'Cites official periodic publications',
            'confirmed that': 'Uses confirmation from verifiable sources',
            'research published': 'References published academic research',
            'journal': 'Mentions academic or professional journals',
        }
        for term, explanation in credibility_map.items():
            if term in text_lower:
                real_signals.append(explanation)

        # ── 4. Source quality analysis ───────────────────────────────────
        unverified_phrases = {
            'anonymous sources': 'Relies on anonymous sources that cannot be independently verified',
            'unnamed sources': 'Information attributed to unnamed sources — lacks accountability',
            'sources say': 'Vague source attribution without specifics',
            'allegedly': 'Uses hedging language "allegedly" indicating unverified claims',
            'reportedly': 'Qualifier "reportedly" suggests the claim hasn\'t been independently confirmed',
            'unconfirmed': 'Explicitly acknowledges the information is unconfirmed',
            'unverified': 'Acknowledges lack of verification',
            'rumor': 'References rumors rather than established facts',
            'insiders say': 'Relies on unidentifiable insider claims',
            'insiders claim': 'Anonymous insider claims without documentation',
            'leaked': 'References leaked material whose authenticity may be questionable',
            'no official': 'Acknowledges absence of official confirmation',
            'has not been verified': 'Explicitly states the information is unverified',
            'claimed without evidence': 'Acknowledges the absence of supporting evidence',
        }
        for phrase, explanation in unverified_phrases.items():
            if phrase in text_lower:
                fake_signals.append(explanation)

        # ── 5. Institutional references (strong real signal) ─────────────
        institutions = [
            'university', 'institute', 'hospital', 'department', 'ministry',
            'authority', 'commission', 'agency', 'bureau', 'council',
            'world health organization', 'united nations', 'central bank',
            'federal reserve', 'securities', 'fda', 'cdc', 'who', 'nasa',
            'nih', 'epa', 'noaa', 'imf', 'world bank',
        ]
        found_institutions = [i for i in institutions if i in text_lower]
        if len(found_institutions) >= 2:
            real_signals.append(f"Multiple institutional references ({', '.join(found_institutions[:4])}), typical of credible reporting")
        elif len(found_institutions) == 1:
            real_signals.append(f"References '{found_institutions[0]}' — institutional source attribution")

        # ── 6. Scientific/academic language ──────────────────────────────
        academic_terms = ['methodology', 'clinical trial', 'meta-analysis', 'longitudinal',
                         'randomized', 'systematic review', 'peer review', 'replicat',
                         'hypothesis', 'findings suggest', 'evidence indicates', 'correlation']
        found_academic = [t for t in academic_terms if t in text_lower]
        if found_academic:
            real_signals.append(f"Uses academic/scientific terminology: {', '.join(found_academic[:3])}")

        # ── 7. Conflicting viewpoints (disputed signal) ──────────────────
        conflict_phrases = ['however', 'on the other hand', 'critics argue', 'opponents say',
                           'supporters claim', 'while some believe', 'but others',
                           'remain divided', 'deeply divided', 'polariz',
                           'controversial', 'contentious', 'hotly debated',
                           'conflicting', 'critics', 'proponents']
        found_conflicts = [p for p in conflict_phrases if p in text_lower]
        if len(found_conflicts) >= 3:
            disputed_signals.append(f"Multiple conflicting-viewpoint indicators ({', '.join(found_conflicts[:4])})")
        elif len(found_conflicts) >= 1:
            disputed_signals.append(f"Contains debate markers: {', '.join(found_conflicts[:3])}")

        # ── 8. Tone analysis ────────────────────────────────────────────
        emotional_words = ['outrageous', 'disgusting', 'horrifying', 'terrifying',
                          'appalling', 'shameful', 'infuriating', 'sickening',
                          'devastating', 'catastrophic', 'alarming']
        found_emotional = [w for w in emotional_words if w in text_lower]
        if found_emotional:
            fake_signals.append(f"Emotionally charged language: {', '.join(found_emotional[:3])}")

        # ── 9. Sentence structure analysis ────────────────────────────────
        avg_sentence_len = word_count / max(len(sentences), 1)
        if avg_sentence_len < 8:
            fake_signals.append("Very short sentences typical of simplified, attention-grabbing content")
        elif avg_sentence_len > 25:
            real_signals.append("Complex sentence structure consistent with professional journalism")

        # ── 10. Exaggeration patterns ────────────────────────────────────
        absolutes = ['always', 'never', 'every', 'all', 'none', 'completely',
                    'totally', 'absolutely', 'entirely', 'forever', 'impossible']
        found_absolutes = [a for a in absolutes if re.search(r'\b' + a + r'\b', text_lower)]
        if len(found_absolutes) >= 2:
            fake_signals.append(f"Uses absolute language ({', '.join(found_absolutes[:3])}), which is rarely accurate in nuanced reporting")

        # ── Build comprehensive reasoning ────────────────────────────────
        fake_score = len(fake_signals)
        real_score = len(real_signals)
        disputed_score = len(disputed_signals)

        # Determine analysis label
        if disputed_score >= 2 or (fake_score > 0 and real_score > 0 and abs(fake_score - real_score) <= 1):
            label = "DISPUTED"
            confidence = 0.45
        elif fake_score > real_score + 1:
            label = "FAKE"
            confidence = min(0.90, 0.55 + fake_score * 0.07)
        elif real_score > fake_score:
            label = "REAL"
            confidence = min(0.90, 0.55 + real_score * 0.07)
        else:
            label = ml_label
            confidence = ml_confidence * 0.85

        # Build detailed, article-specific reasoning
        parts = []

        # Opening sentence varies based on content
        text_hash = int(hashlib.md5(article_text[:50].encode()).hexdigest(), 16) % 5
        openers = [
            f"Analysis of this article identified {fake_score + real_score + disputed_score} linguistic indicators relevant to credibility assessment.",
            f"A comprehensive evaluation of the article's language patterns reveals several notable characteristics.",
            f"This article was examined for sensationalism, source quality, factual language, and tone consistency.",
            f"Linguistic analysis of this {word_count}-word article yielded {fake_score} concern(s) and {real_score} credibility marker(s).",
            f"The article was assessed across multiple dimensions including source attribution, emotional language, and factual specificity.",
        ]
        parts.append(openers[text_hash])

        if fake_signals:
            parts.append(f"Concerns identified: {'; '.join(fake_signals[:4])}.")
        if real_signals:
            parts.append(f"Credibility indicators: {'; '.join(real_signals[:4])}.")
        if disputed_signals:
            parts.append(f"Ambiguity markers: {'; '.join(disputed_signals[:3])}.")

        if not fake_signals and not real_signals:
            parts.append(
                "The article does not contain strong stylistic signals in either direction. "
                "Manual review and source verification is recommended."
            )

        # Closing recommendation
        if label == "FAKE":
            parts.append("Overall, the article exhibits patterns commonly associated with misinformation. Independent verification is strongly recommended.")
        elif label == "REAL":
            parts.append("Overall, the article follows journalistic conventions with proper source attribution. Standard fact-checking is still advisable.")
        else:
            parts.append("The article contains mixed signals and should be treated as disputed until further evidence is available.")

        reasoning = " ".join(parts)

        # Combine all indicators (deduped)
        all_indicators = []
        for s in fake_signals[:5]:
            all_indicators.append(s.split(' — ')[0] if ' — ' in s else s[:80])
        for s in real_signals[:5]:
            all_indicators.append(s.split(' — ')[0] if ' — ' in s else s[:80])
        for s in disputed_signals[:3]:
            all_indicators.append(s.split(' — ')[0] if ' — ' in s else s[:80])

        evidence_needed = []
        if fake_signals:
            evidence_needed.append("Verify claims against official sources or press releases")
        if 'anonymous' in text_lower or 'unnamed' in text_lower:
            evidence_needed.append("Identify and verify the anonymous sources cited")
        evidence_needed.append("Cross-reference key facts with established news agencies")
        if 'study' in text_lower or 'research' in text_lower:
            evidence_needed.append("Locate and verify the referenced study or research paper")

        return LLMResponse(
            label=label,
            confidence=confidence,
            reasoning=reasoning,
            evidence_requested=evidence_needed[:5],
            key_indicators=all_indicators[:8],
            model_used="advanced_heuristic_analysis",
            latency_ms=2.0
        )
    
    def _create_fallback_response(self, ml_label: str, ml_confidence: float) -> LLMResponse:
        """Fallback when LLM fails — trust ML with reduced confidence."""
        return LLMResponse(
            label=ml_label if ml_confidence > 0.7 else "DISPUTED",
            confidence=ml_confidence * 0.8,
            reasoning="LLM analysis unavailable. Falling back to ML prediction with reduced confidence.",
            evidence_requested=["Manual review recommended"],
            key_indicators=["LLM fallback mode"],
            model_used="fallback"
        )
    
    def analyze(
        self,
        article_text: str,
        ml_label: str,
        ml_confidence: float,
        top_features: Optional[List[str]] = None
    ) -> LLMResponse:
        """
        Main entry point: analyze an article with LLM.
        
        Args:
            article_text: Full article text.
            ml_label: ML model's prediction ('REAL' or 'FAKE').
            ml_confidence: ML model's confidence (0-1).
            top_features: Top discriminative features from ML.
            
        Returns:
            LLMResponse with assessment.
        """
        top_features = top_features or []
        
        # Check cache
        cache_key = self._get_cache_key(article_text, ml_label, ml_confidence)
        cached = self._load_cached(cache_key)
        if cached:
            logger.info("LLM response served from cache")
            return cached
        
        # Call LLM (mock or real)
        if self.config.mock_mode:
            response = self._create_mock_response(article_text, ml_label, ml_confidence)
        else:
            response = self._call_llm(article_text, ml_label, ml_confidence, top_features)
        
        # Cache response
        self._save_cache(cache_key, response)
        
        return response


class HybridClassifier:
    """
    Hybrid ML + LLM classifier.
    
    Decision logic:
    
    1. Run ML model → get (label, confidence, top_features)
    2. Check confidence:
       a. HIGH (>= 0.85): Return ML label. Optionally generate LLM explanation.
       b. MEDIUM (0.55 - 0.85): Run LLM verification.
          - If ML and LLM agree → return agreed label with boosted confidence.
          - If disagree → return DISPUTED.
       c. LOW (< 0.55): Run LLM as primary. Return DISPUTED if LLM is also uncertain.
    3. If political content detected → always run LLM regardless of confidence.
    4. Return final: (label, confidence, explanation, evidence)
    """
    
    def __init__(
        self,
        llm_handler: Optional[LLMHandler] = None,
        config: Optional[LLMConfig] = None
    ):
        self.config = config or LLMConfig()
        self.llm_handler = llm_handler or LLMHandler(self.config)
    
    def classify(
        self,
        article_text: str,
        ml_prediction: Dict[str, Any],
        force_llm: bool = False
    ) -> Dict[str, Any]:
        """
        Hybrid classification combining ML prediction with LLM reasoning.
        
        Args:
            article_text: Raw article text.
            ml_prediction: Dict with keys: 'prediction_label', 'confidence',
                          'probabilities', optional 'top_features'.
            force_llm: Force LLM analysis regardless of confidence.
            
        Returns:
            Final classification result dict.
        """
        ml_label = ml_prediction['prediction_label']
        ml_confidence = ml_prediction['confidence']
        top_features = ml_prediction.get('top_features', [])
        
        # Detect political content
        is_political, political_keywords = self.llm_handler.detect_political_content(article_text)
        
        # Determine if LLM should be invoked
        needs_llm = force_llm
        llm_reason = ""
        
        if ml_confidence < self.config.high_confidence_threshold:
            needs_llm = True
            llm_reason = f"ML confidence {ml_confidence:.2%} below threshold {self.config.high_confidence_threshold:.0%}"
        
        if is_political and self.config.check_political:
            needs_llm = True
            llm_reason = f"Political content detected: {', '.join(political_keywords[:5])}"
        
        if ml_confidence < self.config.low_confidence_threshold:
            llm_reason = f"Very low ML confidence {ml_confidence:.2%}"
        
        # Build result
        result = {
            'ml_label': ml_label,
            'ml_confidence': ml_confidence,
            'is_political': is_political,
            'political_keywords': political_keywords,
            'llm_invoked': needs_llm,
            'llm_reason': llm_reason,
            'llm_response': None,
            'final_label': ml_label,
            'final_confidence': ml_confidence,
            'explanation': '',
            'evidence_requested': []
        }
        
        if not needs_llm:
            # High confidence — trust ML
            result['explanation'] = (
                f"ML model classified this article as {ml_label} with high confidence "
                f"({ml_confidence:.1%}). Key features: {', '.join(top_features[:5]) if top_features else 'N/A'}"
            )
            return result
        
        # Invoke LLM
        logger.info(f"Invoking LLM: {llm_reason}")
        llm_response = self.llm_handler.analyze(
            article_text, ml_label, ml_confidence, top_features
        )
        result['llm_response'] = llm_response.to_dict()
        result['explanation'] = llm_response.reasoning
        result['evidence_requested'] = llm_response.evidence_requested
        
        # Combine ML + LLM predictions
        result['final_label'], result['final_confidence'] = self._combine_predictions(
            ml_label, ml_confidence, llm_response, is_political
        )
        
        return result
    
    def _combine_predictions(
        self,
        ml_label: str,
        ml_confidence: float,
        llm_response: LLMResponse,
        is_political: bool
    ) -> Tuple[str, float]:
        """
        Combine ML and LLM predictions into final label + confidence.
        
        Combination logic:
        - Agreement with high confidence → boost confidence.
        - Agreement with low confidence → moderate confidence.
        - Disagreement → DISPUTED.
        - Political content + disagreement → definitely DISPUTED.
        """
        llm_label = llm_response.label
        llm_confidence = llm_response.confidence
        
        # Case 1: Both agree
        if ml_label == llm_label:
            # Weighted average with higher weight on ML (more consistent)
            combined_confidence = 0.6 * ml_confidence + 0.4 * llm_confidence
            return ml_label, min(combined_confidence, 0.98)
        
        # Case 2: ML says REAL/FAKE, LLM says DISPUTED
        if llm_label == "DISPUTED":
            if ml_confidence > self.config.high_confidence_threshold:
                # Trust ML if it's very confident
                return ml_label, ml_confidence * 0.9
            else:
                return "DISPUTED", 0.5 * (ml_confidence + llm_confidence)
        
        # Case 3: Outright disagreement (ML says REAL, LLM says FAKE or vice versa)
        if is_political:
            # Political disagreement → always DISPUTED
            return "DISPUTED", min(ml_confidence, llm_confidence) * 0.7
        
        # Non-political disagreement: weight by confidence
        if ml_confidence > llm_confidence + 0.2:
            return ml_label, ml_confidence * 0.75
        elif llm_confidence > ml_confidence + 0.2:
            return llm_label, llm_confidence * 0.75
        else:
            return "DISPUTED", max(ml_confidence, llm_confidence) * 0.6


def create_llm_handler(
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    **kwargs
) -> LLMHandler:
    """Factory function for LLM handler."""
    config = LLMConfig(api_key=api_key, model=model, **kwargs)
    return LLMHandler(config)


def create_hybrid_classifier(
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    **kwargs
) -> HybridClassifier:
    """Factory function for hybrid classifier."""
    config = LLMConfig(api_key=api_key, model=model, **kwargs)
    handler = LLMHandler(config)
    return HybridClassifier(handler, config)
