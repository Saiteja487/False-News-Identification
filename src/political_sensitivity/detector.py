"""
Political Sensitivity Detector.

A rule-based heuristic layer that identifies politically sensitive, ambiguous,
opinion-heavy, or potentially controversial news articles. When detected, the
article is classified as DISPUTED instead of a binary Fake/Real verdict.

Detection signals:
    1. Political entities & topics (elections, parties, governments, policies)
    2. Strong opinionated / biased language
    3. Emotional manipulation markers
    4. Unverifiable or hedging language
    5. Conflicting-claim indicators

Scoring:
    Each matched signal contributes points. If the total score crosses the
    threshold AND at least 2 political keywords are found, the article is
    flagged as politically sensitive → DISPUTED.
"""

import re
import logging
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ─── Signal Dictionaries ─────────────────────────────────────────────────────

# Political entities, topics, and governance terms
POLITICAL_KEYWORDS: set = {
    # Government & institutions
    'government', 'governance',
    'election', 'elections', 'vote', 'voting', 'ballot', 'referendum',
    'democrat', 'democrats', 'republican', 'republicans',
    'congress', 'senate', 'parliament', 'legislature', 'legislation',
    'impeach', 'impeachment', 'president', 'presidency', 'presidential',
    'governor', 'mayor', 'senator', 'congressman', 'representative',
    'minister', 'prime minister', 'chancellor', 'cabinet', 'union'
    # Parties & movements
    'campaign', 'lobby', 'lobbying', 'political', 'bipartisan',
    'party', 'coalition', 'opposition', 'incumbent',
    'conservative', 'liberal', 'progressive', 'libertarian',
    'left-wing', 'right-wing', 'far-right', 'far-left',
    'socialist', 'capitalist', 'nationalist', 'populist',
    'ruling party', 'opposition leaders',
    # Policy & governance terms
    'policy', 'reform', 'bill', 'regulation', 'regulations',
    'economic reform', 'reform bill', 'economic policy',
    'government report', 'government policy', 'national policy',
    'public policy', 'fiscal policy', 'monetary policy',
    # Hot-button policy topics
    'immigration', 'border wall', 'refugee', 'asylum',
    'abortion', 'pro-life', 'pro-choice', 'roe v wade',
    'gun control', 'second amendment', 'gun rights',
    'climate policy', 'climate change', 'green new deal', 'paris agreement',
    'healthcare', 'obamacare', 'medicare', 'medicaid',
    'tax reform', 'tax cuts', 'welfare', 'social security', 'taxation',
    'sanctions', 'tariff', 'trade war',
    'inequality', 'inequalities', 'middle-class', 'middle class',
    'corporations', 'small businesses',
    # Security & conflict
    'war', 'military', 'nato', 'coup', 'martial law',
    'protest', 'protests', 'riot', 'riots', 'demonstration',
    'insurrection', 'uprising', 'revolution',
    # Sensitive social terms
    'censorship', 'propaganda', 'disinformation', 'misinformation',
    'conspiracy', 'deep state', 'qanon', 'antifa',
    'supremacist', 'extremist', 'extremism', 'radicalization',
    'terrorism', 'terrorist',
    # Debate & discourse
    'critics', 'proponents', 'supporters', 'opponents',
    'public discourse', 'polarization', 'polarized', 'controversial',
    # Foreign policy
    'geopolitics', 'diplomacy', 'diplomatic', 'embassy',
    'united nations', 'security council', 'foreign policy',
    # Indian politics (broader coverage)
    'modi', 'bjp', 'congress party', 'aap', 'lok sabha', 'rajya sabha',
    'nda', 'upa', 'hindutva', 'secularism',
    # UK politics
    'brexit', 'tory', 'tories', 'labour party', 'house of commons',
}

# Strong opinion / bias markers — phrases that indicate subjective stance
BIAS_PHRASES: List[str] = [
    'clearly shows', 'obviously', 'everyone knows', 'it is clear that',
    'undeniably', 'without a doubt', 'no one can deny',
    'the truth is', 'the reality is', 'make no mistake',
    'leftist agenda', 'right-wing agenda', 'radical left', 'radical right',
    'mainstream media', 'liberal media', 'fake news media',
    'corrupt government', 'rigged election', 'rigged system',
    'stolen election', 'witch hunt', 'hoax',
    'freedom fighters', 'anti-national', 'traitor', 'patriot',
    'destroying the country', 'saving the nation',
    'slammed', 'blasted', 'destroyed', 'demolished',  # hyper-partisan verbs
    'wake up', 'sheeple', 'open your eyes',
]

# Emotional manipulation language
EMOTIONAL_MARKERS: List[str] = [
    'outrageous', 'disgusting', 'horrifying', 'terrifying',
    'shocking', 'appalling', 'despicable', 'shameful',
    'unforgivable', 'dangerous', 'catastrophic', 'devastating',
    'infuriating', 'scandalous', 'alarming', 'horrific',
    'heartbreaking', 'sickening', 'enraging',
    'disaster', 'ruin', 'chaos', 'turmoil', 'crisis',
]

# Unverifiable / hedging language — signals uncertain sourcing
UNCERTAINTY_MARKERS: List[str] = [
    'sources say', 'sources claim', 'rumor has it', 'allegedly',
    'unconfirmed reports', 'according to insiders', 'anonymous sources',
    'some people believe', 'it is believed', 'many say',
    'could be', 'might be', 'may have', 'appears to',
    'is said to', 'is thought to', 'reportedly',
    'claims without evidence', 'unverified', 'speculated',
    'raising questions about', 'sparking debate',
]

# Conflicting-claim indicators — signal that multiple sides disagree
CONFLICT_MARKERS: List[str] = [
    'however', 'on the other hand', 'critics argue', 'opponents say',
    'supporters claim', 'while some believe', 'but others say',
    'disputed by', 'denied by', 'contradicted by',
    'fact-checkers say', 'remains controversial', 'hotly debated',
    'divided opinion', 'polarizing', 'contentious',
    # Broader conflict language
    'remain divided', 'remains divided', 'deeply divided', 'divided',
    'strong reactions', 'triggered strong', 'conflicting interpretations',
    'conflicting', 'both supporters and critics', 'supporters and critics',
    'deep polarization', 'celebrated by', 'labeled the decision',
    'long overdue', 'reckless', 'poorly planned',
    'worsen existing', 'true impact', 'disproportionately benefits',
    # Disagreement / opposing-viewpoint patterns
    'while others', 'some calling', 'others warn', 'experts divided',
    'divided experts', 'warn it could', 'insists', 'demanded',
    'calling it a', 'has divided',
]


@dataclass
class SensitivityResult:
    """Container for political sensitivity analysis results."""

    is_sensitive: bool
    score: float
    threshold: float
    political_keywords_found: List[str]
    bias_phrases_found: List[str]
    emotional_markers_found: List[str]
    uncertainty_markers_found: List[str]
    conflict_markers_found: List[str]
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            'is_sensitive': self.is_sensitive,
            'score': round(self.score, 2),
            'threshold': self.threshold,
            'political_keywords_found': self.political_keywords_found,
            'bias_phrases_found': self.bias_phrases_found,
            'emotional_markers_found': self.emotional_markers_found,
            'uncertainty_markers_found': self.uncertainty_markers_found,
            'conflict_markers_found': self.conflict_markers_found,
            'summary': self.summary,
        }


class PoliticalSensitivityDetector:
    """
    Rule-based detector that scores articles for political sensitivity.

    Usage:
        detector = PoliticalSensitivityDetector()
        result = detector.analyze("The president signed the new bill...")
        if result.is_sensitive:
            label = "DISPUTED"
    """

    # ── Scoring weights ──────────────────────────────────────────────────
    WEIGHT_POLITICAL: float = 1.0   # per matched keyword
    WEIGHT_BIAS: float = 1.5        # per matched bias phrase
    WEIGHT_EMOTIONAL: float = 1.0   # per matched emotional marker
    WEIGHT_UNCERTAINTY: float = 1.0 # per matched uncertainty marker
    WEIGHT_CONFLICT: float = 1.0    # per matched conflict marker

    # Minimum political keywords required before flagging
    MIN_POLITICAL_HITS: int = 2
    # Total score threshold to flag as sensitive
    SCORE_THRESHOLD: float = 4.0

    def __init__(
        self,
        score_threshold: float = 4.0,
        min_political_hits: int = 2,
    ):
        self.score_threshold = score_threshold
        self.min_political_hits = min_political_hits

    # ── Public API ────────────────────────────────────────────────────────

    def analyze(self, text: str) -> SensitivityResult:
        """
        Analyze a news article for political sensitivity.

        Args:
            text: Raw article text.

        Returns:
            SensitivityResult with score, matched signals, and verdict.
        """
        text_lower = text.lower()

        # 1. Political keywords (word-boundary aware for short keywords)
        political_hits = self._find_keywords(text_lower, POLITICAL_KEYWORDS)

        # 2. Bias phrases (substring match, already multi-word)
        bias_hits = self._find_phrases(text_lower, BIAS_PHRASES)

        # 3. Emotional markers
        emotional_hits = self._find_phrases(text_lower, EMOTIONAL_MARKERS)

        # 4. Uncertainty markers
        uncertainty_hits = self._find_phrases(text_lower, UNCERTAINTY_MARKERS)

        # 5. Conflict markers
        conflict_hits = self._find_phrases(text_lower, CONFLICT_MARKERS)

        # ── Compute total score ──────────────────────────────────────────
        score = (
            len(political_hits) * self.WEIGHT_POLITICAL
            + len(bias_hits) * self.WEIGHT_BIAS
            + len(emotional_hits) * self.WEIGHT_EMOTIONAL
            + len(uncertainty_hits) * self.WEIGHT_UNCERTAINTY
            + len(conflict_hits) * self.WEIGHT_CONFLICT
        )

        # Must have at least MIN_POLITICAL_HITS political keywords
        is_sensitive = (
            score >= self.score_threshold
            and len(political_hits) >= self.min_political_hits
        )

        # Build human-readable summary
        summary = self._build_summary(
            is_sensitive, score, political_hits, bias_hits,
            emotional_hits, uncertainty_hits, conflict_hits,
        )

        logger.debug(
            f"Sensitivity analysis: score={score:.1f}, "
            f"political={len(political_hits)}, bias={len(bias_hits)}, "
            f"emotional={len(emotional_hits)}, uncertainty={len(uncertainty_hits)}, "
            f"conflict={len(conflict_hits)}, sensitive={is_sensitive}"
        )

        return SensitivityResult(
            is_sensitive=is_sensitive,
            score=score,
            threshold=self.score_threshold,
            political_keywords_found=political_hits,
            bias_phrases_found=bias_hits,
            emotional_markers_found=emotional_hits,
            uncertainty_markers_found=uncertainty_hits,
            conflict_markers_found=conflict_hits,
            summary=summary,
        )

    # ── Internals ─────────────────────────────────────────────────────────

    @staticmethod
    def _find_keywords(text: str, keywords: set) -> List[str]:
        """Find keywords using word-boundary regex to avoid partial matches."""
        found = []
        for kw in keywords:
            # Use word boundaries so 'war' doesn't match 'warning'
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, text):
                found.append(kw)
        return sorted(found)

    @staticmethod
    def _find_phrases(text: str, phrases: List[str]) -> List[str]:
        """Find multi-word phrases via substring match (already specific enough)."""
        return sorted([p for p in phrases if p in text])

    @staticmethod
    def _build_summary(
        is_sensitive: bool,
        score: float,
        political: List[str],
        bias: List[str],
        emotional: List[str],
        uncertainty: List[str],
        conflict: List[str],
    ) -> str:
        """Build a human-readable summary of the analysis."""
        if not is_sensitive:
            return "Article does not exhibit significant political sensitivity."

        parts = [
            f"This article has been flagged as politically sensitive (score: {score:.1f})."
        ]
        if political:
            parts.append(f"Political topics detected: {', '.join(political[:5])}.")
        if bias:
            parts.append(f"Bias indicators: {', '.join(bias[:3])}.")
        if emotional:
            parts.append(f"Emotional language: {', '.join(emotional[:3])}.")
        if uncertainty:
            parts.append(f"Unverifiable claims: {', '.join(uncertainty[:3])}.")
        if conflict:
            parts.append(f"Conflicting viewpoints: {', '.join(conflict[:3])}.")
        parts.append(
            "A binary Real/Fake classification may not be appropriate for this content."
        )
        return " ".join(parts)
