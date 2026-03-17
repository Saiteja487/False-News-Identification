"""
Verification Sources Module.

Provides relevant fact-checking and verification sources for each
prediction so users can independently verify the classification.

Sources are selected based on:
  - The content topic (health, science, politics, tech, etc.)
  - The prediction label (REAL, FAKE, DISPUTED)
  - Key entities or subjects detected in the text
"""

import re
import logging
from typing import List, Dict, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ─── Source Database ──────────────────────────────────────────────────────────

@dataclass
class VerificationSource:
    """A single verification source with metadata."""
    name: str
    url: str
    description: str
    category: str       # 'fact-check', 'news-wire', 'domain-expert', 'tool'

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'url': self.url,
            'description': self.description,
            'category': self.category,
        }


# ── General fact-checking sites (always relevant) ────────────────────────────
GENERAL_FACTCHECK_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="Snopes",
        url="https://www.snopes.com",
        description="Oldest and largest online fact-checking site",
        category="fact-check",
    ),
    VerificationSource(
        name="PolitiFact",
        url="https://www.politifact.com",
        description="Pulitzer Prize-winning fact-checking project",
        category="fact-check",
    ),
    VerificationSource(
        name="FactCheck.org",
        url="https://www.factcheck.org",
        description="Nonpartisan fact-checking by the Annenberg Public Policy Center",
        category="fact-check",
    ),
    VerificationSource(
        name="Full Fact",
        url="https://fullfact.org",
        description="UK's independent fact-checking charity",
        category="fact-check",
    ),
]

# ── News wire / primary news agencies ────────────────────────────────────────
NEWS_WIRE_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="Reuters Fact Check",
        url="https://www.reuters.com/fact-check",
        description="Reuters dedicated fact-check vertical",
        category="news-wire",
    ),
    VerificationSource(
        name="AP News Fact Check",
        url="https://apnews.com/hub/ap-fact-check",
        description="Associated Press fact-checking hub",
        category="news-wire",
    ),
    VerificationSource(
        name="AFP Fact Check",
        url="https://factcheck.afp.com",
        description="Agence France-Presse global fact-checking network",
        category="news-wire",
    ),
]

# ── Verification tools ───────────────────────────────────────────────────────
TOOL_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="Google Fact Check Explorer",
        url="https://toolbox.google.com/factcheck/explorer",
        description="Search fact-checks published by verified organizations worldwide",
        category="tool",
    ),
    VerificationSource(
        name="Google Reverse Image Search",
        url="https://images.google.com",
        description="Verify if images have been reused or manipulated",
        category="tool",
    ),
]

# ── Topic-specific sources ───────────────────────────────────────────────────

HEALTH_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="WHO Myth Busters",
        url="https://www.who.int/emergencies/diseases/novel-coronavirus-2019/advice-for-public/myth-busters",
        description="World Health Organization official mythbusting page",
        category="domain-expert",
    ),
    VerificationSource(
        name="Health Feedback",
        url="https://healthfeedback.org",
        description="Network of scientists reviewing health claims in the media",
        category="domain-expert",
    ),
    VerificationSource(
        name="PubMed",
        url="https://pubmed.ncbi.nlm.nih.gov",
        description="US National Library of Medicine — search peer-reviewed medical research",
        category="domain-expert",
    ),
]

SCIENCE_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="Science Feedback",
        url="https://sciencefeedback.co",
        description="Scientists reviewing accuracy of science-related media claims",
        category="domain-expert",
    ),
    VerificationSource(
        name="Retraction Watch",
        url="https://retractionwatch.com",
        description="Tracks retractions of scientific papers",
        category="domain-expert",
    ),
]

POLITICS_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="PolitiFact",
        url="https://www.politifact.com",
        description="Rates the accuracy of political claims on a Truth-O-Meter",
        category="fact-check",
    ),
    VerificationSource(
        name="OpenSecrets",
        url="https://www.opensecrets.org",
        description="Nonpartisan research on money in US politics",
        category="domain-expert",
    ),
    VerificationSource(
        name="GovTrack",
        url="https://www.govtrack.us",
        description="Track US Congress legislation and voting records",
        category="domain-expert",
    ),
]

CLIMATE_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="Climate Feedback",
        url="https://climatefeedback.org",
        description="Scientists reviewing climate change coverage in the media",
        category="domain-expert",
    ),
    VerificationSource(
        name="NASA Climate",
        url="https://climate.nasa.gov",
        description="NASA's authoritative climate science data and evidence",
        category="domain-expert",
    ),
]

TECH_SOURCES: List[VerificationSource] = [
    VerificationSource(
        name="The Verge",
        url="https://www.theverge.com",
        description="Technology news and verified product/tech reporting",
        category="domain-expert",
    ),
    VerificationSource(
        name="Ars Technica",
        url="https://arstechnica.com",
        description="In-depth technology journalism with expert analysis",
        category="domain-expert",
    ),
]


# ─── Topic Detection Keywords ────────────────────────────────────────────────

TOPIC_KEYWORDS: Dict[str, List[str]] = {
    'health': [
        'health', 'medical', 'doctor', 'hospital', 'vaccine', 'virus',
        'disease', 'treatment', 'cure', 'symptom', 'pandemic', 'epidemic',
        'medicine', 'drug', 'pharmaceutical', 'clinical', 'patient',
        'cancer', 'diabetes', 'covid', 'corona', 'surgery', 'diagnosis',
        'nutrition', 'diet', 'exercise', 'mental health', 'therapy',
        'who', 'cdc', 'fda',
    ],
    'science': [
        'scientist', 'research', 'study', 'experiment', 'laboratory',
        'discovery', 'peer-reviewed', 'journal', 'hypothesis', 'data',
        'physics', 'chemistry', 'biology', 'space', 'nasa', 'quantum',
        'evolution', 'genome', 'dna', 'fossil', 'asteroid', 'telescope',
    ],
    'politics': [
        'election', 'vote', 'president', 'congress', 'senate',
        'parliament', 'legislation', 'democrat', 'republican', 'party',
        'campaign', 'governor', 'mayor', 'immigration', 'border',
        'policy', 'political', 'government', 'law', 'regulation',
        'conservative', 'liberal', 'protest', 'bill', 'executive order',
    ],
    'climate': [
        'climate', 'global warming', 'carbon', 'emission', 'greenhouse',
        'renewable', 'fossil fuel', 'sea level', 'temperature',
        'deforestation', 'biodiversity', 'pollution', 'ozone',
        'sustainability', 'clean energy', 'solar', 'wind power',
    ],
    'technology': [
        'technology', 'software', 'hardware', 'artificial intelligence',
        'ai', 'machine learning', 'algorithm', 'data', 'cyber',
        'blockchain', 'cryptocurrency', 'bitcoin', 'startup', 'app',
        'internet', 'social media', 'hack', 'privacy', '5g',
    ],
}


class VerificationSourceProvider:
    """
    Generates a curated list of verification sources for a given article.

    Usage:
        provider = VerificationSourceProvider()
        sources = provider.get_sources(text, prediction_label)
    """

    def __init__(self):
        pass

    def get_sources(
        self,
        text: str,
        prediction_label: str,
    ) -> Dict[str, Any]:
        """
        Return verification sources relevant to the article and its prediction.

        Args:
            text: The article text.
            prediction_label: 'REAL', 'FAKE', or 'DISPUTED'.

        Returns:
            Dict with 'sources' list and 'verification_note'.
        """
        text_lower = text.lower()
        detected_topics = self._detect_topics(text_lower)
        sources: List[VerificationSource] = []
        seen_names: set = set()

        def _add(src_list: List[VerificationSource]):
            for src in src_list:
                if src.name not in seen_names:
                    sources.append(src)
                    seen_names.add(src.name)

        # 1. Always include the Google Fact Check Explorer (best starting point)
        _add(TOOL_SOURCES)

        # 2. Always include top general fact-checkers
        _add(GENERAL_FACTCHECK_SOURCES[:3])  # Snopes, PolitiFact, FactCheck.org

        # 3. Add topic-specific sources
        if 'health' in detected_topics:
            _add(HEALTH_SOURCES)
        if 'science' in detected_topics:
            _add(SCIENCE_SOURCES)
        if 'politics' in detected_topics:
            _add(POLITICS_SOURCES)
        if 'climate' in detected_topics:
            _add(CLIMATE_SOURCES)
        if 'technology' in detected_topics:
            _add(TECH_SOURCES)

        # 4. Add news-wire fact-check verticals
        _add(NEWS_WIRE_SOURCES)

        # 5. Build a verification note based on the label
        verification_note = self._build_note(prediction_label, detected_topics)

        return {
            'sources': [s.to_dict() for s in sources],
            'detected_topics': detected_topics,
            'verification_note': verification_note,
        }

    # ── Internals ─────────────────────────────────────────────────────────────

    def _detect_topics(self, text_lower: str) -> List[str]:
        """Detect which content topics are present in the text."""
        found = []
        for topic, keywords in TOPIC_KEYWORDS.items():
            hits = sum(1 for kw in keywords if re.search(r'\b' + re.escape(kw) + r'\b', text_lower))
            # Require at least 2 keyword matches to flag a topic
            if hits >= 2:
                found.append(topic)
        return sorted(found)

    @staticmethod
    def _build_note(label: str, topics: List[str]) -> str:
        """Build a human-readable verification guidance note."""
        topic_str = ', '.join(topics) if topics else 'general news'

        if label == 'FAKE':
            return (
                f"This article was classified as FAKE. We strongly recommend verifying "
                f"the claims using the fact-checking sources below. The content relates "
                f"to: {topic_str}. Look for the same claims on established fact-checking "
                f"sites. If no reputable source confirms the claims, they are likely false."
            )
        elif label == 'REAL':
            return (
                f"This article was classified as REAL. For additional confidence, you can "
                f"cross-reference the claims with the sources below. The content relates "
                f"to: {topic_str}. Matching reports from wire services (Reuters, AP) "
                f"provide strong corroboration."
            )
        else:  # DISPUTED
            return (
                f"This article was flagged as DISPUTED due to political sensitivity or "
                f"ambiguity. The content relates to: {topic_str}. We recommend checking "
                f"multiple independent sources below before forming a conclusion. "
                f"Look for consensus across fact-checking organizations."
            )
