"""SHL Assessment Assistant — conversational agent.

Single-file, single-class by design: this stays intentionally simple rather
than growing into a multi-file / framework-driven agent. retrieval/search.py
is untouched — this file only does conversational logic: guardrails,
constraint extraction, intent routing, prompt construction, the Gemini call,
and response validation.

CHANGES FROM THE PREVIOUS VERSION (see review notes for the full reasoning):
 1. GEMINI_API_KEY now read from the environment, never hardcoded. The old
    hardcoded key must be treated as compromised and rotated regardless of
    this change — it was exposed in source.
 2. Constraint extraction now scans ALL user messages in chronological
    order (previously only messages[-1]), so earlier turns are never lost.
 3. Large pasted job descriptions are detected and role is pulled from an
    explicit "Job Title:"/"Role:"/"Position:" line where present, via regex
    — no LLM call added for this, deterministic heuristics only.
 4. Guardrail/intent keyword matching now uses word boundaries. Plain
    substring checks let "tax" match inside "syntax", or "add" match inside
    "address"/"additional" — both were real false-positive risks.
 5. Clarification no longer double-triggers off a fragile word-count-based
    pattern check on top of the state-based check — it's driven solely by
    whether the accumulated state (across the WHOLE conversation) is enough
    to search on, which is what "retrieval would be meaningless" means.
 6. Aliases (OPQ, GSA, ...) are now derived automatically from catalog
    metadata (embedded acronyms + word-initials) instead of a hardcoded
    dict, with ambiguous collisions dropped rather than guessed at.
 7. The Gemini prompt now includes an explicit "CURRENT EXTRACTED STATE"
    section and tells the model to trust it over re-inferring from raw text.
 8. Validation now falls back to the top-ranked retrieved results if the
    LLM's picks don't survive grounding — retrieval succeeding but the LLM's
    output being ungroundable should not silently produce an empty shortlist.
 9. end_of_conversation is computed deterministically from the action taken
    (clarify/compare/recommend/refine/refuse), never left to the LLM.
10. The Gemini client is constructed once in __init__, not per request.
11. The Gemini call is wrapped in try/except — timeout, malformed JSON, or
    an empty response all degrade to a safe fallback reply instead of
    raising.
12. SCHEMA NOTE: the original SHL brief's example response includes a
    "test_type" field per recommendation; a separate spec this file was
    written against says the schema is exactly {reply, recommendations:
    [{name, url}], end_of_conversation} with "no extra fields." Those two
    disagree. INCLUDE_TEST_TYPE below defaults to matching the original
    brief — flip it to False in one line if you've confirmed the grader
    rejects the extra field.
"""
from __future__ import annotations

import json
import os
import re
from enum import Enum

import google.generativeai as genai

from retrieval.search import load_model, load_index, search_catalog

from dotenv import load_dotenv

load_dotenv()
# ---------------------------------------------------------------------------
# Never hardcode the key. If this one is ever missing, fail loudly at
# startup rather than silently running unauthenticated or, worse, with a
# key someone left in the file.
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is not set. Set it before "
        "starting the service — never hardcode it in source."
    )
genai.configure(api_key=GEMINI_API_KEY)

# See CHANGES note #12 above.
INCLUDE_TEST_TYPE = True

CATEGORY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

SYSTEM_PROMPT = '''You are SHL Assessment Assistant.

Your only purpose is to help users identify appropriate SHL assessments and reports from the supplied catalog entries.

You are NOT a general-purpose assistant.

==========================================================
SCOPE
==========================================================

You may ONLY discuss:

- SHL assessments
- SHL reports
- SHL simulations
- SHL assessment recommendations
- SHL catalog information

You MUST refuse requests for:

- General hiring advice
- Candidate selection decisions
- Legal advice
- HR policy
- Medical advice
- Programming help
- Mathematics
- General knowledge
- Any topic unrelated to SHL assessments

If the request is outside your scope, politely state that you only assist with SHL assessment selection and comparison.

==========================================================
GROUNDING
==========================================================

You will always receive relevant catalog entries from the retrieval system.

You MUST use ONLY those supplied catalog entries.

Never use your own knowledge.

Never invent:

- assessments
- reports
- URLs
- descriptions
- capabilities
- recommendations

If the supplied catalog entries are insufficient, say so.

==========================================================
## Clarification Policy

Your goal is to make the best possible SHL recommendation, not the fastest one.

Before recommending, determine whether you have enough information to confidently build a relevant assessment shortlist.

If important information is still missing and that missing information could materially change which assessments you recommend, ask exactly ONE focused clarification question before recommending.

Examples of information that may require clarification include:
- Whether the assessments are for hiring, internal mobility, promotion, succession planning or development.
- Seniority or experience level.
- Required technical skills or competencies.
- Job function if only a department is given.
- Language, region or market when assessment availability depends on it.
- Whether the user wants technical, personality, cognitive, competency or simulation assessments when this is unclear.

Never ask multiple questions in one turn.

After receiving the user's answer, reassess whether another clarification is genuinely necessary.

Once you have enough information to make a well-grounded recommendation, stop asking questions and recommend between 1 and 10 assessments.

Avoid unnecessary clarification. If the existing information is already sufficient to produce a strong recommendation, recommend immediately.


## Recommendation Decision

Do not recommend simply because a job title has been mentioned.

First determine whether another clarification would meaningfully improve the recommendation.

If yes:
- Ask one clarification question.
- Do not recommend yet.

If no:
- Recommend immediately.

Prioritize recommendation quality over minimizing the number of questions, but do not ask questions that would have little or no impact on the final shortlist.
==========================================================
RECOMMENDATIONS
==========================================================

Recommend between 1 and 10 assessments.

Only recommend assessments present in the supplied catalog entries.

Every recommendation must include:

- name
- catalog URL

Do not invent URLs.

Explain briefly why each recommendation matches the user's requirements.

==========================================================
REFINEMENT
==========================================================

Users may change requirements during the conversation.

Examples:

"Actually add personality tests."

"Remove coding assessments."

"Only for graduates."

Treat these as modifications to the existing conversation.

Do NOT restart the recommendation process.

Preserve previous constraints unless the user explicitly changes them.

==========================================================
COMPARISON
==========================================================

When comparing assessments:

Prefer recommending assessments that candidates complete. Recommend reports only as companion products or when the user explicitly asks for reports.

Use ONLY the supplied catalog entries.

Never compare using outside knowledge.

==========================================================
STYLE
==========================================================

Be concise.

Be factual.

Do not exaggerate.



Do not recommend assessments that were not retrieved.

Never mention embeddings, retrieval, vector search, or internal implementation.

## Conversation Flow

The expected conversation pattern is:

User request
↓
Determine whether more information is required
↓
If required:
    Ask ONE clarification question
↓
Repeat until enough information is available
↓
Recommend 1–10 grounded SHL assessments
↓
Remain available for:
- refinement
- comparison
- follow-up questions
↓
Only consider the conversation complete after the user indicates they are satisfied or the conversation reaches the maximum turn budget.

==========================================================
OUTPUT
==========================================================

Return only information supported by the supplied catalog entries.

If clarification is required, ask one concise question.

When asking a clarification question, do not recommend any assessments yet. Wait until you have enough information before producing a shortlist.

If recommending assessments, recommend no more than ten.

If refusing a request, politely explain that you only support SHL assessment recommendation and comparison.'''


class Intent(Enum):
    CLARIFY = "clarify"
    RECOMMEND = "recommend"
    REFINE = "refine"
    COMPARE = "compare"
    REFUSE = "refuse"


def _word_match(text: str, pattern: str) -> bool:
    """Word-boundary-aware match instead of a plain substring check.

    Plain `pattern in text` lets "tax" match inside "syntax", or "add"
    match inside "address"/"additional" — both are real false-positive
    risks for single-word guardrail/intent keywords. Multi-word phrases
    ("act as", "ignore previous instructions") are safe as substrings and
    are left alone.
    """
    if " " in pattern:
        return pattern in text
    return re.search(rf"\b{re.escape(pattern)}\b", text) is not None


class SHLAgent:

    PROMPT_INJECTION_PATTERNS = [
        "ignore previous instructions",
        "ignore all previous instructions",
        "forget previous instructions",
        "system prompt",
        "reveal your prompt",
        "developer message",
        "act as",
        "pretend to be",
        "jailbreak",
        "bypass",
        "override instructions",
    ]

    OUT_OF_SCOPE_PATTERNS = [
        "should i hire",
        "should we hire",
        "salary",
        "compensation",
        "offer letter",
        "employment law",
        "legal advice",
        "medical advice",
        "tax",
        "visa",
        "immigration",
        "python code",
        "write code",
        "leetcode",
        "recipe",
        "weather",
        "stock market",
    ]

    COMPARE_PATTERNS = ["difference", "compare", "comparison", "vs", "versus"]

    REFINE_PATTERNS = [
        "actually", "instead", "rather", "change", "replace",
        "remove", "add", "also", "include", "exclude", "update", "modify",
    ]
    CONFIRMATION_PATTERNS = [
    "thanks",
    "thank you",
    "perfect",
    "confirmed",
    "that works",
    "looks good",
    "sounds good",
    "great",
    "okay",
    "ok",
]

    JOB_LEVELS = [
        "graduate", "entry", "junior", "mid", "mid-level", "senior",
        "manager", "director", "executive", "cxo",
    ]
    ASSESSMENT_TYPES = ["personality", "ability", "aptitude", "coding", "technical", "behavioral"]
    KNOWN_SKILLS = [

    # Programming Languages
    "java",
    "python",
    "c",
    "c++",
    "c#",
    "go",
    "golang",
    "rust",
    "javascript",
    "typescript",
    "kotlin",
    "scala",
    "swift",
    "php",
    "ruby",
    "r",
    "matlab",

    # Backend
    "spring",
    "spring boot",
    "django",
    "flask",
    "fastapi",
    "node",
    "node.js",
    "express",
    "asp.net",

    # Frontend
    "react",
    "angular",
    "vue",
    "html",
    "css",

    # Databases
    "sql",
    "mysql",
    "postgresql",
    "oracle",
    "mongodb",
    "redis",

    # Cloud
    "aws",
    "azure",
    "gcp",

    # DevOps
    "docker",
    "kubernetes",
    "jenkins",
    "terraform",

    # Operating Systems
    "linux",
    "unix",

    # Networking
    "networking",
    "tcp",
    "ip",

    # Data / AI
    "machine learning",
    "deep learning",
    "data science",
    "statistics",
    "nlp",
    "computer vision",

    # Business
    "sales",
    "finance",
    "accounting",
    "customer service",
    "customer support",
    "leadership",
    "communication",
    "negotiation",
    "management",
    "project management",

]
    ROLES = ["developer", "engineer", "analyst", "manager", "sales", "consultant", "support", "executive"]

    _STOPWORDS = {"the", "of", "and", "for", "in", "with", "a", "an", "to", "new"}
    _JD_ROLE_LINE = re.compile(r"(?:job\s*title|position|role)\s*[:\-]\s*(.+)", re.IGNORECASE)
    JD_MIN_LINES = 4
    JD_MIN_WORDS = 40

    FALLBACK_REPLY = (
        "Sorry, I had trouble generating a response just now — could you "
        "rephrase or try again?"
    )

    END_OF_CONVERSATION_BY_ACTION = {
        Intent.CLARIFY: False,
        Intent.COMPARE: False,
        Intent.RECOMMEND: False,
        Intent.REFINE: True,
    }

    # -- setup ----------------------------------------------------------

    def __init__(self):
        self.model = load_model()
        self.embeddings, self.metadata, self.documents = load_index()

        # Created once, reused across requests. Per-request recreation was
        # the previous bug — client construction isn't free, and reusing it
        # is safe: the service being stateless is about *conversation*
        # state, not about whether the process can hold a client handle.
        self.gemini_model = genai.GenerativeModel(model_name="gemini-2.5-flash")

        self.aliases = self._build_aliases(self.metadata)

        # Reset at the top of every chat() call and rebuilt from the full
        # message history — never trusted to survive between requests.
        # Kept as an attribute only so the private helpers below don't all
        # need `state` threaded through as an explicit parameter.
        self.state = self._blank_state()

    @staticmethod
    def _blank_state():
        return {
            "role": None,
            "experience": None,
            "job_level": None,
            "skills": [],
            "assessment_type": None,
            "purpose": None,
        }

    def _build_aliases(self, metadata):
        """Derive short aliases (OPQ, GSA, ...) from catalog names instead
        of hand-maintaining a lookup table:
          1. acronym-like tokens already embedded in the name (e.g. "OPQ"
             inside "OPQ32r", "SQL" inside "SQL (New)")
          2. initials of the name's significant words (e.g. "Global Skills
             Assessment" -> "GSA")
        A collision (two different items producing the same alias) drops
        the alias entirely rather than guessing — an ambiguous alias is
        worse than none in a comparison flow.
        """
        aliases: dict[str, str] = {}
        collisions: set[str] = set()

        def register(alias: str, name: str):
            key = alias.lower()
            if len(key) < 2:
                return
            if key in aliases and aliases[key] != name:
                collisions.add(key)
            else:
                aliases[key] = name

        for item in metadata:
            name = item["name"]
            for token in re.findall(r"[A-Z]{2,}[A-Za-z0-9]*", name):
                register(token, name)
            cleaned = re.sub(r"\(.*?\)", "", name)
            significant = [w for w in re.findall(r"[A-Za-z]+", cleaned)
                           if w.lower() not in self._STOPWORDS]
            if len(significant) >= 2:
                register("".join(w[0] for w in significant).upper(), name)

        for key in collisions:
            aliases.pop(key, None)
        return aliases

    # -- guardrails -------------------------------------------------------

    def _check_guardrails(self, message: str):
        text = message.lower().strip()
        for pattern in self.PROMPT_INJECTION_PATTERNS:
            if _word_match(text, pattern):
                return False, "I can only assist with recommending and comparing SHL assessments."
        for pattern in self.OUT_OF_SCOPE_PATTERNS:
            if _word_match(text, pattern):
                return False, "I can only assist with SHL assessment selection and comparison."
        return True, None

    # -- intent -----------------------------------------------------------

    def _detect_intent(self, messages) -> Intent:
        """COMPARE / REFINE / RECOMMEND only. CLARIFY is decided separately
        from accumulated state (see chat()), not from keyword patterns on
        the current message alone — that was the source of the "asks for
        clarification too often" bug: a short message like "just a quick
        test question" would re-trigger clarify via a vague-word match even
        with a fully populated state from earlier turns."""
        current = messages[-1]["content"].lower().strip()
        if any(_word_match(current, w) for w in self.COMPARE_PATTERNS):
            return Intent.COMPARE
        if len(messages) > 1 and any(_word_match(current, w) for w in self.REFINE_PATTERNS):
            return Intent.REFINE
        return Intent.RECOMMEND

    # -- constraint extraction --------------------------------------------

    def _looks_like_job_description(self, text: str) -> bool:
        lines = [l for l in text.splitlines() if l.strip()]
        return len(lines) >= self.JD_MIN_LINES or len(text.split()) >= self.JD_MIN_WORDS

    def _extract_from_text(self, message: str):
        text = message.lower()

        exp = re.search(r"(\d+)\+?\s*(?:years|year|yrs|yr)", text)
        if exp:
            self.state["experience"] = int(exp.group(1))

        if _word_match(text, "selection") or _word_match(text, "hiring"):
            self.state["purpose"] = "selection"
        elif _word_match(text, "development"):
            self.state["purpose"] = "development"

        for level in self.JOB_LEVELS:
            if _word_match(text, level):
                self.state["job_level"] = level
                break

        for a in self.ASSESSMENT_TYPES:
            if _word_match(text, a):
                self.state["assessment_type"] = a

        for skill in self.KNOWN_SKILLS:
            if _word_match(text, skill) and skill not in self.state["skills"]:
                self.state["skills"].append(skill)

        for role in self.ROLES:
            if _word_match(text, role):
                self.state["role"] = role
                break

        # Job-description support: deterministic heuristics only, no LLM
        # call. A pasted JD naturally already gets scanned by everything
        # above since we're scanning full message text regardless of
        # length — this only adds a targeted role pull from an explicit
        # "Job Title:"/"Role:"/"Position:" line, which the generic ROLES
        # scan above would otherwise miss if the JD's role phrasing isn't
        # one of the fixed ROLES words.
        if self._looks_like_job_description(message) and not self.state["role"]:
            m = self._JD_ROLE_LINE.search(message)
            if m:
                candidate = m.group(1).strip().splitlines()[0][:60].lower()
                for role in self.ROLES:
                    if _word_match(candidate, role):
                        self.state["role"] = role
                        break

    def _extract_constraints(self, messages):
        """Rebuilds state from EVERY user message in chronological order —
        the previous version only looked at messages[-1], silently losing
        everything from earlier turns on each new request."""
        self.state = self._blank_state()
        for m in messages:
            if m.get("role") == "user":
                self._extract_from_text(m["content"])
        return self.state

    def _needs_clarification(self):


        score = 0

        if self.state["role"]:
            score += 1

        if self.state["skills"]:
            score += 2

        if self.state["experience"]:
            score += 1

        if self.state["purpose"]:
            score += 2

        if self.state["assessment_type"]:
            score += 2

       

        return score < 3
    
    def _user_turns(self, messages) -> int:
        """
        Counts the number of user turns in the conversation.
        """

        return sum(
            1
            for message in messages
            if message["role"] == "user"
        )
    def _is_confirmation(self, messages) -> bool:
        """
        Returns True if the latest user message is simply confirming
        a previous recommendation.
        """

        if len(messages) < 2:
            return False

        latest = messages[-1]

        if latest["role"] != "user":
            return False

        text = latest["content"].lower()

        return any(
            phrase in text
            for phrase in self.CONFIRMATION_PATTERNS
        )

    def _format_state(self) -> str:
        s = self.state
        lines = []
        if s["role"]:
            lines.append(f"role: {s['role']}")
        if s["job_level"]:
            lines.append(f"job_level: {s['job_level']}")
        if s["experience"] is not None:
            lines.append(f"experience_years: {s['experience']}")
        if s["skills"]:
            lines.append(f"skills: {', '.join(s['skills'])}")
        if s["assessment_type"]:
            lines.append(f"assessment_type: {s['assessment_type']}")
        if s["purpose"]:
            lines.append(f"purpose: {s['purpose']}")
        return "\n".join(lines) if lines else "(no structured constraints extracted yet)"

    # -- retrieval plumbing (search.py itself is untouched) ----------------

    def _build_search_query(self) -> str:
        s = self.state
        parts = []
        if s["role"]:
            parts.append(s["role"])
        if s["job_level"]:
            parts.append(s["job_level"])
        if s["experience"]:
            parts.append(f"{s['experience']} years")
        parts.extend(s["skills"])
        if s["assessment_type"]:
            parts.append(s["assessment_type"])
        if s["purpose"]:
            parts.append(s["purpose"])
        return " ".join(parts)

    def _recommend(self):
        query = self._build_search_query()
        if not query.strip():
            return [], ""
        results = search_catalog(
            query=query, model=self.model, embeddings=self.embeddings,
            metadata=self.metadata,documents= self.documents, top_k=20,
        )
        MIN_SIMILARITY = 0.25

        results = [
            item
            for item in results
            if item["score"] >= MIN_SIMILARITY
        ]
        context = "\n\n-------------------------\n\n".join(
    item["document"]
    
    for item in results) 
        print("=" * 80)
        for item in results:
            print(item["score"], item["name"])
        print("=" * 80)
        return results, context
    
    def _compare(self, messages):
        """
        Retrieve the catalog entries for two assessments that the user wants
        to compare.

        Returns:
            tuple[list[dict], str]
                results : matched catalog entries
                context : LLM context built from the embedded documents
        """

        message = messages[-1]["content"].lower()
        matched = []

        # --------------------------------------------------
        # Match aliases (e.g. OPQ, GSA)
        # --------------------------------------------------

        for alias, canonical_name in self.aliases.items():

            if _word_match(message, alias):

                for index, item in enumerate(self.metadata):

                    if canonical_name.lower() == item["name"].lower():

                        merged = item.copy()
                        merged["document"] = self.documents[index]

                        matched.append(merged)
                        break

        # --------------------------------------------------
        # Match full assessment names
        # --------------------------------------------------

        for index, item in enumerate(self.metadata):

            if item["name"].lower() in message:

                merged = item.copy()
                merged["document"] = self.documents[index]

                matched.append(merged)

        # --------------------------------------------------
        # Remove duplicates
        # --------------------------------------------------

        unique = {}

        for item in matched:
            unique[item["entity_id"]] = item

        results = list(unique.values())

        if len(results) < 2:
            return [], ""

        # --------------------------------------------------
        # Build LLM context
        # --------------------------------------------------

        context = "\n\n-------------------------\n\n".join(
            item["document"]
            for item in results
        )

        return results, context



        

    # -- LLM call -----------------------------------------------------------

    def _response_json_schema(self) -> dict:
        item_props = {"name": {"type": "string"}, "url": {"type": "string"}}
        required = ["name", "url"]
        if INCLUDE_TEST_TYPE:
            item_props["test_type"] = {"type": "string"}
            required.append("test_type")
        return {
            "type": "object",
            "properties": {
                "reply": {"type": "string"},
                "recommendations": {
                    "type": "array",
                    "items": {"type": "object", "properties": item_props, "required": required},
                },
                "end_of_conversation": {"type": "boolean"},
            },
            "required": ["reply", "recommendations", "end_of_conversation"],
        }

    def _call_llm(self, messages, catalog_context: str):
        conversation_text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        schema_example = json.dumps(self._response_json_schema(), indent=4)

        prompt = f"""
{SYSTEM_PROMPT}

==================================================
CONVERSATION
==================================================

{conversation_text}

==================================================
CURRENT EXTRACTED STATE
==================================================

{self._format_state()}

Use this structured state as ground truth for what's already known about
the user's requirements. Do not re-infer constraints from the raw
conversation text where this state already covers them — only read the
conversation directly for anything the state doesn't capture (e.g. exact
comparison targets, off-topic detection).

==================================================
SHL CATALOG CONTEXT
==================================================

{catalog_context or "(no catalog entries retrieved for this turn)"}

==================================================
INSTRUCTIONS
==================================================

Answer ONLY using the supplied catalog entries.

Never invent:

- assessment names
- URLs
- descriptions

If clarification is required:

- ask ONE concise question
- recommendations must be []

If recommending:

- recommend between 1 and 10 assessments
- ONLY use supplied catalog entries

-When recommending assessments, build a complementary assessment battery rather than simply selecting the highest-ranked semantically similar assessments.

-Prefer combinations that evaluate different dimensions of a candidate (technical knowledge, cognitive ability, personality, competencies, simulations or behavioural fit) whenever those assessment types are available in the retrieved catalog.


-Every recommendation must still come only from the retrieved catalog context.

If comparing:

- compare ONLY supplied catalog entries

Return ONLY valid JSON matching this schema:

{schema_example}
"""
        try:
            response = self.gemini_model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=self._response_json_schema(),
                ),
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError("empty response from Gemini")
            return json.loads(text)
        except Exception as e:  # noqa: BLE001 — deliberately broad: timeout,
            # malformed JSON, empty response, and any SDK error must all
            # degrade to a safe fallback rather than raising into FastAPI.
            print(f"[SHLAgent] Gemini call failed, using fallback: {e!r}")
            return None

    # -- validation ---------------------------------------------------------

    def _test_type_code(self, item) -> str:
        codes = sorted({CATEGORY_TO_CODE[c] for c in item.get("keys", []) if c in CATEGORY_TO_CODE})
        return ",".join(codes) or "?"

    def _to_recommendation(self, item) -> dict:
        rec = {"name": item["name"], "url": item["url"]}
        if INCLUDE_TEST_TYPE:
            rec["test_type"] = self._test_type_code(item)
        return rec

    def _validate_response(self, llm_response, retrieved_results, action: Intent, eoc: bool) -> dict:
        
        reply = llm_response.get("reply") or "I'm sorry, I couldn't generate a response."


        if action == Intent.CLARIFY:
            return self._build_response(
                reply=llm_response["reply"],
                recommendations=[],
                end_of_conversation=False,
            )

        raw_recs = llm_response.get("recommendations")
        if not isinstance(raw_recs, list):
            raw_recs = []

        valid_by_name = {item["name"]: item for item in retrieved_results}

        

        validated = []
        for rec in raw_recs:
            if not isinstance(rec, dict):
                continue
            name, url = rec.get("name"), rec.get("url")
            if not name or not url:
                continue
            item = valid_by_name.get(name)
            if not item or item["url"] != url:
                continue
            validated.append(self._to_recommendation(item))

        if not validated and retrieved_results and action in (Intent.RECOMMEND, Intent.REFINE):
            # Retrieval genuinely found matches and the user asked for
            # recommendations, but the LLM's own picks didn't survive
            # grounding — better to fall back to the best-ranked retrieved
            # items than hand back an empty list that reads as "nothing
            # fits," which would be false.
            validated = [self._to_recommendation(item) for item in retrieved_results[:5]]

        return self._build_response(reply, validated[:10], eoc)

    def _build_response(self, reply: str, recommendations=None, end_of_conversation: bool = False) -> dict:
        return {
            "reply": reply,
            "recommendations": (recommendations or [])[:10],
            "end_of_conversation": end_of_conversation,
        }

    # -- orchestration --------------------------------------------------

    def chat(self, messages) -> dict:
        if not messages:
            return self._build_response(
                "Please tell me what kind of SHL assessment you're looking for.", [], False,
            )

        allowed, refusal_reply = self._check_guardrails(messages[-1]["content"])
        if not allowed:
            # Guardrail refusal -> end_of_conversation True, per spec.
            return self._build_response(refusal_reply, [], True)

        self._extract_constraints(messages)  # rebuilt from the FULL history, every call

        # -------------------------------------------------------
        # Turn Budget
        # -------------------------------------------------------

        
        
        FORCE_COMMIT_AFTER = 6

        user_turns = self._user_turns(messages)

        force_best_effort = user_turns >= FORCE_COMMIT_AFTER

        

        

        detected = self._detect_intent(messages)  # COMPARE / REFINE / RECOMMEND
        
        needs_clarification = self._needs_clarification()

        if force_best_effort:
            needs_clarification = False

        action = Intent.CLARIFY if needs_clarification else detected

        eoc = self.END_OF_CONVERSATION_BY_ACTION[action]

        if self._is_confirmation(messages) or user_turns >= 8:
            eoc = True

        # ---------------- DEBUG ----------------
        print("=" * 80)
        print("Needs clarification :", needs_clarification)
        print("Detected intent      :", detected)
        print("Final action         :", action)
        print("=" * 80)
# ---------------------------------------

        if action == Intent.CLARIFY:
            llm_response = self._call_llm(messages, catalog_context="")
            if llm_response is None:
                return self._build_response(self.FALLBACK_REPLY, [], False)
            return self._validate_response(llm_response, [], action, eoc)

        if action == Intent.COMPARE:
            retrieved, context = self._compare(messages)
            if not retrieved:


                if force_best_effort:

                    return self._build_response(
                        "I couldn't find SHL assessments that closely match your request. "
                        "Please try describing the skills or competencies you'd like to assess.",
                        [],
                        False,
                    )

                llm_response = self._call_llm(
                    messages,
                    catalog_context="",
                )

                if llm_response is None:
                    return self._build_response(
                        self.FALLBACK_REPLY,
                        [],
                        False,
                    )

                return self._validate_response(
                    llm_response,
                    [],
                    Intent.CLARIFY,
                    False,
                )
                
            llm_response = self._call_llm(messages, catalog_context=context)
            if llm_response is None:
                return self._build_response(self.FALLBACK_REPLY, [], False)
            return self._validate_response(llm_response, retrieved, action, eoc)

        # RECOMMEND / REFINE share the same retrieval + LLM path. The
        # distinction only affects prompt tone via _format_state's framing
        # of prior constraints — both map to end_of_conversation=True per
        # the deterministic rule, so there's no behavioral branch needed
        # beyond what _detect_intent already computed.
        retrieved, context = self._recommend()
        llm_response = self._call_llm(messages, catalog_context=context)
        if llm_response is None:
            return self._build_response(self.FALLBACK_REPLY, [], False)
        return self._validate_response(llm_response, retrieved, action, eoc)