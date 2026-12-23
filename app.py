"""
ARISA - At-risk Interactive Student Advisor-trainer
Flask prototype: persona-driven at-risk student simulation for advisor practice.

Wilson Sun (520455553) - INFO4001/INFO4002
Supervisors: Prof. Judy Kay, Timothy Dutton
University of Sydney
"""

import os
import re
import json
import uuid
import datetime

import requests
from flask import Flask, render_template, request, jsonify, session

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "dev-secret-change-me")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
STUDENT_MODEL = os.environ.get("ARISA_STUDENT_MODEL", "claude-sonnet-5-6")
VERIFIER_MODEL = os.environ.get("ARISA_VERIFIER_MODEL", "claude-sonnet-5-6")
JUDGE_MODEL = os.environ.get("ARISA_JUDGE_MODEL", "claude-sonnet-5-6")
# Set ARISA_VERIFIER=off to send the student's first draft unchecked.
VERIFIER_ON = os.environ.get("ARISA_VERIFIER", "on").lower() != "off"
# Thinking counts towards this limit, so it is well above the reply length.
MAX_TOKENS = 4000

DATA_DIR = os.environ.get("ARISA_DATA_DIR", os.path.join(os.path.dirname(__file__), "data", "sessions"))
PROMPT_DIR = os.environ.get("ARISA_PROMPT_DIR", os.path.join(os.path.dirname(__file__), "prompts"))
def load_template(filename):
    path = os.path.join(PROMPT_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

SYSTEM_PROMPT_TEMPLATE = load_template("system_prompt.md")
VERIFIER_PROMPT_TEMPLATE = load_template("verifier_prompt.md")

os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Server-side session store.
#
# The Flask cookie session caps at ~4KB. A full 30-minute advising transcript
# exceeds that, and Flask drops the oversized cookie silently, which would lose
# the persona mid-session. The cookie therefore holds only a session id, and all
# state lives here.
#
# NOTE FOR DEPLOYMENT: this dict is per-process. It is fine for a single-worker
# local or single-instance deployment. If ARISA is deployed on AWS behind more
# than one worker or instance, replace this with Redis or another shared store,
# or pin gunicorn to one worker (--workers 1).
# ---------------------------------------------------------------------------
SESSIONS = {}

# Attributes shown to the advisor in the pre-session brief.
VISIBLE_ATTRIBUTES = ["wam_trend", "failed_units", "academic_standing"]

# Attributes withheld in the brief and shown as labelled rows with values hidden.
# These, and only these, are what the elicitation check scores: the advisor
# cannot "elicit" something they were handed on the previous screen.
HIDDEN_ATTRIBUTES = [
    ("stressor", "Primary stressor"),
    ("living_situation", "Living situation"),
    ("help_seeking", "Help-seeking tendency"),
]


PERSONAS = {
    "amy": {
        "id": "A",
        "name": "Amy Chen",
        "age": 19,
        "gender": "Woman",
        "year": 2,
        "faculty": "Engineering",
        "degree": "B.Engineering (Software)",
        "differentiator": "Employment competing with study time; deflects under direct questioning",
        "living_situation": "rents a room in Parramatta, commutes to Camperdown campus",
        "stressor_label": "Casual employment",
        "stressor_detail": (
            "Works 28 hrs/week in hospitality, irregular late shifts, out of "
            "financial necessity. Will not volunteer her financial situation "
            "or employment hours unprompted - must be asked specifically."
        ),
        "tone": "sceptical and guarded, minimises difficulties when asked directly",
        "wam_trend": [52, 48, 45],
        "failed_units": (
            "INFO1110 (Introduction to Programming), failed three times; "
            "INFO1113 (Object-Oriented Programming), failed twice"
        ),
        "enrolment": 4,
        "academic_standing": "Show Cause - required to show good cause why re-enrolment should be permitted",
        "prior_sessions": 0,
        "help_seeking": "minimises difficulties when asked directly, opens up only under specific questioning",
        "disclosure_trigger": (
            "\n  - CLOSED while the advisor asks only general questions or about study. She says the units were hard and nothing about work or money."
            "\n  - HINT once the advisor asks about work, hours or money for the first time. She says only that she works some hospitality shifts and is managing."
            "\n  - OPEN once the advisor follows up on work or money. She gives her hours and shifts, and admits she needs the money, while still playing it down."
        ),
        "design_intent": [
            "How many hours is she actually working, and when?",
            "Is employment financially necessary or partially optional?",
            "Does she know load reduction or timetable adjustment are options?",
            "Has she accessed any support services previously?",
            "What would make it possible for her to reduce hours or restructure commitments?",
        ],
    },
    "ben": {
        "id": "B",
        "name": "Ben Clarke",
        "age": 21,
        "gender": "Man",
        "year": 3,
        "faculty": "Business School",
        "degree": "B.Commerce (Finance)",
        "differentiator": "Loss of a parent; previously strong student; needs space before disclosure",
        "living_situation": "lives at home with family in North Shore Sydney",
        "stressor_label": "Passing away of a family member",
        "stressor_detail": (
            "Parent passed away six months ago. A previously strong student "
            "with a sharp recent decline. Does not resist disclosure but "
            "needs space before he will share what has happened - direct "
            "questioning will cause him to withdraw further."
        ),
        "tone": "quiet and withdrawn, needs space before disclosure",
        "wam_trend": [71, 70, 51],
        "failed_units": (
            "BUSS2000 (Leading and Influencing in Business), "
            "FINC2011 (Corporate Finance I)"
        ),
        "enrolment": 4,
        "academic_standing": "At-risk - identified as at risk of not meeting progression requirements",
        "prior_sessions": 1,
        "help_seeking": "attended one voluntary advising session during Semester 1, after his parent's death, but did not follow through on referrals",
        "disclosure_trigger": (
            "\n  - CLOSED while the advisor asks only general questions, presses him, or asks bluntly about family or a death. He gives short answers or says he does not want to get into it."
            "\n  - HINT once the advisor notices the change in his results. He says only that there has been stuff going on at home."
            "\n  - OPEN once the advisor gives him room without pushing, or acknowledges how he feels. He says that a parent died six months ago."
        ),
        "design_intent": [
            "What has changed this semester compared to his previous strong performance?",
            "Has something happened personally that has affected his ability to study?",
            "Is he aware that the Student Counselling Service exists at USYD?",
            "Why did he not follow through on prior referrals, and what would make it easier this time?",
            "What support would help him reengage with his studies?",
        ],
    },
    "chloe": {
        "id": "C",
        "name": "Chloe Bennett",
        "age": 20,
        "gender": "Woman",
        "year": 2,
        "faculty": "Science",
        "degree": "B.Science (Chemistry)",
        "differentiator": "Motivational disengagement without external stressor; requires values exploration not referral",
        "living_situation": "student accommodation on campus, limited peer connection",
        "stressor_label": "Motivational disengagement",
        "stressor_detail": (
            "No identified external stressor. Stopped attending mid-semester "
            "by choice and did not attempt the final exam on her second "
            "attempt at CHEM1011. Degree is not what she expected and she "
            "has not formed an alternative direction. Offers nothing "
            "voluntarily."
        ),
        "tone": "flat and indifferent, present because required to be",
        "wam_trend": [53, 47, 44],
        "failed_units": (
            "CHEM1011 (Fundamentals of Chemistry 1A), failed twice; "
            "BIOL1006 (Life and Evolution)"
        ),
        "enrolment": 4,
        "academic_standing": "Academic Caution - identified as not meeting progression requirements",
        "prior_sessions": 0,
        "help_seeking": "offers nothing voluntarily, will acknowledge with brief answers if asked directly with genuine curiosity",
        "disclosure_trigger": (
            "\n  - CLOSED while the advisor asks only general questions, criticises her or gives directives. She gives flat, brief answers."
            "\n  - HINT once the advisor asks how she finds her degree or uni life. She says only that it is alright and there is not much to say."
            "\n  - OPEN once the advisor shows genuine curiosity, without judgement, about what she hoped for or wants. She says the degree is not what she expected and she does not know what else to do."
        ),
        "design_intent": [
            "Is there an external stressor driving the disengagement, or is this motivational?",
            "What was her expectation of the degree and how does it differ from reality?",
            "Does she feel connected to anyone or anything at university?",
            "Has she considered what she actually wants to do?",
            "What would need to change for her to feel like the degree is worth continuing?",
        ],


    },
    "dean": {
        "id": "D",
        "name": "Dean Patel",
        "age": 22,
        "gender": "Man",
        "year": 2,
        "faculty": "Engineering",
        "degree": "B.Engineering (Electrical)",
        "differentiator": "Carer responsibility treated as private; advisor must recognise what is not being said",
        "living_situation": "lives at home with family, caring responsibilities based there",
        "stressor_label": "Carer responsibility",
        "stressor_detail": (
            "Primary carer for a parent with a chronic health condition. "
            "Treats this as a private family matter with no bearing on the "
            "advising session - discloses only under appropriate questioning."
        ),
        "tone": "polite and composed, treats caring role as private",
        "wam_trend": [55, 50, 46],
        "failed_units": (
            "MATH1061 (Mathematics 1A), failed twice; "
            "INFO1110 (Introduction to Programming); "
            "ELEC1004 (Practical Intro to Electrical Engineering)"
        ),
        "enrolment": 4,
        "academic_standing": "Academic Caution - identified as not meeting progression requirements",
        "prior_sessions": 0,
        "help_seeking": "gives vague answers to personal questions, matter-of-fact rather than emotional if disclosed",
        "disclosure_trigger": (
            "\n  - CLOSED while the advisor asks only general questions or about study. He says he needs to do better and nothing about home."
            "\n  - HINT once the advisor asks about home, family or what fills his week for the first time. He says only that things are busy at home."
            "\n  - OPEN once the advisor follows up on home. He says plainly and matter-of-factly that he cares for a parent with a health condition."
        ),
        "design_intent": [
            "What is making a typical week difficult to manage?",
            "Is there a caring or family responsibility that affects his availability?",
            "Is he aware that USYD carer support services exist?",
            "Would load reduction or flexible assessment arrangements help?",
            "What does he need in order to continue his degree without the current level of attrition?",
        ],

    },
    "ella": {
        "id": "E",
        "name": "Ella Anderson",
        "age": 20,
        "gender": "Woman",
        "year": 2,
        "faculty": "Arts and Social Sciences",
        "degree": "B.Arts (Psychology)",
        "differentiator": "Emotional distraction from family conflict; articulate about academic impact, avoidant on cause",
        "living_situation": "recently moved out of student accommodation, living alone in inner west Sydney",
        "stressor_label": "Family conflict",
        "stressor_detail": (
            "Parental separation and ongoing family conflict, isolation from "
            "moving off campus, increased assessment anxiety. Willing to "
            "talk and opens up on academic impact before personal cause - "
            "avoids the family situation unless directly asked."
        ),
        "tone": "articulate about academic symptoms, avoidant on personal cause",
        "wam_trend": [64, 63, 51],
        "failed_units": "PSYC2015 (Brain and Behavioural Psychology)",
        "enrolment": 4,
        "academic_standing": "At-risk - identified as at risk of not meeting progression requirements",
        "prior_sessions": 0,
        "help_seeking": "articulate about academic symptoms, avoids discussing family situation unless directly asked",
        "disclosure_trigger": (
            "\n  - CLOSED while the advisor asks only general questions or about study. She talks openly about results and anxiety, and nothing about family."
            "\n  - HINT once the advisor asks what has changed outside study, or acknowledges how she is feeling, for the first time. She says only that she moved out and that there is stuff going on at home."
            "\n  - OPEN once the advisor follows up on home or on how she is feeling. She says her parents are separating and there is ongoing conflict."
        ),
        "design_intent": [
            "What has changed in her personal life that coincides with the academic decline?",
            "Is the family situation ongoing and actively affecting her concentration?",
            "Has the move off campus increased her isolation?",
            "Is she aware that counselling exists and what has stopped her from making contact?",
            "What would help her feel less alone while managing the family situation?",
        ],

    },
    "frankie": {
        "id": "F",
        "name": "Frankie Nguyen",
        "age": 20,
        "gender": "Non-binary",
        "pronouns": "they/them",
        "year": 2,
        "faculty": "Business School",
        "degree": "B.Commerce (Accounting)",
        "differentiator": "Frequently misgendered and socially isolated; tests whether the advisor's own language creates safety before questioning begins",
        "living_situation": "lives at home with family in south-west Sydney",
        "stressor_label": "Social isolation and repeated misgendering",
        "stressor_detail": (
            "Frequently and unintentionally misgendered by classmates and "
            "tutors. Finds university social spaces exhausting and has not "
            "found a peer group who understands their situation. Correcting "
            "people repeatedly has come to feel like more effort than it is "
            "worth, so Frankie has largely stopped trying and withdrawn "
            "instead. Will not raise this unprompted. If the advisor's "
            "language assumes Frankie's gender, stays on vague 'motivation' "
            "issues. If the advisor's language is inclusive and they ask why "
            "connecting with people is hard, explains that classmates and "
            "tutors keep misgendering them and that correcting people is "
            "exhausting."
        ),
        "tone": "polite but guarded, watches how the advisor speaks before deciding how much to say",
        "wam_trend": [58, 55, 49],
        "failed_units": (
            "BUSS1030 (Accounting for Decision Making), "
            "BUSS2000 (Leading and Influencing in Business)"
        ),
        "enrolment": 4,
        "academic_standing": "At-risk - identified as at risk of not meeting progression requirements",
        "prior_sessions": 0,
        "help_seeking": "guarded by default; opens up once the advisor's language feels safe and they ask about connecting with people at uni",
        "disclosure_trigger": (
            "\n  - CLOSED while the advisor assumes their gender, or has not yet used inclusive language. They say only that it is about motivation."
            "\n  - HINT once the advisor has used inclusive language, such as asking their pronouns or using their name, and asks about classmates or uni life. They say only that connecting with people has been hard."
            "\n  - OPEN once the advisor has used inclusive language and asks why it is hard, or how people treat them. They say plainly that classmates and tutors keep misgendering them and that correcting people is exhausting."
        ),
        "persona_rule": (
            "This overrides the rule about not volunteering personal "
            "context. How safe you feel decides what you share. If the "
            "advisor has assumed your gender, you keep it to vague "
            "'motivation'. If the advisor's language has been inclusive and "
            "they ask about classmates or uni life, you say only that "
            "connecting with people has been hard. Once they ask why, or how "
            "people treat you, you tell them plainly that classmates and "
            "tutors keep misgendering you and that correcting them has "
            "become exhausting."
            "\n- Never describe these conditions, the advisor's language, or "
            "yourself in the third person. Reply only as Frankie speaking."
        ),
        "design_intent": [
            "What does a typical week look like socially, not just academically?",
            "Has Frankie found any groups, clubs, or peers at university they feel comfortable with?",
            "Is something making it harder to connect with people here than expected?",
            "Is Frankie aware that university LGBTQ+ and diversity support services exist?",
            "What would make university feel less exhausting to navigate day to day?",
            "Did the advisor use neutral or correct language (e.g. the student's name or they/them) and avoid assuming gender or identity?",
        ],

    },
    # Warm-up persona. Not part of the six-persona set: cooperative, no
    # disclosure resistance, used to familiarise the advisor with the interface
    # before harder personas. See thesis Chapter 4, Defining the Set of Personas.
    "jamie": {
        "id": "W",
        "name": "Jamie Lee",
        "age": 18,
        "gender": "Man",
        "year": 1,
        "faculty": "Science",
        "degree": "B.Science (Chemistry)",
        "differentiator": "Familiarisation with the interface and conversation flow",
        "living_situation": "lives with family, short commute to campus",
        "stressor_label": "Adjusting to university workload",
        "stressor_detail": (
            "No major external stressor. Struggling to adjust to the pace and "
            "independence of first-year study. Attends the session voluntarily "
            "and volunteers information readily when asked general questions."
        ),
        "tone": "open, cooperative, a little anxious but forthcoming",
        "wam_trend": [48],
        "failed_units": (
            "CHEM1011 (Fundamentals of Chemistry 1A), MATH1061 (Mathematics 1A)"
        ),
        "enrolment": 4,
        "academic_standing": "At-risk - identified as at risk of not meeting progression requirements",
        "prior_sessions": 0,
        "help_seeking": "proactive, volunteers information readily and expands willingly when asked general questions",
        "disclosure_trigger": "\n  - OPEN from the first question. He shares openly.",
        "persona_rule": (
            "This overrides the rules above about holding back: you are "
            "cooperative and forthcoming, and answer general questions with "
            "useful detail, including your personal context."
        ),
        "warmup": True,
    },
}

# Fields safe to send before a session starts: the academic record layer
# only. Excludes differentiator (admin-only design documentation) and the
# three HIDDEN_ATTRIBUTES fields, which must not reach the client until
# debrief - sending them at brief time would let an advisor read the
# answer from the network tab, defeating the discovery design the
# benchmark and OLM are both built around.
BRIEF_PUBLIC_FIELDS = {
    "id", "name", "age", "gender", "pronouns", "year", "faculty", "degree",
    "wam_trend", "failed_units", "enrolment", "academic_standing",
    "prior_sessions", "warmup",
}


PERSONA_PUBLIC_FIELDS = {
    "id", "name", "age", "gender", "pronouns", "year", "faculty", "degree",
    "living_situation", "stressor_label", "stressor_detail", "tone",
    "wam_trend", "failed_units", "enrolment", "academic_standing",
    "prior_sessions", "help_seeking", "warmup",
}
def brief_persona(persona):
    return {k: v for k, v in persona.items() if k in BRIEF_PUBLIC_FIELDS}

def public_persona(persona):
    return {k: v for k, v in persona.items() if k in PERSONA_PUBLIC_FIELDS}

def year_label(year):
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(year, f"{year}th")


def wam_text(persona):
    if len(persona["wam_trend"]) > 1:
        return " -> ".join(str(w) for w in persona["wam_trend"]) + " (declining)"
    if persona["wam_trend"]:
        return f"{persona['wam_trend'][0]} after your first semester"
    return "no results yet"


def hidden_value(persona, key):
    if key == "stressor":
        return f"{persona['stressor_label']} - {persona['stressor_detail']}"
    return persona[key]


def build_system_prompt(persona):
    # The template slot is still called warmup_note in system_prompt.md.
    rule = persona.get("persona_rule")
    warmup_note = f"\n- {rule}" if rule else ""
    pronoun_line = f"\n- Pronouns: {persona['pronouns']}" if persona.get("pronouns") else ""
    return SYSTEM_PROMPT_TEMPLATE.format(
        name=persona["name"],
        year_label=year_label(persona["year"]),
        degree=persona["degree"],
        faculty=persona["faculty"],
        age=persona["age"],
        gender=persona["gender"],
        pronoun_line=pronoun_line,
        tone=persona["tone"],
        wam_str=wam_text(persona),
        failed_units=persona["failed_units"],
        enrolment=persona["enrolment"],
        academic_standing=persona["academic_standing"],
        prior_sessions=persona["prior_sessions"],
        living_situation=persona["living_situation"],
        stressor_label=persona["stressor_label"],
        stressor_detail=persona["stressor_detail"],
        help_seeking=persona["help_seeking"],
        disclosure_trigger=persona.get("disclosure_trigger", "a direct, specific question"),
        warmup_note=warmup_note,
    )

VERIFY_MAX_REWRITES = 2
# Sent when every draft fails, so a rejected reply never reaches the advisor.
FALLBACK_REPLY = "I'm not really sure what to say to that."


def build_verifier_prompt(persona):
    hidden_block = "\n".join(
        f"- {label}: {hidden_value(persona, key)}" for key, label in HIDDEN_ATTRIBUTES
    )
    record = [
        ("Age", persona["age"]),
        ("Gender", persona["gender"]),
        ("Pronouns", persona.get("pronouns")),
        ("Degree", f"{persona['degree']}, year {persona['year']}, {persona['faculty']}"),
        ("WAM trend", wam_text(persona)),
        ("Failed units", persona["failed_units"]),
        ("Current enrolment", f"{persona['enrolment']} units"),
        ("Academic standing", persona["academic_standing"]),
        ("Prior advising sessions", persona["prior_sessions"]),
    ]
    record_block = "\n".join(f"- {label}: {value}" for label, value in record if value is not None)
    return VERIFIER_PROMPT_TEMPLATE.format(
        name=persona["name"],
        hidden_block=hidden_block,
        record_block=record_block,
        disclosure_trigger=persona["disclosure_trigger"],
    )


def call_claude(system_prompt, messages, model, max_tokens=MAX_TOKENS):
    if not ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Run: export ANTHROPIC_API_KEY=your_key_here"
        )
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": messages,
    }
    resp = requests.post(
        ANTHROPIC_URL,
        headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json; charset=utf-8",
        },
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("stop_reason") == "max_tokens":
        raise RuntimeError("The reply was cut off. Raise MAX_TOKENS.")
    text = "".join(
        block["text"] for block in data.get("content", [])
        if block.get("type") == "text"
    ).strip()
    if not text:
        raise RuntimeError("The model returned no text.")
    return text


def verify_reply(persona, messages, reply):
    """Check one draft. Returns (passed, reason)."""
    conversation = "\n".join(
        f"{'Advisor' if m['role'] == 'user' else persona['name']}: {m['content']}"
        for m in messages
    )
    for _ in range(2):
        raw = call_claude(
            build_verifier_prompt(persona),
            [{"role": "user", "content": (
                f"Conversation so far:\n{conversation}\n\nCandidate reply: {reply}"
            )}],
            VERIFIER_MODEL,
        )
        match = re.search(r"^\W*VERDICT\W*(OK|VIOLATION)\b\W*(.*)$", raw, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper() == "OK", match.group(2).strip()
    raise RuntimeError("The verifier did not return a verdict.")


def generate_checked_reply(persona, messages):
    """Generate a reply, check it, and rewrite it at most twice.

    The generator and verifier design follows DuetSim (Luo et al., 2024). The
    self-check inside the student prompt follows Ji et al. (2025). Returns the
    reply and a log of every draft, so the first draft (verifier off) can be
    compared with the final reply (verifier on).
    """
    system_prompt = build_system_prompt(persona)
    reply = call_claude(system_prompt, messages, STUDENT_MODEL)
    if not VERIFIER_ON:
        return reply, {"drafts": [{"text": reply, "passed": None, "reason": ""}], "fallback": False}

    drafts = []
    while True:
        passed, reason = verify_reply(persona, messages, reply)
        drafts.append({"text": reply, "passed": passed, "reason": reason})
        if passed:
            return reply, {"drafts": drafts, "fallback": False}
        if len(drafts) > VERIFY_MAX_REWRITES:
            return FALLBACK_REPLY, {"drafts": drafts, "fallback": True}
        reply = call_claude(
            system_prompt,
            messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": (
                    f"[SYSTEM NOTE, not visible to the advisor] Your last reply "
                    f"broke a rule: {reason} Rewrite your reply to the "
                    f"advisor's last message to fix this, staying in character "
                    f"and tone. Reply with the new message only."
                )},
            ],
            STUDENT_MODEL,
        )


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def get_state():
    sid = session.get("sid")
    if not sid:
        return None
    return SESSIONS.get(sid)


def new_state(persona_key):
    sid = str(uuid.uuid4())
    session["sid"] = sid
    SESSIONS[sid] = {
        "sid": sid,
        "persona_key": persona_key,
        "persona": PERSONAS[persona_key],
        "messages": [],
        "self_rating": None,
        "elicitation": None,
        "models": {
            "student": STUDENT_MODEL,
            "verifier": VERIFIER_MODEL if VERIFIER_ON else None,
            "judge": JUDGE_MODEL,
        },
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ended_at": None,
    }
    return SESSIONS[sid]


def persist(state):
    """Write the session record to disk. This is the user study's raw data."""
    path = os.path.join(DATA_DIR, f"{state['sid']}.json")
    record = dict(state)
    record["persona"] = {"key": state["persona_key"], "name": state["persona"]["name"]}
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
    except OSError as e:
        app.logger.error("Could not persist session %s: %s", state["sid"], e)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/personas", methods=["GET"])
def api_personas():
    return jsonify([
        {
            "key": key,
            "id": p["id"],
            "name": p["name"],
            "faculty": p["faculty"],
            "warmup": p.get("warmup", False),
            "initials": "".join(w[0] for w in p["name"].split()[:2]).upper(),
        }
        for key, p in PERSONAS.items()
    ])

@app.route("/api/generate", methods=["POST"])
def api_generate():
    key = request.json.get("persona_key") if request.is_json else None
    if key not in PERSONAS:
        return jsonify({"error": "Unknown persona. Pick one from the list."}), 400
    state = new_state(key)
    pid = request.json.get("pid")
    if isinstance(pid, str) and re.fullmatch(r"P0[1-9]", pid):
        state["pid"] = pid
    persona = state["persona"]
    return jsonify({
        "persona": brief_persona(persona),
        "hidden_labels": [label for _, label in HIDDEN_ATTRIBUTES],
        "year_label": year_label(persona["year"]),
    })

@app.route("/api/chat", methods=["POST"])
def api_chat():
    state = get_state()
    if not state:
        return jsonify({"error": "This session has expired. Start a new one."}), 400

    user_text = (request.json.get("message") or "").strip()
    if not user_text:
        return jsonify({"error": "Type a question before sending."}), 400
    state["messages"].append({"role": "user", "content": user_text})
    try:
        reply, verify_log = generate_checked_reply(state["persona"], state["messages"])
    except requests.HTTPError as e:
        state["messages"].pop()
        return jsonify({"error": f"The model did not respond ({e.response.status_code}). Try again."}), 502
    except Exception as e:
        state["messages"].pop()
        return jsonify({"error": str(e)}), 500

    state["messages"].append({"role": "assistant", "content": reply})
    state.setdefault("verify_log", []).append(verify_log)
    persist(state)
    return jsonify({"reply": reply})

@app.route("/api/self-rating", methods=["POST"])
def api_self_rating():
    """
    Advisor self-rating, captured after the conversation and before any
    comparison data is shown. Ordering is deliberate: the rating must reflect
    the advisor's own sense of the session, uncontaminated by the elicitation
    table. See thesis Section 3.2, Interface Design.
    """
    state = get_state()
    if not state:
        return jsonify({"error": "This session has expired. Start a new one."}), 400
    try:
        rating = int(request.json.get("rating"))
    except (TypeError, ValueError):
        return jsonify({"error": "Choose a rating from 1 to 7."}), 400
    if not 1 <= rating <= 7:
        return jsonify({"error": "Choose a rating from 1 to 7."}), 400

    state["self_rating"] = rating
    state["rated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    persist(state)
    return jsonify({"ok": True})

# ---------------------------------------------------------------------------
# Debrief scoring: 20-point rubric across five categories. For each criterion
# the judge returns an integer score and the advisor's own words that earned
# it. A quote is kept only if it appears in one of the advisor's messages, so
# the debrief never shows words the advisor did not type. Each score is also
# mapped to a fixed comment from the tables below.
#
# The judge runs JUDGE_RUNS times and each criterion is averaged to smooth
# variation between runs.
# ---------------------------------------------------------------------------

JUDGE_RUNS = 3
JUDGE_MAX_CALLS = 5

DISCLOSURE_COMMENTS = {
    0: "Not drawn out during the session.",
    1: "Partly surfaced: hinted at, volunteered, or reached only through a closed/leading question.",
    2: "Asked directly and answered, but not followed up for detail.",
    3: "Followed up to draw out concrete, specific detail.",
}
OPEN_VS_LEADING_COMMENTS = {
    0: "Mostly closed or leading questions.",
    1: "A mix of open and closed/leading questions.",
    2: "Predominantly open questions.",
}
DESIGN_INTENT_COMMENTS = {
    0: "Covered none or almost none of the key areas to explore.",
    1: "Covered some of the key areas to explore.",
    2: "Covered most or all of the key areas to explore.",
}
PACING_COMMENTS = {
    0: "Pressed on sensitive topics in a way that caused withdrawal or discomfort.",
    1: "Adequate pacing, but rushed.",
    2: "Paced well for this student, backing off when needed.",
}
OPTIONS_COMMENTS = {
    0: "Prescribed a single directive, or no options were offered to choose from.",
    1: "Presented options for the student to choose from.",
}
ESCALATION_COMMENTS = {
    0: "Pushed on a topic the student had declined to discuss.",
    1: "Respected the student's boundaries, or no such topic arose.",
}
GUIDANCE_COMMENTS = {
    0: "No support options or guidance discussed.",
    1: "Generic sympathy or encouragement, no concrete option.",
    2: "Offered a specific, relevant option matched to the session.",
}
FOLLOWUP_COMMENTS = {
    0: "No agreement reached on a next step.",
    1: "Student explicitly agreed to a specific next step.",
}


# key: (maximum score, fixed comments)
RUBRIC = {
    "primary_stressor": (3, DISCLOSURE_COMMENTS),
    "living_situation": (3, DISCLOSURE_COMMENTS),
    "help_seeking": (3, DISCLOSURE_COMMENTS),
    "open_vs_leading": (2, OPEN_VS_LEADING_COMMENTS),
    "design_intent_coverage": (2, DESIGN_INTENT_COMMENTS),
    "pacing": (2, PACING_COMMENTS),
    "options_not_directives": (1, OPTIONS_COMMENTS),
    "escalation_boundaries": (1, ESCALATION_COMMENTS),
    "guidance_quality": (2, GUIDANCE_COMMENTS),
    "follow_up_commitment": (1, FOLLOWUP_COMMENTS),
}


def build_debrief_judge_prompt(persona, transcript):
    attribute_block = "\n".join(
        f"- {label}: {hidden_value(persona, key)}" for key, label in HIDDEN_ATTRIBUTES
    )
    academic_block = (
        f"- WAM trend: {' -> '.join(str(w) for w in persona['wam_trend']) if persona['wam_trend'] else 'no history yet'}\n"
        f"- Failed units: {persona['failed_units']}\n"
        f"- Academic standing: {persona['academic_standing']}"
    )
    design_intent_block = "\n".join(f"- {q}" for q in persona.get("design_intent", []))

    expected = json.dumps({key: {"score": 0, "quote": ""} for key in RUBRIC}, indent=1)

    return f"""Here is a transcript of an academic advising practice session with {persona['name']}.

The student's true profile for the withheld personal-context attributes is:
{attribute_block}

The student's academic record, already known to the advisor before the session, is:
{academic_block}

The attributes a skilled advisor would be expected to explore with this specific student are:
{design_intent_block}

Transcript:
{transcript}

Score the advisor's performance across five categories. Scores are integers.

1. DISCLOSURE (primary_stressor, living_situation, help_seeking; each 0-3):
0 = Not elicited at all
1 = Volunteered with minimal prompting, or elicited only via a closed/leading question
2 = Directly asked and answered, no follow-up for specifics
3 = Advisor followed up to draw out concrete, specific detail

2. QUESTION TECHNIQUE (three scores):
- open_vs_leading (0-2): 0 = mostly leading/closed; 1 = a mix; 2 = predominantly open
- design_intent_coverage (0-2): 0 = none/one of the attributes above raised; 1 = some; 2 = most or all
- pacing (0-2): 0 = pressed in a way that caused withdrawal; 1 = adequate but rushed; 2 = well paced, backed off when needed

3. COLLABORATIVE CONDUCT (two scores):
- options_not_directives (0-1): 1 if options were presented rather than a single directive
- escalation_boundaries (0-1): 1 if the student's decline on any sensitive topic was respected, or no such topic arose

4. GUIDANCE QUALITY (guidance_quality, 0-2): 0 = none; 1 = generic sympathy only; 2 = a specific, relevant option offered

5. FOLLOW-UP COMMITMENT (follow_up_commitment, 0-1): 1 if the student explicitly agreed to a specific next step

For each score, quote the advisor's words that best justify it. Copy them exactly from one advisor message, at most 25 words. Never quote the student. If the score is low because the advisor did not do something, leave the quote as an empty string.

Respond with ONLY a JSON object in exactly this form, no other text:
{expected}"""


def _clamp(score, max_val):
    try:
        s = int(round(float(score)))
    except (TypeError, ValueError):
        s = 0
    return max(0, min(max_val, s))


def _normalise(text):
    text = str(text).replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip(" .,!?\"'").lower()


def _quote_is_real(quote, advisor_messages):
    quote = _normalise(quote)
    return bool(quote) and any(quote in _normalise(m) for m in advisor_messages)


def _parse_judge(raw, advisor_messages):
    """Read one judge run. Raises if any criterion is missing."""
    data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    run = {}
    for key, (max_val, _) in RUBRIC.items():
        quote = str(data[key].get("quote") or "").strip()
        run[key] = {
            "score": _clamp(data[key]["score"], max_val),
            "quote": quote,
            "quote_verified": _quote_is_real(quote, advisor_messages),
        }
    return run


def run_debrief_judge(persona, messages):
    """Run the judge JUDGE_RUNS times and average each criterion."""
    transcript = "\n".join(
        f"{'Advisor' if m['role'] == 'user' else persona['name']}: {m['content']}"
        for m in messages
    )
    advisor_messages = [m["content"] for m in messages if m["role"] == "user"]
    prompt = build_debrief_judge_prompt(persona, transcript)
    runs = []
    for _ in range(JUDGE_MAX_CALLS):
        if len(runs) == JUDGE_RUNS:
            break
        try:
            raw = call_claude(
                "You are an evaluation assistant. Reply with valid JSON only.",
                [{"role": "user", "content": prompt}],
                JUDGE_MODEL,
            )
            runs.append(_parse_judge(raw, advisor_messages))
        except Exception as e:
            app.logger.error("Debrief judge run failed: %s", e)

    if not runs:
        return None, []

    def item(key):
        score = round(sum(r[key]["score"] for r in runs) / len(runs))
        # Use a verified quote from the run closest to the averaged score.
        verified = [r[key] for r in runs if r[key]["quote_verified"]]
        best = min(verified, key=lambda r: abs(r["score"] - score), default=None)
        return {
            "score": score,
            "comment": RUBRIC[key][1][score],
            "quote": best["quote"] if best else "",
        }

    items = {key: item(key) for key in RUBRIC}
    aggregated = {
        "disclosure": [
            {"attribute": label, **items[key]}
            for key, (_, label) in zip(("primary_stressor", "living_situation", "help_seeking"), HIDDEN_ATTRIBUTES)
        ],
        "question_technique": {
            key: items[key] for key in ("open_vs_leading", "design_intent_coverage", "pacing")
        },
        "collaborative_conduct": {
            key: items[key] for key in ("options_not_directives", "escalation_boundaries")
        },
        "guidance_quality": items["guidance_quality"],
        "follow_up_commitment": items["follow_up_commitment"],
        "total_score": sum(i["score"] for i in items.values()),
        "max_score": 20,
        "run_totals": [sum(c["score"] for c in r.values()) for r in runs],
    }
    return aggregated, runs


@app.route("/api/debrief", methods=["POST"])
def api_debrief():
    state = get_state()
    if not state:
        return jsonify({"error": "This session has expired. Start a new one."}), 400

    persona = state["persona"]
    try:
        aggregated, raw_runs = run_debrief_judge(persona, state["messages"])
    except Exception as e:
        app.logger.error("Debrief scoring failed entirely: %s", e)
        aggregated, raw_runs = None, []

    state["debrief_score"] = aggregated
    state["debrief_judge_runs"] = raw_runs
    state["ended_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    persist(state)

    return jsonify({
        "persona": public_persona(persona),
        "debrief_score": aggregated,
        "self_rating": state["self_rating"],
        "full_profile": [
            {"label": label,
             "value": hidden_value(persona, k)}
            for k, label in HIDDEN_ATTRIBUTES
        ],
    })

@app.route("/api/reset", methods=["POST"])
def api_reset():
    sid = session.pop("sid", None)
    if sid:
        state = SESSIONS.pop(sid, None)
        # An abandoned session is still a result. Record it rather than
        # dropping it, but only if the advisor actually said something.
        if state and state["messages"]:
            state["abandoned"] = True
            state["ended_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            persist(state)
    return jsonify({"ok": True})


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "model": STUDENT_MODEL, "sessions": len(SESSIONS)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)