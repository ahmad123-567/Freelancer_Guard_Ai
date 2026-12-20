"""FreelanceGuard AI - multi-agent logic.

4 specialist agents run in parallel, then an Orchestrator agent merges
their findings into a final verdict. A rule-based fallback ("demo mode")
works without any API key so the app never looks broken.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

AGENTS = {
    "message": {
        "name": "Message Scam Analyst",
        "icon": "💬",
        "focus": (
            "Analyse the client's message for scam language: urgency, pressure, "
            "too-good-to-be-true pay, requests to move to WhatsApp/Telegram, "
            "vague job description, poor grammar patterns typical of scripts, "
            "fake-cheque or 'send money first' tricks."
        ),
    },
    "profile": {
        "name": "Client Profile Verifier",
        "icon": "🕵️",
        "focus": (
            "Assess how trustworthy the client profile looks from the structured "
            "details: account age, payment verification, platform, hiring history, "
            "whether they avoid the platform's protections."
        ),
    },
    "payment": {
        "name": "Payment Risk Analyst",
        "icon": "💸",
        "focus": (
            "Assess payment risk: upfront fees asked from the freelancer, unusual "
            "payment methods (crypto, gift cards, cheque overpayment, personal "
            "transfer), budget vs scope mismatch, no escrow/milestones."
        ),
    },
    "contract": {
        "name": "Contract Reviewer",
        "icon": "📜",
        "focus": (
            "Review the contract/agreement text for unfair clauses: unlimited "
            "revisions, no payment deadline, IP transfer before payment, "
            "non-compete, penalties only for the freelancer, vague scope, "
            "unilateral termination. If no contract text is given, say so and "
            "score the missing-contract risk."
        ),
    },
}

AGENT_JSON_RULES = (
    "Reply ONLY with a JSON object with these keys: "
    '"score" (integer 0-100, higher = riskier), '
    '"verdict" (max 12 words), '
    '"red_flags" (list of short strings), '
    '"green_flags" (list of short strings), '
    '"explanation" (2-3 sentences, simple English). '
    "Do not invent facts that are not in the input."
)

ORCH_PROMPT = (
    "You are the lead FreelanceGuard analyst. You receive reports from four "
    "specialist agents about a freelance job offer. Combine them into a final "
    "decision. Reply ONLY with a JSON object with keys: "
    '"overall_score" (integer 0-100, higher = riskier), '
    '"risk_level" ("Low", "Medium", "High" or "Critical"), '
    '"summary" (3-4 sentences, simple English), '
    '"recommended_actions" (list of 3-6 short, concrete steps for the freelancer), '
    '"safe_reply" (a polite, professional reply the freelancer can send to the '
    "client that protects them, e.g. asks to use platform escrow/milestones)."
)


# ---------------------------------------------------------------- helpers
def risk_level(score: int) -> str:
    if score < 30:
        return "Low"
    if score < 55:
        return "Medium"
    if score < 80:
        return "High"
    return "Critical"


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _call(client: OpenAI, model: str, system: str, user: str) -> dict:
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    try:
        resp = client.chat.completions.create(
            response_format={"type": "json_object"}, **kwargs
        )
    except Exception:
        # some OpenAI-compatible providers do not support response_format
        resp = client.chat.completions.create(**kwargs)
    return _parse_json(resp.choices[0].message.content)


def _clean_agent(d: dict) -> dict:
    return {
        "score": max(0, min(100, int(d.get("score", 50)))),
        "verdict": str(d.get("verdict", "")),
        "red_flags": [str(x) for x in d.get("red_flags", [])][:6],
        "green_flags": [str(x) for x in d.get("green_flags", [])][:5],
        "explanation": str(d.get("explanation", "")),
    }


def _agent_input(key: str, data: dict) -> str:
    structured = (
        f"Platform: {data['platform']}\n"
        f"Budget (USD): {data['budget']}\n"
        f"Payment method offered: {data['payment']}\n"
        f"Client account age: {data['acc_age']}\n"
        f"Payment method verified: {data['verified']}\n"
        f"Asked to chat/pay outside platform: {data['offplat']}\n"
        f"Asked freelancer to pay money upfront: {data['upfront']}\n"
    )
    if key == "message":
        return f"CLIENT MESSAGE:\n{data['msg'] or '(none provided)'}"
    if key == "contract":
        return f"CONTRACT TEXT:\n{data['contract'] or '(no contract provided)'}"
    if key == "payment":
        return structured + f"\nCLIENT MESSAGE:\n{data['msg'] or '(none)'}"
    return structured


# ------------------------------------------------------- AI pipeline
def run_ai(api_key, base_url, model, data, on_progress=None):
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    results = {}

    def work(key):
        system = f"You are the {AGENTS[key]['name']}. {AGENTS[key]['focus']} {AGENT_JSON_RULES}"
        return key, _clean_agent(_call(client, model, system, _agent_input(key, data)))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(work, k) for k in AGENTS]
        for i, f in enumerate(as_completed(futures), 1):
            key, res = f.result()
            results[key] = res
            if on_progress:
                on_progress(key, i, len(AGENTS))

    brief = json.dumps(results, indent=2)
    final = _call(client, model, ORCH_PROMPT, f"SPECIALIST REPORTS:\n{brief}")
    score = max(0, min(100, int(final.get("overall_score", 50))))
    final_clean = {
        "overall_score": score,
        "risk_level": final.get("risk_level") or risk_level(score),
        "summary": str(final.get("summary", "")),
        "recommended_actions": [str(x) for x in final.get("recommended_actions", [])],
        "safe_reply": str(final.get("safe_reply", "")),
    }
    return results, final_clean


# ---------------------------------------------- offline demo (no API key)
MSG_PATTERNS = [
    (r"urgent|asap|immediately|right now|today only", 12, "Pressure / urgency language"),
    (r"whatsapp|telegram|skype|signal|gmail\.com|outside (upwork|fiverr|the platform)", 18, "Pushes chat outside the platform"),
    (r"send (me )?(money|\$|usd|fee)|registration fee|security deposit|buy (software|equipment)", 25, "Asks freelancer to pay first"),
    (r"cheque|check will be|overpay|refund the (extra|difference)", 25, "Cheque / overpayment trick"),
    (r"gift card|crypto|bitcoin|usdt|western union", 20, "Risky payment method"),
    (r"\$\s?\d{3,}.*(per hour|/hr|per day)|easy money|no experience", 15, "Unrealistic pay for the work"),
    (r"dear sir|dear freelancer|kindly revert|do the needful", 6, "Generic template-style wording"),
]
CONTRACT_PATTERNS = [
    (r"unlimited revisions", 20, "Unlimited revisions"),
    (r"ownership .*(upon|on) (delivery|submission)|all rights .*transfer(red)? (immediately|upon delivery)", 20, "IP transfers before payment"),
    (r"non-?compete", 12, "Non-compete clause"),
    (r"(sole|absolute) discretion|may terminate .*without (notice|payment)", 18, "One-sided termination"),
    (r"payment .*(within|after) (90|120)|net ?(90|120)|upon client satisfaction", 18, "Very late / conditional payment"),
    (r"penalt(y|ies) .*freelancer|freelancer (shall|will) pay", 15, "Penalties only for freelancer"),
]


def _scan(text, patterns):
    score, flags = 0, []
    for pat, w, label in patterns:
        if re.search(pat, text or "", re.I):
            score += w
            flags.append(label)
    return min(score, 100), flags


def run_demo(data):
    results = {}

    s, f = _scan(data["msg"], MSG_PATTERNS)
    results["message"] = {
        "score": s, "red_flags": f,
        "green_flags": [] if f else ["No scam phrases detected"],
        "verdict": "Suspicious wording found" if s >= 30 else "Message looks normal",
        "explanation": "Rule-based scan of the client message (demo mode, no AI).",
    }

    p, pf, pg = 10, [], []
    if data["acc_age"] in ("Less than 1 week", "1-4 weeks"):
        p += 30; pf.append("Very new client account")
    else:
        pg.append("Established account")
    if data["verified"] == "No":
        p += 25; pf.append("Payment method not verified")
    else:
        pg.append("Payment method verified")
    if data["offplat"] == "Yes":
        p += 25; pf.append("Wants to leave the platform")
    if data["platform"] in ("Direct / Email", "WhatsApp / Telegram"):
        p += 15; pf.append("No platform protection")
    results["profile"] = {
        "score": min(p, 100), "red_flags": pf, "green_flags": pg,
        "verdict": "High-risk client profile" if p >= 55 else "Profile looks acceptable",
        "explanation": "Rule-based check of the client's account details (demo mode).",
    }

    q, qf, qg = 5, [], []
    if data["upfront"] == "Yes":
        q += 45; qf.append("Client wants money from you first")
    if data["payment"] in ("Crypto", "Gift cards", "Cheque", "Personal bank transfer"):
        q += 25; qf.append(f"Risky payment method: {data['payment']}")
    else:
        qg.append("Safer payment method")
    if data["budget"] >= 2000 and data["platform"] not in ("Upwork", "Fiverr", "Freelancer.com"):
        q += 10; qf.append("Large budget without escrow")
    results["payment"] = {
        "score": min(q, 100), "red_flags": qf, "green_flags": qg,
        "verdict": "Payment looks dangerous" if q >= 55 else "Payment risk is manageable",
        "explanation": "Rule-based payment analysis (demo mode).",
    }

    if data["contract"].strip():
        c, cf = _scan(data["contract"], CONTRACT_PATTERNS)
        cg = [] if cf else ["No unfair clauses detected"]
        verdict = "Unfair clauses found" if c >= 30 else "Contract looks fair"
    else:
        c, cf, cg = 35, ["No written contract provided"], []
        verdict = "Missing contract"
    results["contract"] = {
        "score": c, "red_flags": cf, "green_flags": cg, "verdict": verdict,
        "explanation": "Rule-based clause scan (demo mode).",
    }

    weights = {"message": .3, "profile": .2, "payment": .3, "contract": .2}
    overall = int(sum(results[k]["score"] * w for k, w in weights.items()))
    top = max(r["score"] for r in results.values())
    overall = max(overall, int(top * 0.8))
    lvl = risk_level(overall)
    actions = {
        "Low": ["Proceed, but still use milestones.", "Keep all chats on the platform."],
        "Medium": ["Ask for a written scope and milestones.", "Use platform escrow.", "Verify the client's profile and reviews."],
        "High": ["Do not start work before escrow is funded.", "Never pay any fee upfront.", "Keep chats on-platform as evidence.", "Request a video call to verify identity."],
        "Critical": ["Do NOT proceed.", "Never send money, software purchases or personal documents.", "Report the client to the platform.", "Save screenshots as evidence."],
    }[lvl]
    final = {
        "overall_score": overall, "risk_level": lvl,
        "summary": f"Demo mode (rule-based) result: overall risk is {lvl} ({overall}/100). Add an API key for full AI reasoning.",
        "recommended_actions": actions,
        "safe_reply": (
            "Hello, thank you for the opportunity. To proceed I work with a written scope, "
            "milestone-based payments and platform escrow. I don't take on projects that require "
            "upfront payments from my side. If this works for you, please share the details through the platform."
        ),
    }
    return results, final
