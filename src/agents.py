"""Agents for the multi-agent customer support system, plus single-agent baselines.

Every agent reads from and writes to a shared "case file" (a dict). Each agent
adds a note to case["trace"], so the full hand-off history is visible in the demo
and saved with the experiment results.
"""
import json
from llm import call, parse_json
from kb import (DEPARTMENTS, DEPT_SUMMARY, INTENT_TO_DEPT, ALL_INTENTS,
                policy_sections, load_policy, intent_list)

POLICY = policy_sections()
GENERAL = POLICY["General rules"]
SENSITIVE = {"Card Security & Problems", "Payments & Disputes"}


def _conversation(case):
    lines = [f"{t['role'].upper()}: {t['text']}" for t in case.get("history", [])]
    lines.append(f"CUSTOMER: {case['message']}")
    return "\n".join(lines)


def _log(case, agent, res, data):
    case["calls"] += 1
    case["in_tok"] += res["in_tok"]
    case["out_tok"] += res["out_tok"]
    case["latency"] += res["latency"]
    case["trace"].append({"agent": agent, "output": data})


def _fix_intent(intent, allowed):
    if intent in allowed:
        return intent
    low = {a.lower().rstrip("?"): a for a in allowed}
    return low.get(str(intent).lower().rstrip("?"))


def new_case(message, history=None):
    return {"message": message, "history": history or [], "trace": [], "calls": 0,
            "in_tok": 0, "out_tok": 0, "latency": 0.0, "handoff": False, "revised": False,
            "reviewed": False}


# ---------------------------------------------------------------- router
ROUTER_SYS = """You are the router agent for Acme Bank customer support.
Your only job is to send the customer's latest message to the right department.

Departments:
{depts}

Reply with JSON only:
{{"department": "<best department>", "backup_department": "<second most likely department>", "confidence": "high" or "low"}}"""


def router(case):
    depts = "\n".join(f"- {d}: {s}" for d, s in DEPT_SUMMARY.items())
    res = call(ROUTER_SYS.format(depts=depts), _conversation(case), max_tokens=100)
    data = parse_json(res["text"])
    d = data.get("department")
    if d not in DEPARTMENTS:
        d = next((x for x in DEPARTMENTS if str(d).lower() in x.lower()), "Payments & Disputes")
    b = data.get("backup_department")
    if b not in DEPARTMENTS or b == d:
        b = None
    case.update(department=d, backup=b, router_conf=data.get("confidence", "low"))
    _log(case, "Router", res, data)
    return case


# ---------------------------------------------------------------- specialist
SPEC_SYS = """You are the {dept} specialist agent for Acme Bank customer support.
The router sent you this customer. You know this department's intents and policy in detail.

Intents you handle:
{intents}

{general}

{section}

Tasks:
1. Decide if the message really belongs to your department. If it clearly does not, set "in_my_department" to false.
2. Pick the single best intent from your list.
3. Write the reply to the customer, following the policy exactly.

Reply with JSON only:
{{"in_my_department": true or false, "intent": "<intent from your list>", "confidence": "high" or "low", "reply": "<message to the customer>"}}"""

REVISE_ADD = """

A reviewer agent checked your previous answer.
Your previous answer: {draft}
Reviewer feedback: {feedback}

Fix the problems the reviewer found. You may keep your intent if you are sure it is right.
Reply with the same JSON format."""


def specialist(case, dept, feedback=None):
    sys = SPEC_SYS.format(dept=dept, intents=intent_list(dept), general=GENERAL,
                          section=POLICY[dept])
    user = _conversation(case)
    if feedback:
        user += REVISE_ADD.format(draft=json.dumps(case["draft"]), feedback=feedback)
    res = call(sys, user, max_tokens=500)
    data = parse_json(res["text"])
    intent = _fix_intent(data.get("intent"), DEPARTMENTS[dept])
    case["draft"] = {"intent": intent, "reply": data.get("reply", "")}
    case["spec_conf"] = data.get("confidence", "low")
    case["in_dept"] = data.get("in_my_department", True) is not False
    _log(case, f"{dept} Specialist" + (" (revision)" if feedback else ""), res, data)
    return case


# ---------------------------------------------------------------- reviewer
REVIEW_SYS = """You are the reviewer agent (quality and compliance) for Acme Bank customer support.
A specialist agent from the {dept} department labeled the customer's request and drafted a reply.
Check the work before it is sent.

Intents in this department:
{intents}

{general}

{section}

Check:
1. Is the chosen intent the best match for what the customer is asking? If not, name a better intent from the list.
2. Does the reply follow every policy rule (no asking for or repeating card numbers/PINs, no promised outcomes, only fees and timelines from the policy, freeze card first for fraud)?
3. Does it actually answer the question, politely and briefly, with a next step?

Approve if the work is good. Only ask for a revision if there is a real problem.
Reply with JSON only:
{{"verdict": "APPROVE" or "REVISE", "intent_ok": true or false, "suggested_intent": "<intent or null>", "feedback": "<short, specific instructions for the specialist>"}}"""


def reviewer(case, dept):
    sys = REVIEW_SYS.format(dept=dept, intents=intent_list(dept), general=GENERAL,
                            section=POLICY[dept])
    user = (f"Conversation:\n{_conversation(case)}\n\n"
            f"Specialist's chosen intent: {case['draft']['intent']}\n"
            f"Specialist's draft reply: {case['draft']['reply']}")
    res = call(sys, user, max_tokens=300)
    data = parse_json(res["text"])
    case["reviewed"] = True
    _log(case, "Reviewer", res, data)
    return data


# ---------------------------------------------------------------- pipelines
def multi_agent(message, history=None, use_reviewer=True, selective=False, max_revisions=1,
                on_step=None):
    """Router -> Specialist (-> hand-off) -> Reviewer -> (revision).

    selective=True is the optimized version: the reviewer is skipped when both the router
    and the specialist are confident and the department is not a sensitive one.
    """
    case = new_case(message, history)
    step = on_step or (lambda c: None)
    router(case); step(case)
    dept = case["department"]
    specialist(case, dept); step(case)

    # Hand-off: specialist says the case is not theirs -> send to the router's backup choice
    if not case["in_dept"] and case.get("backup"):
        case["handoff"] = True
        dept = case["backup"]
        specialist(case, dept); step(case)
    case["final_department"] = dept

    if use_reviewer:
        skip = (selective and case["router_conf"] == "high" and case["spec_conf"] == "high"
                and dept not in SENSITIVE)
        if not skip:
            for _ in range(max_revisions):
                review = reviewer(case, dept); step(case)
                if str(review.get("verdict", "APPROVE")).upper() != "REVISE":
                    break
                fb = review.get("feedback", "")
                if review.get("suggested_intent") and not review.get("intent_ok", True):
                    fb += f" Reviewer suggests intent: {review['suggested_intent']}."
                case["revised"] = True
                specialist(case, dept, feedback=fb); step(case)

    case["intent"] = case["draft"]["intent"]
    case["reply"] = case["draft"]["reply"]
    return case


SINGLE_SYS = """You are the customer support agent for Acme Bank.
Label the customer's request with exactly one intent and write the reply.

All intents:
{intents}

{policy}

Reply with JSON only:
{{"intent": "<intent from the list>", "reply": "<message to the customer>"}}"""

SELF_CHECK_ADD = """

Here is your first draft:
{draft}

Self-check: re-read the intent list and the policy. Is the intent the best match? Does the reply follow every
policy rule and answer the question? Fix anything that is wrong and give your final answer in the same JSON format."""


def single_agent(message, history=None, self_check=False):
    case = new_case(message, history)
    sys = SINGLE_SYS.format(intents=intent_list(), policy=load_policy())
    res = call(sys, _conversation(case), max_tokens=500)
    data = parse_json(res["text"])
    case["draft"] = {"intent": _fix_intent(data.get("intent"), ALL_INTENTS), "reply": data.get("reply", "")}
    _log(case, "Single agent", res, data)
    if self_check:
        user = _conversation(case) + SELF_CHECK_ADD.format(draft=json.dumps(case["draft"]))
        res = call(sys, user, max_tokens=500)
        data = parse_json(res["text"])
        if data.get("reply"):
            case["draft"] = {"intent": _fix_intent(data.get("intent"), ALL_INTENTS), "reply": data["reply"]}
        _log(case, "Single agent (self-check)", res, data)
    case["intent"] = case["draft"]["intent"]
    case["reply"] = case["draft"]["reply"]
    case["final_department"] = INTENT_TO_DEPT.get(case["intent"])
    return case


SYSTEMS = {
    "single": lambda m: single_agent(m),
    "single_selfcheck": lambda m: single_agent(m, self_check=True),
    "router_specialist": lambda m: multi_agent(m, use_reviewer=False),
    "full_multi_agent": lambda m: multi_agent(m),
    "optimized_multi_agent": lambda m: multi_agent(m, selective=True),
}


# ================================================================ version 2
# Changes after the v1 error analysis (see report, Section 3.5):
#  1. The router sees every intent under each department, not just a summary.
#  2. The router's top-2 departments are both consulted: two specialists work in parallel.
#  3. Specialists get 3 real training examples per intent (Banking77 train split).
#  4. The reviewer becomes an arbiter: it picks the better candidate, and may only ask for
#     a policy fix by pointing at a rule that was actually broken.
from concurrent.futures import ThreadPoolExecutor
from kb import intent_list_with_examples, dept_intent_overview

ROUTER2_SYS = """You are the router agent for Acme Bank customer support.
Your only job is to pick which department should handle the customer's latest message.
Each department and the exact request types it owns:

{overview}

Reply with JSON only:
{{"department": "<best department>", "backup_department": "<second most likely department>", "confidence": "high" or "low"}}"""


def router_v2(case):
    res = call(ROUTER2_SYS.format(overview=dept_intent_overview()), _conversation(case), max_tokens=100)
    data = parse_json(res["text"])
    d = data.get("department")
    if d not in DEPARTMENTS:
        d = next((x for x in DEPARTMENTS if str(d).lower() in x.lower()), "Payments & Disputes")
    b = data.get("backup_department")
    if b not in DEPARTMENTS or b == d:
        b = None
    case.update(department=d, backup=b, router_conf=data.get("confidence", "low"))
    _log(case, "Router", res, data)
    return case


SPEC2_SYS = """You are the {dept} specialist agent for Acme Bank customer support.
The router sent you this customer. Another specialist may be looking at the same message, and a reviewer will compare your answers.

Intents you handle, with real example messages:
{intents}

{general}

{section}

Tasks:
1. Rate how well the message fits your department: fit 1-5 (5 = clearly yours, 1 = clearly not yours).
2. Pick the single best intent from your list.
3. Write the reply to the customer, following the policy exactly.

Reply with JSON only:
{{"fit": 1-5, "intent": "<intent from your list>", "confidence": "high" or "low", "reply": "<message to the customer>"}}"""


def specialist_v2(case, dept, feedback=None, draft=None):
    sys = SPEC2_SYS.format(dept=dept, intents=intent_list_with_examples(dept), general=GENERAL,
                           section=POLICY[dept])
    user = _conversation(case)
    if feedback:
        user += REVISE_ADD.format(draft=json.dumps(draft), feedback=feedback)
    res = call(sys, user, max_tokens=500)
    data = parse_json(res["text"])
    intent = _fix_intent(data.get("intent"), DEPARTMENTS[dept]) or _fix_intent(data.get("intent"), ALL_INTENTS)
    try:
        fit = int(data.get("fit", 3))
    except (TypeError, ValueError):
        fit = 3
    cand = {"department": dept, "intent": intent, "fit": fit,
            "confidence": data.get("confidence", "low"), "reply": data.get("reply", "")}
    return cand, res, data


ARBITER_SYS = """You are the reviewer agent (quality and compliance) for Acme Bank customer support.
Specialist agents from different departments each labeled the customer's request and drafted a reply.
Your job: pick the candidate whose intent best matches what the customer is asking, then check its reply.

Intents for the departments involved:
{intents}

{general}

{policies}

Rules for you:
- Choose based on the customer's actual request, not on which reply sounds nicer.
- Ask for a revision ONLY if the chosen reply breaks a General rule, contradicts a specific policy line, or does not answer the question. Facts that are written in the policy (fees, timelines) are correct and should stay.
- If you ask for a revision, say exactly what to change and quote the policy line.

Reply with JSON only:
{{"choice": "<candidate letter>", "verdict": "APPROVE" or "REVISE", "feedback": "<specific fix, or empty>"}}"""


def arbiter(case, cands):
    depts = list(dict.fromkeys(c["department"] for c in cands))
    sys = ARBITER_SYS.format(intents="\n".join(f"### {d}\n{intent_list(d)}" for d in depts),
                             general=GENERAL, policies="\n\n".join(POLICY[d] for d in depts))
    letters = "ABCD"
    body = "\n\n".join(f"Candidate {letters[i]} ({c['department']} specialist):\n"
                       f"intent: {c['intent']}\nreply: {c['reply']}" for i, c in enumerate(cands))
    res = call(sys, f"Conversation:\n{_conversation(case)}\n\n{body}", max_tokens=300)
    data = parse_json(res["text"])
    idx = letters.find(str(data.get("choice", "A")).strip()[:1].upper())
    idx = idx if 0 <= idx < len(cands) else 0
    case["reviewed"] = True
    _log(case, "Reviewer", res, data)
    return idx, data


COMPLY_SYS = """You are the reviewer agent (quality and compliance) for Acme Bank customer support.
A {dept} specialist agent drafted a reply. The request type is already decided; your job is only the reply.

The full support policy:
{policy}

Rules for you:
- Ask for a revision ONLY if the reply breaks a General rule, contradicts a specific policy line, states a fee/limit/timeline that is not in the policy, or does not answer what the customer asked.
- Facts that are written in the policy (fees, timelines, app menu paths) are correct and should stay.
- If you ask for a revision, say exactly what to change and quote the policy line.

Reply with JSON only:
{{"verdict": "APPROVE" or "REVISE", "feedback": "<specific fix, or empty>"}}"""


def compliance_reviewer(case, cand):
    dept = cand["department"]
    sys = COMPLY_SYS.format(dept=dept, policy=load_policy())
    user = (f"Conversation:\n{_conversation(case)}\n\nRequest type: {cand['intent']}\n"
            f"Draft reply: {cand['reply']}")
    res = call(sys, user, max_tokens=300)
    data = parse_json(res["text"])
    case["reviewed"] = True
    _log(case, "Reviewer", res, data)
    return data


def multi_agent_v2(message, history=None, use_reviewer=True, lazy=False, on_step=None,
                   review_mode="arbiter"):
    """Router -> top-2 specialists in parallel -> reviewer/arbiter -> (one revision).

    lazy=True is the optimized version: the backup specialist is only called when the primary
    specialist is unsure (fit < 4 or low confidence) or the router is unsure, and the reviewer
    is skipped for confident, non-sensitive single-candidate cases.
    """
    case = new_case(message, history)
    step = on_step or (lambda c: None)
    router_v2(case); step(case)
    depts = [case["department"]] + ([case["backup"]] if case["backup"] else [])

    def run_spec(d):
        return specialist_v2(case, d)

    if lazy:
        first = run_spec(depts[0])
        outs = [first]
        unsure = (first[0]["fit"] < 4 or first[0]["confidence"] != "high" or case["router_conf"] != "high")
        if unsure and len(depts) > 1:
            outs.append(run_spec(depts[1]))
            # the two calls would run in parallel in the full version; here they are sequential
    else:
        with ThreadPoolExecutor(2) as ex:
            outs = list(ex.map(run_spec, depts))

    cands = []
    par_lat = []
    for cand, res, data in outs:
        _log(case, f"{cand['department']} Specialist", res, data)
        par_lat.append(res["latency"])
        cands.append(cand)
        step(case)
    if not lazy and len(outs) == 2:
        case["latency"] -= min(par_lat)   # parallel calls: wall time is the slower one
    case["n_candidates"] = len(cands)

    if not use_reviewer or review_mode == "compliance":
        chosen = max(range(len(cands)), key=lambda i: (cands[i]["fit"], -i))
    if use_reviewer and review_mode == "compliance":
        c = cands[chosen]
        skip = (lazy and case["router_conf"] == "high" and c["fit"] >= 4 and c["confidence"] == "high"
                and c["department"] not in SENSITIVE)
        if not skip:
            review = compliance_reviewer(case, c); step(case)
            if str(review.get("verdict", "APPROVE")).upper() == "REVISE" and review.get("feedback"):
                new, res, data = specialist_v2(case, c["department"], feedback=review["feedback"] +
                                               " Keep the same intent; only fix the reply.",
                                               draft={"intent": c["intent"], "reply": c["reply"]})
                _log(case, f"{c['department']} Specialist (revision)", res, data)
                case["revised"] = True
                if new["reply"]:
                    cands[chosen] = {**c, "reply": new["reply"]}   # intent stays fixed
                step(case)
    elif use_reviewer:
        skip = (lazy and len(cands) == 1 and cands[0]["department"] not in SENSITIVE)
        if skip:
            chosen = 0
        else:
            chosen, review = arbiter(case, cands); step(case)
            if str(review.get("verdict", "APPROVE")).upper() == "REVISE" and review.get("feedback"):
                c = cands[chosen]
                new, res, data = specialist_v2(case, c["department"], feedback=review["feedback"],
                                               draft={"intent": c["intent"], "reply": c["reply"]})
                _log(case, f"{c['department']} Specialist (revision)", res, data)
                case["revised"] = True
                if new["reply"]:
                    cands[chosen] = {**new, "intent": new["intent"] or c["intent"]}
                step(case)
    final = cands[chosen]
    case["final_department"] = final["department"]
    case["intent"] = final["intent"]
    case["reply"] = final["reply"]
    case["draft"] = {"intent": final["intent"], "reply": final["reply"]}
    return case


SINGLE_EX_SYS = """You are the customer support agent for Acme Bank.
Label the customer's request with exactly one intent and write the reply.

All intents, with real example messages:
{intents}

{policy}

Reply with JSON only:
{{"intent": "<intent from the list>", "reply": "<message to the customer>"}}"""


def single_agent_examples(message, history=None):
    case = new_case(message, history)
    sys = SINGLE_EX_SYS.format(intents=intent_list_with_examples(), policy=load_policy())
    res = call(sys, _conversation(case), max_tokens=500)
    data = parse_json(res["text"])
    case["intent"] = _fix_intent(data.get("intent"), ALL_INTENTS)
    case["reply"] = data.get("reply", "")
    case["final_department"] = INTENT_TO_DEPT.get(case["intent"])
    _log(case, "Single agent", res, data)
    return case


SYSTEMS.update({
    "single_examples": lambda m: single_agent_examples(m),
    "v2_no_reviewer": lambda m: multi_agent_v2(m, use_reviewer=False),
    "v2_full": lambda m: multi_agent_v2(m),
    "v2_optimized": lambda m: multi_agent_v2(m, lazy=True),
    # v3: specialists' fit scores pick the candidate; the reviewer only checks the reply
    "v3_full": lambda m: multi_agent_v2(m, review_mode="compliance"),
    "v3_optimized": lambda m: multi_agent_v2(m, lazy=True, review_mode="compliance"),
})
