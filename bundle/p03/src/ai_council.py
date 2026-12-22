"""AI Council: Structured evidence prompt builder and multi-LLM parallel API client."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import re
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from src.models import MatchRecord, PredictionResult


@dataclass(frozen=True)
class ProviderConfig:
    key: str
    label: str
    api_type: str       # "openai_compat" or "gemini"
    endpoint: str
    default_model: str
    free_note: str


PROVIDERS: Dict[str, ProviderConfig] = {
    "gemini": ProviderConfig(
        key="gemini",
        label="Google Gemini (Free Tier)",
        api_type="gemini",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        default_model="gemini-3.5-flash-lite",
        free_note="Free key at aistudio.google.com",
    ),
    "groq": ProviderConfig(
        key="groq",
        label="Groq (Free Tier)",
        api_type="openai_compat",
        endpoint="https://api.groq.com/openai/v1/chat/completions",
        default_model="llama-3.3-70b-versatile",
        free_note="Free key at console.groq.com",
    ),
    "openrouter": ProviderConfig(
        key="openrouter",
        label="OpenRouter (Free Models)",
        api_type="openai_compat",
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        default_model="openrouter/free",
        free_note="Free ':free' models at openrouter.ai",
    ),
    "deepseek": ProviderConfig(
        key="deepseek",
        label="DeepSeek API",
        api_type="openai_compat",
        endpoint="https://api.deepseek.com/chat/completions",
        default_model="deepseek-chat",
        free_note="platform.deepseek.com",
    ),
    "openai": ProviderConfig(
        key="openai",
        label="ChatGPT / OpenAI",
        api_type="openai_compat",
        endpoint="https://api.openai.com/v1/chat/completions",
        default_model="gpt-4o-mini",
        free_note="platform.openai.com",
    ),
    "grok": ProviderConfig(
        key="grok",
        label="Grok / xAI",
        api_type="openai_compat",
        endpoint="https://api.x.ai/v1/chat/completions",
        default_model="grok-3-mini",
        free_note="console.x.ai",
    ),
}


@dataclass
class CouncilVote:
    provider_key: str
    provider_label: str
    model: str
    pick_code: str      # Valid WD code or "ERROR"
    confidence: str     # e.g. "68%"
    reason: str
    error: str = ""


def build_evidence_prompt(res: PredictionResult, completed: List[MatchRecord]) -> str:
    """Build a compact, hallucination-proof evidence prompt for any LLM (web chat or API)."""
    c1 = res.primary_spec.wd_code
    c2 = res.alternate_spec.wd_code
    c1_team = res.home_team if res.primary_spec.match_winner == "HOME" else res.away_team
    c2_team = res.home_team if res.alternate_spec.match_winner == "HOME" else res.away_team

    lines = [
        "You are an expert SRL T20 cricket pattern analyst.",
        "Analyze the verified historical statistics below and choose between the ONLY TWO valid outcomes for this toss.",
        "",
        f"MATCH #{res.seq_num} ({res.match_id}): {res.fixture} | Slot {res.slot} ({res.time_str})",
        f"TOSS HINT: {res.toss_winner_team} ({res.toss_winner_side}) won toss and elected to {res.toss_decision}.",
        "",
        "VALID OUTCOME OPTIONS (YOU MUST PICK ONE):",
        f"  Option A: {c1} ({c1_team} {res.primary_spec.win_style}S & WINS)",
        f"  Option B: {c2} ({c2_team} {res.alternate_spec.win_style}S & WINS)",
        "",
        f"STATISTICAL ENGINE BASELINE: {c1} ({res.primary_win_prob*100:.1f}%, {res.confidence})",
        "",
        "1. EXACT IDENTICAL TWINS (Same fixture, slot/time, toss winner & decision):",
    ]
    if res.exact_twins:
        for m in res.exact_twins[-8:]:
            lines.append(f"  - #{m.seq_num}: {m.fixture} -> {m.wd_code} | {m.score}")
    else:
        lines.append("  - None found.")

    lines.append("")
    lines.append("2. VENUE + TOSS TWINS (All slots for same Home-Away & toss):")
    if res.venue_toss_twins:
        for m in res.venue_toss_twins[-8:]:
            lines.append(f"  - #{m.seq_num}: {m.fixture} -> {m.wd_code} | {m.score}")
    else:
        lines.append("  - None found.")

    lines.append("")
    lines.append(f"3. HEAD-TO-HEAD OVERALL ({res.home_team} vs {res.away_team}, {len(res.h2h_matches)} matches):")
    h_h2h = sum(1 for m in res.h2h_matches if m.winner_team == res.home_team)
    a_h2h = len(res.h2h_matches) - h_h2h
    lines.append(f"  Total: {res.home_team} {h_h2h} - {res.away_team} {a_h2h}")
    for m in res.h2h_matches[-6:]:
        lines.append(f"  - #{m.seq_num}: {m.fixture} -> {m.wd_code} | {m.score}")

    lines.append("")
    c1_slot = sum(1 for m in res.slot_toss_matches if m.wd_code == c1)
    c2_slot = sum(1 for m in res.slot_toss_matches if m.wd_code == c2)
    lines.append(f"4. SLOT {res.slot} ({res.time_str}) + SAME TOSS ({len(res.slot_toss_matches)} matches): {c1}={c1_slot}, {c2}={c2_slot}")
    recent_slot = res.slot_toss_matches[-8:]
    if recent_slot:
        rc1 = sum(1 for m in recent_slot if m.wd_code == c1)
        rc2 = len(recent_slot) - rc1
        lines.append(f"  Last {len(recent_slot)} in this slot+toss: {c1}={rc1}, {c2}={rc2}")

    h_rw = sum(1 for m in res.home_role_matches if m.winner_team == res.home_team)
    a_rw = sum(1 for m in res.away_role_matches if m.winner_team == res.away_team)
    lines.extend([
        "",
        "5. TEAM ROLE SPLITS & FORM:",
        f"  - {res.home_team} Home in this role: {h_rw}/{len(res.home_role_matches)}",
        f"  - {res.away_team} Away in this role: {a_rw}/{len(res.away_role_matches)}",
        f"  - Elo: {res.home_team} {res.elo_ratings.get(res.home_team, 1500):.1f} vs {res.away_team} {res.elo_ratings.get(res.away_team, 1500):.1f}",
    ])

    h_last5 = [m for m in completed if res.home_team in (m.home_team, m.away_team)][-5:]
    a_last5 = [m for m in completed if res.away_team in (m.home_team, m.away_team)][-5:]
    lines.append("  - " + res.home_team + " Last 5: " + ", ".join(f"#{m.seq_num}({'W' if m.winner_team == res.home_team else 'L'})" for m in h_last5))
    lines.append("  - " + res.away_team + " Last 5: " + ", ".join(f"#{m.seq_num}({'W' if m.winner_team == res.away_team else 'L'})" for m in a_last5))

    lines.extend([
        "",
        "Respond ONLY with valid JSON in this exact format:",
        f'{{"pick": "{c1} or {c2}", "confidence": "50-99%", "reason": "concise 2-sentence explanation citing the strongest pattern"}}',
    ])
    return "\n".join(lines)


def _parse_llm_vote(raw_text: str, valid_codes: Tuple[str, str], cfg: ProviderConfig, model: str) -> CouncilVote:
    text = raw_text.strip()
    pick = ""
    conf = "?"
    reason = text

    # Try extracting JSON block
    json_match = re.search(r"\{.*?\}", text, re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            pick_raw = str(obj.get("pick", "")).strip().upper()
            for code in valid_codes:
                if code in pick_raw:
                    pick = code
                    break
            conf = str(obj.get("confidence", "?")).strip()
            reason = str(obj.get("reason", text)).strip()
        except Exception:
            pass

    if not pick:
        upper = text.upper()
        for code in valid_codes:
            if code in upper:
                pick = code
                break

    if not pick:
        return CouncilVote(cfg.key, cfg.label, model, "ERROR", "?", text[:300], error="Could not parse valid outcome code from response.")

    return CouncilVote(cfg.key, cfg.label, model, pick, conf, reason)


def _call_single_provider(
    cfg: ProviderConfig,
    api_key: str,
    model: str,
    prompt: str,
    valid_codes: Tuple[str, str],
    timeout: int = 30,
) -> CouncilVote:
    use_model = model.strip() or cfg.default_model
    try:
        if cfg.api_type == "gemini":
            url = cfg.endpoint.format(model=use_model, api_key=api_key.strip())
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2},
            }
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "SRL-Pattern-Predictor/1.0",
            }
        else:
            url = cfg.endpoint
            payload = {
                "model": use_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key.strip()}",
                "User-Agent": "SRL-Pattern-Predictor/1.0",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))

        if cfg.api_type == "gemini":
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            raw_text = data["choices"][0]["message"]["content"]

        return _parse_llm_vote(raw_text, valid_codes, cfg, use_model)

    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")[:200]
        return CouncilVote(cfg.key, cfg.label, use_model, "ERROR", "?", "", error=f"HTTP {exc.code}: {err_body}")
    except Exception as exc:
        return CouncilVote(cfg.key, cfg.label, use_model, "ERROR", "?", "", error=str(exc))


def query_ai_council(
    res: PredictionResult,
    completed: List[MatchRecord],
    enabled_providers: List[Tuple[str, str, str]],  # [(provider_key, api_key, model), ...]
) -> Tuple[str, List[CouncilVote]]:
    """
    Query all enabled LLM providers in parallel.
    Returns (prompt_text, list_of_votes).
    """
    prompt = build_evidence_prompt(res, completed)
    valid_codes = (res.primary_spec.wd_code, res.alternate_spec.wd_code)
    votes: List[CouncilVote] = []

    active = [(k, key, mod) for k, key, mod in enabled_providers if k in PROVIDERS and key.strip()]
    if not active:
        return prompt, votes

    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        futures = {
            pool.submit(_call_single_provider, PROVIDERS[k], key, mod, prompt, valid_codes): k
            for k, key, mod in active
        }
        for fut in as_completed(futures):
            votes.append(fut.result())

    # Sort votes in PROVIDERS order
    order = list(PROVIDERS.keys())
    votes.sort(key=lambda v: order.index(v.provider_key) if v.provider_key in order else 99)
    return prompt, votes
