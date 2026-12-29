"""Optional endpoint-model advisory layer.

Works with ALL common providers via env keys, and core works with none:
- Gemini: ODF_GEMINI_API_KEY (or GEMINI_API_KEY), model ODF_GEMINI_MODEL
- OpenAI: ODF_OPENAI_API_KEY (or OPENAI_API_KEY), ODF_OPENAI_MODEL
- Anthropic: ODF_ANTHROPIC_API_KEY, ODF_ANTHROPIC_MODEL
- Any OpenAI-compatible endpoint: ODF_LLM_BASE_URL + ODF_LLM_API_KEY + ODF_LLM_MODEL
Advisory ONLY: explains a finished report, never produces/alters the
forensic score, never receives media (only redacted score summary).
Keys from env only, never logged/returned."""
from __future__ import annotations
import json, os, urllib.request, urllib.parse

def _env(*names):
    for n in names:
        if os.environ.get(n): return os.environ[n]
    return None

def provider_status():
    return {
      "gemini":{"configured":bool(_env("ODF_GEMINI_API_KEY","GEMINI_API_KEY")),
                "model":os.environ.get("ODF_GEMINI_MODEL","gemini-flash-lite-latest"),"role":"advisory_only"},
      "openai":{"configured":bool(_env("ODF_OPENAI_API_KEY","OPENAI_API_KEY")),
                "model":os.environ.get("ODF_OPENAI_MODEL","gpt-4o-mini"),"role":"advisory_only"},
      "anthropic":{"configured":bool(_env("ODF_ANTHROPIC_API_KEY","ANTHROPIC_API_KEY")),
                   "model":os.environ.get("ODF_ANTHROPIC_MODEL","claude-3-5-haiku-latest"),"role":"advisory_only"},
      "openai_compatible":{"configured":bool(os.environ.get("ODF_LLM_BASE_URL") and os.environ.get("ODF_LLM_MODEL")),
                   "base_url_host":urllib.parse.urlparse(os.environ.get("ODF_LLM_BASE_URL","")).hostname,
                   "model":os.environ.get("ODF_LLM_MODEL"),"role":"advisory_only"},
      "core_works_without_any_provider":True}

def _post(url,headers,body):
    u=urllib.parse.urlparse(url)
    if u.scheme!="https": raise ValueError("provider endpoint must be https")
    req=urllib.request.Request(url,data=json.dumps(body).encode(),
        headers={"Content-Type":"application/json",**headers},method="POST")
    with urllib.request.urlopen(req,timeout=60) as r:  # nosec B310 - scheme validated https above
        return json.loads(r.read().decode())

def _summary(report):
    f=report.get("fusion",{})
    return {"assessment":report.get("overall_assessment"),"fusion_score":f.get("score"),
            "uncertainty":f.get("uncertainty"),
            "modules":{k:{"score":v.get("score"),"available":v.get("available")}
                       for k,v in report.get("modules",{}).items()},
            "limitations":report.get("limitations",[])[:5]}

PROMPT=("Explain this deepfake-forensics report summary in plain language. "
        "Do NOT change the assessment or score. State it is probabilistic "
        "evidence, not proof. Summary: ")

def advise(report, provider="auto"):
    """Return advisory text or unavailable status. Never alters report."""
    st=provider_status()
    order=["gemini","openai","anthropic","openai_compatible"] if provider=="auto" else [provider]
    chosen=next((p for p in order if st.get(p,{}).get("configured")),None)
    if not chosen:
        return {"available":False,"provider":None,
                "note":"No endpoint key configured; core forensic result is complete without it."}
    text=PROMPT+json.dumps(_summary(report))
    try:
        if chosen=="gemini":
            key=_env("ODF_GEMINI_API_KEY","GEMINI_API_KEY"); model=st["gemini"]["model"]
            d=_post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    {"x-goog-api-key":key},{"contents":[{"parts":[{"text":text}]}]})
            out=d["candidates"][0]["content"]["parts"][0]["text"]
        elif chosen=="anthropic":
            key=_env("ODF_ANTHROPIC_API_KEY","ANTHROPIC_API_KEY")
            d=_post("https://api.anthropic.com/v1/messages",
                    {"x-api-key":key,"anthropic-version":"2023-06-01"},
                    {"model":st["anthropic"]["model"],"max_tokens":600,
                     "messages":[{"role":"user","content":text}]})
            out=d["content"][0]["text"]
        else:
            if chosen=="openai":
                base="https://api.openai.com/v1"; key=_env("ODF_OPENAI_API_KEY","OPENAI_API_KEY"); model=st["openai"]["model"]
            else:
                base=os.environ["ODF_LLM_BASE_URL"].rstrip("/"); key=os.environ.get("ODF_LLM_API_KEY",""); model=os.environ["ODF_LLM_MODEL"]
            d=_post(base+"/chat/completions",{"Authorization":f"Bearer {key}"},
                    {"model":model,"messages":[{"role":"user","content":text}]})
            out=d["choices"][0]["message"]["content"]
        return {"available":True,"provider":chosen,"advisory":out,
                "note":"Advisory explanation only; forensic score unchanged. No media was sent."}
    except Exception as e:
        return {"available":False,"provider":chosen,"error":type(e).__name__,
                "note":"Provider failed; core forensic result unaffected."}
