import os, sys, re, json, time, types
os.environ["GROQ_API_KEY"] = "dummy"
sys.path.insert(0, os.path.dirname(__file__))
time.sleep = lambda *_: None            # no real waiting in tests

from fastapi.testclient import TestClient
from app.main import app
from app.db.client import supabase
from app import store
from app.auth import get_current_user_id
from app.engine import content_generation as cg, verification as vf, templates_config as tc, storage
from app.routers import reports as R
from docx import Document

DAILY = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_x` service tier "
         "`on_demand` on tokens per day (TPD): Limit 200000, Used 199755, Requested 902. "
         "Please try again in 4m43.824s. Need more tokens?")
MINUTE = ("Rate limit reached ... on tokens per minute (TPM): Limit 8000, Used 7900, Requested 900. "
          "Please try again in 7.66s.")

class Err(Exception):
    def __init__(self, status, msg): super().__init__(f"Error code: {status} - {msg}"); self.status_code = status

class FakeGroq:
    """Scripted stand-in for the Groq client. `script` is a list of callables run per call index."""
    def __init__(self): self.calls = []; self.fail = lambda kind, n, section: None
        # fail(kind, n, section): return an Exception to raise, or None
    @property
    def chat(self): return self
    @property
    def completions(self): return self
    def create(self, model, messages, max_completion_tokens, **kw):
        sysmsg, user = messages[0]["content"], messages[-1]["content"]
        if "ONE section of a college project report" in sysmsg:
            kind = "gen"; section = re.search(r'ONLY this section: "(.*?)"', user).group(1)
            body = {"intro": f"Intro of {section}", "table": None,
                    "subsections": [{"heading": f"{section} A", "text": "- point 1\n- point 2", "table": None}]}
        elif "strict academic report reviewer" in sysmsg:
            kind = "rev"; section = re.search(r'Section being reviewed: "(.*?)"', user).group(1)
            body = {"clean": True, "issues": []}
        else:
            raise AssertionError("unexpected prompt")
        n = sum(1 for c in self.calls if c[0] == kind and c[2] == "ok")
        err = self.fail(kind, n, section)
        self.calls.append((kind, section, "err" if err else "ok"))
        if err: raise err
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(body)))])
    def count(self, kind): return sum(1 for c in self.calls if c[0] == kind and c[2] == "ok")

fake = FakeGroq()
cg.get_client = lambda: fake
vf.get_client = lambda: fake
client = TestClient(app)
app.dependency_overrides[get_current_user_id] = lambda: "user-1"

SECTIONS = ["Abstract", "Introduction", "Methodology", "Conclusion"]
def payload(**kw):
    d = {"topic": "Test Topic", "sections": SECTIONS, "user_prompt": "write it", "template_name": "x.docx"}
    d.update(kw); return d

def fresh():
    supabase.reset(); storage.UPLOADED.clear(); tc.MODE["dual"] = False
    fake.calls.clear(); fake.fail = lambda *a: None

def report():  return supabase.rows[0]
def labels():  return [e[1]["progress"]["label"] for e in supabase.log if e[0] == "update" and "progress" in e[1]]
def docx_headings(rid):
    d = Document(storage.UPLOADED[rid]); return [p.text for p in d.paragraphs if p.text.strip()]
ok = lambda name: print(f"PASS  {name}")

# ---------- A. happy path + specific live status ----------
fresh()
r = client.post("/reports/generate", json=payload()); rid = r.json()["report_id"]
assert r.json()["status"] == "queued"
rep = report()
assert rep["status"] == "completed", rep["status"]
assert rep["pipeline_state"] is None and rep["final_file_url"].endswith(f"{rid}.docx")
assert rep["request_data"]["topic"] == "Test Topic"
ls = labels()
for expect in ["Writing section 1 of 4: Abstract", "Writing section 4 of 4: Conclusion",
               "Checking section 1 of 4: Abstract", "Checking section 4 of 4: Conclusion", "Your report is ready"]:
    assert expect in ls, (expect, ls)
assert fake.count("gen") == 4 and fake.count("rev") == 4
st = client.get(f"/reports/{rid}/status").json()
assert st["status"] == "completed" and st["progress"]["total"] == 4 and st["progress"]["verified"] == 4
heads = docx_headings(rid)
order = [h for h in heads if h in SECTIONS or any(h.endswith(s) for s in SECTIONS)]
idx = [next(i for i, h in enumerate(heads) if s in h) for s in SECTIONS]
assert idx == sorted(idx), (idx, heads)   # sections in request order despite jsonb key reordering
ok("A happy path: per-section status, saved request, docx in correct order")

# ---------- B. daily limit mid-generation -> paused, then resume w/o regenerating ----------
fresh()
fake.fail = lambda kind, n, section: Err(429, DAILY) if kind == "gen" and n >= 2 else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
rep = report()
assert rep["status"] == "paused" and rep["error"] is None, (rep["status"], rep["error"])
assert [e["key"] for e in rep["pipeline_state"]["generated"]] == ["Abstract", "Introduction"]
p = rep["progress"]
assert p["generated"] == 2 and p["total"] == 4 and p["pause_reason"] == "daily_limit"
assert abs(p["retry_after_seconds"] - 283.824) < 0.01 and "2 of 4 sections written" in p["label"] and "5 minutes" in p["label"], p["label"]
assert fake.calls.count(("gen", "Methodology", "err")) == 1       # stopped at once, no retry storm
st = client.get(f"/reports/{rid}/status").json(); assert st["status"] == "paused"
before = fake.count("gen")
fake.fail = lambda *a: None
r = client.post(f"/reports/{rid}/resume"); assert r.status_code == 200, r.text
rep = report(); assert rep["status"] == "completed"
assert fake.count("gen") - before == 2, "resume must only write the 2 missing sections"
assert fake.count("gen") == 4
ok("B daily limit pauses with 2 sections saved; resume writes only the missing 2")

# ---------- C. limit during verification ----------
fresh()
fake.fail = lambda kind, n, section: Err(429, DAILY) if kind == "rev" and n >= 2 else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
rep = report(); assert rep["status"] == "paused"
assert len(rep["pipeline_state"]["generated"]) == 4 and len(rep["pipeline_state"]["verified"]) == 2
assert "all 4 sections written, 2 of 4 checked" in rep["progress"]["label"], rep["progress"]["label"]
g0, v0 = fake.count("gen"), fake.count("rev"); fake.fail = lambda *a: None
client.post(f"/reports/{rid}/resume")
assert report()["status"] == "completed" and fake.count("gen") == g0 and fake.count("rev") - v0 == 2
ok("C pause during verification; resume re-checks only the 2 unchecked sections, rewrites none")

# ---------- D. double click / wrong state ----------
fresh()
fake.fail = lambda kind, n, section: Err(429, DAILY) if kind == "gen" and n >= 1 else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
assert store.claim_for_resume(rid) is True
assert store.claim_for_resume(rid) is False                       # second click loses
r = client.post(f"/reports/{rid}/resume"); assert r.status_code == 409   # status now 'queued'
fresh(); rid = client.post("/reports/generate", json=payload()).json()["report_id"]   # completed report
assert client.post(f"/reports/{rid}/resume").status_code == 409
assert client.post("/reports/nope/resume").status_code == 404
ok("D resume is race-safe; completed/unknown reports are refused")

# ---------- E/F. per-minute limits ----------
fresh()
fake.fail = lambda kind, n, section: Err(429, MINUTE) if kind == "gen" and section == "Introduction" and not getattr(fake, "_m", 0) >= 2 and not setattr(fake, "_m", getattr(fake, "_m", 0) + 1) else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
assert report()["status"] == "completed" and fake.count("gen") == 4
ok("F per-minute 429 twice then success: waits and retries, report completes")
fresh()
fake.fail = lambda kind, n, section: Err(429, MINUTE) if kind == "gen" and n >= 1 else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
rep = report(); assert rep["status"] == "paused" and rep["progress"]["pause_reason"] == "rate_limit_exhausted"
assert len(rep["pipeline_state"]["generated"]) == 1
ok("E per-minute 429 that never clears: pauses (not fails) after retries, 1 section saved")

# ---------- G. ordinary error -> failed but resumable ----------
fresh()
fake.fail = lambda kind, n, section: Err(500, "boom") if kind == "gen" and n == 2 else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
rep = report(); assert rep["status"] == "failed" and "boom" in rep["error"]
assert len(rep["pipeline_state"]["generated"]) == 2 and "finished sections are saved" in rep["progress"]["label"]
fake.fail = lambda *a: None; client.post(f"/reports/{rid}/resume")
assert report()["status"] == "completed" and fake.count("gen") == 4
ok("G non-limit error -> failed with sections kept; 'try again' resumes")

# ---------- H. missing image checked BEFORE spending tokens ----------
fresh()
rid = client.post("/reports/generate", json=payload(images=[{"section": "Abstract", "image_id": "missing.png"}])).json()["report_id"]
rep = report(); assert rep["status"] == "failed" and "missing.png" in rep["error"] and not fake.calls
ok("H missing figure fails immediately with zero Groq calls")

# ---------- I. ownership ----------
fresh(); fake.fail = lambda kind, n, section: Err(429, DAILY) if kind == "gen" else None
rid = client.post("/reports/generate", json=payload()).json()["report_id"]
app.dependency_overrides[get_current_user_id] = lambda: "someone-else"
assert client.post(f"/reports/{rid}/resume").status_code == 403
assert client.get(f"/reports/{rid}/status").status_code == 403
app.dependency_overrides[get_current_user_id] = lambda: "user-1"
ok("I other users get 403 on status and resume")

# ---------- J. dual-circuit keys + order ----------
fresh(); tc.MODE["dual"] = True
body = payload(sections=["Introduction", "Circuit Design"], circuit_1_name="Wein Bridge", circuit_1_details="d1",
               circuit_2_name="Astable", circuit_2_details="d2")
fake.fail = lambda kind, n, section: Err(429, DAILY) if kind == "gen" and n >= 3 else None
rid = client.post("/reports/generate", json=body).json()["report_id"]
assert [e["key"] for e in report()["pipeline_state"]["generated"]] == ["Wein Bridge - Introduction", "Wein Bridge - Circuit Design", "Astable - Introduction"]
fake.fail = lambda *a: None; client.post(f"/reports/{rid}/resume")
assert report()["status"] == "completed" and fake.count("gen") == 4
ok("J dual-circuit mode: composite keys saved in order and resumed correctly")

# ---------- K. guarantees: prompts and docx builder untouched ----------
import filecmp, difflib
for f in ["engine/docx_builder.py", "engine/groq_client.py"]:
    assert filecmp.cmp(f"/home/claude/orig/app/{f}", f"app/{f}", shallow=False), f
orig = open("/home/claude/orig/app/engine/content_generation.py").read()
new = open("app/engine/content_generation.py").read()
grab = lambda t: t[t.index("SCAFFOLD_SYSTEM_PROMPT = ("):t.index("def _status_code_of") if "class GroqQuotaPause" not in t else t.index("class GroqQuotaPause")]
assert grab(orig).strip() == grab(new).strip()
v_o = open("/home/claude/orig/app/engine/verification.py").read(); v_n = open("app/engine/verification.py").read()
cut = lambda t: t[:t.index("def verify_one_section") if "def verify_one_section" in t else t.index("def verify_and_fix_report")]
assert cut(v_o) == cut(v_n)
ok("K docx_builder, groq_client, generation prompt and review/fix prompts are byte-identical")
print("\nALL TESTS PASSED")
