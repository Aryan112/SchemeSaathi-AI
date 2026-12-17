"""SchemeSaathi public demo: compact local semantic search and persistent accounts."""
import asyncio
import base64
import hashlib
import json
import os
import re
from time import monotonic
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from .store import Database, UserError, SESSION_SECONDS
from psycopg_pool import PoolTimeout, TooManyRequests

ROOT=Path(__file__).resolve().parent
STAGES={"Saved","Applied","Exam scheduled","Result awaited","Selected","Rejected"}
MAX_BODY=12000
COOKIE="ss_cloud"

def text(p,key,maxlen,required=True):
    v=p.get(key,"")
    if not isinstance(v,str) or len(v)>maxlen or (required and not v.strip()):
        raise UserError("Check the "+key+" field.")
    return v

def integer(p,key,low,high):
    v=p.get(key)
    if isinstance(v,bool) or not isinstance(v,(str,int)) or not re.fullmatch(r"[0-9]{1,12}",str(v)):
        raise UserError("Check the "+key+" field.")
    n=int(v)
    if not low<=n<=high:raise UserError("Check the "+key+" field.")
    return n

def gemini_config():
    from scheme_ai.answer import DEFAULT_MODEL
    key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    model=os.getenv("GEMINI_MODEL",DEFAULT_MODEL).strip()
    if not key or key.strip().lower() in {"your_api_key","paste_your_key_here"}:
        raise UserError("AI answers are unavailable. Use local search.")
    if not re.fullmatch(r"gemini-[a-zA-Z0-9.\-]+",model):
        raise UserError("Gemini model is not configured. Use local search.")
    return key,model

class Gemini:
    """One REST request, no automatic API retries or client tracing."""
    def __init__(self,key,model):
        self.key=key
        self.model=model
    def invoke(self,messages):
        from types import SimpleNamespace
        system,question=messages[0][1],messages[1][1]
        try:
            with httpx.Client(timeout=45,follow_redirects=False) as client:
                response=client.post(
                    "https://generativelanguage.googleapis.com/v1beta/models/"+self.model+":generateContent",
                    headers={"x-goog-api-key":self.key},
                    json={"systemInstruction":{"parts":[{"text":system}]},
                          "contents":[{"role":"user","parts":[{"text":question}]}],
                          "generationConfig":{"maxOutputTokens":1536,"temperature":0.1}},
                )
                response.raise_for_status()
                data=response.json()
                parts=data.get("candidates",[{}])[0].get("content",{}).get("parts",[])
                return SimpleNamespace(text="\n".join(x.get("text","") for x in parts if not x.get("thought")))
        except (httpx.HTTPError,ValueError,IndexError,TypeError):
            raise UserError("Gemini is unavailable or its quota was reached. Try local search.") from None

class Services:
    """Separate local AI services so cloud storage can be tested independently."""
    def records(self):
        from scheme_ai.catalog import load_catalog
        return load_catalog()
    @lru_cache(maxsize=1)
    def _index(self,fingerprint):
        from scheme_ai.vector_store import open_index
        return open_index(self.records())
    def store(self,rows):
        from scheme_ai.catalog import catalog_hash
        return self._index(catalog_hash(rows))
    def retrieve(self,question,rows):
        from scheme_ai.retrieve import retrieve_records
        return retrieve_records(question,rows,self.store(rows))
    def warm(self):
        # Load and exercise the already-built ONNX model once at startup.
        rows=self.records()
        self.store(rows).encoder.encode(["opportunity search"])
    def answer(self,question,rows,config):
        from scheme_ai.answer import answer_question
        return answer_question(question,rows,self.store(rows),Gemini(*config))

def make_app(db=None, services=None, origin=None):
    from threading import Lock
    origin=(origin or os.getenv("PUBLIC_ORIGIN") or os.getenv("RENDER_EXTERNAL_URL") or "http://127.0.0.1:8780").rstrip("/")
    address=urlsplit(origin)
    secure=address.scheme=="https"
    if address.username or address.path or address.query or address.fragment or not address.hostname:
        raise RuntimeError("PUBLIC_ORIGIN must be a complete origin with no path.")
    if not secure and origin!="http://127.0.0.1:8780":
        raise RuntimeError("Use HTTPS except for the local staging server.")
    ai_lock=Lock()
    services=services or Services()
    html=(ROOT/"index.html").read_text(encoding="utf-8")
    script=re.search(r"<script>(.*?)</script>",html,re.S).group(1)
    script_hash=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    @asynccontextmanager
    async def lifespan(app):
        app.state.db=db if db is not None else Database()
        try:
            await run_in_threadpool(app.state.db.initialize)
            if hasattr(services,"warm"):
                await run_in_threadpool(services.warm)
                print("Local semantic search is warm and ready.",flush=True)
            yield
        finally:
            if hasattr(app.state.db,"close"):
                await run_in_threadpool(app.state.db.close)
    app=FastAPI(title="SchemeSaathi",docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
    # Keep slow Gemini requests and password hashing out of the regular request lane.
    capacity=asyncio.Semaphore(4)
    ai_capacity=asyncio.Semaphore(1)
    auth_capacity=asyncio.Semaphore(1)

    @app.middleware("http")
    async def security(request,call_next):
        # A strict origin check below prevents cross-origin JSON mutations.
        if request.headers.get("host","").lower()!=address.netloc.lower() and not (request.method=="GET" and request.url.path=="/health"):
            return JSONResponse({"error":"Unknown host."},status_code=400)
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["X-Frame-Options"]="DENY"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["Content-Security-Policy"]=(
            "default-src 'none'; script-src 'sha256-"+script_hash+"'; "
            "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        if secure:response.headers["Strict-Transport-Security"]="max-age=31536000"
        return response

    @app.get("/")
    def home():return HTMLResponse(html)
    @app.get("/health")
    def health():return {"status":"ok"}

    def action(path,p,token):
        from scheme_ai.catalog import vacancy_status
        from scheme_ai.recommend import recommend,Profile,GOALS,EDUCATION,EMPLOYMENT
        db=app.state.db
        if path in {"login","signup"}:
            return {},db.authenticate(path,text(p,"email",254),text(p,"password",128),token)
        if path=="logout":
            db.logout(token)
            return {},""
        if path=="account":
            return db.account(token),None
        rows=services.records()
        valid_ids={r.id for r in rows}
        if path=="catalog":
            # Public browsing never waits on Neon. Account hydration is separate.
            account={"user":None,"saved":[],"progress":{}} if p.get("public") is True else db.account(token)
            return dict(**account,goals=list(GOALS),levels=EDUCATION,work=EMPLOYMENT,
                        rows=[dict(r.data,title=r.title,kind=r.kind,stateLabel=vacancy_status(r) if r.kind=="vacancy" else r.data.get("state")) for r in rows]),None
        if path in {"save","progress"}:
            rid=text(p,"id",20)
            if rid not in valid_ids:raise UserError("Unknown opportunity.")
            if path=="save":
                if type(p.get("on")) is not bool:raise UserError("Invalid save request.")
                return db.save_for_session(token,rid,p["on"]),None
            stage=text(p,"stage",40)
            if stage not in STAGES:raise UserError("Select a valid stage.")
            raw=text(p,"exam",10,False)
            try: exam=date.fromisoformat(raw) if raw else None
            except ValueError:raise UserError("Enter a valid exam date.") from None
            if stage=="Exam scheduled" and not exam:raise UserError("Enter the exam date.")
            return db.progress_for_session(token,rid,stage,exam),None
        if path=="matches":
            level=text(p,"level",60)
            work=text(p,"work",60)
            goal=text(p,"goal",100)
            if level not in EDUCATION or work not in EMPLOYMENT or goal not in GOALS:raise UserError("Select valid profile options.")
            profile=Profile(integer(p,"age",14,100),level,text(p,"field",100,False),text(p,"state",100,False) or "Not specified",work,goal,integer(p,"income",0,999999999999) if p.get("income") not in (None,"") else None)
            a,b=recommend(rows,profile)
            return {"results":[dict(id=x.record.id,label=x.label,reasons=x.matches+x.conflicts+x.review) for x in a+b]},None
        if path=="ask":
            question=text(p,"question",1000).strip()
            local=p.get("local") in (True,"on")
            config=None
            if not local:
                user=db.user(token)
                if not user:raise UserError("Sign in for an AI answer, or enable Local search.")
                config=gemini_config()
            # The existing embedding model must not be instantiated concurrently.
            if not ai_lock.acquire(blocking=False):raise UserError("Search is busy. Please try again shortly.")
            try:
                if local:
                    matches=services.retrieve(question,rows)
                    return {"answer":"Local semantic search results. Check the official records below.","ids":[r.id for r in matches]},None
                db.reserve_ai(user)
                result=services.answer(question,rows,config)
                return {"answer":result["answer"],"ids":[r.id for r in result["matches"]]},None
            finally:
                ai_lock.release()
        raise UserError("Unknown request.")

    @app.post("/{path}")
    async def api(path:str,request:Request):
        if request.headers.get("origin")!=origin or request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
            return JSONResponse({"error":"Request origin or type not allowed."},status_code=403)
        if path not in {"catalog","account","signup","login","logout","save","progress","matches","ask"}:
            return JSONResponse({"error":"Unknown request."},status_code=404)
        try:
            data=bytearray()
            async for chunk in request.stream():
                data.extend(chunk)
                if len(data)>MAX_BODY:
                    return JSONResponse({"error":"Request is too large."},status_code=413)
            p=json.loads(data)
            if not isinstance(p,dict):raise UserError("Invalid JSON request.")
            token=request.cookies.get(COOKIE,"")
            gate=ai_capacity if path=="ask" else auth_capacity if path in {"signup","login"} else capacity
            started=monotonic()
            try:await asyncio.wait_for(gate.acquire(),timeout=5 if path!="ask" else .5)
            except TimeoutError:
                print("Request queue full:",path,flush=True)
                return JSONResponse({"error":"Search is busy. Try again shortly." if path=="ask" else "Server is busy. Try again shortly."},status_code=503)
            try:result,cookie=await run_in_threadpool(action,path,p,token)
            finally:
                gate.release()
                print(f"Request {path} completed in {monotonic()-started:.2f}s",flush=True)
            response=JSONResponse(result)
            if cookie is not None:
                response.set_cookie(COOKIE,cookie,max_age=SESSION_SECONDS if cookie else 0,
                                    secure=secure,httponly=True,samesite="strict",path="/")
            return response
        except (UserError,ValueError) as exc:
            # Do not return dependency/SQL/credential details from arbitrary ValueError.
            message=str(exc) if isinstance(exc,UserError) else "Invalid request or catalog data."
            return JSONResponse({"error":message},status_code=400)
        except (PoolTimeout, TooManyRequests):
            print("Database connection pool unavailable:",path,flush=True)
            return JSONResponse({"error":"Database is taking longer to respond. Please try again shortly."},status_code=503)
        except Exception as exc:
            # Never print secrets, SQL parameters, question or traceback into public logs.
            print("Request failed:",type(exc).__name__,flush=True)
            return JSONResponse({"error":"Could not complete the request. Try again shortly."},status_code=503)
    return app

app=make_app()

if __name__=="__main__":
    import uvicorn
    # This command intentionally serves only the user's Mac, never a public interface.
    uvicorn.run(app,host="127.0.0.1",port=8780,access_log=False)
