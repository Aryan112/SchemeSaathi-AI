"""No network calls, no Gemini requests and no real user accounts."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import sleep
from unittest.mock import patch
from fastapi.testclient import TestClient
from scheme_ai.catalog import Record
from .server import make_app
from .store import UserError, password_digest, credentials

ORIGIN="http://127.0.0.1:8780"
class FakeDB:
    def __init__(self):
        self.saved={}
        self.progress_rows={}
        self.ai_calls=0
    def initialize(self):pass
    def user(self,token):return token if token in ("one@example.test","two@example.test") else None
    def authenticate(self,path,email,password,token):return email
    def logout(self,token):pass
    def snapshot(self,user):return sorted(self.saved.get(user,set())),self.progress_rows.get(user,{})
    def account(self,token):
        user=self.user(token);saved,progress=self.snapshot(user)
        return {"user":user,"saved":saved,"progress":progress}
    def save_for_session(self,token,record,on):
        user=self.user(token)
        if not user:raise UserError("Sign in to update your shortlist.")
        self.save(user,record,on)
        return {"id":record,"on":on}
    def progress_for_session(self,token,record,stage,exam):
        user=self.user(token)
        if not user:raise UserError("Sign in to update your shortlist.")
        self.progress(user,record,stage,exam)
        return {"id":record,"stage":stage,"exam":str(exam or "")}
    def save(self,user,record,on):
        items=self.saved.setdefault(user,set())
        if on:items.add(record)
        else:
            items.discard(record)
            self.progress_rows.setdefault(user,{}).pop(record,None)
        return sorted(items)
    def progress(self,user,record,stage,exam):
        self.save(user,record,True)
        self.progress_rows.setdefault(user,{})[record]=[stage,str(exam or "")]
    def reserve_ai(self,user):self.ai_calls+=1
class FakeServices:
    def records(self):
        return [Record("SCH001","scheme","Skill scheme",{"name":"Skill scheme","id":"SCH001","state":"All India","category":"Skills & Employment"}),Record("VAC001","vacancy","CSE job",{"title":"CSE job","id":"VAC001","status":"open","category":"Employment"})]
    def retrieve(self,question,rows):return rows
    def answer(self,question,rows,config):return {"answer":"Check [VAC001].","matches":[rows[1]]}

class APITests(unittest.TestCase):
    def setUp(self):
        self.storage=FakeDB()
        self.patcher=patch("scheme_ai.catalog.vacancy_status",lambda r:r.data["status"])
        self.patcher.start()
        self.client=TestClient(make_app(self.storage,FakeServices()),base_url=ORIGIN)
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None)
        self.patcher.stop()
    def post(self,path,p=None,origin=ORIGIN):
        return self.client.post("/"+path,json=p or {},headers={"Origin":origin})
    def login(self,email):
        return self.post("login",{"email":email,"password":"longunique-test-password"})
    def test_origin_missing_wrong_and_wrong_host(self):
        self.assertEqual(self.client.post("/catalog",json={}).status_code,403)
        self.assertEqual(self.post("catalog",origin="https://bad.example").status_code,403)
        self.assertEqual(self.client.get("/",headers={"host":"bad.example"}).status_code,400)
    def test_home_and_catalog(self):
        response=self.client.get("/")
        self.assertEqual(response.status_code,200)
        self.assertIn("script-src 'sha256-",response.headers["Content-Security-Policy"])
        data=self.post("catalog").json()
        self.assertEqual(len(data["rows"]),2)
        self.assertIsNone(data["user"])
    def test_guest_save_and_ai_require_account(self):
        self.assertEqual(self.post("save",{"id":"VAC001","on":True}).status_code,400)
        self.assertEqual(self.post("ask",{"question":"CSE jobs"}).status_code,400)
        self.assertEqual(self.storage.ai_calls,0)
    def test_guest_local_search_has_no_api_quota_cost(self):
        data=self.post("ask",{"question":"CSE jobs","local":"on"}).json()
        self.assertIn("VAC001",data["ids"])
        self.assertEqual(self.storage.ai_calls,0)
    def test_account_separation_and_tracker(self):
        cookie=self.login("one@example.test").headers["set-cookie"].lower()
        self.assertIn("httponly",cookie);self.assertIn("samesite=strict",cookie)
        self.assertEqual(self.post("progress",{"id":"VAC001","stage":"Exam scheduled","exam":"2027-01-01"}).status_code,200)
        self.assertEqual(self.post("catalog").json()["progress"]["VAC001"],["Exam scheduled","2027-01-01"])
        self.post("logout")
        self.login("two@example.test")
        self.assertEqual(self.post("catalog").json()["saved"],[])
        self.login("one@example.test")
        self.post("save",{"id":"VAC001","on":False})
        self.assertEqual(self.post("catalog").json()["progress"],{})
    def test_invalid_input(self):
        self.login("one@example.test")
        for path,p in [("save",{"id":"INVALID","on":True}),("save",{"id":"VAC001","on":"true"}),("progress",{"id":"VAC001","stage":"Exam scheduled","exam":""}),("matches",{"age":131}),("ask",{"local":"on","question":"a"*1001})]:
            self.assertEqual(self.post(path,p).status_code,400)
        self.assertEqual(self.post("ask",{"question":"a"*12001}).status_code,413)
    def test_ai_reserves_budget_before_answer(self):
        self.login("one@example.test")
        with patch("cloud.server.gemini_config",return_value=("fake","gemini-test")):
            self.assertEqual(self.post("ask",{"question":"CSE jobs"}).json()["ids"],["VAC001"])
            self.assertEqual(self.storage.ai_calls,1)
            with patch.object(self.storage,"reserve_ai",side_effect=UserError("Usage limit reached.")):
                self.assertEqual(self.post("ask",{"question":"CSE jobs"}).status_code,400)
    def test_regular_requests_wait_instead_of_immediately_failing(self):
        self.login("one@example.test")
        entered=0
        lock=Lock()
        ready=Event()
        release=Event()
        original=self.storage.save
        def slow_save(*args):
            nonlocal entered
            with lock:
                entered+=1
                if entered==4:ready.set()
            if not release.wait(3):
                raise RuntimeError("test timed out")
            return original(*args)
        with patch.object(self.storage,"save",side_effect=slow_save):
            with ThreadPoolExecutor(max_workers=5) as executor:
                jobs=[executor.submit(self.post,"save",{"id":"VAC001","on":True}) for _ in range(4)]
                self.assertTrue(ready.wait(3))
                fifth=executor.submit(self.post,"save",{"id":"SCH001","on":True})
                sleep(.3)
                release.set()
                self.assertEqual([j.result(timeout=5).status_code for j in jobs+[fifth]],[200]*5)
    def test_public_browsing_does_not_touch_account_database(self):
        self.login("one@example.test")
        with patch.object(self.storage,"account",side_effect=AssertionError("Remote DB access")),patch.object(self.storage,"user",side_effect=AssertionError("Remote DB access")):
            self.assertEqual(self.post("catalog",{"public":True}).status_code,200)
            self.assertEqual(self.post("ask",{"question":"CSE jobs","local":True}).status_code,200)
            self.assertEqual(self.post("matches",{"level":"Graduate","work":"Unemployed","age":"22","goal":"Any scheme","field":"CSE","state":"Uttar Pradesh","income":""}).status_code,200)
    def test_account_endpoint_keeps_private_state_separate(self):
        self.login("one@example.test")
        self.assertEqual(self.post("save",{"id":"VAC001","on":True}).json(),{"id":"VAC001","on":True})
        self.assertEqual(self.post("account").json()["saved"],["VAC001"])
        self.assertEqual(self.post("catalog",{"public":True}).json()["saved"],[])
        self.login("two@example.test")
        self.assertEqual(self.post("account").json()["saved"],[])
    def test_save_and_remove_each_use_one_authorized_query(self):
        from unittest.mock import MagicMock
        from contextlib import contextmanager
        from cloud.store import Database,hash_token
        db=object.__new__(Database)
        connection=MagicMock()
        connection.execute.return_value.fetchone.return_value=("one@example.test",)
        count=0
        @contextmanager
        def connect():
            nonlocal count
            count+=1
            yield connection
        db.connect=connect
        for on in (True,False):
            self.assertEqual(db.save_for_session("test-session","VAC001",on),{"id":"VAC001","on":on})
            self.assertEqual(connection.execute.call_args.args[1],(hash_token("test-session"),"VAC001"))
        self.assertEqual(count,2)
        self.assertEqual(connection.execute.call_count,2)
        connection.execute.return_value.fetchone.return_value=None
        with self.assertRaises(UserError):db.save_for_session("invalid","VAC001",True)
    def test_account_snapshot_handles_empty_and_saved_rows(self):
        from unittest.mock import MagicMock
        from contextlib import contextmanager
        from datetime import date
        from cloud.store import Database
        db=object.__new__(Database)
        connection=MagicMock()
        db.connect=lambda:connection
        # Use a yielding mock context manager for both calls.
        @contextmanager
        def connect():yield connection
        db.connect=connect
        connection.execute.return_value.fetchall.return_value=[("one@example.test",None,None,None)]
        self.assertEqual(db.account("token"),{"user":"one@example.test","saved":[],"progress":{}})
        connection.execute.return_value.fetchall.return_value=[("one@example.test","VAC001","Applied",None),("one@example.test","VAC002","Exam scheduled",date(2027,1,1))]
        result=db.account("token")
        self.assertEqual(result["saved"],["VAC001","VAC002"])
        self.assertEqual(result["progress"]["VAC002"],["Exam scheduled","2027-01-01"])
    def test_password_hash_and_validation(self):
        self.assertEqual(credentials("One@Example.Test","a-unique-test-password")[0],"one@example.test")
        with self.assertRaises(UserError):credentials("x","123")
        a=password_digest("a-unique-test-password",b"a"*16)
        b=password_digest("a-unique-test-password",b"b"*16)
        self.assertNotEqual(a,b)
        self.assertEqual(a,password_digest("a-unique-test-password",b"a"*16))
if __name__=="__main__":unittest.main()
