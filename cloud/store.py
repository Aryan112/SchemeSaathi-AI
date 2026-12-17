"""PostgreSQL persistence for public demo accounts, saved records and quotas."""
import hashlib
import os
import re
import secrets
from contextlib import contextmanager
from datetime import datetime
from threading import Lock
from zoneinfo import ZoneInfo

import psycopg
import certifi
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS ss_users (
  email TEXT PRIMARY KEY, salt BYTEA NOT NULL, digest BYTEA NOT NULL
);
CREATE TABLE IF NOT EXISTS ss_sessions (
  token TEXT PRIMARY KEY, email TEXT NOT NULL REFERENCES ss_users(email) ON DELETE CASCADE,
  expires TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS ss_saved (
  email TEXT NOT NULL REFERENCES ss_users(email) ON DELETE CASCADE,
  id TEXT NOT NULL, PRIMARY KEY(email,id)
);
CREATE TABLE IF NOT EXISTS ss_progress (
  email TEXT NOT NULL, id TEXT NOT NULL, stage TEXT NOT NULL, exam DATE,
  PRIMARY KEY(email,id),
  FOREIGN KEY(email,id) REFERENCES ss_saved(email,id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ss_quota (
  bucket TEXT NOT NULL, window_start BIGINT NOT NULL,
  used INTEGER NOT NULL CHECK(used >= 1), PRIMARY KEY(bucket,window_start)
);
"""
SESSION_SECONDS = 8 * 3600
HASH_LOCK = Lock()

class UserError(Exception):
    pass

def hash_token(value):
    return hashlib.sha256(value.encode()).hexdigest()

def password_digest(password, salt):
    # Bound concurrent memory-intensive password computations.
    with HASH_LOCK:
        return hashlib.scrypt(password.encode(), salt=salt, n=32768, r=8, p=3,
                              maxmem=64 * 1024 * 1024)

def credentials(email, password):
    if not isinstance(email,str) or not isinstance(password,str):
        raise UserError("Enter an email and password.")
    email = email.strip().lower()
    if len(email)>254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email) or not 12<=len(password)<=128:
        raise UserError("Use a valid email and a password of 12 to 128 characters.")
    return email, password

class Database:
    def __init__(self, url=None):
        self.url = url or os.getenv("DATABASE_URL")
        if not self.url:
            raise RuntimeError("DATABASE_URL is missing. Add it to your private environment.")
        # Reuse a small number of connections rather than repeatedly performing TLS
        # and authentication. Close idle connections and check for stale Neon sessions.
        self.pool = ConnectionPool(
            conninfo=self.url,
            kwargs={"sslmode":"verify-full", "sslrootcert":certifi.where(),
                    "connect_timeout":10, "autocommit":False, "prepare_threshold":None},
            min_size=0, max_size=4, max_waiting=16, timeout=15,
            max_idle=60, max_lifetime=1800, reconnect_timeout=30, num_workers=2,
            check=ConnectionPool.check_connection, open=False,
        )
        self.pool.open()
    def close(self):
        self.pool.close()
    @contextmanager
    def connect(self):
        with self.pool.connection() as conn:
            conn.execute("SET LOCAL statement_timeout = '10s'")
            yield conn
    def initialize(self):
        with self.connect() as conn:
            conn.execute(SCHEMA)
            conn.execute("DELETE FROM ss_sessions WHERE expires<=now()")
            conn.execute("DELETE FROM ss_quota WHERE window_start < extract(epoch FROM now())::bigint-172800")
    def _session_user(self,conn,token):
        if not token or len(token)>64:return None
        row=conn.execute("SELECT email FROM ss_sessions WHERE token=%s AND expires>now()",(hash_token(token),)).fetchone()
        return row[0] if row else None
    def user(self,token):
        if not token or len(token)>64:return None
        with self.connect() as conn:
            return self._session_user(conn,token)
    def account(self,token):
        # One query validates the session and fetches the entire account snapshot.
        # The left join retains an authenticated account with no saved records.
        if not token or len(token)>64:return {"user":None,"saved":[],"progress":{}}
        with self.connect() as conn:
            rows=conn.execute("""
                SELECT s.email, a.id, p.stage, p.exam
                FROM ss_sessions s
                LEFT JOIN ss_saved a ON a.email=s.email
                LEFT JOIN ss_progress p ON p.email=a.email AND p.id=a.id
                WHERE s.token=%s AND s.expires>now()
                ORDER BY a.id
            """,(hash_token(token),)).fetchall()
            if not rows:return {"user":None,"saved":[],"progress":{}}
            return {"user":rows[0][0],"saved":[r[1] for r in rows if r[1] is not None],
                    "progress":{r[1]:[r[2],r[3].isoformat() if r[3] else ""] for r in rows if r[2] is not None}}
    def logout(self,token):
        if token and len(token)<=64:
            with self.connect() as conn:
                conn.execute("DELETE FROM ss_sessions WHERE token=%s",(hash_token(token),))
    def reserve(self,limits,window_start):
        # One transaction, common key ordering prevents deadlocks.
        # Capacity is consumed before an external call, even if that call fails.
        try:
            with self.connect() as conn:
                for name,limit in sorted(limits):
                    result=conn.execute("""
                    INSERT INTO ss_quota(bucket,window_start,used) VALUES (%s,%s,1)
                    ON CONFLICT(bucket,window_start) DO UPDATE SET used=ss_quota.used+1
                    WHERE ss_quota.used < %s RETURNING used
                    """,(name,window_start,limit)).fetchone() if limit>0 else None
                    if result is None:
                        raise UserError("Usage limit reached. Try local search or return later.")
        except UserError:
            raise
    def authenticate(self, path, email, password, token):
        email,password=credentials(email,password)
        # Persistent global + per-email attempt cap. No untrusted proxy IP dependence.
        now=int(datetime.now().timestamp())
        self.reserve([("auth:global",80),("auth:email:"+hash_token(email),8)],now-now%900)
        with self.connect() as conn:
            row=conn.execute("SELECT salt,digest FROM ss_users WHERE email=%s",(email,)).fetchone()
        salt=bytes(row[0]) if row else secrets.token_bytes(16)
        digest=password_digest(password,salt)
        with self.connect() as conn:
            if path=="signup":
                inserted=conn.execute("INSERT INTO ss_users(email,salt,digest) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING RETURNING email",(email,salt,digest)).fetchone()
                if not inserted:raise UserError("Could not create account. Try signing in.")
            elif not row or not secrets.compare_digest(bytes(row[1]),digest):
                raise UserError("Check your email and password.")
            new=secrets.token_urlsafe(32)
            if token and len(token)<=64:
                conn.execute("DELETE FROM ss_sessions WHERE token=%s",(hash_token(token),))
            conn.execute("DELETE FROM ss_sessions WHERE expires<=now()")
            conn.execute("INSERT INTO ss_sessions(token,email,expires) VALUES (%s,%s,now() + (%s * interval '1 second'))",(hash_token(new),email,SESSION_SECONDS))
            return new
    def save_for_session(self,token,record_id,on):
        if not token or len(token)>64:raise UserError("Sign in to update your shortlist.")
        # Session verification + idempotent save/remove happen in one transaction.
        # One data-changing CTE avoids another network statement and readback.
        if on:
            sql="""WITH authorized AS (
                    SELECT email FROM ss_sessions WHERE token=%s AND expires>now()
                ), mutated AS (
                    INSERT INTO ss_saved(email,id) SELECT email,%s FROM authorized WHERE true
                    ON CONFLICT DO NOTHING RETURNING id
                ) SELECT email FROM authorized"""
        else:
            sql="""WITH authorized AS (
                    SELECT email FROM ss_sessions WHERE token=%s AND expires>now()
                ), mutated AS (
                    DELETE FROM ss_saved a USING authorized u
                    WHERE a.email=u.email AND a.id=%s RETURNING a.id
                ) SELECT email FROM authorized"""
        with self.connect() as conn:
            if conn.execute(sql,(hash_token(token),record_id)).fetchone() is None:
                raise UserError("Sign in to update your shortlist.")
        return {"id":record_id,"on":on}
    def progress_for_session(self,token,record_id,stage,exam):
        if not token or len(token)>64:raise UserError("Sign in to update your shortlist.")
        with self.connect() as conn:
            user=self._session_user(conn,token)
            if not user:raise UserError("Sign in to update your shortlist.")
            # Keep the dependent writes in this one verified session transaction.
            conn.execute("INSERT INTO ss_saved(email,id) VALUES (%s,%s) ON CONFLICT DO NOTHING",(user,record_id))
            conn.execute("""INSERT INTO ss_progress(email,id,stage,exam) VALUES (%s,%s,%s,%s)
                ON CONFLICT(email,id) DO UPDATE SET stage=excluded.stage,exam=excluded.exam""",(user,record_id,stage,exam))
        return {"id":record_id,"stage":stage,"exam":exam.isoformat() if exam else ""}
    def reserve_ai(self,user):
        now=datetime.now(ZoneInfo("Asia/Kolkata"))
        start=int(now.replace(hour=0,minute=0,second=0,microsecond=0).timestamp())
        total=max(0,min(100,int(os.getenv("AI_DAILY_LIMIT","20"))))
        per_user=max(0,min(total,int(os.getenv("AI_USER_DAILY_LIMIT","4"))))
        self.reserve([("ai:global",total),("ai:user:"+hash_token(user),per_user)],start)
