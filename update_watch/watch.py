"""Local and CI notice monitor. No API keys or external packages."""
import argparse,datetime as dt,hashlib,html,json,re,sys,time
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urljoin,urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'review'
URLS=dict(research='https://iitk.ac.in/dord/scientific-and-research-staff',admin='https://www.iitk.ac.in/doad/administrative-staff',kerala='https://www.keralapsc.gov.in/notifications',schemes='https://dbtbharat.gov.in/central-scheme/list')
def today():return dt.datetime.now(ZoneInfo('Asia/Kolkata')).date().isoformat()
def clean(s):return ' '.join(s.split())
def norm(s):return re.sub(r'[^a-z0-9]','',s.lower())
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(p)
def safe(u):
    a=urlsplit(u)
    return a.scheme=='https' and a.netloc in {'iitk.ac.in','www.iitk.ac.in','keralapsc.gov.in','www.keralapsc.gov.in','dbtbharat.gov.in','www.dbtbharat.gov.in'}
class Redirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not safe(newurl):raise ValueError('Unexpected redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)
def fetch(url):
    if not safe(url):raise ValueError('Unapproved source')
    with build_opener(Redirect()).open(Request(url,headers={'User-Agent':'SchemeSaathi/1.0 (daily public notices)'}),timeout=25) as res:
        data=res.read(5000001)
        if len(data)>5000000:raise ValueError('Page too large')
        return data.decode('utf8',errors='replace')
class Page(HTMLParser):
    def __init__(self,base,body):
        super().__init__()
        self.base=base;self.rows=[];self.links=[];self.row=None;self.cell=None;self.link=None;self.items=[];self.li=None
        self.feed(body);self.close()
    def handle_starttag(self,t,a):
        if t=='tr':self.row=[]
        if t in ('td','th'):self.cell=['','']
        if t=='li':self.li=''
        if t=='a':
            href=dict(a).get('href') or ''
            self.link=['',urljoin(self.base,href)]
            if self.cell is not None and href:self.cell[1]=self.link[1]
    def handle_data(self,d):
        if self.cell is not None:self.cell[0]+=d+' '
        if self.link is not None:self.link[0]+=d+' '
        if self.li is not None:self.li+=d+' '
    def handle_endtag(self,t):
        if t=='a' and self.link:
            self.links.append((clean(self.link[0]),self.link[1]));self.link=None
        if t=='li' and self.li is not None:self.items.append(clean(self.li));self.li=None
        if t in ('td','th') and self.cell is not None and self.row is not None:
            self.row.append((clean(self.cell[0]),self.cell[1]));self.cell=None
        if t=='tr' and self.row:self.rows.append(self.row);self.row=None
def date(s):
    s=re.sub(r'(?<=\d)(st|th|nd|rd)\b','',s.replace(',',''),flags=re.I)
    for fmt in ['%d %B %Y','%d %b %Y','%d-%m-%Y','%d/%m/%Y','%d.%m.%Y']:
        try:return dt.datetime.strptime(clean(s),fmt).date().isoformat()
        except ValueError:pass
    return None
def listing(src,title,end,url,org,place):
    if not safe(url) or not title:raise ValueError('Unexpected listing link')
    return dict(title=title,organisation=org,location=place,category='Project staff' if src!='kerala' else 'State recruitment',application_end=end,official_url=url,notification_url=url,qualification=[],total_vacancies=None,min_age=None,max_age=None,application_start=None,application_end_time_ist=None,status='open',notes='Directory summary. Verify restrictions, qualifications and closing time in the notice.',eligibility_check='manual_review_required')
def parse(src,body,get=fetch,issues=None,base=None):
    page=Page(base or URLS[src],body);results=[]
    if src=='schemes':
        names={}
        for n in page.items+[t for t,u in page.links]+[t for row in page.rows for t,u in row]:
            n=re.sub(r'^\s*\d+[.)]\s*','',clean(n))
            if re.search(r'(?i)\d+\s+schemes|^department of|^ministry of|^DBT schemes$|^central schemes$',n):continue
            if 6<len(n)<250 and re.search(r'(?i)scholar|fellow|yojan|scheme|pension|grant|incentive|mission|assistance|subsidy|stipend|kisan|benefit|programme|internship|award|coaching|support|welfare|training|education|livelihood|honorarium|poshan|insurance|samman|abhiyan',n):
                names[norm(n)]=n
        for n,u in page.links:
            if 6<len(n)<250 and norm(n) in names:names[norm(n)]=n
        if len(names)<50:raise ValueError(f'DBT incomplete: {len(names)} matches, {len(page.items)} list items, {len(page.links)} links, {len(page.rows)} rows, {len(body)} chars')
        return names
    if src=='kerala':
        for row in page.rows:
            if len(row)<3 or 'GAZETTE' not in row[0][0].upper():continue
            end=date(row[-1][0]);url=row[0][1]
            if not end:continue
            if end<today():continue
            if not safe(url):raise ValueError('Check gazette link')
            if get is fetch:time.sleep(1)
            try:detail=Page(url,get(url))
            except Exception as exc:
                if issues is None:raise
                issues[url]=str(exc)
                continue
            matches=[(t,u) for t,u in detail.links if re.search(r'cat\s*\.?\s*no',t,re.I) and '.pdf' in u.lower()]
            if not matches:
                if issues is None:raise ValueError('Gazette PDF links missing')
                issues[url]='Gazette PDF links missing'
                continue
            results.extend(listing(src,t,end,u,'Kerala Public Service Commission','Kerala') for t,u in matches)
        if not any(len(r)>=3 and date(r[-1][0]) and 'GAZETTE' in r[0][0].upper() for r in page.rows):raise ValueError('No gazette table')
    else:
        for row in page.rows:
            if len(row)<6:continue
            end=date(row[4][0])
            if end and row[5][1]:
                results.append(listing(src,row[0][0]+' – '+row[1][0],end,row[5][1],'IIT Kanpur','Kanpur, Uttar Pradesh'))
        if not results:raise ValueError('No recruitment rows parsed')
    return results
def identity(u):
    a=urlsplit(u or '')
    return a.netloc.removeprefix('www.')+a.path.replace('/doad/','/dord/').replace('/index.php/','/').rstrip('/')
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:12]
def scan(get=fetch):
    schemes=read(ROOT/'data/schemes.json');jobs=read(ROOT/'data/vacancies.json')
    existing={identity(x.get('notification_url') or x.get('official_url')):x for x in jobs}
    known={norm(x.get('source_entry') or x['name']) for x in schemes}|{norm(x['name']) for x in schemes}
    report=dict(date=today(),errors={},sources={},items=[],expired=[x['id'] for x in jobs if x.get('application_end') and x['application_end']<today()])
    seen=set()
    for src,url in URLS.items():
        try:
            alternatives={'kerala':'https://keralapsc.gov.in/notifications','schemes':'https://dbtbharat.gov.in/index.php/central-scheme/list'}
            failures=[]
            for endpoint in dict.fromkeys([url,alternatives.get(src,url)]):
                try:
                    issues={}
                    found=parse(src,get(endpoint),get,issues,endpoint)
                    report['errors'].update(issues)
                    break
                except Exception as exc:failures.append(endpoint+' '+str(exc))
            else:raise ValueError(' | '.join(failures))
            print(src, len(found), 'parsed from', endpoint,flush=True)
            report['sources'][src]=len(found)
            if src=='schemes':
                base=ROOT/'update_watch/dbt_baseline.json'
                prior=read(base) if base.exists() else {}
                if prior and len(found)<.8*len(prior):raise ValueError('DBT list unexpectedly small')
                write(OUT/'dbt_snapshot.json',found)
                if not prior:report['baseline_required']=True
                for n,title in found.items():
                    if n in known or n in prior:continue
                    report['items'].append(dict(change='scheme lead',record=dict(name=title,source_entry=title,official_url=url,category='Other',description='Government DBT directory entry. Check current rules and intake.',state=None,status='partially_verified',eligibility_check='manual_review_required',eligibility=[],benefits=[],required_documents=[],application_status='unconfirmed')))
                continue
            for r in found:
                k=identity(r['official_url']);old=existing.get(k)
                if k in seen:continue
                seen.add(k)
                if old:
                    if old.get('application_end')!=r['application_end'] and r['application_end']>=today():
                        report['items'].append(dict(change='deadline',id=old['id'],previous=old.get('application_end'),record=r))
                elif r['application_end']>=today():
                    report['items'].append(dict(change='new notice',record=r))
        except Exception as e:report['errors'][src]=str(e)
    for item in report['items']:item['key']=key(item)
    if (OUT/'queue.json').exists():
        write(OUT/'previous.json',read(OUT/'queue.json'))
    write(OUT/'queue.json',report)
    render(report)
    print('Candidates:',len(report['items']),'Past deadline:',len(report['expired']),'Errors:',report['errors'])
    return report
def render(r):
    esc=html.escape
    blocks=[]
    for x in r['items']:
        d=x['record'];name=esc(d.get('name') or d.get('title'));u=esc(d['official_url'])
        blocks.append(f"""<article><small>{esc(x['change'])} · {x['key']}</small><h3>{name}</h3>{esc(str(x.get('previous') or ''))} {esc(str(d.get('application_end') or 'Intake unconfirmed'))} <a href="{u}" target="_blank" rel="noreferrer">Check source ↗</a></article>""")
    (OUT/'review.html').write_text("""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>SchemeSaathi review</title><style>body{font:16px/1.5 system-ui;background:#f3f7f4;color:#103c37;max-width:920px;margin:4% auto;padding:18px}article{background:white;border-radius:15px;padding:22px;margin:12px 0}small{color:#6041a6}h3{margin:8px 0}a{color:#056854}</style><h1>SchemeSaathi · Review</h1>"""+esc(r['date'])+f" · {len(blocks)} candidates · {len(r['expired'])} past deadlines<p>Check the notice, restrictions and possible duplicates before approval. First DBT scans include existing directory entries.</p>"+esc(str(r['errors'] or 'No source errors reported'))+'<details><summary>Past deadlines</summary>'+esc(', '.join(r['expired']))+'</details>'+''.join(blocks),encoding='utf8')
if __name__=='__main__':
    report=scan()
    sys.exit(1 if report['errors'] else 0)
