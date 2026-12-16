import json,re,sys,subprocess,html,unicodedata
sys.path.insert(0,sys.argv[1]); 
def norm(t):
    t=html.unescape(t); t=unicodedata.normalize('NFKC',t)
    for a,b in [('’',"'"),('‘',"'"),('“','"'),('”','"'),('–','-'),('—','-')]: t=t.replace(a,b)
    return ' '.join(re.sub(r'[^a-z0-9]+',' ',t.lower()).split())
def get(u):
    r=subprocess.run(['curl','-sL','--compressed','-m','60','-A','Mozilla/5.0',u],capture_output=True); return r.stdout.decode('utf-8','replace')
def alt(u):
    m=re.search(r'arxiv\.org/abs/([\d.]+)',u)
    if m:
        t=get(f'https://arxiv.org/html/{m[1]}')
        if len(t)<20000: t=get(f'https://export.arxiv.org/abs/{m[1]}')
        return t
    m=re.search(r'(\w+)\.stackexchange\.com/questions/(\d+)',u)
    if m:
        site=m[1]
        j=json.loads(get(f'https://api.stackexchange.com/2.3/questions/{m[2]}?site={site}&filter=withbody'))
        return ' '.join(q.get('title','')+' '+q.get('body','') for q in j.get('items',[]))
    m=re.search(r'PMC(\d+)',u)
    if m: return get(f'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{m[1]}/fullTextXML')
    return ''
want={('forums',int(x)) for x in sys.argv[2].split(',')}|{('papers',int(x)) for x in sys.argv[3].split(',')}
for f in ['forums','papers']:
    for i,l in enumerate(open(f'collect/{f}.jsonl')):
        if (f,i) not in want: continue
        e=json.loads(l); raw=alt(e['url'])
        text=norm(re.sub(r'<[^>]+>',' ',re.sub(r'(?s)<(script|style)[^>]*>.*?</\1>',' ',raw)))
        segs=[norm(s) for s in re.split(r'\s*(?:\.\.\.|…|\[\.\.\.\])\s*',e['quote']) if norm(s)]
        miss=[s for s in segs if s not in text]
        print(f,i,'OK' if not miss else 'MISS',len(raw), (miss[0][:120] if miss else ''))
