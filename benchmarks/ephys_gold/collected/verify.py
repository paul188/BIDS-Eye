import json,re,sys,hashlib,subprocess,html,unicodedata,pathlib
pages=pathlib.Path(sys.argv[1]); out=[]
def norm(t):
    t=html.unescape(t); t=unicodedata.normalize('NFKC',t)
    t=t.replace('’',"'").replace('‘',"'").replace('“','"').replace('”','"').replace('–','-').replace('—','-')
    t=re.sub(r'[^a-z0-9]+',' ',t.lower()); return ' '.join(t.split())
def fetch(u):
    p=pages/hashlib.md5(u.encode()).hexdigest()
    if not p.exists():
        r=subprocess.run(['curl','-sL','-m','40','-A','Mozilla/5.0 (X11; Linux x86_64) Gecko/20100101 Firefox/130.0',u],capture_output=True)
        p.write_bytes(r.stdout)
    raw=p.read_bytes().decode('utf-8','replace')
    raw=re.sub(r'(?s)<(script|style)[^>]*>.*?</\1>',' ',raw)
    return norm(re.sub(r'<[^>]+>',' ',raw)), len(raw)
for f in sys.argv[2:]:
    for i,l in enumerate(open(f)):
        e=json.loads(l); text,n=fetch(e['url'])
        segs=[norm(s) for s in re.split(r'\s*(?:\.\.\.|…|\[\.\.\.\])\s*',e['quote']) if norm(s)]
        hits=[s in text for s in segs]
        # partial: longest run of 8 words found
        frac=sum(hits)/len(hits)
        if frac<1:
            ok8=[any(' '.join(s.split()[k:k+8]) in text for k in range(max(1,len(s.split())-7))) for s in segs]
        else: ok8=hits
        print(f"{f.split('.')[0][:6]}\t{i}\t{'OK' if frac==1 else ('PART' if all(ok8) else 'MISS')}\t{n}\t{e['url'][:90]}")
