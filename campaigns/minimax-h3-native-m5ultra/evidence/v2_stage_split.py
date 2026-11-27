import json,statistics as st,collections,sys,os
root=sys.argv[1]
cells=['s1-establish','s2-conflict','s3-intervene','s4-water','s5-realize','s6-night']
order=[('video VAE encoder','total'),('Qwen vision encoder','total'),('Qwen text encoder','total'),('H3 DiT','load'),('H3 DiT','GPU Euler denoise'),('audio VAE decoder','total'),('video VAE decoder','total')]
names=['vaeEnc','vision','textEnc','ditLoad','denoise','audioVAE','videoVAE']
tot=collections.defaultdict(float); suite=0
print('| cell | real | '+' | '.join(names)+' | unattributed |')
print('|'+'---|'*(len(names)+3))
for c in cells:
    rows=[]
    for arm in ['baseline0','baseline1','candidate0','candidate1']:
        r=json.load(open(f'{root}/{c}/{arm}/record.json'))
        d={(p['label'],p['phase']):p['wall_s'] for p in r['profile']}
        d['real']=r['real_s']; rows.append(d)
    med={k:st.median(x.get(k,0) for x in rows) for k in order+['real']}
    s=sum(med[k] for k in order)
    print(f"| {c} | {med['real']:.2f} | "+' | '.join(f"{med[k]:.2f}" for k in order)+f" | {med['real']-s:.2f} |")
    for n,k in zip(names,order): tot[n]+=med[k]
    tot['unattributed']+=med['real']-s; suite+=med['real']
print(f"\nsuite (sum of 4-run medians) = {suite:.2f} s")
for k,v in tot.items(): print(f"- {k}: {v:.2f} s = {100*v/suite:.1f}%")
