"""The 87 excess elements of Pair_gamma over M~(1,gamma)^bot (Proposition 6.5) split as 15 over the empty
partial map (no morphism of Act) and 72 over nonempty partial maps, for both guard settings. Exact enumeration."""
S=[(a,b,c,g) for a in (0,1) for b in (0,1) for c in (0,1) for g in (0,1)]
idx={s:k for k,s in enumerate(S)}
def gens(one,grd):
    out=[]
    for i in range(3):
        out.append(tuple(idx[s[:i]+(0,)+s[i+1:]] for s in S))
        r=[]
        for s in S:
            y=s[:i]+(1,)+s[i+1:]
            r.append(idx[y] if ((not grd or s[3]==0) and not(one and sum(y[:3])==3)) else -1)
        out.append(tuple(r))
    out.append(tuple(idx[(s[0],s[1],s[2],0)] for s in S))
    out.append(tuple(idx[(s[1],s[0],s[2],s[3])] for s in S))
    out.append(tuple(idx[(s[0],s[2],s[1],s[3])] for s in S))
    return out
def comp(f,g): return tuple(-1 if x<0 else g[x] for x in f)
ok=bad=0
def chk(n,c):
    global ok,bad; ok+=bool(c); bad+=not c; print("PASS" if c else "FAIL", n)
for grd in (0,1):
    G1=gens(1,grd);G2=gens(0,grd)
    e=tuple(range(16));seen={(e,e)};fr=[(e,e)]
    while fr:
        nf=[]
        for f1,f2 in fr:
            for a,b in zip(G1,G2):
                h=(comp(f1,a),comp(f2,b))
                if h not in seen: seen.add(h);nf.append(h)
        fr=nf
    M1={p[0] for p in seen}
    from collections import Counter
    c=Counter(p[0] for p in seen)
    empty=tuple([-1]*16)
    excess_nonempty=sum(v-1 for k,v in c.items() if k!=empty)
    chk(f"guard={grd}: excess |Pair| - |M1| = 87", len(seen)-len(M1)==87)
    chk(f"guard={grd}: 15 excess elements over the empty map", c.get(empty,0)-1==15)
    chk(f"guard={grd}: 72 excess elements over nonempty maps", excess_nonempty==72)
print(f"PASS {ok} / FAIL {bad}")
