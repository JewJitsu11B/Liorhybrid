"""The 87 excess elements of Pair_gamma over M~(1,gamma)^bot (Proposition 6.5) split as 15 over the empty
partial map (no morphism of Act) and 72 over nonempty partial maps, for both guard settings. Exact enumeration."""
State = tuple[int, ...]  # (S, D, H, g), each 0/1
PMap = tuple[int, ...]  # partial map on the 16 state indices (-1 = undefined)
S: list[State]=[(a,b,c,g) for a in (0,1) for b in (0,1) for c in (0,1) for g in (0,1)]
idx: dict[State, int]={s:k for k,s in enumerate(S)}
def gens(one: int, grd: int) -> list[PMap]:
    out: list[PMap]=[]
    for i in range(3):
        out.append(tuple(idx[s[:i]+(0,)+s[i+1:]] for s in S))
        r: list[int]=[]
        for s in S:
            y=s[:i]+(1,)+s[i+1:]
            r.append(idx[y] if ((not grd or s[3]==0) and not(one and sum(y[:3])==3)) else -1)
        out.append(tuple(r))
    out.append(tuple(idx[(s[0],s[1],s[2],0)] for s in S))
    out.append(tuple(idx[(s[1],s[0],s[2],s[3])] for s in S))
    out.append(tuple(idx[(s[0],s[2],s[1],s[3])] for s in S))
    return out
def comp(f: PMap, g: PMap) -> PMap: return tuple(-1 if x<0 else g[x] for x in f)
ok=bad=0
def chk(n: str, c: bool) -> None:
    global ok,bad; ok+=bool(c); bad+=not c; print("PASS" if c else "FAIL", n)
covered: set[tuple[str, int]]=set()  # (check, guard) instances actually run
for grd in (0,1):
    G1=gens(1,grd);G2=gens(0,grd)
    e: PMap=tuple(range(16));seen: set[tuple[PMap, PMap]]={(e,e)};fr: list[tuple[PMap, PMap]]=[(e,e)]
    while fr:
        nf: list[tuple[PMap, PMap]]=[]
        for f1,f2 in fr:
            for a,b in zip(G1,G2):
                h=(comp(f1,a),comp(f2,b))
                if h not in seen: seen.add(h);nf.append(h)
        fr=nf
    M1={p[0] for p in seen}
    from collections import Counter
    c=Counter(p[0] for p in seen)
    empty: PMap=tuple([-1]*16)
    excess_nonempty=sum(v-1 for k,v in c.items() if k!=empty)
    chk(f"guard={grd}: excess |Pair| - |M1| = 87", len(seen)-len(M1)==87)
    chk(f"guard={grd}: 15 excess elements over the empty map", c.get(empty,0)-1==15)
    chk(f"guard={grd}: 72 excess elements over nonempty maps", excess_nonempty==72)
    covered|={("excess87",grd),("empty15",grd),("nonempty72",grd)}
chk("loop coverage: all three counts checked for guard=0 and guard=1", covered=={(n,g) for n in ("excess87","empty15","nonempty72") for g in (0,1)})
print(f"PASS {ok} / FAIL {bad}")
raise SystemExit(1 if bad else 0)
