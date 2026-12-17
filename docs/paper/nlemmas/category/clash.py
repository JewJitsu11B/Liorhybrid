import itertools, importlib.util, sys, io, contextlib
spec=importlib.util.spec_from_file_location("cc",__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"check_category.py")); cc=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(cc)
for grd in (0,):
    _,g1,n1,c1,id1=cc.MON[(1,grd)]; _,g2,n2,c2,id2=cc.MON[(0,grd)]
    nonperm=[k for k,n in enumerate(n1) if n[0]!='perm']
    def ev(gs,comp,ident,w):
        f=ident
        for k in w: f=comp(f,gs[k])
        return f
    found=None
    for L in range(1,5):
        for w in itertools.product(nonperm,repeat=L):
            for L2 in range(0,L+1):
                for w2 in itertools.product(nonperm,repeat=L2):
                    if ev(g1,c1,id1,w)==ev(g1,c1,id1,w2) and ev(g2,c2,id2,w)!=ev(g2,c2,id2,w2):
                        found=([n1[k] for k in w],[n1[k] for k in w2]); break
                if found: break
            if found: break
        if found: break
    print(found)
