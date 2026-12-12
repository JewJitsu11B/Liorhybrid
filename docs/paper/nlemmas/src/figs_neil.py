import itertools, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"figs")
BLUE,ORANGE,AQUA,INK,INK2,GRAY="#257de0","#f47230","#00b894","#191919","#666666","#9a9a9a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"savefig.dpi":200})
subs=[frozenset(s) for k in range(4) for s in itertools.combinations(range(3),k)]
idx={s:i for i,s in enumerate(subs)}; nm=lambda s:"∅" if not s else "".join("SDH"[i] for i in sorted(s))
def bm(A,B):
    seq=sorted(A)+sorted(B); sg=1
    for i in range(len(seq)):
        for j in range(len(seq)-1-i):
            if seq[j]>seq[j+1]: seq[j],seq[j+1]=seq[j+1],seq[j]; sg=-sg
    out=[]
    for x in seq:
        if out and out[-1]==x: out.pop()
        else: out.append(x)
    return sg,frozenset(out)
def op(i,kind):
    M=np.zeros((8,8),int)
    for B in subs:
        if kind=="e" or (kind=="cd" and i not in B) or (kind=="c" and i in B):
            s,C=bm(frozenset([i]),B); M[idx[C],idx[B]]=s
    return M
# Fig: 8x8 matrices for i = S
fig,axs=plt.subplots(1,3,figsize=(9.4,3.4))
for ax,(M,t,col) in zip(axs,[(op(0,"cd"),"c_S† = e_S ∧ ·   (sacrifice S)",ORANGE),(op(0,"c"),"c_S = e_S ⌋ ·   (resolve S)",BLUE),(op(0,"e"),"ê_S = c_S† + c_S   (geometric)",AQUA)]):
    ax.set_xlim(-0.5,7.5); ax.set_ylim(7.5,-0.5); ax.set_aspect("equal")
    for k in range(9):
        ax.axhline(k-0.5,color="#eeeeee",lw=0.6); ax.axvline(k-0.5,color="#eeeeee",lw=0.6)
    for r in range(8):
        for c in range(8):
            v=M[r,c]
            if v: ax.add_patch(plt.Rectangle((c-0.45,r-0.45),0.9,0.9,color=col,alpha=0.22))
            ax.text(c,r,{1:"1",-1:"−1",0:"·"}[v],ha="center",va="center",fontsize=8,color=INK if v else "#bbbbbb",family="DejaVu Sans Mono")
    labs=[nm(s) for s in subs]
    ax.set_xticks(range(8)); ax.set_xticklabels(labs,fontsize=7); ax.set_yticks(range(8)); ax.set_yticklabels(labs,fontsize=7)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(t,fontsize=8.5,color=INK,fontweight="bold")
fig.text(0.5,0.02,"Basis: blades e_Z indexed by deficit sets Z ⊆ {S,D,H}, ordered by grade (columns = input, rows = output).",ha="center",fontsize=8,color=INK2)
fig.savefig(f"{OUT}/n_matrices.png",bbox_inches="tight",facecolor="white"); plt.close(fig)
# Fig: Hasse diagram, flip = copairing of two partial maps
pos={}
for g in range(4):
    lay=[s for s in subs if len(s)==g]
    for k,s in enumerate(lay): pos[s]=((k-(len(lay)-1)/2)*1.6,g*1.25)
fig,ax=plt.subplots(figsize=(6.4,4.2))
for A in subs:
    for B in subs:
        if A<B and len(B)==len(A)+1: ax.plot(*zip(pos[A],pos[B]),color="#e3e3e3",lw=1,zorder=0)
for B in subs:
    if 0 not in B:
        C=B|{0}; (x0,y0),(x1,y1)=pos[B],pos[C]
        ax.add_patch(FancyArrowPatch((x0-0.07,y0+0.1),(x1-0.07,y1-0.1),arrowstyle="-|>",mutation_scale=11,color=ORANGE,lw=1.6,connectionstyle="arc3,rad=0.12"))
        ax.add_patch(FancyArrowPatch((x1+0.07,y1-0.1),(x0+0.07,y0+0.1),arrowstyle="-|>",mutation_scale=11,color=BLUE,lw=1.6,connectionstyle="arc3,rad=0.12"))
for s,(x,y) in pos.items():
    feas=len(s)>=1
    ax.scatter(x,y,s=520,color="white",edgecolor=INK if feas else AQUA,lw=1.6 if feas else 2.4,zorder=3)
    ax.text(x,y,nm(s),ha="center",va="center",fontsize=8.5,color=INK,zorder=4)
for g,t in enumerate(["N=0  (two-state)","N=1  (poster rows)","N=2","N=3"]):
    ax.text(3.2,g*1.25,t,fontsize=8,color=INK2,va="center")
ax.plot([],[],color=ORANGE,lw=2,label="c_S†: sacrifice S (defined iff S ∉ Z)")
ax.plot([],[],color=BLUE,lw=2,label="c_S: resolve S (defined iff S ∈ Z)")
ax.legend(loc="upper left",fontsize=7.5,frameon=False,bbox_to_anchor=(-0.02,1.08))
ax.set_xlim(-2.4,4.6); ax.set_ylim(-0.6,4.3); ax.axis("off")
ax.set_title("Deficit lattice: ê_S = copairing of c_S† and c_S over {Z ∌ S} ⊔ {Z ∋ S}",fontsize=9,fontweight="bold",color=INK,y=1.06)
fig.savefig(f"{OUT}/n_hasse.png",bbox_inches="tight",facecolor="white"); plt.close(fig)
print("ok")
