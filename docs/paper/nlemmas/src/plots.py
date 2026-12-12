import numpy as np, matplotlib, os
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Polygon
from scipy.integrate import solve_ivp
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"figs")
BLUE,ORANGE,AQUA,INK,INK2,GRAY="#257de0","#f47230","#00b894","#191919","#666666","#9a9a9a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":"#bbbbbb","axes.labelcolor":INK2,
  "xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":200,
  "axes.titleweight":"bold","axes.titlecolor":INK})
CM=LinearSegmentedColormap.from_list("div",["#c4500f",ORANGE,"#f6c9ae","#e6e6e6","#a9cdf3",BLUE,"#0f4f9e"])
names=["Hare","Boar","Stag"]; lv=np.array([1,2,3])
A=np.array([[3*min(a,b)-2*a+1 for b in lv] for a in lv],float)   # row = you, col = partner
assert (A==np.array([[2,2,2],[0,3,3],[-2,1,4]])).all()
norm=TwoSlopeNorm(vmin=-2,vcenter=0,vmax=4)

# 1. Payoff landscape: exact 3D bars + heatmap
fig=plt.figure(figsize=(11,4.6))
ax=fig.add_subplot(1,2,1,projection="3d")
for i in range(3):
    for j in range(3):
        v=A[i,j]; ax.bar3d(j-0.38,i-0.38,0 if v>=0 else v,0.76,0.76,max(abs(v),0.06),color=CM(norm(v)),edgecolor="white",linewidth=0.6,shade=True,alpha=0.95)
        ax.text(j,i,(v if v>0 else 0)+0.45,f"{int(v)}",ha="center",fontsize=11,color=INK,fontweight="bold",zorder=10)
ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_yticks(range(3)); ax.set_yticklabels(names)
ax.set_xlabel("partner's choice",labelpad=6); ax.set_ylabel("your choice",labelpad=6); ax.set_zlabel("your payoff π",labelpad=2)
ax.set_zlim(-2.5,4.8); ax.view_init(26,232); ax.set_title("Your payoff: 3×3 discrete (no surface between cells)",fontsize=10)
ax2=fig.add_subplot(1,2,2)
im=ax2.imshow(A,cmap=CM,norm=norm,origin="lower")
for i in range(3):
    for j in range(3):
        ax2.text(j,i,f"{int(A[i,j])}",ha="center",va="center",fontsize=16,fontweight="bold",color="white" if abs(A[i,j])>=3 else INK)
for k in range(3): ax2.add_patch(plt.Rectangle((k-0.5,k-0.5),1,1,fill=False,ec=INK,lw=2))
ax2.set_xticks(range(3)); ax2.set_xticklabels(names); ax2.set_yticks(range(3)); ax2.set_yticklabels(names)
ax2.set_xlabel("partner's choice"); ax2.set_ylabel("your choice"); ax2.spines[:].set_visible(False)
ax2.set_title("π = 3·min − 2·you + 1   (boxed: the 3 pure Nash equilibria)",fontsize=10)
fig.colorbar(im,ax=ax2,fraction=0.046,label="π")
fig.savefig(f"{D}/1_payoff_landscape.png",bbox_inches="tight",facecolor="white"); plt.close(fig)

# 2. Strategy simplex: population mean payoff, replicator flow, basins
V=np.array([[0,0],[1,0],[0.5,np.sqrt(3)/2]])        # Hare, Boar, Stag
to2=lambda x: x@V
def mean_pay(x): return x@A@x
def rep(t,x): f=A@x; return x*(f-x@f)
n=220; pts=[]; vals=[]
for i in range(n+1):
    for j in range(n+1-i):
        x=np.array([i,j,n-i-j])/n; pts.append(x); vals.append(mean_pay(x))
pts=np.array(pts); vals=np.array(vals); P2=to2(pts)
# basins
m=70; bpts=[];blab=[]
for i in range(1,m):
    for j in range(1,m-i):
        x=np.array([i,j,m-i-j])/m
        s=solve_ivp(rep,(0,200),x,rtol=1e-8,atol=1e-10).y[:,-1]; bpts.append(x); blab.append(int(np.argmax(s)))
bpts=np.array(bpts); blab=np.array(blab); share=np.bincount(blab,minlength=3)/len(blab)
# interior / edge mixed equilibria (exact): pairwise p=2/3 on upper strategy, and interior
fig,axs=plt.subplots(1,2,figsize=(11,4.9))
SEQ=LinearSegmentedColormap.from_list("seq",["#eef4fc","#a9cdf3",BLUE,"#0f4f9e"])
ax=axs[0]; tri=ax.tricontourf(P2[:,0],P2[:,1],vals,levels=np.linspace(4/3,4,25),cmap=SEQ)
cs=ax.tricontour(P2[:,0],P2[:,1],vals,levels=[1.5,2,2.5,3,3.5],colors="white",linewidths=0.7)
ax.clabel(cs,fontsize=7,fmt="%.1f")
fig.colorbar(tri,ax=ax,fraction=0.035,shrink=0.7,pad=0.02,label="mean payoff xᵀAx",ticks=[4/3,2,2.5,3,3.5,4],format=lambda v,_: "4/3" if abs(v-4/3)<1e-6 else f"{v:g}")
mn=to2(np.array([2/3,0,1/3])); ax.scatter(*mn,marker="v",s=60,color=ORANGE,ec=INK,zorder=6)
ax.annotate("minimum 4/3 at\n(⅔ Hare, ⅓ Stag)",mn,xytext=(0.05,0.45),fontsize=8,arrowprops=dict(arrowstyle="->",color=INK))
ax.set_title("Population mean payoff\n(random pairwise matching)",fontsize=10)
ax=axs[1]; cols=[ORANGE,GRAY,BLUE]
ax.scatter(*to2(bpts).T,c=[cols[k] for k in blab],s=9,alpha=0.55,lw=0)
for x0 in [np.array(v) for v in [(0.2,0.3,0.5),(0.1,0.2,0.7),(0.4,0.4,0.2),(0.15,0.55,0.3),(0.05,0.15,0.8),(0.3,0.1,0.6),(0.1,0.6,0.3),(0.02,0.08,0.9)]]:
    tr=solve_ivp(rep,(0,40),x0,dense_output=True,rtol=1e-8).y.T; p=to2(tr)
    ax.plot(*p.T,color=INK,lw=1); ax.annotate("",xy=p[min(25,len(p)-1)],xytext=p[min(20,len(p)-2)],arrowprops=dict(arrowstyle="-|>",color=INK,lw=1))
ax.set_title("Replicator dynamics:\nbasins of attraction",fontsize=10)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=f"→ all {nm} ({s:.0%} of simplex)") for c,nm,s in zip(cols,names,share)],
          loc="upper center",frameon=False,fontsize=8.5,bbox_to_anchor=(0.5,0.02),ncol=1)
for a in axs:
    a.add_patch(Polygon(V,closed=True,fill=False,ec=INK,lw=1.2)); a.set_aspect("equal"); a.axis("off")
    for k,(x,y) in enumerate(V):
        a.scatter(x,y,s=60,color="white",ec=INK,zorder=5)
        a.text(x+(-0.11 if k==0 else 0.11 if k==1 else 0),y+(0.07 if k==2 else -0.1),f"all {names[k]}\nπ = {int(A[k,k])}",ha="center",fontsize=8.5,color=INK)
    a.set_xlim(-0.2,1.2); a.set_ylim(-0.2,1.08)
fig.savefig(f"{D}/2_strategy_simplex.png",bbox_inches="tight",facecolor="white"); plt.close(fig)

# 3. Dilemma expected utility (exact)
p=np.linspace(0,1,400)
fig,ax=plt.subplots(figsize=(7.5,4))
ax.axvspan(0,2/3,color=ORANGE,alpha=0.08); ax.axvspan(2/3,1,color=BLUE,alpha=0.08)
ax.plot(p,7*p-3,color=BLUE,lw=2.2,label="Dissent: U_D(p) = 7p − 3"); ax.plot(p,p+1,color=ORANGE,lw=2.2,label="Conform: U_C(p) = p + 1")
ax.axvline(2/3,color=INK,ls="--",lw=1); ax.scatter([2/3],[5/3],color="white",ec=INK,zorder=5,s=50)
ax.annotate("p = 2/3, U = 5/3",(2/3,5/3),xytext=(0.36,2.9),fontsize=9,arrowprops=dict(arrowstyle="->",color=INK))
ax.text(0.2,-2.4,"conformity favored",color=ORANGE,fontsize=9,fontweight="bold"); ax.text(0.73,-2.4,"dissent favored",color=BLUE,fontsize=9,fontweight="bold")
ax.set_xlabel("probability q that the partner dissents"); ax.set_ylabel("expected payoff")
ax.set_xticks([0,0.25,0.5,2/3,1]); ax.set_xticklabels(["0","25%","50%","66.7%","100%"]); ax.set_ylim(-3.2,4.3)
ax.grid(alpha=0.25); ax.legend(frameon=False,loc="upper left",fontsize=9); ax.set_title("2×2 conformity dilemma: dissent threshold",fontsize=10)
fig.savefig(f"{D}/3_dilemma_expected_utility.png",bbox_inches="tight",facecolor="white"); plt.close(fig)

# 4. Trust threshold vs number of hunters
nn=np.arange(2,21); ps=(2/3)**(1/(nn-1))
fig,ax=plt.subplots(figsize=(7.5,3.8))
ax.plot(nn,ps,color=BLUE,lw=2,marker="o",ms=5)
for k in (2,3,5,10,20):
    v=(2/3)**(1/(k-1)); ax.annotate(f"{v:.1%}",(k,v),xytext=(4,-13),textcoords="offset points",fontsize=8.5,color=INK)
ax.axhline(1,color=GRAY,lw=1,ls=":"); ax.set_ylim(0.6,1.02)
ax.set_xlabel("number of players m"); ax.set_xticks([2,3,5,10,15,20]); ax.set_ylabel("threshold p*_m per partner")
ax.set_title("m players, independent partners: climb iff p^(m−1) > 2/3",fontsize=10); ax.grid(alpha=0.25)
fig.savefig(f"{D}/4_trust_threshold.png",bbox_inches="tight",facecolor="white"); plt.close(fig)
print("basin shares (Hare, Boar, Stag):",np.round(share,3)); print("mean payoff range:",vals.min(),vals.max())
