"""Recreate the orbital figure and nonlinear LaTeX table from the two CSVs.

Run: python reproduce_figures.py
Requires Matplotlib. Outputs are written to generated/ beside this script.
No Manifold repository, archived results or optimizers are needed.
"""
from pathlib import Path
import csv
import os
import statistics
import sys

# Allow direct use of the existing Windows conda Python executable.
_dll_handles=[]
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
if os.name=='nt':
    for folder in [Path(sys.prefix)/'Library/bin',Path(sys.prefix)/'DLLs']:
        if folder.exists():
            _dll_handles.append(os.add_dll_directory(str(folder)))
            os.environ['PATH']=str(folder)+os.pathsep+os.environ.get('PATH','')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter,LogLocator,NullFormatter

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated'
OUT.mkdir(exist_ok=True)
counts=[20,40,70,100,150,200,300,500]
rows=list(csv.DictReader((ROOT/'orbital_runs.csv').open(newline='')))
assert len(rows)==2240, 'Expected all 2240 saved orbital method runs'
summary=[]
for layout in ['random','antipodal']:
    for method in ['GT + balls','GT + split-planes','Gaussian + balls','SCP']:
        for M in counts:
            group=[r for r in rows if r['layout']==layout and r['method']==method and int(r['M'])==M]
            if not group:continue
            safe=[r for r in group if r['safe']=='True']
            assert len(group)==len(safe)==40, (layout,method,M)
            summary.append(dict(layout=layout,method=method,M=M,n=len(group),target=40,n_safe=len(safe),
                                mean_gap_pct=statistics.mean(float(r['gap_pct']) for r in safe),
                                mean_seconds=statistics.mean(float(r['seconds']) for r in group)))
assert len(summary)==56
with (OUT/'orbital_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)

plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,'axes.labelsize':11,'legend.fontsize':9,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
styles={'GT + balls':('#B33759','o'),'GT + split-planes':('#A47A1E','s'),'Gaussian + balls':('#008F95','^'),'SCP':('#64758B','D')}
fig,axes=plt.subplots(2,1,figsize=(4.6,4.6),sharex=True)
for method,(color,marker) in styles.items():
    for layout,ls in [('random','-'),('antipodal','--')]:
        g=[r for r in summary if r['method']==method and r['layout']==layout]
        for ax,key in zip(axes,['mean_gap_pct','mean_seconds']):
            g2=[r for r in g if r[key] is not None and r[key]>0]
            ax.plot([r['M'] for r in g2],[r[key] for r in g2],color=color,marker=marker,ls=ls,lw=1.25,ms=4)
            for r in g2:
                if r['n']<r['target']:ax.plot(r['M'],r[key],marker=marker,color=color,mfc='white',mew=1.1,ms=5,ls='none')
for ax in axes:
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xticks(counts,labels=[str(m) for m in counts]);ax.tick_params(axis='x',labelrotation=35);ax.grid(axis='y',which='major',alpha=.2);ax.minorticks_off()
axes[0].tick_params(axis='x',which='both',labelbottom=False)
axes[1].set_xlabel(r'Number of payloads, $M$')
axes[0].set_ylabel('Mean fuel gap (%)');axes[0].set_yticks([5,10,20,50,100,200]);axes[0].yaxis.set_major_formatter(ScalarFormatter());axes[0].set_ylim(4,230)
axes[0].yaxis.set_minor_locator(LogLocator(base=10,subs=(2,3,4,5,6,7,8,9)))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].tick_params(axis='y',which='minor',length=3,width=.7)
axes[1].set_ylabel('Mean method runtime (s)');axes[1].set_ylim(.04,1e4)
axes[0].legend(handles=[Line2D([0],[0],color='#555555',ls='-',label='Random-ball'),Line2D([0],[0],color='#555555',ls='--',label='Near-antipodal')],loc='upper left',frameon=False)
axes[1].legend(handles=[Line2D([0],[0],color=c,marker=m,label=k,lw=1.25,ms=4) for k,(c,m) in styles.items()],loc='upper right',bbox_to_anchor=(1, .995),handlelength=1.1,handletextpad=.5,frameon=False)
fig.subplots_adjust(left=.18,right=.98,bottom=.14,top=.98,hspace=.08)
for ext in ['pdf','png','svg']:fig.savefig(OUT/f'fuel_gap_runtime.{ext}',dpi=260,facecolor='white')
plt.close(fig)

rows=list(csv.DictReader((ROOT/'nonlinear_runs.csv').open(newline='')))
assert len(rows)==160
assert all(r['safe']=='True' and r['converged']=='True' for r in rows)
table=[];ranges=[]
for layout,label,M in [('random','Random',20),('random','Random',40),('sphere','Antipodal',20),('sphere','Antipodal',40)]:
    group=[r for r in rows if r['layout']==layout and int(r['M'])==M]
    gt=[r for r in group if r['method']=='GT_balls']
    scp={r['case']:r for r in group if r['method']=='Centralized_SCP'}
    assert len(gt)==len(scp)==20
    ratios=[float(r['fuel_N_s'])/float(scp[r['case']]['fuel_N_s']) for r in gt]
    a=[float(r['seconds']) for r in gt];b=[float(r['seconds']) for r in scp.values()]
    ranges.append(dict(layout=layout,M=M,instances=20,ratio_min=min(ratios),ratio_max=max(ratios),
                       gt_seconds_min=min(a),gt_seconds_max=max(a),scp_seconds_min=min(b),scp_seconds_max=max(b)))
    table.append(f'{label}, $M={M}$ & {min(ratios):.3f}--{max(ratios):.3f} & '
                 f'{min(a):.2f}--{max(a):.2f} & {min(b):.2f}--{max(b):.2f}'+r' \\')
with (OUT/'nonlinear_table_ranges.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(ranges[0]));writer.writeheader();writer.writerows(ranges)
latex=r'''\begin{table}[t]
\centering
\caption{Drag in a vortical current, twenty instances per row: GT fuel relative to SCP and sequential computation times after the shared nominals.}
\label{tab:drag}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccc}
\toprule
Instances & GT/SCP fuel & GT [s] & SCP [s] \\
\midrule
'''+ '\n'.join(table)+'\n'+r'''\bottomrule
\end{tabular}
\end{table}
'''
(OUT/'table_drag.tex').write_text(latex)
print('Recreated figure (PDF/PNG/SVG), table and summaries in '+str(OUT))
