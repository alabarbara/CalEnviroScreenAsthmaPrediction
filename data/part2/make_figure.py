"""Reproduce imputed OLS coefficient figure. Run from repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
out=Path(__file__).resolve().parent
d=pd.read_csv(root/'data/clean_data/eda_training.csv')
r=pd.read_csv(root/'data/calenviroscreen.csv').set_index('census_tract')
cols=['poverty','unemployment','linguistic_isolation','ozone','pm2_5']
groups={'Bay Area':['Alameda','Contra Costa','Marin','Napa','San Francisco','San Mateo','Santa Clara','Solano','Sonoma'],'San Joaquin Valley':['San Joaquin','Stanislaus','Merced','Madera','Fresno','Kings','Tulare','Kern'],'SoCal':['Imperial','Los Angeles','Orange','Riverside','San Bernardino','San Diego','San Luis Obispo','Santa Barbara','Ventura']}
mapping={c:k for k,v in groups.items() for c in v}
r['region']=r.california_county.map(mapping).fillna('Other')
dev=r.loc[d.census_tract].copy().dropna(subset=['asthma'])
hold=r.loc[~r.index.isin(d.census_tract)].copy().dropna(subset=['asthma'])
med=dev[cols].median(); rows=[]
for label,z in [('Development',dev),('Holdout',hold)]:
 z=z.copy();z[cols]=z[cols].fillna(med)
 X=np.column_stack([np.ones(len(z)),z[cols],*[z.region.eq(k).astype(float) for k in ['Other','San Joaquin Valley','SoCal']]])
 y=z.asthma.to_numpy();n,p=X.shape
 b=np.linalg.lstsq(X,y,rcond=None)[0];se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum((y-X@b)**2)/(n-p));q=t.ppf(.975,n-p)
 for name,bb,ss in zip(['Intercept']+cols+['Other','San Joaquin Valley','SoCal'],b,se):
  rows.append(dict(sample=label,term=name,estimate=bb,lower=bb-q*ss,upper=bb+q*ss,n=n))
data=pd.DataFrame(rows);data.to_csv(out/'coefficient_intervals_imputed.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(10,8.1),facecolor='white')
gs=fig.add_gridspec(2,2,left=.22,right=.97,top=.81,bottom=.17,hspace=.85,wspace=.55)
axes=[fig.add_subplot(gs[0,:]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])]
panels=[
 (axes[0],['poverty','unemployment','linguistic_isolation'],['Poverty','Unemployment','Linguistic isolation'],'A  Socioeconomic indicators','Change per 1 percentage point'),
 (axes[1],['Other','San Joaquin Valley','SoCal'],['Other','San Joaquin Valley','Southern California'],'B  Region vs. Bay Area','Adjusted regional difference'),
 (axes[2],['pm2_5'],['PM2.5'],'C  Fine-particle pollution','Change per 1 µg/m³')]
colors={'Development':'#2166AC','Holdout':'#C65D12'}
for ax,terms,labels,title,xlabel in panels:
 ax.axvline(0,color='#707780',ls='--',lw=1)
 for j,term in enumerate(terms):
  for sample,dy,marker in [('Development',.12,'o'),('Holdout',-.12,'s')]:
   v=data[(data.term==term)&(data['sample']==sample)].iloc[0]
   ax.errorbar(v.estimate,j+dy,xerr=[[v.estimate-v.lower],[v.upper-v.estimate]],fmt=marker,color=colors[sample],capsize=4,ms=6,lw=1.7)
 ax.set_yticks(range(len(terms)),labels);ax.invert_yaxis();ax.set_title(title,loc='left',fontweight='bold',fontsize=11,pad=13)
 ax.set_xlabel(xlabel,fontsize=9,labelpad=9);ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True)
 ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=10)
axes[0].set_xlim(-.85,1.5)
axes[1].set_xlim(-28,2)
axes[2].set_xlim(-.3,1.7)
fig.text(.06,.95,'Asthma ED rates: adjusted associations',fontsize=18,fontweight='bold',color='#192D42')
fig.text(.06,.91,'OLS coefficients and conventional 95% confidence intervals · median-imputed predictors',fontsize=10,color='#445260')
handles=[Line2D([0],[0],marker=m,color=colors[s],label=s+' (n = '+f'{len(dev) if s=="Development" else len(hold):,}'+')',lw=1.7) for s,m in [('Development','o'),('Holdout','s')]]
fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.055,.883),frameon=False,ncol=2,fontsize=10)
fig.text(.06,.09,'Outcome units: asthma ED visits per 10,000 residents. Panels use different x-axis scales.',fontsize=9,color='#445260')
fig.text(.06,.063,'All estimates adjust for the other modeled predictors. Holdout uses development-fitted medians.',fontsize=9,color='#445260')
fig.text(.06,.036,'Ozone omitted from this display for scale: development 55.23 [−31.94, 142.40]; holdout 42.11 [−135.88, 220.09].',fontsize=8.3,color='#445260')
fig.savefig(out/'figure_3ab_imputed.png',dpi=300)
fig.savefig(out/'figure_3ab_imputed.pdf')
