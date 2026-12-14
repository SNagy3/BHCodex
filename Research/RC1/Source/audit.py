"""Independent RC1 verification of archived evidence; does not import bhcodex."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,sympy as s,mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'Figures'; VAL=ROOT/'Validation'; FIG.mkdir(exist_ok=True); VAL.mkdir(exist_ok=True)
commits={'alpha2':'400092e7ff4ddb1aebc3a96d03d2a3a2db6179a7','alpha3':'eb54af95ea9d9ce0056c34e4cf7650576b462ff2','alpha4':'eb54af95ea9d9ce0056c34e4cf7650576b462ff2','beta1':'1576b1a094f41b71d3f3ea3780abc6f63050cea7'}
report={}; nfiles=0
for name,commit in commits.items():
 d=ROOT/name; seen=set()
 for line in (d/'sha256.txt').read_text().splitlines():
  digest,f=line.split('  ',1);assert Path(f).name==f and f not in seen;seen.add(f);assert hashlib.sha256((d/f).read_bytes()).hexdigest()==digest,(name,f)
 assert seen=={p.name for p in d.iterdir() if p.is_file() and p.name!='sha256.txt'}
 assert json.loads((d/'report.json').read_text())['commit']==commit;nfiles+=len(seen)
report['verified_archives']=len(commits);report['verified_files']=nfiles
read=lambda phase,file:pd.read_csv(ROOT/phase/file)
a=read('alpha2','static_atlas.csv');af=read('alpha2','static_atlas_fine.csv');k=read('alpha2','kerr_atlas.csv');assert (a.status=='ok').all() and (af.status=='ok').all() and k.domain_flag.isin(['ok','anchor']).all()
report['atlas_rows']=[len(a),len(af),len(k)]; assert report['atlas_rows']==[10006,20006,10201]
for phase,file,cols,key in [('alpha2','cross_solver.csv',['delta_K','delta_C'],'cross_solver'),('alpha4','high_precision_replication.csv',['delta_K','delta_C'],'replication'),('alpha4','upstream_comparison.csv',['delta_K','delta_C'],'upstream'),('beta1','tensor_audit.csv',['stress_error','curvature_error'],'tensor'),('beta1','gauge_audit.csv',['ricci_error','curvature_error'],'gauge')]:
 d=read(phase,file);report[key]={'rows':len(d),'maxima':{c:float(d[c].max()) for c in cols}};assert all(np.isfinite(list(report[key]['maxima'].values())))
# Independent symbolic algebra: exact first-order responses, rank and core certificate.
r,e=s.symbols('r e');A0=1-2/r;F0=3*A0*A0.diff(r)+r*A0*A0.diff(r,2)-2*r*A0.diff(r)**2
assert s.simplify(F0-2*(r-6)/r**3)==0 and F0.diff(r).subs(r,6)==s.Rational(1,108)
def resp(h,p):
 at=lambda z,x:s.sympify(z).subs(r,x)
 return [s.Rational(3,2)*at(h+18*h.diff(r)+72*h.diff(r,2),6),-s.Rational(3,2)*at(h,s.Rational(3,2)),-s.Rational(3,2)*at(h,3),-s.sqrt(2)*at(h/3+2*h.diff(r),6)/(1-s.sqrt(s.Rational(8,9))),-2*at(h,2),at(2*h.diff(r)+2*h-p,2),at(2*h+80*h.diff(r)+384*h.diff(r,2)-p,8),at(-s.Rational(8,3)*h+s.Rational(64,3)*h.diff(r)-s.Rational(256,3)*h.diff(r,2)+s.Rational(4,3)*p-s.Rational(40,3)*p.diff(r),8)]
z=s.Integer(0); J=s.Matrix.hstack(*(s.Matrix(resp(h,p)) for h,p in [(r**(-n),z) for n in range(2,10)]+[(z,r**(-n)) for n in range(2,6)]));assert J.rank()==8;assert len(J.nullspace())==4
arch=read('alpha3','response_matrix.csv').iloc[:,1:].to_numpy(float);assert np.max(np.abs(np.array(J,float)-arch))<1e-12
report['rank']=J.rank();report['nullity']=len(J.nullspace())
x,b=s.symbols('x b',positive=True);m=s.Rational(315,16)*(x**3/3-3*x**5/5+3*x**7/7-x**9/9)
assert m.subs(x,1)==1 and all(m.diff(x,n).subs(x,1)==0 for n in (1,2,3));assert s.factor(m.diff(x)-s.Rational(315,16)*x*x*(1-x*x)**3)==0
assert s.expand(s.Rational(27,16)-2*r**3+r**4-(r-s.Rational(3,2))**2*(r*r+r+s.Rational(3,4)))==0
rho=s.factor(m.diff(x)/(4*s.pi*b**3*x*x));pt=-rho-x*rho.diff(x)/2
report['core_certificate']={'rho':str(rho),'rho_plus_pt':str(s.factor(rho+pt)),'rho_minus_pt':str(s.factor(rho-pt)),'central_curvature_coefficient':str(s.Rational(33075,8))}
# Independently differentiate the implicit extrema to second order.
coeff=[]
for name,h,j in [('hayward',4/r**4,-8/r**7),('bardeen',3/r**3,-s.Rational(15,4)/r**5),('reissner_nordstrom',1/r**2,z)]:
 A=A0+e*h+e*e*j; Ap=A.diff(r);F=3*A*Ap+r*A*A.diff(r,2)-2*r*Ap**2; K=s.sqrt(Ap/(2*r))*6**s.Rational(3,2); W=-r**4*A; C=s.sqrt(W/s.Rational(27,16))
 def derivatives(F,Q,r0):
  at=lambda f:s.simplify(f.subs({r:r0,e:0})); x1=-at(F.diff(e))/at(F.diff(r)); x2=-(at(F.diff(e,2))+2*at(F.diff(r,e))*x1+at(F.diff(r,2))*x1*x1)/at(F.diff(r));return s.simplify(at(Q.diff(e))+at(Q.diff(r))*x1),s.simplify(at(Q.diff(e,2))+2*at(Q.diff(r,e))*x1+at(Q.diff(r,2))*x1*x1+at(Q.diff(r))*x2)
 k1,k2=derivatives(F,K,6);c1,c2=derivatives(W.diff(r),C,s.Rational(3,2));coeff.append({'model':name,'alpha':str(c1/k1),'beta':str(s.simplify((c2*k1-c1*k2)/(2*k1**3)))})
co=pd.DataFrame(coeff);ref=read('alpha2','higher_order.csv');assert co[['alpha','beta']].equals(ref[['alpha','beta']]);co.to_csv(VAL/'independent_coefficients.csv',index=False)
# Independent 250-digit Dymnikova calculation.
precision=[]
with mp.workdps(250):
 for ustr in ['0.5','0.7','0.9','1.1']:
  u=mp.mpf(ustr);f=lambda r:1-2/r*(1-mp.exp(-r**3/(2*u*u)));fp=lambda r:mp.diff(f,r);F=lambda r:3*f(r)*fp(r)+r*f(r)*mp.diff(f,r,2)-2*r*fp(r)**2
  q=mp.findroot(F,(mp.mpf('5.9'),mp.mpf('6.1')),tol=mp.mpf('1e-230'));shift=mp.sqrt(fp(q)/(2*q))*6**mp.mpf('1.5')-1;precision.append({'u':ustr,'delta_K':mp.nstr(shift,30),'delta_r':mp.nstr(q-6,30)})
pd.DataFrame(precision).to_csv(VAL/'independent_dymnikova.csv',index=False)
old=read('alpha2','dymnikova_precision.csv');assert np.allclose([float(x['delta_K']) for x in precision],old.delta_K,rtol=1e-8,atol=0)
rot=read('alpha4','rotating_surface.csv');spec=read('beta1','spectral_convergence.csv');h=read('beta1','horizons.csv');cores=read('alpha4','regular_core.csv');assert (rot.status=='ok').all() and (spec.status=='ok').all();assert len(rot)==441 and len(spec)==35
report['rotation']={'rows':len(rot),'max_gain':float((rot.C_norm/rot.constant_C_norm-1).max()),'largest_ritz':float(spec.lambda32.max()),'mode_change':float(spec.change.max()),'positive_ritz_rows':int((spec.lambda32>0).sum())}
report['core']={'original_NEC_min':float(h[h.kind=='original'].min_NEC.min()),'triple_NEC_min':float(h[h.kind=='triple'].min_NEC.min()),'max_W_error':float(abs(h.max_W-27/16).max())}
summary=read('alpha3','synthetic_summary.csv');raw=read('alpha3','synthetic_observatory.csv');recomputed=raw.groupby('observables')[['correct','covered','true_model_probability']].mean();assert np.allclose(recomputed.loc[summary.observables].values,summary[['correct','covered','true_model_probability']].values); report['synthetic']=summary.to_dict('records');ood=read('alpha4','held_out.csv');oodsum=read('alpha4','held_out_summary.csv');recomputed=ood.groupby(['held_out','kind','observables'])[['rejected','max_model_probability']].mean();assert np.allclose(recomputed.loc[pd.MultiIndex.from_frame(oodsum[['held_out','kind','observables']])].values,oodsum[['rejected','max_model_probability']].values);report['held_out_rows']=len(ood)
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':7,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def finish(fig,name):fig.tight_layout();fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),dpi=250,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.5,3.0));rr=np.linspace(0,2,601);ax.plot(rr,2*rr**3-rr**4,'k--',lw=1.2,label='Schwarzschild');
for b,g in cores.groupby('b'):ax.plot(g.r,g.W,label=f'b/M = {b:g}')
ax.set(xlim=(0,2),xlabel='Areal radius / M',ylabel=r'$W=-r^4 A$ (trapped region)');ax.axvline(1.5,color='.6',ls=':');ax.legend();finish(fig,'core_objective')
fig,ax=plt.subplots(figsize=(4.5,3.0));rr=np.geomspace(.03,3,301);ax.plot(rr,48/rr**6,'k--',label='Schwarzschild');
for b,g in cores.groupby('b'):ax.plot(g.r,g.kretschmann,label=f'b/M = {b:g}')
ax.set(yscale='log',ylim=(.01,1e8),xlabel='Areal radius / M',ylabel='Kretschmann scalar × M⁴');ax.legend();finish(fig,'core_curvature')
fig,ax=plt.subplots(figsize=(4.5,3.0));
for name,g in a.groupby('model'):ax.plot(g.K_norm,g.C_norm,label=name.replace('_',' '),lw=1.4,marker='.' if len(g)==1 else None)
ax.set(xlabel='Normalized ISCO frequency',ylabel='Normalized restricted volume rate');ax.legend();finish(fig,'static_atlas')
fig,ax=plt.subplots(figsize=(4.5,3.0));p=read('beta1','core_profiles.csv');bb=min(p.b.unique(),key=lambda b:abs(b-1));p=p[np.isclose(p.b,bb)];
for kind,g in p.groupby('kind'):ax.plot(g.r,g.NEC,label=kind)
ax.axhline(0,color='.6',ls=':');ax.set(xlim=(0,bb),xlabel='Areal radius / M',ylabel='Minimum NEC margin × M²',title=f'Core radius b/M = {bb:.3f}');ax.legend();finish(fig,'core_energy')
fig,ax=plt.subplots(figsize=(4.5,3.0));sc=ax.scatter(rot.K_norm,rot.C_norm,c=rot.a,s=9,cmap='viridis');fig.colorbar(sc,ax=ax,label='Spin');ax.set(xlabel='Normalized ISCO frequency',ylabel='Normalized stationary volume rate');finish(fig,'rotating_surface')
fig,ax=plt.subplots(figsize=(4.5,3.0));
for frac,g in spec.groupby('fraction'):ax.plot(g.a,g.lambda32,'o-',ms=2,label=f'u/u_ext = {frac:g}')
ax.axhline(0,color='.6',ls=':');ax.set(xlabel='Spin',ylabel='Largest 32-mode Ritz eigenvalue');ax.legend();finish(fig,'spectral')
fig,ax=plt.subplots(figsize=(5.5,3.2));g=oodsum[oodsum.kind=='held_out'].pivot(index='held_out',columns='observables',values='rejected');g.columns=['Original pair','All eight','Six exterior'] if len(g.columns)==3 else g.columns;g.plot.bar(ax=ax,width=.8);ax.set(ylabel='Rejection rate',ylim=(0,1),xlabel='Omitted model');ax.set_xticklabels([t.get_text().replace('_',' ') for t in ax.get_xticklabels()],rotation=35,ha='right');ax.legend();finish(fig,'held_out')
report['scope']='Internal archive and algebra audit; not external peer review or full pipeline re-execution.'
(VAL/'audit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
