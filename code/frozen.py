import numpy as np
from candidates import blur,norm,edge
RENAME={'A': 'image', 'B': 'B', 'AB': 'imageB', 'crop': 'crop', 'A_fixedhist': 'fixedhist', 'A_entropy': 'entropy', 'A_source': 'intervention', 'B_agreement': 'B_agree', 'B_confidence': 'B_conf', 'AB_fixedhist': 'fixedhistB', 'AB_entropy': 'entropyB'}
def extract(z):
    p=z['p'];near,far=z['near'],z['wide'];nv,fv=z['near_valid'],z['wide_valid'];valid=np.maximum(nv,fv)
    local=np.where(valid>0,(nv*near+fv*far)/np.maximum(.01,nv+fv),p)
    d=(local-p)*valid
    budget=.12+.88*np.maximum(abs(z['large_deep']-z['small_deep']),abs(z['large_fine']-z['small_fine']))
    weight=.2+.8*blur(np.where(d>=0,np.minimum(near,far),1-np.maximum(near,far)).astype('float32'),7)
    return p,d,budget,valid>.2,weight

def transport(budget,mask,rank,distribution=None):
    out=budget.copy()
    if mask.any():
        order=np.argsort(rank[mask],kind='stable');values=np.sort(budget[mask]) if distribution is None else np.interp(np.linspace(0,1,len(order)),np.linspace(0,1,len(distribution)),distribution)
        v=np.empty(len(order),dtype='float32');v[order]=values;out[mask]=v
    return out

def changes(z,hist):
    p,d,budget,mask,weight=extract(z);unc=4*p*(1-p)
    caps={}
    caps['image']=transport(budget,mask,unc)
    # Foreground and background corrections have distinct costs: preserve per-side source budget distributions.
    caps['polarity']=budget.copy()
    for sign in [d<0,d>=0]:
        sel=mask&sign
        caps['polarity'][sel]=transport(budget,sel,unc)[sel]
    sem=.5*(z['large_deep']+z['small_deep'])
    support=np.where(d>0,sem,1-sem);rank=unc*.65+.35*blur(support,9)
    caps['semantic']=transport(budget,mask,rank)
    caps['contour']=transport(budget,mask,.65*unc+.35*norm(edge(z['gray']))*norm(edge(p)))
    caps['intervention']=budget
    caps['fixedhist']=transport(budget,mask,unc,hist)
    caps['entropy']=.12+.88*unc
    caps['uniform']=np.mean(budget[mask]) if mask.any() else .12
    vals={'B':d*weight,'crop':d,'B_agree':d*(.25+.75*np.exp(-4*abs(z['near']-z['wide']))),'B_conf':d*(.2+.8*blur(np.minimum(abs(2*z['near']-1),abs(2*z['wide']-1)),7))}
    for key,cap in caps.items():
        a=np.clip(d,-cap,cap);vals[key]=a;vals[key+'B']=a*weight
    return vals

def predict_from_bank(z,coef,hist):
    p=z['p'];values=changes(z,hist);vals={'baseline':p}
    for tag,name in RENAME.items():vals[tag]=np.clip(p+coef[name]*values[name],0,1)
    # Equal-strength B replacement to isolate its benefit once the selected A is held fixed.
    _,d,budget,mask,w=extract(z);cap=transport(budget,mask,4*p*(1-p));a=np.clip(d,-cap,cap)
    confidence=.2+.8*blur(np.minimum(abs(2*z['near']-1),abs(2*z['wide']-1)),7)
    agree=.25+.75*np.exp(-4*abs(z['near']-z['wide']))
    vals['AB_Bconfidence']=np.clip(p+coef['imageB']*a*confidence,0,1)
    vals['AB_Bagree']=np.clip(p+coef['imageB']*a*agree,0,1)
    return vals
