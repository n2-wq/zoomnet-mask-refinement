import cv2,numpy as np
def blur(z,r):return cv2.blur(z,(r,r))

def edge(z):return np.hypot(cv2.Sobel(z,cv2.CV_32F,1,0),cv2.Sobel(z,cv2.CV_32F,0,1))

def norm(z):return np.clip(z/(.001+np.quantile(z,.90)),0,1).astype('float32')

def align(q,p,band):
    # Probability calibration at the two foreground/background anchor populations.
    lo=band&(p<.12);hi=band&(p>.88)
    if min(int(lo.sum()),int(hi.sum()))<10:return q
    q0,q1=np.median(q[lo]),np.median(q[hi])
    if q1-q0<.18:return q
    return np.clip((q-q0)/(q1-q0)*(np.median(p[hi])-np.median(p[lo]))+np.median(p[lo]),0,1)

def candidates(z):
    p=z['p'];q=z['flip'];wide=z['broad'];g=z['gray']
    ld,sd,lf,sf=[z[k] for k in ['large_deep','small_deep','large_fine','small_fine']]
    near,far=z['near'],z['wide'];nv,fv=z['near_valid'],z['wide_valid']
    internal=(ld+sd+lf+sf)/4;pool=(q+wide)*.5;avg=(q+wide+internal)/3
    delta=pool-p;u=4*p*(1-p);eg=norm(edge(g));ep=norm(edge(p));E=lambda x:4*x*(1-x)
    sim=lambda x,y:np.exp(-4*abs(x-y))
    # G01: scale-specific evidence masks horizontal view artefacts.
    w1=sim(q,(lf+ld)/2);w2=sim(wide,(sf+sd)/2)
    yield 'G01',(w1*q+w2*wide)/(w1+w2)-p,delta
    # G02: neighborhood votes for a new component are attenuated by false-positive background support.
    majority=blur(((q>.5)==(wide>.5)).astype('float32'),13)
    d=avg-p
    yield 'G02',d*(.25+.75*majority)*(.5+.5*sim(blur(avg,15),blur(internal,15))),d
    # G03: use the more reliable of two semantic counterfactuals at coarse spatial scales.
    aa=sim(blur(ld,15),blur(pool,15));bb=sim(blur(sd,15),blur(pool,15))
    sem=(aa*ld+bb*sd)/(aa+bb)
    yield 'G03',.5*(blur(sem-p,13)+delta),.5*(blur((ld+sd)/2-p,13)+delta)
    # G04: transfer fine-scale response only where its edge is supported by the RGB image.
    detail=lf-blur(lf,9);other=sf-blur(sf,9)
    sel=np.clip(.5+.5*(norm(edge(lf))-norm(edge(sf)))*eg,0,1)
    yield 'G04',delta+sel*detail+(1-sel)*other-(p-blur(p,9)),delta+(detail+other)/2-(p-blur(p,9))
    # G05: trim inconsistent scale outliers before adding the independent outer view.
    stack=np.stack([p,q,wide,ld,sd]);med=np.median(stack,axis=0)
    yield 'G05',.5*(med+pool)-p,.5*(stack.mean(0)+pool)-p
    # G06: recover uncertain object interiors when the spatially broader prediction and deep branch agree.
    support=blur(((wide>.55)&(sd>.55)).astype('float32'),17);support_neg=blur(((wide<.45)&(sd<.45)).astype('float32'),17)
    d=(wide+q+sd)/3-p
    yield 'G06',d*(.3+.7*np.where(d>0,support,support_neg)),d
    # G07: attenuate only the questionable side of an orientation-induced displacement.
    sign=np.sign(q-p);reversal=(q-p)*(wide-p)<0
    orient=blur(sign*(ld-sd),7)
    yield 'G07',.5*(wide-p)+(q-p)*np.where(reversal,.25+.2*np.tanh(4*orient),.5),delta
    # G08: favor the native prediction on clear object interiors and reward stable cross-view entropy reduction on disputes.
    score=np.exp(-2*(E(q)+abs(q-internal)));score2=np.exp(-2*(E(wide)+abs(wide-internal)))
    yield 'G08',(score*q+score2*wide)/(score+score2)-p,delta
    # G09: preserve coarse global extent and take the high-frequency residual from edge-aligned orientation.
    edgeq=sim(norm(edge(q)),eg);edgew=sim(norm(edge(wide)),eg)
    high=(edgeq*(q-blur(q,11))+edgew*(wide-blur(wide,11)))/(edgeq+edgew)
    yield 'G09',blur(delta,11)+high-(p-blur(p,11)),delta
    # G10: align view confidence using the same foreground/background masks supported by both deep branches.
    stable=(abs(ld-sd)<.12)
    yield 'G10',(align(q,p,stable)+align(wide,p,stable))*.5-p,delta
    # L arms share two explicitly re-encoded local areas and their valid reprojections.
    den=np.maximum(.01,nv+fv);local=(nv*near+fv*far)/den
    valid=np.maximum(nv,fv);local=np.where(valid>0,local,p)
    d=(local-p)*valid;conf=sim(near,far)
    yield 'L01',d*(.25+.75*conf),d
    # Calibrate each crop separately using nested coarse/fine consensus, retaining local contrast.
    anchor=(abs(lf-sf)<.12)&(abs(ld-sd)<.15)
    cal=(nv*align(near,p,(nv>.9)&anchor)+fv*align(far,p,(fv>.9)&anchor))/den
    yield 'L02',(cal-p)*valid,d
    # Prefer wider semantic context in smooth regions and preserve inner-crop high-frequency variations at edges.
    low=blur(far-p,15);hi=(near-blur(near,15))-(p-blur(p,15))
    yield 'L03',low*fv+hi*nv*(.35+.65*norm(edge(lf))),.5*((near-p)*nv+(far-p)*fv)
    # Patch gains must have the same polarity as a local foreground/background color likelihood difference.
    mu1=blur(p*g,17)/(.01+blur(p,17));mu0=blur((1-p)*g,17)/(.01+blur(1-p,17))
    evidence=(abs(g-mu0)-abs(g-mu1))*np.sign(d)
    yield 'L04',d*(.65+.35*np.tanh(12*evidence)),d
    # Drop isolated proposed edits rather than suppressing whole uncertain boundaries.
    prop=(local>.5)!=(p>.5);_,lab,st,_=cv2.connectedComponentsWithStats(prop.astype('uint8'))
    size=st[lab,4];reg=np.where(prop,1-np.exp(-size/12),1)
    yield 'L05',d*(.3+.7*reg.astype('float32')),d
    # Blend by crop-border reliability and by alignment to the native edge gradient.
    a1=nv*sim(norm(edge(near)),np.maximum(eg,ep));a2=fv*sim(norm(edge(far)),np.maximum(eg,ep))
    yield 'L06',((a1*near+a2*far)/np.maximum(.001,a1+a2)-p)*valid,d
    # Limit local extrapolation using disagreement from the coarse and fine SIU interventions.
    budget=.12+.88*np.maximum(abs(ld-sd),abs(lf-sf))
    yield 'L07',np.clip(d,-budget,budget),d
    # Monotone foreground and background reconstruction from a trusted interior.
    seed=(p>.78)&(far>.6);mask=(local>.38)|(p>.5);_,lab=cv2.connectedComponents(mask.astype('uint8'))
    ids=np.unique(lab[seed]);supported=np.isin(lab,ids[ids!=0])
    yield 'L08',d*np.where(d>0,.25+.75*supported,.35+.65*conf).astype('float32'),d
    # Remove signed area drift from object-interior bands, preserve evidence near changing boundaries.
    inner=(abs(p-.5)>.3)&(valid>.9)
    dc=float(np.median((local-p)[inner])) if inner.any() else 0
    coarse=blur(local-p,25)
    yield 'L09',(local-p-(dc+.4*coarse)*(1-np.maximum(ep,u)))*valid,d
    # Reweight outward and inward edits by independently estimated positive/negative anchor reliability.
    vote=np.where(d>=0,np.minimum(near,far),1-np.maximum(near,far))
    reliable=blur(vote.astype('float32'),7)
    yield 'L10',d*(.2+.8*reliable),d
