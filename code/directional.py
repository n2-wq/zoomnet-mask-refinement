import numpy as np
from frozen import extract,transport
from candidates import blur
def components(z):
    p,d,budget,mask,weight=extract(z);a=np.clip(d,-(cap:=transport(budget,mask,4*p*(1-p))),cap)
    n,f=z['near'],z['wide'];mean=.5*(n+f);gap=abs(n-f)
    directional=np.where(d>=0,mean,1-mean)
    votes={'direction_mean':directional,'gap_half_neutral':.5-.5*gap,'gap_agreement':1-gap}
    updates={'B':d*weight,'A':a,'AB':a*weight}
    full=.2+.8*blur((directional-.5*gap).astype('float32'),7)
    assert np.max(abs(weight-full))<1e-5
    for name,v in votes.items():
        w=.2+.8*blur(v.astype('float32'),7)
        updates['B_'+name]=d*w
        updates['AB_'+name]=a*w
    return p,updates
