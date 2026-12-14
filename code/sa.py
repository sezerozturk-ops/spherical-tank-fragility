import numpy as np
T=np.array([1.190,0.912,0.474,0.364,1.269,0.975])
def sdof_sa(a,dt,T=T,z=0.05):
    """Nigam-Jennings exact piecewise-linear; returns pseudo-spectral acceleration w^2*max|u| (units of a)."""
    T=np.atleast_1d(T).astype(float);w=2*np.pi/T;r=np.sqrt(1-z*z);wd=w*r
    e=np.exp(-z*w*dt);s=np.sin(wd*dt);c=np.cos(wd*dt)
    A11=e*(s*z/r+c);A12=e*s/wd;A21=-e*w*s/r;A22=e*(c-z*s/r)
    k1=(2*z*z-1)/(w**2*dt);k2=2*z/(w**3*dt)
    B11=e*((k1+z/w)*s/wd+(k2+1/w**2)*c)-k2
    B12=-e*(k1*s/wd+k2*c)-1/w**2+k2
    B21=e*((k1+z/w)*(c-z*s/r)-(k2+1/w**2)*(wd*s+z*w*c))+1/(w**2*dt)
    B22=-e*(k1*(c-z*s/r)-k2*(wd*s+z*w*c))-1/(w**2*dt)
    p=-np.asarray(a,float);u=np.zeros_like(w);v=np.zeros_like(w);mx=np.zeros_like(w)
    for i in range(len(p)-1):
        un=A11*u+A12*v+B11*p[i]+B12*p[i+1]
        v=A21*u+A22*v+B21*p[i]+B22*p[i+1];u=un
        mx=np.maximum(mx,np.abs(u))
    return mx*w**2
