"""Из корня: .venv/Scripts/python publications/2026_lab-report/spectrum.py"""
from pathlib import Path
import numpy as np,matplotlib.pyplot as plt
N=512;x=np.arange(N)*2*np.pi/N-np.pi;k=np.fft.fftfreq(N)*N
h=.0005;L=-1-3j-.05j*k**2
z=np.exp(L*h/2);c=2*N*(z[0]-1)/L[0]
def half(y):
 # Точный линейный полушаг с постоянной накачкой в моде 0.
 b=np.fft.fft(y)*z;b[:,0]+=c
 return np.fft.ifft(b)
y=np.array([1.6,3.2])[:,None]*np.exp(-.5*(x/.32933120784708886)**2)
u=[y]
for i in range(60000):
 a=half(y);y=half(a*np.exp(1j*h*abs(a)**2))
 if i%20==19:u.append(y)
u=np.array(u)
print(abs(u[[148,350],0,:]).max(1)**2,abs(y).max(1)**2)
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(2,2,figsize=(10,6),layout='constrained')
for j in range(2):
 p=ax[j,0];q=ax[j,1];v=abs(u[:,j])**2
 im=p.pcolormesh(x[128:385],np.arange(3001)*.01,v[:,128:385],rasterized=True,shading='auto',vmin=0,vmax=13,cmap='magma')
 p.set(xlabel=r'Угол $\theta$, рад',ylabel='Время $t$',title=['а)  $A=1{,}6$','в)  $A=3{,}2$'][j]);fig.colorbar(im,ax=p,label=r'$|\psi|^2$',extend='max')
 s=abs(np.fft.fft(y[j])/N)**2;d=10*np.log10(s/s.max())
 q.vlines(k,-65,d,color='#204974',lw=1.5);q.scatter(k,d,s=8,color='#147771');q.set(xlim=(-31,31),ylim=(-65,3),xlabel=r'Номер моды $\mu$',ylabel='Мощность, дБ',title=['б)  $t=30$','г)  $t=30$'][j]);q.grid(alpha=.2)
output_dir = Path(__file__).parent / "figures"
output_dir.mkdir(exist_ok=True)
fig.savefig(output_dir / "spectrum.pdf", dpi=210)
