"""How weak a C/A code may be: detections of the acquisition (nacw.core.dsp.ca_code) against C/N0, for 20 ms, 0.1, 0.3 and 1 s of the test transmitter in white noise.

    python tools/gps_l1_sensitivity.py

Every bound pays for the whole search (32 GPS and 11 SBAS codes, all Doppler bins and code phases, both looks). Only four codes are computed, the sent one among them, so the variance the
tail is taken from holds eight times more of the satellite's own peak than in the full search: at high C/N0 the bounds printed are worse than the verifier's, at the threshold about the same."""
import numpy as np,math,time
from nacw.core.dsp import ca_code as ca
from nacw.stage2_verify.waveforms import gps_l1_ca as s2
from nacw.synth.waveforms import gps_l1_ca as g
from nacw.synth.waveforms._base import noise_only
fs=2.8e6
full={}
for T in (20,100,300,1000): full[T]=(32*402+11*42)*2048
pay={20:full[20],100:full[100],300:2*full[300],1000:2*full[1000]}
for kind in ("gps","sbas"):
  for T,levels,N in ((20,(33,35,37,39,41,43),12),(100,(27,29,31,33,35,37),12),(300,(24,26,28,30,32,34),8),(1000,(22,24,26,28,30),5)):
    row=[]
    for cn in levels:
        hit=0; err=[]; lps=[]
        for k in range(N):
            r=np.random.default_rng(1000*T+k)
            p=int(r.integers(1,33)) if kind=="gps" else 133
            x,tr=g.sky(r,fs,T/1e3+.002,[p] if kind=="gps" else [],[] if kind=="gps" else [p],levels_db=[0.0])
            y=(x*math.sqrt(10**(cn/10)/fs)+noise_only(len(x),r)).astype(np.complex64)
            z,rate=ca.to_rate(y,fs,T)
            pr=(p,1 if p!=1 else 2,17 if p!=17 else 18,30 if p!=30 else 29)
            a=ca.acquire(z,rate,pr,10 if kind=="gps" else 1,10e3)
            lp=a.log10_p[0]+math.log10(pay[T]); lps.append(lp)
            if lp<=-4: hit+=1; err.append(10*math.log10(a.ratio[0]/(a.coherent_ms*1e-3))-cn)
        row.append(f"{cn}: {hit}/{N} (median {np.median(lps):.1f}"+(f", C/N0 {np.mean(err):+.1f} dB)" if err else ")"))
    print(kind,T,"ms ","; ".join(row),flush=True)
