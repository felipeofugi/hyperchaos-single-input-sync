import os,sys; import sos_w as M
for lam in (0.1,1.0):
    for mu0 in (1.0,100.0):
        s=M.solve_margin(lam,mu0)
        print("D=%d lam=%g mu0=%g -> %s tau=%s (%.1fs)"%(M.D,lam,mu0,s['status'],s.get('tau'),s['time']),flush=True)
