"""R17 mean-bulk interfacial H2/H2O countertransport closure.
The existing bounded reactor supplies mean gas composition; one conductance
moves hydrogen and water in opposite directions with equal molar flux.
"""
import numpy as np
import cell_precracking_r16 as reactor
R,F,TREF=reactor.R,reactor.F,reactor.TREF
LOWER,UPPER,INITIAL=reactor.LOWER,reactor.UPPER,reactor.INITIAL

def voltage(parameters,temperature,fuel,flow,current,*,elements=32,dispersion=reactor.DISPERSION,complete=False,return_fields=False,**kwargs):
    j=np.asarray(current,float)
    old,fields=reactor.voltage(parameters,temperature,fuel,flow,j,elements=elements,dispersion=dispersion,complete=complete,return_fields=True,**kwargs)
    order=len(fields['x'])//elements
    gw=reactor.operators(elements,dispersion,order)[5]
    H,W=fields['h2'],fields['water'];hm,wm=H@gw,W@gw;T=fields['temperature_K']
    JD=np.exp(parameters[6])*(T/TREF)**.75
    interface_h=hm-j/JD;interface_w=wm+j/JD
    if np.any(interface_h<=0) or np.any(interface_w<=0):raise ValueError('Nonpositive interfacial gas fraction')
    scale=R*T/(2*F)
    value=old+scale*(np.log(hm/wm)-(np.log(H/W)@gw))-scale*np.log1p(j/(JD*wm))
    if return_fields:return value,{**fields,'interface_h2':interface_h,'interface_water':interface_w,'transport_current_scale_A_cm2':JD}
    return value
