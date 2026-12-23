"""Hydrogen and steam countertransport at the anode interface."""

import numpy as np

import cell_precracking_r16 as reactor

R, F, TREF = reactor.R, reactor.F, reactor.TREF
LOWER, UPPER, INITIAL = reactor.LOWER, reactor.UPPER, reactor.INITIAL


def voltage(
    parameters,
    temperature,
    fuel,
    flow,
    current,
    *,
    elements=32,
    dispersion=reactor.DISPERSION,
    complete=False,
    return_fields=False,
    **kwargs,
):
    j = np.asarray(current, float)
    bulk_voltage, fields = reactor.voltage(
        parameters,
        temperature,
        fuel,
        flow,
        j,
        elements=elements,
        dispersion=dispersion,
        complete=complete,
        return_fields=True,
        **kwargs,
    )
    order = len(fields["x"]) // elements
    weights = reactor.operators(elements, dispersion, order)[5]
    h2, water = fields["h2"], fields["water"]
    mean_h2, mean_water = h2 @ weights, water @ weights
    temp = fields["temperature_K"]
    transport_scale = np.exp(parameters[6]) * (temp / TREF) ** 0.75
    interface_h = mean_h2 - j / transport_scale
    interface_w = mean_water + j / transport_scale
    if np.any(interface_h <= 0) or np.any(interface_w <= 0):
        raise ValueError("Nonpositive interfacial gas fraction")
    scale = R * temp / (2 * F)
    value = (
        bulk_voltage
        + scale * (np.log(mean_h2 / mean_water) - (np.log(h2 / water) @ weights))
        - scale * np.log1p(j / (transport_scale * mean_water))
    )
    if return_fields:
        return value, {
            **fields,
            "interface_h2": interface_h,
            "interface_water": interface_w,
            "transport_current_scale_A_cm2": transport_scale,
        }
    return value
