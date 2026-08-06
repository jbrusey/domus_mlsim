"""Connect simulators and controller and run them for set conditions."""

import importlib.resources
import numpy as np

from .cols import (
    DV0_UT_COLUMNS, DV0_UT_MAX, DV0_UT_MIN, DV0_XT_COLUMNS,
    DV1_UT_COLUMNS, DV1_UT_MAX, DV1_UT_MIN, DV1_XT_COLUMNS,
    HVAC_UT_COLUMNS, HVAC_UT_MAX, HVAC_UT_MIN, HVAC_XT_COLUMNS,
    DV0Ut, DV0Xt, DV1Ut, DV1Xt, HvacUt, HvacXt,
)
from .json import lr_from_json_file
from .mlsim import MLSim
from .simple_hvac import SimpleHvac
from .util import kw_to_array

_FRONT_BENCH = (  # front-bench temperature sensors: driver/1,2,3 and passenger/1,2,3
    "t_drvr1", "t_drvr2", "t_drvr3",
    "t_psgr1", "t_psgr2", "t_psgr3",
    "m_drvr1", "m_drvr2", "m_drvr3",
    "m_psgr1", "m_psgr2", "m_psgr3",
)


def _estimate_cabin_temperature(b_x, state_columns):
    assert len(b_x) == len(state_columns)
    return np.mean(b_x[[getattr(state_columns, name) for name in _FRONT_BENCH]])


def estimate_cabin_temperature_dv0(b_x):
    """Estimate cabin temperature from DV0 front-bench temperatures."""
    return _estimate_cabin_temperature(b_x, DV0Xt)


def estimate_cabin_temperature_dv1(b_x):
    """Estimate cabin temperature from DV1 front-bench temperatures."""
    return _estimate_cabin_temperature(b_x, DV1Xt)


def _update_control_inputs(c_u, b_x, h_x, cab_t, window_temperature):
    c_u[SimpleHvac.Ut.cabin_temperature] = cab_t
    c_u[SimpleHvac.Ut.window_temperature] = b_x[window_temperature]
    c_u[[SimpleHvac.Ut.cabin_humidity, SimpleHvac.Ut.vent_temperature]] = h_x[
        [HvacXt.cab_RH, HvacXt.vent_T]
    ]


def update_control_inputs_dv0(c_u, b_x, h_x, cab_t):
    """Update control inputs from DV0 state."""
    _update_control_inputs(c_u, b_x, h_x, cab_t, DV0Xt.ws)


def update_control_inputs_dv1(c_u, b_x, h_x, cab_t):
    """Update control inputs from DV1 state."""
    _update_control_inputs(c_u, b_x, h_x, cab_t, DV1Xt.ws)


def update_hvac_inputs(h_u, c_x, cab_t):
    """Update HVAC inputs from controller state."""
    h_u[HvacUt.cab_T] = cab_t
    h_u[[HvacUt.blw_power, HvacUt.cmp_power, HvacUt.hv_heater,
         HvacUt.fan_power, HvacUt.recirc]] = c_x[
        [SimpleHvac.Xt.blower_level, SimpleHvac.Xt.compressor_power,
         SimpleHvac.Xt.heater_power, SimpleHvac.Xt.fan_power,
         SimpleHvac.Xt.recirc]
    ]


def update_dv0_inputs(b_u, h_x, c_x):
    """Update DV0 inputs from HVAC and controller state."""
    b_u[[DV0Ut.t_HVACMain, DV0Ut.v_HVACMain]] = h_x[
        [HvacXt.vent_T, HvacXt.evp_mdot]
    ]
    b_u[[DV0Ut.recirc, DV0Ut.dist_defrost]] = c_x[
        [SimpleHvac.Xt.recirc, SimpleHvac.Xt.dist_defrost]
    ]


def update_dv1_inputs(b_u, h_x, c_x):
    """Update DV1 inputs from HVAC and controller state."""
    b_u[[DV1Ut.new_air_mode_Floor_SO_Defrost, DV1Ut.seat_off]] = [1, 1]
    b_u[DV1Ut.HvacMain] = h_x[HvacXt.vent_T]
    b_u[[DV1Ut.recirc, DV1Ut.window_heating, DV1Ut.dist_defrost]] = c_x[
        [SimpleHvac.Xt.recirc, SimpleHvac.Xt.window_heating,
         SimpleHvac.Xt.dist_defrost]
    ]
    b_u[DV1Ut.vent_flow_rate] = np.interp(
        c_x[SimpleHvac.Xt.blower_level],
        np.array([5, 10, 18], dtype=np.float32) * 17 + 94,
        np.array([1, 3, 5], dtype=np.float32),
    )


def _load_model(filename):
    path = importlib.resources.files(__package__).joinpath("model", filename)
    return lr_from_json_file(str(path))


def load_dv0():
    return _load_model("3d_lr.json")


def load_dv1():
    return _load_model("dv1_lr.json")


def load_hvac():
    return _load_model("hvac_lr.json")


def _make_sim(scaler_and_model, state, *, xlag, ulag, xlen, ulen, ut_min, ut_max):
    return MLSim(
        scaler_and_model,
        initial_state=np.vstack([state] * xlag),
        xlag=xlag,
        ulag=ulag,
        xlen=xlen,
        ulen=ulen,
        ut_min=ut_min,
        ut_max=ut_max,
    )


def make_dv0_sim(scaler_and_model, cabin_state):
    return _make_sim(
        scaler_and_model, cabin_state, xlag=2, ulag=2,
        xlen=len(DV0_XT_COLUMNS), ulen=len(DV0_UT_COLUMNS),
        ut_min=DV0_UT_MIN, ut_max=DV0_UT_MAX,
    )


def make_dv1_sim(scaler_and_model, cabin_state):
    return _make_sim(
        scaler_and_model, cabin_state, xlag=1, ulag=1,
        xlen=len(DV1_XT_COLUMNS), ulen=len(DV1_UT_COLUMNS),
        ut_min=DV1_UT_MIN, ut_max=DV1_UT_MAX,
    )


def make_hvac_sim(scaler_and_model, hvac_state):
    return _make_sim(
        scaler_and_model, hvac_state, xlag=1, ulag=1,
        xlen=len(HVAC_XT_COLUMNS), ulen=len(HVAC_UT_COLUMNS),
        ut_min=HVAC_UT_MIN, ut_max=HVAC_UT_MAX,
    )


def _initial_cabin_state(columns, cabin_t, cabin_v, cabin_rh):
    return kw_to_array(
        columns,
        **{
            name: cabin_v if name.startswith("v_")
            else cabin_rh if name == "rhc" else cabin_t
            for name in columns
        },
    )


def _run_sim(
    cabin_model, hvac_model, controller, setpoint, n,
    ambient_t, ambient_rh, cabin_t, cabin_v, cabin_rh,
    solar1, solar2, car_speed, *, cabin_columns, cabin_ut,
    make_cabin, estimate_temperature, update_control, update_cabin,
    log_inputs=False,
):
    b_x = _initial_cabin_state(cabin_columns, cabin_t, cabin_v, cabin_rh)
    h_x = kw_to_array(
        HVAC_XT_COLUMNS, cab_RH=cabin_rh, evp_mdot=cabin_v, vent_T=cabin_t
    )
    cabin_mlsim = make_cabin(cabin_model, b_x)
    hvac_mlsim = make_hvac_sim(hvac_model, h_x)

    cabin = np.zeros((n, len(b_x)), dtype=np.float32)
    cabin[0] = b_x
    hvac = np.zeros((n, len(h_x)), dtype=np.float32)
    hvac[0] = h_x
    ctrl = np.zeros((n, len(SimpleHvac.Xt)), dtype=np.float32)
    c_u = np.zeros(len(controller.Ut), dtype=np.float32)
    c_u[controller.Ut.setpoint] = setpoint
    h_u = np.zeros(len(HvacUt), dtype=np.float32)
    h_u[[HvacUt.ambient, HvacUt.humidity, HvacUt.solar, HvacUt.speed]] = [
        ambient_t, ambient_rh, solar1, car_speed
    ]
    b_u = np.zeros(len(cabin_ut), dtype=np.float32)
    b_u[[cabin_ut.t_a, cabin_ut.rh_a, cabin_ut.rad1,
         cabin_ut.rad2, cabin_ut.VehicleSpeed]] = [
        ambient_t, ambient_rh, solar1, solar2, car_speed / 100 * 27.778
    ]

    logs = ()
    if log_inputs:
        logs = tuple(np.zeros((n, len(values)), dtype=np.float32)
                     for values in (b_u, h_u, c_u))
    for i in range(n):
        cab_t = estimate_temperature(b_x)
        update_control(c_u, b_x, h_x, cab_t)
        c_x = controller.step(c_u)
        update_hvac_inputs(h_u, c_x, cab_t)
        _, h_x = hvac_mlsim.step(h_u)
        update_cabin(b_u, h_x, c_x)
        _, b_x = cabin_mlsim.step(b_u)
        cabin[i], hvac[i], ctrl[i] = b_x, h_x, c_x
        if log_inputs:
            for log, values in zip(logs, (b_u, h_u, c_u)):
                log[i] = values

    return (cabin, hvac, ctrl, *logs) if log_inputs else (cabin, hvac, ctrl)


def run_dv0_sim(
    dv0_scaler_and_model, hvac_scaler_and_model, controller, setpoint, n,
    ambient_t, ambient_rh, cabin_t, cabin_v, cabin_rh, solar1, solar2,
    car_speed, log_inputs=False,
):
    return _run_sim(
        dv0_scaler_and_model, hvac_scaler_and_model, controller, setpoint, n,
        ambient_t, ambient_rh, cabin_t, cabin_v, cabin_rh, solar1, solar2,
        car_speed, cabin_columns=DV0_XT_COLUMNS, cabin_ut=DV0Ut,
        make_cabin=make_dv0_sim, estimate_temperature=estimate_cabin_temperature_dv0,
        update_control=update_control_inputs_dv0, update_cabin=update_dv0_inputs,
        log_inputs=log_inputs,
    )


def run_dv1_sim(
    dv1_scaler_and_model, hvac_scaler_and_model, controller, setpoint, n,
    ambient_t, ambient_rh, cabin_t, cabin_v, cabin_rh, solar1, solar2,
    car_speed, log_inputs=False,
):
    return _run_sim(
        dv1_scaler_and_model, hvac_scaler_and_model, controller, setpoint, n,
        ambient_t, ambient_rh, cabin_t, cabin_v, cabin_rh, solar1, solar2,
        car_speed, cabin_columns=DV1_XT_COLUMNS, cabin_ut=DV1Ut,
        make_cabin=make_dv1_sim, estimate_temperature=estimate_cabin_temperature_dv1,
        update_control=update_control_inputs_dv1, update_cabin=update_dv1_inputs,
        log_inputs=log_inputs,
    )
