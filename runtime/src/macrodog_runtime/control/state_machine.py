# SPDX-License-Identifier: Apache-2.0

"""Locomotion state machine. v1 recovery is a damped sink, not a learned policy."""

from __future__ import annotations

from enum import Enum


class State(Enum):
    BOOT = "boot"
    IDLE = "idle"
    CALIBRATE = "calibrate"
    STAND = "stand"
    WALK = "walk"
    RECOVER = "recover"
    FAULT = "fault"
    ESTOP = "estop"


class Event(Enum):
    BOOT_OK = "boot_ok"
    BOOT_FAIL = "boot_fail"
    REQUEST_CALIBRATE = "request_calibrate"
    CALIBRATE_DONE = "calibrate_done"
    REQUEST_STAND = "request_stand"
    REQUEST_WALK = "request_walk"
    REQUEST_SIT = "request_sit"
    FALL = "fall"
    OPERATOR_ACK = "operator_ack"
    FAULT = "fault"
    ESTOP = "estop"
    RESET = "reset"
    TELEOP_LOSS = "teleop_loss"


_TABLE: dict[tuple[State, Event], State] = {
    (State.BOOT, Event.BOOT_OK): State.IDLE,
    (State.IDLE, Event.REQUEST_CALIBRATE): State.CALIBRATE,
    (State.IDLE, Event.REQUEST_STAND): State.STAND,
    (State.CALIBRATE, Event.CALIBRATE_DONE): State.IDLE,
    (State.STAND, Event.REQUEST_WALK): State.WALK,
    (State.STAND, Event.REQUEST_SIT): State.IDLE,
    (State.WALK, Event.REQUEST_SIT): State.STAND,
    (State.WALK, Event.REQUEST_STAND): State.STAND,
    (State.WALK, Event.TELEOP_LOSS): State.STAND,
    (State.RECOVER, Event.OPERATOR_ACK): State.IDLE,
}


def transition(
    state: State,
    event: Event,
    *,
    still: bool = False,
    cause_clear: bool = False,
) -> State:
    """Return the next state. Unknown pairs stay put. E-stop and fault latch."""

    if event is Event.ESTOP:
        return State.ESTOP
    if state is State.ESTOP:
        if event is Event.RESET and cause_clear:
            return State.IDLE
        return State.ESTOP
    if event in (Event.FAULT, Event.BOOT_FAIL):
        return State.FAULT
    if state is State.FAULT:
        if event is Event.RESET and cause_clear:
            return State.IDLE
        return State.FAULT
    if event is Event.FALL and state in (State.WALK, State.STAND):
        return State.RECOVER
    if state is State.RECOVER and event is Event.OPERATOR_ACK and not still:
        return State.RECOVER
    return _TABLE.get((state, event), state)


def apply_events(
    state: State,
    events: list[Event],
    *,
    still: bool = False,
    cause_clear: bool = False,
) -> State:
    """Apply events so e-stop wins over a fault and a fault wins over a fall."""

    order = (
        Event.BOOT_OK,
        Event.REQUEST_CALIBRATE,
        Event.CALIBRATE_DONE,
        Event.REQUEST_STAND,
        Event.REQUEST_WALK,
        Event.REQUEST_SIT,
        Event.TELEOP_LOSS,
        Event.OPERATOR_ACK,
        Event.RESET,
        Event.FALL,
        Event.FAULT,
        Event.BOOT_FAIL,
        Event.ESTOP,
    )
    rank = {event: index for index, event in enumerate(order)}
    for event in sorted(events, key=lambda item: rank.get(item, 0)):
        state = transition(state, event, still=still, cause_clear=cause_clear)
    return state


def output_mode(state: State, fault_ticks: int, fault_damp_ticks: int) -> str:
    """``off`` disables torque, ``damp`` sinks, ``impedance`` tracks a position."""

    if state in (State.ESTOP, State.BOOT, State.IDLE):
        return "off"
    if state is State.FAULT:
        return "damp" if fault_ticks < fault_damp_ticks else "off"
    if state is State.RECOVER:
        return "damp"
    return "impedance"
