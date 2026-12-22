"""Admit every requested accelerator in caller order; concurrent scopes share devices."""

from collections import namedtuple
from contextlib import contextmanager

from trex.runtime import accelerator_pool as pool


def test_concurrent_scopes_share_every_device_in_execution_order(monkeypatch):
    Device = namedtuple("Device", "platform id")
    devices = tuple(Device("gpu", index) for index in (2, 0, 1))
    monkeypatch.delenv(pool.DEVICE_SHARE_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setattr(pool, "driver_memory_profile", lambda device: {"device_key": f"GPU-{device.id}"})
    admissions = []

    @contextmanager
    def observe(admission):
        admissions.append(admission)
        try:
            yield
        finally:
            admissions.pop()

    with pool.observe_accelerator_admissions(observe), pool.accelerator_execution_scope(devices) as admitted:
        assert admitted == devices
        assert admissions[0]["acquired_devices"] == list(map(str, devices))
        with pool.accelerator_execution_scope(devices[:1]) as nested:
            assert nested == devices[:1]
            assert len(admissions) == 1
    assert admissions == []
    # A second, independent scope is admitted the same devices, not refused.
    with pool.accelerator_execution_scope(devices) as first, pool.accelerator_execution_scope(devices) as second:
        assert first == devices
        assert second == devices
    monkeypatch.setenv(pool.DEVICE_SHARE_ENVIRONMENT_VARIABLE, "2")
    with pool.accelerator_execution_scope(devices) as capped:
        assert capped == devices[:2]
    assert pool.execution_devices(devices) == devices
