import os

import pytest

from rulebreak import workers
from rulebreak.config import Config


class FakeLM:
    n_layers, d_model, dtype = 2, 4, "none"

    def __init__(self, model_id, device="auto", dtype="auto", thinking=False):
        if model_id == "broken":
            raise RuntimeError("cannot load")
        self.device = device


def fake_init(*args):  # spawned workers import modules afresh, so the fake is installed there
    workers.LM = FakeLM
    workers_init(*args)


workers_init = workers._init


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    monkeypatch.setattr(workers, "LM", FakeLM)
    monkeypatch.setattr(workers, "_init", fake_init)


def square(cfg, lm, job):
    if job == "bad":
        raise KeyError("bad job")
    return job ** 2, lm.device, os.getpid()


def test_one_device_stays_in_this_process():
    w = workers.Workers(Config(), ["cpu"])
    out = list(w.map(square, range(5)))
    assert [o[0] for o in out] == [0, 1, 4, 9, 16] and {o[2] for o in out} == {os.getpid()}
    w.close()


def test_several_devices_keep_order_and_pass_on_errors():
    w = workers.Workers(Config(), ["a", "b"])
    try:
        assert (w.n_layers, w.d_model) == (2, 4)
        out = list(w.map(square, range(400)))
        assert [o[0] for o in out] == [i ** 2 for i in range(400)]
        assert {o[1] for o in out} == {"a", "b"} and os.getpid() not in {o[2] for o in out}
        assert list(w.map(square, [])) == []
        with pytest.raises(KeyError):
            list(w.map(square, [1, "bad", 2]))
    finally:
        w.close()


def test_a_model_that_cannot_load_stops_the_run():
    with pytest.raises(Exception):
        workers.Workers(Config(model_id="broken"), ["a", "b"])


def test_device_choice(monkeypatch):
    monkeypatch.setattr(workers.torch.cuda, "device_count", lambda: 2)
    assert workers.devices(Config(gpus=2)) == ["cuda:0", "cuda:1"]
    assert workers.devices(Config(gpus=2, split=True)) == [["cuda:0", "cuda:1"]]
    assert workers.devices(Config(device="cpu", split=True)) == workers.devices(Config(device="cpu")) == ["cpu"]
    for cfg in (Config(gpus=3), Config(gpus=2, device="cpu")):
        with pytest.raises(SystemExit):
            workers.devices(cfg)
    with pytest.raises(ValueError):
        Config(gpus=0).validate()
