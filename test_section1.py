import pytest
import torch
from fast_ar_setup import load_old_and_new, make_input, run


@pytest.fixture
def models():
    return load_old_and_new()


def test_same_codes(models):
    old, new = models
    frame = make_input(batch=3)

    old_result = run(old, frame)
    new_result = run(new, frame)

    assert torch.equal(old_result.codes, new_result.codes)