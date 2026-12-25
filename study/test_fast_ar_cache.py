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


def test_same_scores(models):
    old, new = models
    frame = make_input(batch=3)

    old_result = run(old, frame)
    new_result = run(new, frame)

    torch.testing.assert_close(old_result.scores, new_result.scores)



def test_token_count(models):
    old, new = models
    frame = make_input(batch=3)

    assert run(old, frame).tokens == 54
    assert run(new, frame).tokens == 10


def test_reused_cache(models):
    old, new = models

    for batch in (3, 1, 3):
        frame = make_input(batch)
        old_result = run(old, frame)
        new_result = run(new, frame)

        assert torch.equal(old_result.codes, new_result.codes)
        torch.testing.assert_close(old_result.scores, new_result.scores)