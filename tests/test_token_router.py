import pytest

torch = pytest.importorskip("torch")

from skyanchor.model.token_router import TokenRouter


def test_router_reduces_each_two_by_two_block_to_one_token():
    router = TokenRouter(hidden_dim=8, merge_size=2)
    tokens = torch.randn(4 * 6, 8)

    merged, scores, info = router(tokens, grid_h=4, grid_w=6)

    assert merged.shape == (2 * 3, 8)
    assert scores.shape == (4 * 6, 1)
    assert info["h_out"] == 2
    assert info["w_out"] == 3
