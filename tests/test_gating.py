import torch
from paes.core.projector import PaESLLMCore

def test_projector_output_shape():
    core = PaESLLMCore(embed_dim=64, threshold=0.5, mode="heuristic")
    x = torch.randn(2, 10, 64)
    coeff, state_map, stats = core(x)
    assert coeff.shape == (2, 10)
    assert state_map.shape == (2, 10)
    assert "savings" in stats

def test_projector_coeff_range():
    core = PaESLLMCore(embed_dim=64, threshold=0.5, mode="heuristic")
    x = torch.randn(2, 10, 64)
    coeff, _, _ = core(x)
    valid = {0.0, 0.15, 0.25, 1.0}
    for v in coeff.unique().tolist():
        assert round(v, 2) in valid
