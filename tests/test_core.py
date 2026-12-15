import ast
from pathlib import Path

import torch
from lineslm import LM
import lineslm.core as core

torch.set_num_threads(1)

def test_physical_line_budget():
    source = Path(core.__file__).read_text()
    assert len(source.splitlines()) <= 25
    assert "Transformer" not in source
    tree = ast.parse(source)
    assert len([node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]) == 1

def test_shape_and_causality():
    torch.manual_seed(7)
    model = LM(d=16, h=2, n=1, c=16, f=2).eval()
    a = torch.tensor([[10, 20, 30, 40]])
    b = torch.tensor([[10, 20, 99, 99]])
    assert model(a).shape == (1, 4, 256)
    torch.testing.assert_close(model(a)[:, :2], model(b)[:, :2], atol=1e-5, rtol=1e-5)

def test_training_reduces_loss_and_generates():
    torch.manual_seed(7)
    model = LM(d=16, h=2, n=1, c=16, f=2)
    record = "abc>def\n"
    ids = torch.tensor([list(record.encode())])
    def loss():
        return torch.nn.functional.cross_entropy(model(ids[:, :-1]).transpose(1, 2), ids[:, 1:]).item()
    before = loss()
    model.fit([record], steps=80, batch=4, lr=.01)
    assert loss() < before * .2
    assert model.generate("abc>", steps=4) == "def"
    assert all(p.device.type == "cpu" for p in model.parameters())

def test_variable_length_answer_only_training():
    torch.manual_seed(7)
    model = LM(d=16, h=2, n=1, c=32, f=2)
    model.fit(["a>x\n", "longer>yes\n"], steps=160, batch=2, lr=.01, separator=ord(">"))
    assert model.generate("a>", steps=4) == "x"
    assert model.generate("longer>", steps=4) == "yes"
