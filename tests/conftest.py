import sys
from types import SimpleNamespace

# replace demo.py, so the tests need neither PyTorch nor the trained model
sys.modules["demo"] = SimpleNamespace(
  load_model=lambda: (None, None),
  predict=None,
)