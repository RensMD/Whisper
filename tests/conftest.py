import pytest
import json


@pytest.fixture
def tmp_vocabulary(tmp_path):
    """Create a temporary vocabulary.json for testing."""
    vocab = {"corrections": {}, "terms": []}
    path = tmp_path / "vocabulary.json"
    path.write_text(json.dumps(vocab))
    return path


@pytest.fixture
def sample_corrections():
    """Common test corrections."""
    return {
        "openclaw": {"correct": "OpenClaw", "count": 3, "confidence": 0.9},
        "wisper flow": {"correct": "Wispr Flow", "count": 5, "confidence": 1.0},
    }
