import sys
import types
from types import SimpleNamespace

from cm_evaluation.models.openai import OpenAIRunner, _extract_text


class _Resp:
    output_text = "A"
    usage = SimpleNamespace(
        input_tokens=11,
        output_tokens=2,
        output_tokens_details=SimpleNamespace(reasoning_tokens=4),
    )
    status = "completed"
    id = "resp_1"


def test_extract_text_prefers_output_text() -> None:
    assert _extract_text(SimpleNamespace(output_text="B", output=[])) == "B"


def test_openai_request_preserves_image_order(tmp_path, monkeypatch) -> None:
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            self.responses = self

        def create(self, **kwargs):
            captured.update(kwargs)
            return _Resp()

    fake = types.ModuleType("openai")
    fake.OpenAI = lambda **k: Client()
    monkeypatch.setitem(sys.modules, "openai", fake)

    a = tmp_path / "img_0.png"
    b = tmp_path / "img_1.png"
    a.write_bytes(b"png")
    b.write_bytes(b"png")
    runner = OpenAIRunner("gpt-test", reasoning_effort="low")
    result = runner.generate(
        [a, b],
        system="SYS",
        question="Where is the chair?",
        max_new_tokens=16,
        do_sample=False,
    )
    assert result.text == "A"
    assert result.n_images == 2
    assert result.input_tokens == 11
    assert result.reasoning_tokens == 4
    assert result.request_id == "resp_1"
    assert captured["model"] == "gpt-test"
    assert captured["instructions"] == "SYS"
    assert captured["reasoning"] == {"effort": "low"}
    content = captured["input"][0]["content"]
    texts = [block["text"] for block in content if block["type"] == "input_text"]
    images = [block for block in content if block["type"] == "input_image"]
    assert texts[:2] == ["frame 1 of 2", "frame 2 of 2"]
    assert texts[-1] == "Where is the chair?"
    assert len(images) == 2
    assert "gold" not in str(captured).lower()
    assert "Image 1:" not in str(captured)
