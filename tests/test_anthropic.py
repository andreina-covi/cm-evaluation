import sys
import types
from types import SimpleNamespace

from cm_evaluation.models.anthropic import AnthropicRunner, _extract_text


class _Block:
    def __init__(self, type: str, text: str = ""):
        self.type = type
        self.text = text


class _Msg:
    content = [_Block("thinking", "secret"), _Block("text", "C")]
    usage = SimpleNamespace(
        input_tokens=9,
        output_tokens=3,
        output_tokens_details=SimpleNamespace(thinking_tokens=2),
    )
    stop_reason = "end_turn"
    id = "msg_1"


def test_extract_text_skips_thinking() -> None:
    assert _extract_text(_Msg()) == "C"


def test_anthropic_request_preserves_image_order(tmp_path, monkeypatch) -> None:
    captured: dict = {}

    class Client:
        def __init__(self, **kwargs):
            self.messages = self

        def create(self, **kwargs):
            captured.update(kwargs)
            return _Msg()

    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda **k: Client()
    monkeypatch.setitem(sys.modules, "anthropic", fake)

    a = tmp_path / "img_0.png"
    b = tmp_path / "img_1.png"
    a.write_bytes(b"png")
    b.write_bytes(b"png")
    runner = AnthropicRunner(
        "claude-test", thinking={"type": "adaptive"}, effort="medium"
    )
    result = runner.generate(
        [a, b],
        system="SYS",
        question="Where is the window?",
        max_new_tokens=32,
    )
    assert result.text == "C"
    assert result.n_images == 2
    assert result.output_tokens == 3
    assert result.reasoning_tokens == 2
    assert result.finish_reason == "end_turn"
    assert captured["model"] == "claude-test"
    assert captured["system"] == "SYS"
    assert captured["thinking"] == {"type": "adaptive"}
    assert captured["output_config"] == {"effort": "medium"}
    content = captured["messages"][0]["content"]
    texts = [block["text"] for block in content if block["type"] == "text"]
    images = [block for block in content if block["type"] == "image"]
    assert texts[:2] == ["frame 1 of 2", "frame 2 of 2"]
    assert texts[-1] == "Where is the window?"
    assert len(images) == 2
    assert images[0]["source"]["media_type"] == "image/png"
    assert "Image 1:" not in str(captured)
    assert "gold" not in str(captured).lower()
