from app.services.language import detect_language


def test_detect_by_extension():
    assert detect_language("src/app.py") == "python"
    assert detect_language("web/App.JSX") == "javascript"
    assert detect_language("docs/README.md") == "markdown"
    assert detect_language("pkg/data.json") == "json"


def test_detect_by_filename():
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("deploy/Dockerfile.dev") == "dockerfile"
    assert detect_language("Makefile") == "makefile"


def test_detect_unknown():
    assert detect_language("weird.xyz") == "unknown"
    assert detect_language("LICENSE") == "unknown"
