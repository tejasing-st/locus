from pathlib import Path

from locus.parser import extract_symbols

FIXTURE = Path(__file__).parent / "fixtures" / "payments_app"


def _by_qual(path: str):
    src = (FIXTURE / path).read_bytes()
    return {s.qualname: s for s in extract_symbols(src, path)}


def test_extracts_functions_classes_and_methods():
    syms = _by_qual("billing.py")
    assert syms["DunningScheduler"].kind == "class"
    assert syms["DunningScheduler.reattempt_charge"].kind == "method"
    assert syms["backoff_seconds"].kind == "function"
    assert syms["DunningScheduler.reattempt_charge"].path == "billing.py"


def test_docstrings_and_signatures():
    syms = _by_qual("billing.py")
    m = syms["DunningScheduler.reattempt_charge"]
    assert m.docstring.startswith("Try charging the invoice again")
    assert m.signature == "def reattempt_charge(self, invoice, attempt: int = 1)"
    assert syms["mark_invoice_uncollectible"].docstring == ""
    assert m.code.splitlines()[1].startswith('    """Try charging')  # dedented
    assert syms["backoff_seconds"].signature == "def backoff_seconds(attempt: int) -> float"


def test_line_ranges_include_decorators():
    syms = _by_qual("users.py")
    s = syms["parse_config"]
    assert s.code.startswith("@staticmethod")
    assert s.end_line - s.start_line == 4


def test_calls_are_collected_per_scope():
    syms = _by_qual("billing.py")
    calls = syms["DunningScheduler.reattempt_charge"].calls
    assert {"charge", "backoff_seconds", "sleep", "mark_invoice_uncollectible"} <= set(calls)
    users = _by_qual("users.py")
    # The nested helper owns its own calls; the outer method calls the helper.
    assert users["UserRepository.deactivate._audit"].calls == ["log_event"]
    assert users["UserRepository.deactivate"].calls == ["_audit"]
    assert users["UserRepository.deactivate._audit"].kind == "function"


def test_handles_syntax_errors_and_empty_files():
    assert extract_symbols(b"", "empty.py") == []
    broken = extract_symbols(b"def ok():\n    return 1\n\ndef broken(:\n", "broken.py")
    assert "ok" in {s.name for s in broken}
