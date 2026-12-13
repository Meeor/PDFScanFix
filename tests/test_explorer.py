import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pdfscanfix_app import reveal_output


@pytest.mark.skipif(sys.platform != "win32", reason="Windows shell")
def test_result_with_korean_spaces_and_comma_reveals_exact_file(tmp_path, monkeypatch):
    result = tmp_path / "파일 위치 확인, 보정 완료.pdf"
    result.touch()
    shell = ctypes.windll.shell32
    recorded = []

    def select(pidl, count, child_items, flags):
        path = ctypes.create_unicode_buffer(32768)
        assert shell.SHGetPathFromIDListW(pidl, path)
        recorded.append((path.value, count, child_items, flags))
        return 0

    intercepted = SimpleNamespace(
        SHParseDisplayName=shell.SHParseDisplayName,
        SHOpenFolderAndSelectItems=Mock(side_effect=select),
    )
    monkeypatch.setattr(ctypes.windll, "shell32", intercepted)
    fallback = Mock()
    monkeypatch.setattr("os.startfile", fallback)
    reveal_output(result)
    assert recorded == [(str(result), 0, None, 0)]
    fallback.assert_not_called()
