from statsmodels.compat.platform import (
    PLATFORM_32,
    PLATFORM_LINUX,
    PLATFORM_LINUX32,
    PLATFORM_OSX,
    PLATFORM_WIN,
    PLATFORM_WIN32,
    PLATFORM_WIN_ARM64,
)

import platform
import struct


def test_platform_flags():
    system = platform.system()
    # The size of a pointer in bytes
    is_32 = struct.calcsize("P") == 4
    assert PLATFORM_WIN is (system == "Windows")
    assert PLATFORM_OSX is (system == "Darwin")
    assert PLATFORM_LINUX is (system == "Linux")
    assert PLATFORM_32 is is_32
    assert PLATFORM_WIN32 is (system == "Windows" and is_32)
    assert PLATFORM_LINUX32 is (system == "Linux" and is_32)
    # Windows on ARM64 only
    assert not PLATFORM_WIN_ARM64 or PLATFORM_WIN
