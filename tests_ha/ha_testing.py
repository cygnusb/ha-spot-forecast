"""The test helpers of whichever Home Assistant pytest plugin is installed.

Home Assistant publishes its own, ``pytest-homeassistant``, with every release and beta.
Its predecessor ``pytest-homeassistant-custom-component`` stopped at 2026.10 and is only
kept for the oldest supported version. Never install both.
"""

try:
    from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed
    from pytest_homeassistant.components.recorder.common import async_wait_recording_done
    from pytest_homeassistant.test_util.aiohttp import (
        AiohttpClientMocker,
        AiohttpClientMockResponse,
    )
except ModuleNotFoundError:
    from pytest_homeassistant_custom_component.common import (
        MockConfigEntry,
        async_fire_time_changed,
    )
    from pytest_homeassistant_custom_component.components.recorder.common import (
        async_wait_recording_done,
    )
    from pytest_homeassistant_custom_component.test_util.aiohttp import (
        AiohttpClientMocker,
        AiohttpClientMockResponse,
    )

__all__ = [
    "AiohttpClientMockResponse",
    "AiohttpClientMocker",
    "MockConfigEntry",
    "async_fire_time_changed",
    "async_wait_recording_done",
]
