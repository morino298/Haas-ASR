"""The Python runners take a voiceprint as haas_asr does: unit length, used as given."""

import numpy as np
import pytest
from conftest import unit_voiceprint

from ondevice.common.runtime import UNIT_TOLERANCE, check_voiceprint

UNIT = unit_voiceprint(dim=192).numpy()


def test_unit_voiceprint_is_used_as_given():
    np.testing.assert_array_equal(check_voiceprint(UNIT, 192), UNIT)
    # Within the tolerance it is still used as given, not re-normalised.
    nearly = UNIT * np.float32(1 + UNIT_TOLERANCE / 2)
    np.testing.assert_array_equal(check_voiceprint(nearly, 192), nearly)


@pytest.mark.parametrize("scale", [1.01, 0.99, float("nan")])
def test_non_unit_voiceprint_is_refused(scale):
    with pytest.raises(ValueError, match="unit length"):
        check_voiceprint(UNIT * np.float32(scale), 192)


def test_wrong_size_or_no_conditioning_is_refused():
    with pytest.raises(ValueError, match="192 values"):
        check_voiceprint(UNIT[:128], 192)
    with pytest.raises(ValueError, match="no speaker conditioning"):
        check_voiceprint(UNIT, None)
