"""The speaker network export (``ondevice.coreml.speaker``) against haas_asr's own network.

Set HAAS_NEMO to a ``.nemo`` file with a speaker network (Haas-ja-v1.5); without it,
or without haas_asr's speaker code (``haas_asr.speaker``), the tests are skipped.
"""

import pytest
import torch
from ondevice_helpers import speech_like

pytest.importorskip("haas_asr.speaker", reason="needs haas_asr with speaker conditioning")


@pytest.fixture(scope="module")
def network(nemo_ref):
    from ondevice.common.export import speaker_network

    found = speaker_network(nemo_ref)
    if found is None:
        pytest.skip("this model has no speaker network")
    return found


def test_export_matches_the_network(network):
    from ondevice.coreml.speaker import VoiceprintExport

    embedder, (shortest, longest) = network
    assert 0 < shortest < longest
    export = VoiceprintExport(embedder.net).eval()
    for seconds, seed in [(1.0, 0), (3.7, 1)]:
        audio = torch.from_numpy(speech_like(seconds, seed))[None]
        with torch.no_grad():
            expected = embedder(audio)
            got = export(audio)
        assert abs(float(got.norm()) - 1) < 1e-5
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=0)
