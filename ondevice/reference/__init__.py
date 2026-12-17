"""Plain-PyTorch CPU reference of Haas inference, for checking on-device ports.

    from ondevice.reference import load

    ref = load("Haas-ja-v1.5.nemo")
    text = ref.transcribe(audio)                    # mono float32, 16 kHz
    text = ref.transcribe(audio, mode="intended", speaker_embedding=voiceprint)
    mel = ref.features(audio)                       # [n_mels, frames]
    enc = ref.encode(mel, speaker_embedding=None)   # [frames / 8, d_model]
    g, state = ref.prednet_step(ref.blank_id, ref.initial_state(), mode=None)
    logits = ref.joint(enc[0], g)                   # [vocab + 1 + n_durations]

See ``model.py`` for the full contract. fp32 throughout, on the CPU, independent of
NeMo's model class and of flash-linear-attention.
"""

from .model import RefModel, load

__all__ = ["RefModel", "load"]
