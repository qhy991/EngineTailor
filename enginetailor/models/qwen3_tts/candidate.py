"""The selected candidate seam is initially the unchanged official execution.

No speedup is claimed. A bounded worker may alter candidate execution only;
the reference, input protocol and gate remain protected.
"""


def generate(tts, case, settings):
    return tts.generate_custom_voice(
        text=case["text"], language=case["language"], speaker=case["speaker"],
        instruct=case["instruct"], **settings)


def decode(tts, codec_inputs):
    return tts.model.speech_tokenizer.decode(codec_inputs)
