"""Instruction paraphrases for the same low-pass restoration task."""


def get_audio_recon_prompt_list():
    return [
        "Restore the high-frequency detail in the source audio. Preserve its events and timing.",
        "Reconstruct a full-band version of this audio while keeping its content and duration.",
        "Recover the missing treble without changing the sounds or their order.",
        "Undo the low-pass filtering while keeping the original scene and timing.",
        "Restore the source audio's missing upper frequencies and preserve its sound events.",
        "Recover the muffled details in the audio. Keep the same sound sources and timing.",
        "Restore the source audio to full bandwidth while preserving what happens and when.",
        "Rebuild the missing high-frequency components. Keep the rest of the audio intact.",
    ]
