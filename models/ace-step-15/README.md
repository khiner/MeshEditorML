# ACE-Step 1.5

ACE-Step's text-to-music model, version 1.5, MIT licensed. It generates 48 kHz stereo music from a text description in eight steps.
The weights total 6.3 GB: the 2B turbo music model, its autoencoder, and the Qwen3 0.6B text encoder.

## Not exposed

* Lyrics and singing, covers, repainting and stems.
* The planner: a language model that writes a song's tempo, key and structure, needed for long songs with sections.
* Lengths other than 10, 20, 30 and 60 seconds.
