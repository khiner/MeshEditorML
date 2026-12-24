# Magenta RealTime 2

Google's real-time music model, small configuration (230 million weights). It generates 48 kHz stereo music 40 ms at a time, faster than it plays, steered by a text prompt and by the style of a sound.
It has three networks: MusicCoCa, which turns a prompt or ten seconds of sound into a style, a transformer that writes each frame's tokens, and the SpectroStream decoder that turns them into sound.

The code is Apache 2.0 and the weights are CC BY 4.0. The model card adds that Google claims no rights in the output, and that the model must not be used to generate content that infringes the rights of others.

## Not exposed

* Notes. The model takes a number per MIDI pitch, and the app has no MIDI input to fill them from.
* Several prompts blended by weight.
* Continuing from a recording.
* Separate guidance of the coarse and the fine style, which computes each frame twice.
* The `base` configuration, 2.4 billion weights.
