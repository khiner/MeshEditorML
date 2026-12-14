# audio-distort

A custom model trained by `train.py`: a small causal network that makes clean guitar audio sound like one of three overdrive pedals, the Boss Blues Driver, the Ibanez Tube Screamer or the ProCo RAT.
It has 6,337 weights in eight dilated 1D convolutions of 16 channels with tanh activations, and runs on the audio thread through BNNS Graph.

## Data

[EGFxSet](https://zenodo.org/record/7044411), CC BY 4.0: 690 single guitar notes, each recorded clean and through twelve hardware effects, five seconds each at 48 kHz.
The files are pinned from a copy on Hugging Face.

## Limits

* Trained on single notes only: no chords or continuous playing.
* Each pedal is modeled at one knob setting. Gain and tone are not inputs.
