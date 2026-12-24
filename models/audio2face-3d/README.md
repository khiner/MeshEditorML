# Audio2Face-3D 3.0

NVIDIA's speech-to-face model, under the NVIDIA Open Model License. From speech it generates the motion of a performer's face at 60 keys a second, as the weights of ARKit's shapes.
Three performers (identities) are released: Claire, James and Mark. The same speech always gives the same motion.

`native.py` ports the network to MLX from the ONNX file and NVIDIA's [training framework](https://github.com/NVIDIA/Audio2Face-3D-Training-Framework) (Apache-2.0). The shape weights follow NVIDIA's [runtime](https://github.com/NVIDIA/Audio2Face-3D-SDK) (MIT) and each performer's released settings, with three differences:

* The weights are the bounded minimum of the paper's equation 12. The runtime's method gives the same result only while no weight is at a bound, and otherwise leaves out more of the motion.
* The term that keeps weights steady from key to key uses one factor. The runtime uses two, a hundred apart, which pulls the weights toward zero.
* `mouthClose` stays at or below `jawOpen`, so that the lips of a character made for ARKit do not pass through each other. The limit raises the mean vertex error by up to 4%.

## Not exposed

* The vertices of the performers' faces. The export keeps only what the shape weights need.
* The lower teeth's motion and the eyes' angles.
* The saccades and blinks that the runtime adds on its own.
* The runtime's other settings, such as smoothing, the strength of the upper and lower face, and offsets of the eyelids, lips and tongue. Each performer's released values apply.
* Emotions that change over time, and mixtures of emotions.
* Audio2Emotion, NVIDIA's separate model that reads the emotion from the voice.
