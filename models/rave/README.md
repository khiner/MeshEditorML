# RAVE

An autoencoder that plays its input in the timbre it was trained on, block by block. Each timbre is a network of its own.
The architecture is [IRCAM's](https://github.com/acids-ircam/RAVE). The networks are eighteen of the [Intelligent Instruments Lab's](https://huggingface.co/Intelligent-Instruments-Lab/rave-models), and one of the lab's training checkpoints, `organ_archive_b512`.
The networks and RAVE's code are CC BY-NC 4.0: no commercial use, and credit to the lab.

## Timbres

| Timbre | Trained on | Rate | Block |
|-|-|-|-|
| `guitar_iil` | Electric guitar, plucked, struck and scraped | 48 kHz | 2048 |
| `sax_soprano_franziskaschroeder` | Soprano saxophone improvisation | 48 kHz | 2048 |
| `organ_archive` | Organ recordings from archive.org, with vinyl noise | 48 kHz | 2048 |
| `organ_archive_b512` | The same | 48 kHz | 512 |
| `organ_bach` | Bach's church organ music | 48 kHz | 2048 |
| `mrp_strengjavera` | Magnetic resonator piano | 44.1 kHz | 2048 |
| `voice_vocalset` | Singing (VocalSet) | 48 kHz | 2048 |
| `voice_hifitts` | Audiobooks (Hi-Fi TTS) | 48 kHz | 2048 |
| `voice_jvs` | Audiobooks, one speaker (Hi-Fi TTS) | 44.1 kHz | 2048 |
| `voice_vctk` | Read speech, many speakers (VCTK) | 44.1 kHz | 2048 |
| `voice-multi` | Speech and singing from five datasets | 48 kHz | 2048 |
| `birds_motherbird`, `birds_pluma` | Birds | 48 kHz | 2048 |
| `birds_dawnchorus` | A dawn chorus in the Pyrenees | 48 kHz | 512 |
| `water_pondbrain`, `humpbacks_pondbrain`, `marinemammals_pondbrain` | Water, humpback whales, marine mammals | 48 kHz | 2048 |
| `magnets` | Magnets struck and scraped | 48 kHz | 2048 |
| `crozzoli_bigensemblesmusic` | Contemporary music for large ensembles | 48 kHz | 2048 |

The rates are the model card's. The files of `birds_motherbird` and `crozzoli_bigensemblesmusic` say 44.1 kHz instead.

## Limits

* Mono, one timbre per network. The input's pitch and loudness carry over only as far as the training data covers them.
* The output is at least one block late: about 43 ms for a block of 2048 at 48 kHz, and 11 ms for 512.
* A network starts from the state stored with it, which silence leaves. From a state of zeros it takes about 40 blocks of silence to get there.
* `voice_jvs` can jump to near full scale and stay there, for example on music played an octave up, and `birds_dawnchorus` falls silent for up to 0.2 s in loud passages. The originals do the same.
* `guitar_iil`, `organ_archive` and `organ_bach` feed part of their output back in, so rounding differences grow. After a while this export plays another variation of the same sound than the original.

## Not exposed

* The latent dimensions, 8 to 32 per timbre, which could be shifted, scaled or driven by control signals.
* The prior of `magnets`, a network that generates sound without input.
* The adaptive normalization of six of the networks, which can learn the statistics of a source and a target recording.
