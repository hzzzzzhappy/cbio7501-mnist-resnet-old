# config

`config.yaml` holds every setting of the analysis: data paths, random seed,
number of epochs, batch size, learning rate, CPU threads and network width.
Change a setting here, not inside the code. `scripts/train_resnet.py` reads it
(`--config` chooses another file).
