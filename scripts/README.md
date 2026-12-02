# scripts

| Script | What it does | Pixi task |
|--------|--------------|-----------|
| `download_data.py` | Downloads PathMNIST, checks the provider's md5 and our sha256 (`metadata/`), makes it read-only | `pixi run download` |
| `train_resnet.py` | Trains the ResNet with the settings in `config/config.yaml`, writes `results/metrics.json` | `pixi run train` (`pixi run smoke` for a quick synthetic check) |
