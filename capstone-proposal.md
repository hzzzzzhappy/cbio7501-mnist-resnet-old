# Colorectal tissue classification across clinical centers with a ResNet

## Project description

I will train a small residual neural network (ResNet) to classify nine types of colorectal tissue in 28 × 28 colour patches of H&E-stained histology. The patches for training come from one clinical center and the test patches from another. Pixi will manage the software environment and one command (`pixi run reproduce`) will download the data, train the model and render a Quarto report.

## Scientific question

How accurately does the ResNet classify tissue from a clinical center it has never seen, and which tissue types does it confuse most often? I will train on the 89,996 official PathMNIST training patches and select the checkpoint with the highest accuracy on the 10,004 validation patches (same center). I will then evaluate it once on the 7,180 test patches from the other center, report accuracy and macro-F1, and use a confusion matrix to find the most frequent errors.

## GitHub repository

[hzzzzzhappy/cbio7501-mnist-resnet](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet) · [Windows reproduction guide](https://github.com/hzzzzzhappy/cbio7501-mnist-resnet#windows-reviewer-quick-start)

## Data and license

I will use [PathMNIST from MedMNIST v2](https://doi.org/10.5281/zenodo.10519652) (Yang et al., *Scientific Data*, 2023), derived from [Kather et al.'s colorectal histology datasets](https://doi.org/10.5281/zenodo.1214456) (*PLOS Medicine*, 2019). PathMNIST is available under [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
