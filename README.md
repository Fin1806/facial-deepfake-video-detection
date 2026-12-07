# Facial Deepfake Video Detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/HiDF_RTFS10K_SDFVD_Full_Training.ipynb)

A university deep learning project that uses EfficientNet-B0 transfer learning to detect face-swapped videos. The notebooks cover data preparation, training, and evaluation on video-level splits.

## Notebooks

- [HiDF, RTFS10K, and SDFVD training](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/HiDF_RTFS10K_SDFVD_Full_Training.ipynb)
- [HiDF training and DeepfakeTIMIT evaluation](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/HiDF_Training_DeepfakeTIMIT_Test.ipynb)
- [DeepfakeTIMIT pilot](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/DeepfakeTIMIT_Pilot.ipynb)
- [Original project notebook](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/Final_Project.ipynb)

## Run in Colab

1. Open a notebook from the list above. Select a GPU runtime for training.
2. Put the project code in your Google Drive in a folder named Deep Learning Final Project, or point the notebook's project variable at your existing folder. The folder must include the deepfake package.
3. Mount your Drive using the notebook setup cell. Obtain the datasets required by the notebook and set the data paths to match where you stored them. Dataset files and checkpoints are stored separately from this repository.
4. Run the setup, data preparation, training, and evaluation cells in order. To save changes to your own Drive, use File > Save a copy in Drive.

## Run the protocol tests

    python -m unittest discover -s tests
