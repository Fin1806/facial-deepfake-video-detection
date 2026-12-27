# Facial Deepfake Video Detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/Deep%20Fake%20Final%20Project.ipynb)

A university deep learning project that detects face-swapped videos. The final notebook compares EfficientNet-B0, Xception, and GenD-CLIP on the HiDF and DeepfakeTIMIT HQ test sets.

## Notebooks

- [Final project: EfficientNet-B0, Xception, and GenD-CLIP](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/Deep%20Fake%20Final%20Project.ipynb)
- [HiDF, RTFS10K, and SDFVD training](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/HiDF_RTFS10K_SDFVD_Full_Training.ipynb)

Earlier notebooks, kept in `archive/`:

- [HiDF training and DeepfakeTIMIT evaluation](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/archive/HiDF_Training_DeepfakeTIMIT_Test.ipynb)
- [DeepfakeTIMIT pilot](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/archive/DeepfakeTIMIT_Pilot.ipynb)
- [Original project notebook](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/archive/Final_Project.ipynb)

## Web app

The Streamlit app and its trained models are on the [`streamlit-deploy`](https://github.com/Fin1806/facial-deepfake-video-detection/tree/streamlit-deploy) branch. Streamlit Community Cloud deploys from that branch, so keep it and its `streamlit_app.py` in place or the app link will stop working.

## Run in Colab

1. Open a notebook from the list above. Select a GPU runtime for training.
2. For the final notebook, set `PROJECT_FOLDER` to your project folder in Google Drive. Its setup cell mounts Drive. Running it requires the saved split manifests and either prepared face crops or the data to rebuild them. The `load` action also requires the model's saved checkpoint.
3. For the earlier training notebooks, copy the code to Drive in a folder named `Deep Learning Final Project`, including the `deepfake` package, or set the notebook's project path to your copy. Set the data paths to where you stored the required datasets.
4. Run the cells in order. To save changes to your own Drive, use File > Save a copy in Drive.

## Run the protocol tests

    python -m unittest discover -s tests
