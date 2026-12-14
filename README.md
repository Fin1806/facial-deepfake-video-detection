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

## Web app

The app (`app.py`, `web/`) scores whether the main face in an MP4 of up to 60 seconds was swapped. It finds the faces once, scores them with every model in the bundle, and takes the verdict from the main model (GenD-CLIP by default); the others are shown for comparison. It only runs trained checkpoints from a bundle in `deployment/`, which is kept out of git.

1. Download the run folders to deploy from your Drive: `G1-full`, `X1-full` and `E1-full` in `work/deep-fake-final-project-v1/full/comparison-01/runs/`. Each holds `result.json` and its `best-epoch-*.pt`.
2. Bundle them. This checks each checkpoint's SHA-256 against its `result.json` and needs no PyTorch. Add `--main <run>` to take the verdict from another run:

        python -m deepfake bundle-run --run path/to/G1-full path/to/X1-full path/to/E1-full

3. Run it locally with the packages from `requirements.txt` installed, then open http://127.0.0.1:7860:

        python app.py

   Or with Docker, which also downloads the GenD base into the image:

        docker build -t faceswap-scan . && docker run -p 7860:7860 faceswap-scan

## Deploy to a Hugging Face Space

1. Create a Space on huggingface.co with the Docker SDK and a blank template, on the free CPU hardware.
2. Stage only what the Space needs (app, package, web page and bundle) into an empty folder:

        python -m deepfake stage-space --out ../faceswap-space

3. Upload it, after signing in with `hf auth login`:

        hf upload <your-username>/<space-name> ../faceswap-space . --repo-type space

The Space builds the image (several minutes, since it includes the 1.22 GB GenD base), starts the app on port 7860 and loads the model in the background so the first visitor doesn't wait for it. A free Space sleeps after 48 hours without visitors and takes a minute or two to wake.

## Deploy to Streamlit Community Cloud

This branch (`streamlit-deploy`) also has `streamlit_app.py`, which runs the same models and scoring (`deepfake/service.py`) with a Streamlit interface in the same design. Streamlit Community Cloud is free and builds straight from GitHub.

1. The bundle of `G1-full`, `X1-full` and `E1-full` (about 100 MB, mostly Xception) is already committed in `deployment/`, which this branch tracks. If you bundle different runs, commit `deployment/` again.

2. Push the branch to GitHub: `git push -u origin streamlit-deploy`.
3. On share.streamlit.io, choose Create app, pick this repository, the `streamlit-deploy` branch and `streamlit_app.py`. Under Advanced settings, choose Python 3.12.

The first boot installs CPU-only PyTorch (from `requirements.txt`) and the system libraries in `packages.txt`, then downloads the 1.22 GB GenD base from Hugging Face. The models load in the background on startup. Community Cloud gives each app up to 2.7 GB of memory, and an app sleeps after 12 hours without visitors.
