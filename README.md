# Facial Deepfake Video Detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/Deep%20Fake%20Final%20Project.ipynb)

A university deep learning project that detects face-swapped videos. The final notebook compares EfficientNet-B0, Xception, and GenD-CLIP on the HiDF and DeepfakeTIMIT HQ test sets. The Streamlit app scores an uploaded video with all three trained models.

## What's in this repository

| Path | Contents |
|---|---|
| `Deep Fake Final Project.ipynb` | Final notebook: training, evaluation and model comparison |
| `HiDF_RTFS10K_SDFVD_Full_Training.ipynb` | Data preparation and first full training run |
| `archive/` | Earlier notebooks |
| `streamlit_app.py` | Streamlit app |
| `app.py`, `web/` | FastAPI version of the app |
| `deepfake/` | Shared code for data, models, scoring and evaluation |
| `deployment/` | Trained checkpoints used by the apps |
| `tests/` | Tests |

## Results

Accuracy uses each model's threshold from HiDF validation. No model was trained on DeepfakeTIMIT.

| Model | HiDF accuracy | HiDF AUROC | DeepfakeTIMIT HQ accuracy | DeepfakeTIMIT HQ AUROC |
|---|---|---|---|---|
| GenD-CLIP | 100% | 1.000 | 72.75% | 0.975 |
| Xception | 97% | 0.999 | 63.5% | 0.710 |
| EfficientNet-B0 | 97% | 0.987 | 56.75% | 0.616 |

The HiDF test set has 100 videos and DeepfakeTIMIT HQ has 400.

## Notebooks

- [Final project: EfficientNet-B0, Xception, and GenD-CLIP](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/Deep%20Fake%20Final%20Project.ipynb)
- [HiDF, RTFS10K, and SDFVD training](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/HiDF_RTFS10K_SDFVD_Full_Training.ipynb)

Earlier notebooks, kept in `archive/`:

- [HiDF training and DeepfakeTIMIT evaluation](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/archive/HiDF_Training_DeepfakeTIMIT_Test.ipynb)
- [DeepfakeTIMIT pilot](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/archive/DeepfakeTIMIT_Pilot.ipynb)
- [Original project notebook](https://colab.research.google.com/github/Fin1806/facial-deepfake-video-detection/blob/main/archive/Final_Project.ipynb)

## Run in Colab

1. Open a notebook from the list above. Select a GPU runtime for training.
2. For the final notebook, set `PROJECT_FOLDER` to your project folder in Google Drive. Its setup cell mounts Drive. Running it requires the saved split manifests and either prepared face crops or the data to rebuild them. The `load` action also requires the model's saved checkpoint.
3. For the earlier training notebooks, copy the code to Drive in a folder named `Deep Learning Final Project`, including the `deepfake` package, or set the notebook's project path to your copy. Set the data paths to where you stored the required datasets.
4. Run the cells in order. To save changes to your own Drive, use File > Save a copy in Drive.

## Run the tests

    python -m unittest discover -s tests

## Web app

Both apps score whether the main face in an MP4 of up to 60 seconds was swapped. They find the faces once, score them with every model in the bundle, and take the verdict from the main model (GenD-CLIP by default); the others are shown for comparison. They only run trained checkpoints from the bundle in `deployment/`, which is included in this repository.

Install the packages from `requirements.txt`, then start one of them:

    streamlit run streamlit_app.py
    python app.py

`app.py` opens at http://127.0.0.1:7860. It also runs with Docker, which downloads the GenD base into the image:

    docker build -t faceswap-scan . && docker run -p 7860:7860 faceswap-scan

### Use different checkpoints

1. Download the run folders to deploy from your Drive: `G1-full`, `X1-full` and `E1-full` in `work/deep-fake-final-project-v1/full/comparison-01/runs/`. Each holds `result.json` and its `best-epoch-*.pt`.
2. Bundle them, then commit `deployment/`. This checks each checkpoint's SHA-256 against its `result.json` and needs no PyTorch. Add `--main <run>` to take the verdict from another run:

        python -m deepfake bundle-run --run path/to/G1-full path/to/X1-full path/to/E1-full

## Deploy to a Hugging Face Space

1. Create a Space on huggingface.co with the Docker SDK and a blank template, on the free CPU hardware.
2. Stage only what the Space needs (app, package, web page and bundle) into an empty folder:

        python -m deepfake stage-space --out ../faceswap-space

3. Upload it, after signing in with `hf auth login`:

        hf upload <your-username>/<space-name> ../faceswap-space . --repo-type space

The Space builds the image (several minutes, since it includes the 1.22 GB GenD base), starts the app on port 7860 and loads the model in the background so the first visitor doesn't wait for it. A free Space sleeps after 48 hours without visitors and takes a minute or two to wake.

## Deploy to Streamlit Community Cloud

On share.streamlit.io, choose Create app, then pick this repository, the `main` branch and `streamlit_app.py`. Under Advanced settings, choose Python 3.12.

Streamlit ties an app to its repository, branch and file. An app that was deployed from the `streamlit-deploy` branch keeps running from it, so don't delete that branch until the app has been redeployed from `main`.

The first boot installs CPU-only PyTorch (from `requirements.txt`) and the system libraries in `packages.txt`, then downloads the 1.22 GB GenD base from Hugging Face. The models load in the background on startup. Community Cloud gives each app up to 2.7 GB of memory, and an app sleeps after 12 hours without visitors.
