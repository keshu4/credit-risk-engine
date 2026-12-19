# Deployment

The API runs in one Docker image. The image contains the code in `src/`, the trained model
in `models/`, and only the libraries needed to serve it. The same image runs on a laptop, on
Render and on Hugging Face Spaces.

| File | Purpose |
|---|---|
| `deploy/Dockerfile` | builds the image |
| `deploy/requirements-serve.txt` | exact library versions for the image, made by `make requirements` |
| `.dockerignore` | keeps the data folder out of the build |
| `render.yaml` | tells Render how to build and run the service |
| `deploy/hf_space.py` | uploads the same image to a Hugging Face Space |

The app must answer `GET /health` and listen on the port given in the `PORT` environment
variable.

## Deploying on Render (free)

1. Push the repo to GitHub, including the `models/` folder.
2. On render.com, choose New, then Blueprint, then pick this repo and click Apply.
3. When the service shows "Live", copy its URL. Every push to `main` deploys again.

The free plan sleeps after 15 minutes without traffic and takes about a minute to wake up.

## Deploying on Hugging Face

Since 2026, Hugging Face Docker Spaces need a PRO account. With one, run
`make hf-space SPACE=<your-username>/credit-risk-engine`.

## Reusing this setup in another project

1. Copy `deploy/`, `.dockerignore` and `render.yaml` into the new repo.
2. In `pyproject.toml`, list only the libraries the API needs under `dependencies`, and put
   training libraries in the `train` group. Copy the `requirements` target from the Makefile.
3. In `deploy/Dockerfile`, change `APP_MODULE` to the new app and `CRE_MODEL_DIR` to the new
   model folder. Remove the `libgomp1` line if the model does not use LightGBM or XGBoost.
4. In `render.yaml`, change the service name.
5. If the model is larger than about 100 MB, store it on the Hugging Face Hub and download it
   when the app starts, instead of copying `models/` into the image.
