import os
import sys
import modal
 
app = modal.App("transformer-training")
 
ARTIFACTS_VOL = modal.Volume.from_name("mt-artifacts", create_if_missing=True)
HF_VOL = modal.Volume.from_name("mt-hf-cache", create_if_missing=True)
 
image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands(
        "pip install --upgrade pip",
        "pip install --index-url https://download.pytorch.org/whl/cu121 "
        "torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1",
        "pip install datasets tokenizers torchmetrics tensorboard tqdm",
    )
    .add_local_dir(".", remote_path="/app", copy=True)  # filtered by .modalignore
    .env({"TOKENIZERS_PARALLELISM": "false"})
)
 
@app.function(
    image=image,
    gpu="A10G",   
    volumes={
        "/artifacts": ARTIFACTS_VOL,
        "/root/.cache/huggingface": HF_VOL,
    },
    timeout=60 * 60 * 24,
)
def train_on_modal(num_epochs: int | None = None, preload: str | None = None):
    sys.path.insert(0, "/app")
    os.chdir("/artifacts")

    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("HF_DATASETS_CACHE", "/root/.cache/huggingface/datasets")
    os.environ.setdefault("HF_HUB_CACHE", "/root/.cache/huggingface/hub")

    from config import get_config
    from train import train_model

    config = get_config()

    if num_epochs is not None:
        config["num_epochs"] = int(num_epochs)

    if preload is not None:
        config["preload"] = preload

    print("==> Starting training with config:", config)
    train_model(config)
    print("Training complete — artifacts saved in /artifacts")

 
@app.function(
    image=image,
    gpu=None,   
    volumes={"/artifacts": ARTIFACTS_VOL},
    timeout=60 * 60 * 24,
)
@modal.web_server(port=6006)   
def tensorboard():
    import subprocess

    print("\nTensorBoard is starting...")
    print("A public URL will appear once the server boots.\n")

    subprocess.Popen(
        [
            "tensorboard",
            "--logdir", "/artifacts",
            "--host", "0.0.0.0",
            "--port", "6006",
        ]
    ).wait()

 
if __name__ == "__main__":
    train_on_modal.remote()
