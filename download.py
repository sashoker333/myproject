import modal

vol = modal.Volume.from_name("comfy-models", create_if_missing=True)
app = modal.App("model-downloader")

dl_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface_hub", "requests"
)
MODELS = "/models"


@app.function(
    image=dl_image,
    volumes={MODELS: vol},
    secrets=[modal.Secret.from_name("civitai")],
    timeout=3600,
)
def civitai(version_id: int, subdir: str):
    import os, requests

    meta = requests.get(
        f"https://civitai.com/api/v1/model-versions/{version_id}", timeout=60
    ).json()
    files = meta["files"]
    # берём основной файл, если он помечен, иначе первый
    f = next((x for x in files if x.get("primary")), files[0])

    token = os.environ["CIVITAI_TOKEN"]
    target_dir = f"{MODELS}/{subdir}"
    os.makedirs(target_dir, exist_ok=True)
    target = f"{target_dir}/{f['name']}"

    print(f"Качаю {f['name']} ({f['sizeKB'] / 1024:.0f} MB) -> {subdir}/")
    with requests.get(f["downloadUrl"], params={"token": token},
                      stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(target, "wb") as out:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                out.write(chunk)

    vol.commit()
    print(f"Готово: {target}")


@app.function(
    image=dl_image,
    volumes={MODELS: vol},
    secrets=[modal.Secret.from_name("hf-token")],
    timeout=3600,
)
def hf(repo: str, filename: str, subdir: str):
    import os, shutil
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=repo,
        filename=filename,
        token=os.environ.get("HF_TOKEN"),
        cache_dir="/tmp/hf",  # временный кэш, в volume он не попадёт
    )
    target_dir = f"{MODELS}/{subdir}"
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(path, target_dir)
    vol.commit()
    print(f"Готово: {target_dir}/{os.path.basename(path)}")


# Локальные точки входа для запуска из терминала

@app.local_entrypoint()
def civitai_job(version_id: int, subdir: str = "checkpoints"):
    civitai.remote(version_id, subdir)


@app.local_entrypoint()
def hf_job(repo: str, filename: str, subdir: str = "checkpoints"):
    hf.remote(repo, filename, subdir)