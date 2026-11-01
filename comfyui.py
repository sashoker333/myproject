import modal

APP_NAME = "comfyui"
VOLUME_NAME = "comfy-models"
COMFY_PORT = 8188

# Кастомные ноды. Для каждой можно зафиксировать commit в виде "url@commit".
# Без @commit клонируется текущая версия default-ветки.
CUSTOM_NODES = [
    "https://github.com/ltdrdata/ComfyUI-Impact-Pack",
    "https://github.com/ltdrdata/ComfyUI-Impact-Subpack",
    "https://github.com/cubiq/ComfyUI_IPAdapter_plus",
    "https://github.com/ssitu/ComfyUI_UltimateSDUpscale",
    # "https://github.com/ltdrdata/ComfyUI-Manager",
    # "https://github.com/rgthree/rgthree-comfy",
]

# Файл extra_model_paths.yaml должен лежать рядом с comfy_app.py
EXTRA_MODEL_PATHS = "extra_model_paths.yaml"


def node_install_cmds(repos):
    cmds = []
    for entry in repos:
        url, _, commit = entry.partition("@")
        name = url.rstrip("/").split("/")[-1]
        path = f"/root/comfy/custom_nodes/{name}"
        cmds.append(f"git clone {url} {path}")
        if commit:
            cmds.append(f"git -C {path} checkout {commit}")
        cmds.append(
            f"if [ -f {path}/requirements.txt ]; then pip install -r {path}/requirements.txt; fi"
        )
        cmds.append(
            f"if [ -f {path}/install.py ]; then cd {path} && python install.py; fi"
        )
    return cmds


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .run_commands(
        "git clone https://github.com/comfyanonymous/ComfyUI /root/comfy",
        "cd /root/comfy && pip install -r requirements.txt",
    )
    .run_commands(*node_install_cmds(CUSTOM_NODES))
    .add_local_file(EXTRA_MODEL_PATHS, "/root/comfy/extra_model_paths.yaml")
)

vol = modal.Volume.from_name(VOLUME_NAME)  # без create_if_missing
app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/models": vol},
    timeout=60 * 60,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=20)
@modal.web_server(port=COMFY_PORT, startup_timeout=300)
def ui():
    import subprocess
    subprocess.Popen(
        [
            "python", "main.py",
            "--listen", "0.0.0.0",
            "--port", str(COMFY_PORT),
            "--extra-model-paths-config", "/root/comfy/extra_model_paths.yaml",
        ],
        cwd="/root/comfy",
    )