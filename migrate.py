import os
import shutil
import modal

SRC_VOLUME = "hf-hub-cache"
DST_VOLUME = "comfy-models"

src_vol = modal.Volume.from_name(SRC_VOLUME)
dst_vol = modal.Volume.from_name(DST_VOLUME, create_if_missing=True)

app = modal.App("migrate-hf-cache")
image = modal.Image.debian_slim(python_version="3.11")

SRC = "/src"
DST = "/dst"

# Файлы, лежащие в корне hf-hub-cache: имя -> папка назначения
ROOT_FILES = {
    "animagineXL40_v4Opt.safetensors": "checkpoints",
    "novaAnimeXL_ilV190.safetensors": "checkpoints",
    "noobaiXLNAIXL_epsilonPred11Version.safetensors": "checkpoints",
    "anime_screencap-IL-NOOB_v3.safetensors": "loras",
    # "anime_screencap-IL-NOOB_V3.safetensors" намеренно не указан: это дубликат
}

# HF-репозитории: папка в кэше -> папка назначения
REPOS = {
    "models--stabilityai--sdxl-vae": "vae",
    "models--Kim2091--AnimeSharp": "upscale_models",
    "models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K": "clip_vision",
    "models--h94--IP-Adapter": "ipadapter",
    "models--Bingsu--adetailer": "ultralytics/bbox",
}

# Для некоторых репозиториев берём только определённые расширения
REPO_EXT = {
    "models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K": (".safetensors",),
}

SKIP_NAMES = {".gitattributes", "README.md"}


def plan():
    ops = []  # (путь-источник, путь-назначение)

    for name, sub in ROOT_FILES.items():
        src = os.path.join(SRC, name)
        if os.path.isfile(src):
            ops.append((src, os.path.join(DST, sub, name)))
        else:
            print(f"НЕ НАЙДЕН в корне: {name}")

    for repo, sub in REPOS.items():
        snaps = os.path.join(SRC, repo, "snapshots")
        if not os.path.isdir(snaps):
            print(f"НЕ НАЙДЕН: {repo}/snapshots")
            continue
        exts = REPO_EXT.get(repo)
        for h in os.listdir(snaps):
            for root, _, files in os.walk(os.path.join(snaps, h)):
                for f in files:
                    if f in SKIP_NAMES:
                        continue
                    if exts and not f.endswith(exts):
                        continue
                    # os.walk видит симлинки как файлы, os.path.getsize следует по ним
                    ops.append((os.path.join(root, f), os.path.join(DST, sub, f)))
    return ops


@app.function(
    image=image,
    volumes={SRC: src_vol, DST: dst_vol},
    timeout=2 * 60 * 60,
)
def migrate(dry_run: bool = True):
    todo, seen, total = [], set(), 0

    for src, dst in plan():
        if dst in seen:
            print(f"ПРОПУСК, конфликт имени: {src}")
            continue
        seen.add(dst)
        size = os.path.getsize(src)
        total += size
        todo.append((src, dst, size))
        print(f"{size / 1e9:6.2f} GB  {dst.replace(DST + '/', '')}  <-  {src.replace(SRC + '/', '')}")

    print(f"\nИтого: {total / 1e9:.1f} GB, файлов: {len(todo)}")

    if dry_run:
        print("Dry run: ничего не скопировано. Для копирования запустите с --no-dry-run")
        return

    for src, dst, size in todo:
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            print(f"уже есть, пропускаю: {dst}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"копирую: {dst}")
        shutil.copyfile(src, dst)
        dst_vol.commit()

    dst_vol.commit()
    print("Готово")


@app.local_entrypoint()
def main(dry_run: bool = True):
    migrate.remote(dry_run)