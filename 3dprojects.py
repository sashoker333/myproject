import modal
import io
import base64
import os
from pathlib import Path

app = modal.App("trellis-3d-studio")

# Образ с TRELLIS
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        "git", "wget", "curl", "libgl1-mesa-glx", "libglib2.0-0",
        "libsm6", "libxext6", "libxrender-dev", "ffmpeg"
    )
    .run_commands(
        "git clone https://github.com/microsoft/TRELLIS.git /root/TRELLIS",
        "cd /root/TRELLIS && pip install -e .",
        "pip install gradio==4.44.0 rembg[gpu] trimesh",
        # Скачиваем предобученные веса
        "cd /root/TRELLIS && python -c \"from trellis.models import Trellis; Trellis.from_pretrained('microsoft/TRELLIS-image-large')\""
    )
    .env({"PYTHONPATH": "/root/TRELLIS"})
)

# Volume для кэша моделей (чтобы не качать каждый раз)
cache_volume = modal.Volume.from_name("trellis-cache", create_if_missing=True)

@app.cls(gpu="A100-80GB", image=image, volumes={"/root/.cache": cache_volume}, timeout=600)
class TrellisModel:
    @modal.enter()
    def load_model(self):
        import torch
        from trellis.models import Trellis
        from trellis.pipelines import TrellisImageTo3DPipeline
        
        self.device = "cuda"
        self.pipeline = TrellisImageTo3DPipeline.from_pretrained(
            "microsoft/TRELLIS-image-large"
        )
        self.pipeline.to(self.device)
        
        # Для удаления фона
        from rembg import remove
        self.remove_bg = remove
        
    def preprocess_image(self, image_bytes):
        """Удаляем фон, приводим к 512x512"""
        from PIL import Image
        import numpy as np
        
        img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        
        # Удаление фона
        img_no_bg = self.remove_bg(img)
        
        # Центрируем и ресайзим
        bbox = img_no_bg.getbbox()
        if bbox:
            img_no_bg = img_no_bg.crop(bbox)
        
        # Квадратный канвас с паддингом
        max_size = 512
        img_no_bg.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        canvas = Image.new("RGBA", (max_size, max_size), (0, 0, 0, 0))
        offset = ((max_size - img_no_bg.width) // 2, (max_size - img_no_bg.height) // 2)
        canvas.paste(img_no_bg, offset)
        
        return canvas.convert("RGB")
    
    @modal.method()
    def generate(self, image_bytes: bytes, seed: int = 42, mesh_simplify: float = 0.95):
        """Генерация 3D модели"""
        import torch
        import trimesh
        
        # Препроцессинг
        processed_img = self.preprocess_image(image_bytes)
        
        # Сохраняем временно
        temp_path = "/tmp/input.png"
        processed_img.save(temp_path)
        
        # Генерация
        torch.manual_seed(seed)
        with torch.no_grad():
            outputs = self.pipeline.run(
                temp_path,
                seed=seed,
                sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
                slat_sampler_params={"steps": 12, "cfg_strength": 3.0},
            )
        
        # Извлекаем GLB (mesh с текстурами)
        glb_path = "/tmp/output.glb"
        
        # TRELLIS возвращает разные форматы, берем GLB
        if "glb" in outputs:
            with open(glb_path, "wb") as f:
                f.write(outputs["glb"])
        elif "mesh" in outputs:
            # Конвертируем mesh в GLB
            mesh = outputs["mesh"]
            if hasattr(mesh, "export"):
                mesh.export(glb_path)
            else:
                # Собираем через trimesh
                vertices = mesh.vertices.cpu().numpy()
                faces = mesh.faces.cpu().numpy()
                
                # UV и текстуры если есть
                if hasattr(mesh, 'uv') and mesh.uv is not None:
                    uv = mesh.uv.cpu().numpy()
                    # Создаем trimesh с UV
                    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                    tm.visual = trimesh.visual.TextureVisuals(uv=uv)
                else:
                    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                
                tm.export(glb_path)
        
        # Читаем результат
        with open(glb_path, "rb") as f:
            glb_bytes = f.read()
        
        # Также делаем превью-рендер для веба
        preview_path = "/tmp/preview.png"
        self._render_preview(glb_path, preview_path)
        
        with open(preview_path, "rb") as f:
            preview_b64 = base64.b64encode(f.read()).decode()
        
        return glb_bytes, preview_b64
    
    def _render_preview(self, glb_path, output_path):
        """Рендерим превью через trimesh"""
        try:
            import trimesh
            scene = trimesh.load(glb_path)
            if isinstance(scene, trimesh.Scene):
                # Находим основной mesh
                for geom in scene.geometry.values():
                    if isinstance(geom, trimesh.Trimesh):
                        png = geom.scene().save_image(resolution=(512, 512))
                        with open(output_path, "wb") as f:
                            f.write(png)
                        return
            png = scene.save_image(resolution=(512, 512))
            with open(output_path, "wb") as f:
                f.write(png)
        except:
            # Если рендер не сработал, черный квадрат
            from PIL import Image
            Image.new("RGB", (512, 512), (30, 30, 30)).save(output_path)

# Веб-интерфейс
@app.function(image=image, timeout=3600)
@modal.web_endpoint(method="POST")
def generate_3d(image: modal.File, seed: int = 42):
    """API endpoint"""
    model = TrellisModel()
    image_bytes = image.read()
    glb_bytes, preview_b64 = model.generate(image_bytes, seed)
    
    return {
        "glb": base64.b64encode(glb_bytes).decode(),
        "preview": preview_b64,
        "filename": "model.glb"
    }

# Gradio UI
@app.function(image=image, timeout=3600)
@modal.asgi_app()
def web():
    import gradio as gr
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    import base64
    
    app_fastapi = FastAPI()
    
    @app_fastapi.get("/", response_class=HTMLResponse)
    async def root():
        return """
        <!DOCTYPE html>
        <html>
        <head>
            <title>TRELLIS 3D Studio</title>
            <style>
                * { margin: 0; padding: 0; box-sizing: border-box; }
                body { 
                    font-family: 'Segoe UI', system-ui, sans-serif;
                    background: linear-gradient(135deg, #0f0f1e 0%, #1a1a2e 100%);
                    color: #fff;
                    min-height: 100vh;
                    padding: 20px;
                }
                .container { max-width: 1200px; margin: 0 auto; }
                h1 { 
                    text-align: center; 
                    margin-bottom: 10px;
                    background: linear-gradient(90deg, #00d4ff, #7b2cbf);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    font-size: 2.5em;
                }
                .subtitle { 
                    text-align: center; 
                    color: #888; 
                    margin-bottom: 30px;
                }
                .upload-zone {
                    border: 3px dashed #444;
                    border-radius: 20px;
                    padding: 60px;
                    text-align: center;
                    background: rgba(255,255,255,0.03);
                    transition: all 0.3s;
                    cursor: pointer;
                }
                .upload-zone:hover {
                    border-color: #00d4ff;
                    background: rgba(0,212,255,0.05);
                }
                .upload-zone.dragover {
                    border-color: #00d4ff;
                    background: rgba(0,212,255,0.1);
                    transform: scale(1.02);
                }
                #preview-img {
                    max-width: 300px;
                    max-height: 300px;
                    border-radius: 10px;
                    margin: 20px auto;
                    display: none;
                }
                .controls {
                    margin: 30px 0;
                    display: flex;
                    gap: 20px;
                    justify-content: center;
                    flex-wrap: wrap;
                }
                .btn {
                    padding: 15px 40px;
                    border: none;
                    border-radius: 30px;
                    font-size: 16px;
                    font-weight: bold;
                    cursor: pointer;
                    transition: all 0.3s;
                    text-transform: uppercase;
                    letter-spacing: 1px;
                }
                .btn-primary {
                    background: linear-gradient(90deg, #00d4ff, #7b2cbf);
                    color: white;
                }
                .btn-primary:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 10px 30px rgba(0,212,255,0.3);
                }
                .btn-primary:disabled {
                    opacity: 0.5;
                    cursor: not-allowed;
                    transform: none;
                }
                .result-section {
                    display: none;
                    margin-top: 40px;
                    background: rgba(255,255,255,0.05);
                    border-radius: 20px;
                    padding: 30px;
                }
                .model-viewer-container {
                    width: 100%;
                    height: 500px;
                    border-radius: 15px;
                    overflow: hidden;
                    background: #000;
                }
                model-viewer {
                    width: 100%;
                    height: 100%;
                }
                .download-btn {
                    display: inline-block;
                    margin-top: 20px;
                    padding: 12px 30px;
                    background: #00d4ff;
                    color: #000;
                    text-decoration: none;
                    border-radius: 25px;
                    font-weight: bold;
                }
                .loading {
                    display: none;
                    text-align: center;
                    margin: 30px 0;
                }
                .spinner {
                    border: 4px solid rgba(255,255,255,0.1);
                    border-left-color: #00d4ff;
                    border-radius: 50%;
                    width: 50px;
                    height: 50px;
                    animation: spin 1s linear infinite;
                    margin: 0 auto 20px;
                }
                @keyframes spin { to { transform: rotate(360deg); } }
                .params {
                    background: rgba(255,255,255,0.05);
                    padding: 20px;
                    border-radius: 15px;
                    margin: 20px 0;
                }
                label { display: block; margin: 10px 0 5px; color: #aaa; }
                input[type="range"] { width: 100%; }
                .value-display { color: #00d4ff; font-weight: bold; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎨 TRELLIS 3D Studio</h1>
                <p class="subtitle">Фото → 3D модель за 30 секунд | Powered by A100 80GB</p>
                
                <div class="upload-zone" id="dropZone">
                    <p style="font-size: 3em; margin-bottom: 10px;">📸</p>
                    <p>Перетащи фото сюда или кликни</p>
                    <input type="file" id="fileInput" accept="image/*" style="display: none;">
                </div>
                
                <img id="preview-img" src="" alt="Preview">
                
                <div class="params">
                    <label>🎲 Seed: <span class="value-display" id="seedVal">42</span></label>
                    <input type="range" id="seed" min="0" max="9999" value="42">
                    
                    <label>✨ Качество детализации: <span class="value-display" id="qualityVal">95%</span></label>
                    <input type="range" id="quality" min="50" max="100" value="95">
                </div>
                
                <div class="controls">
                    <button class="btn btn-primary" id="generateBtn" disabled>🚀 Сгенерировать 3D</button>
                </div>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Магия происходит... 30-60 секунд</p>
                </div>
                
                <div class="result-section" id="resultSection">
                    <h2 style="margin-bottom: 20px;">✅ Готово! Крути мышкой:</h2>
                    <div class="model-viewer-container">
                        <model-viewer 
                            id="modelViewer"
                            camera-controls 
                            auto-rotate
                            shadow-intensity="1"
                            environment-image="neutral">
                        </model-viewer>
                    </div>
                    <a href="#" class="download-btn" id="downloadBtn" download="model.glb">⬇️ Скачать GLB для Prisma3D</a>
                    <p style="margin-top: 15px; color: #888; font-size: 0.9em;">
                        💡 В Prisma3D: Import → выбери этот .glb файл
                    </p>
                </div>
            </div>

            <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js"></script>
            <script>
                const dropZone = document.getElementById('dropZone');
                const fileInput = document.getElementById('fileInput');
                const previewImg = document.getElementById('preview-img');
                const generateBtn = document.getElementById('generateBtn');
                const loading = document.getElementById('loading');
                const resultSection = document.getElementById('resultSection');
                const modelViewer = document.getElementById('modelViewer');
                const downloadBtn = document.getElementById('downloadBtn');
                
                let currentFile = null;
                
                // Upload handlers
                dropZone.onclick = () => fileInput.click();
                dropZone.ondragover = (e) => { e.preventDefault(); dropZone.classList.add('dragover'); };
                dropZone.ondragleave = () => dropZone.classList.remove('dragover');
                dropZone.ondrop = (e) => {
                    e.preventDefault();
                    dropZone.classList.remove('dragover');
                    handleFile(e.dataTransfer.files[0]);
                };
                fileInput.onchange = (e) => handleFile(e.target.files[0]);
                
                function handleFile(file) {
                    if (!file || !file.type.startsWith('image/')) return;
                    currentFile = file;
                    
                    const reader = new FileReader();
                    reader.onload = (e) => {
                        previewImg.src = e.target.result;
                        previewImg.style.display = 'block';
                        generateBtn.disabled = false;
                    };
                    reader.readAsDataURL(file);
                }
                
                // Params
                document.getElementById('seed').oninput = (e) => {
                    document.getElementById('seedVal').textContent = e.target.value;
                };
                document.getElementById('quality').oninput = (e) => {
                    document.getElementById('qualityVal').textContent = e.target.value + '%';
                };
                
                // Generate
                generateBtn.onclick = async () => {
                    if (!currentFile) return;
                    
                    generateBtn.disabled = true;
                    loading.style.display = 'block';
                    resultSection.style.display = 'none';
                    
                    const formData = new FormData();
                    formData.append('image', currentFile);
                    formData.append('seed', document.getElementById('seed').value);
                    
                    try {
                        const response = await fetch('/generate', {
                            method: 'POST',
                            body: formData
                        });
                        
                        const data = await response.json();
                        
                        if (data.glb) {
                            // Создаем blob URL для model-viewer
                            const glbBytes = atob(data.glb);
                            const glbArray = new Uint8Array(glbBytes.length);
                            for (let i = 0; i < glbBytes.length; i++) {
                                glbArray[i] = glbBytes.charCodeAt(i);
                            }
                            const blob = new Blob([glbArray], {type: 'model/gltf-binary'});
                            const url = URL.createObjectURL(blob);
                            
                            modelViewer.src = url;
                            downloadBtn.href = url;
                            downloadBtn.download = 'trellis_model.glb';
                            
                            loading.style.display = 'none';
                            resultSection.style.display = 'block';
                        }
                    } catch (error) {
                        alert('Ошибка: ' + error.message);
                        loading.style.display = 'none';
                    } finally {
                        generateBtn.disabled = false;
                    }
                };
            </script>
        </body>
        </html>
        """
    
    @app_fastapi.post("/generate")
    async def generate_endpoint(image: modal.File, seed: int = 42):
        model = TrellisModel()
        image_bytes = image.read()
        glb_bytes, preview_b64 = model.generate.remote(image_bytes, seed)
        
        return {
            "glb": base64.b64encode(glb_bytes).decode(),
            "preview": preview_b64
        }
    
    return app_fastapi

