# MyType MVP para Google Colab (celdas)

> Copia y pega cada bloque en celdas separadas de Colab, en orden A → G.

## A) Setup + Drive

```python
# ==========================================
# A. SETUP + GOOGLE DRIVE (MyType)
# ==========================================

# 1) Instala dependencias (solo 1 vez por sesión de Colab)
!pip -q install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip -q install transformers diffusers accelerate safetensors gradio pandas numpy pillow scikit-learn tqdm

# 2) Montar Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 3) Imports base
import os
import json
import random
import math
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from datetime import datetime
from tqdm.auto import tqdm

import torch

# 4) Rutas base (TODO en Drive para evitar pérdidas)
BASE_DIR = Path('/content/drive/MyDrive/MyType')
IMG_RAW_DIR = BASE_DIR / 'generated_raw'
IMG_ADULT_DIR = BASE_DIR / 'generated_adults'
USER_DATA_DIR = BASE_DIR / 'user_data'
TYPE_PHOTOS_DIR = USER_DATA_DIR / 'type_photos'
FEEDBACK_CSV = USER_DATA_DIR / 'feedback.csv'
PROFILES_CSV = BASE_DIR / 'dating_profiles.csv'
EMB_NPY = BASE_DIR / 'image_embeddings.npy'
META_JSON = BASE_DIR / 'embeddings_meta.json'

for p in [BASE_DIR, IMG_RAW_DIR, IMG_ADULT_DIR, USER_DATA_DIR, TYPE_PHOTOS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# 5) Configuración global
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', device)
print('Base dir:', BASE_DIR)

# 6) Inicializar feedback.csv si no existe
if not FEEDBACK_CSV.exists():
    pd.DataFrame(columns=[
        'timestamp', 'session_id', 'profile_id', 'action', 'query_text',
        'selected_interests', 'selected_personality', 'selected_lifestyle'
    ]).to_csv(FEEDBACK_CSV, index=False)
    print('feedback.csv creado en:', FEEDBACK_CSV)
else:
    print('feedback.csv ya existe:', FEEDBACK_CSV)
```

## B) Generación de imágenes

```python
# ==========================================
# B. GENERACIÓN DE IMÁGENES SINTÉTICAS (StyleGAN2-ADA)
# ==========================================
# Esta celda usa StyleGAN2-ADA preentrenado (FFHQ) y guarda TODO en Google Drive.

import shutil
import subprocess

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

STYLEGAN_REPO = Path('/content/stylegan2-ada-pytorch')
NETWORK_PKL = str(BASE_DIR / 'ffhq.pkl')
NETWORK_URL = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl'

# 1) Clonar repo una vez
if not STYLEGAN_REPO.exists():
    !git clone --depth 1 https://github.com/NVlabs/stylegan2-ada-pytorch.git /content/stylegan2-ada-pytorch

# 1.1) Dependencias típicas que faltan en algunos runtimes de Colab
!pip -q install click requests tqdm pyspng ninja imageio-ffmpeg

# 2) Descargar modelo preentrenado FFHQ a Drive (persistente)
if not Path(NETWORK_PKL).exists():
    !wget -q -O "{NETWORK_PKL}" "{NETWORK_URL}"


def generate_synthetic_faces_stylegan(
    out_dir: Path,
    n_images: int = 120,
    start_seed: int = 0,
    batch_seeds: int = 20,
):
    """Genera n_images con StyleGAN2-ADA en lotes de seeds y las mueve a Drive."""
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_out = Path('/content/stylegan_out')
    if temp_out.exists():
        shutil.rmtree(temp_out)
    temp_out.mkdir(parents=True, exist_ok=True)

    all_seeds = list(range(start_seed, start_seed + n_images))

    def run_generate(seed_chunk, network):
        seed_arg = f'{seed_chunk[0]}-{seed_chunk[-1]}' if len(seed_chunk) > 1 else f'{seed_chunk[0]}'
        cmd = [
            'python',
            'generate.py',
            '--outdir', str(temp_out),
            '--trunc', '1',
            '--seeds', seed_arg,
            '--network', network
        ]
        result = subprocess.run(
            cmd,
            cwd=str(STYLEGAN_REPO),
            text=True,
            capture_output=True
        )
        return result

    # 3) Ejecutar por chunks (más estable en Colab que 0-119 de una sola vez)
    for i in range(0, len(all_seeds), batch_seeds):
        chunk = all_seeds[i:i + batch_seeds]

        # intento A: .pkl en Drive
        res = run_generate(chunk, NETWORK_PKL)
        if res.returncode == 0:
            continue

        print('⚠️ Falló con NETWORK_PKL local. Reintentando con URL directa...')
        print(res.stderr[-1500:])  # imprime cola del error para diagnóstico

        # intento B: URL oficial
        res2 = run_generate(chunk, NETWORK_URL)
        if res2.returncode != 0:
            print(res2.stderr[-1500:])
            raise RuntimeError(
                f'Error en StyleGAN2-ADA para seeds {chunk[0]}-{chunk[-1]}. '
                'Revisa el traceback mostrado arriba.'
            )

    saved_paths = []
    for src in sorted(temp_out.glob('seed*.png')):
        dst_name = src.name.replace('seed', 'raw_').replace('.png', '.png')
        dst = out_dir / dst_name
        shutil.move(str(src), str(dst))
        saved_paths.append(str(dst))

    shutil.rmtree(temp_out, ignore_errors=True)
    return saved_paths


# Ejecuta generación con StyleGAN2-ADA
raw_paths = generate_synthetic_faces_stylegan(IMG_RAW_DIR, n_images=120, start_seed=0, batch_seeds=20)
print(f'Imágenes generadas: {len(raw_paths)}')
print('Ejemplo:', raw_paths[:3])
```

## C) Filtrado de adultos + género

```python
# ==========================================
# C. FILTRADO DE ADULTOS + DETECCIÓN DE GÉNERO
# ==========================================

from transformers import pipeline

# 1) Clasificador de edad (el que indicaste)
age_classifier = pipeline(
    'image-classification',
    model='nateraw/vit-age-classifier',
    device=0 if device == 'cuda' else -1
)

# 2) Clasificador zero-shot de imágenes con CLIP para género
# Método robusto MVP: comparar labels male/female con zero-shot
from transformers import CLIPProcessor, CLIPModel

clip_model_id = 'openai/clip-vit-base-patch32'
clip_model = CLIPModel.from_pretrained(clip_model_id).to(device)
clip_processor = CLIPProcessor.from_pretrained(clip_model_id)


def infer_gender_clip(img: Image.Image) -> str:
    """Predice género en formato woman/man usando CLIP zero-shot simple."""
    labels = ['a portrait photo of a woman', 'a portrait photo of a man']
    inputs = clip_processor(text=labels, images=img, return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        outputs = clip_model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()

    return 'female' if probs[0] >= probs[1] else 'male'


def age_bucket_to_number(age_group: str) -> int:
    """Convierte bucket a edad estimada para CSV (ejemplo 25-32)."""
    bucket_map = {
        '0-2': 1, '3-9': 6, '10-19': 16,
        '20-29': 25, '30-39': 34, '40-49': 44,
        '50-59': 54, '60-69': 64, '70+': 72
    }
    return bucket_map.get(age_group, 28)


def is_adult_age_group(age_group: str) -> bool:
    """Adulto si está en 20+."""
    adult_groups = {'20-29', '30-39', '40-49', '50-59', '60-69', '70+'}
    return age_group in adult_groups


def filter_adults_and_tag_gender(raw_dir: Path, adult_dir: Path):
    """Filtra imágenes adultas, copia a carpeta final y devuelve metadata base."""
    adult_dir.mkdir(parents=True, exist_ok=True)
    results = []

    image_paths = sorted(list(raw_dir.glob('*.png')))
    print(f'Total candidatas: {len(image_paths)}')

    for img_path in tqdm(image_paths, desc='Filtrando edad + género'):
        img = Image.open(img_path).convert('RGB')

        # edad
        pred = age_classifier(img, top_k=1)[0]
        age_group = pred['label']

        if not is_adult_age_group(age_group):
            continue

        # género
        gender = infer_gender_clip(img)

        # guardar copia en carpeta de adultos
        out_name = img_path.name.replace('raw_', 'adult_')
        out_path = adult_dir / out_name
        img.save(out_path)

        results.append({
            'image_path': str(out_path),
            'age_group': age_group,
            'age': age_bucket_to_number(age_group),
            'gender': gender
        })

    return pd.DataFrame(results)

adult_df = filter_adults_and_tag_gender(IMG_RAW_DIR, IMG_ADULT_DIR)
print('Adultos retenidos:', len(adult_df))
adult_df.head()
```

## D) Creación de dating_profiles.csv

```python
# ==========================================
# D. CREACIÓN DE dating_profiles.csv
# ==========================================

from transformers import BlipProcessor, BlipForConditionalGeneration

# BLIP para descripción visual
blip_processor = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base')
blip_model = BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base').to(device)

female_names = [
    'Sofía', 'Valentina', 'Camila', 'Martina', 'Lucía', 'Isabella', 'Emma', 'Mía',
    'Julia', 'Paula', 'Daniela', 'Carla', 'Elena', 'Natalia', 'Marina'
]
male_names = [
    'Mateo', 'Santiago', 'Lucas', 'Nicolás', 'Daniel', 'Alejandro', 'Leo', 'Gabriel',
    'Samuel', 'Tomás', 'Andrés', 'Martín', 'Javier', 'Bruno', 'Adrián'
]

interests_pool = [
    'viajes', 'gym', 'cine', 'lectura', 'tecnología', 'música', 'arte', 'senderismo',
    'cocina', 'emprendimiento', 'fotografía', 'yoga', 'gaming', 'mascotas'
]
personality_pool = ['extrovertido/a', 'tranquilo/a', 'aventurero/a', 'analítico/a', 'creativo/a', 'empático/a']
lifestyle_pool = ['activo', 'balanceado', 'nocturno', 'familiar', 'nómada digital', 'saludable']
relationship_goals = ['relación seria', 'conocer gente', 'casual', 'amistad con potencial']


def caption_image_blip(img: Image.Image, max_new_tokens: int = 30) -> str:
    inputs = blip_processor(images=img, return_tensors='pt').to(device)
    with torch.no_grad():
        out = blip_model.generate(**inputs, max_new_tokens=max_new_tokens)
    return blip_processor.decode(out[0], skip_special_tokens=True)


def build_bio(name, age, visual_description, interests, personality, lifestyle, goal):
    return (
        f'Hola, soy {name}, tengo {age} años. {visual_description}. '
        f'Me encantan {", ".join(interests)}. '
        f'Mi personalidad es {personality} y llevo un estilo de vida {lifestyle}. '
        f'Ahora busco: {goal}.'
    )


def create_profiles_csv(adult_df: pd.DataFrame, out_csv: Path):
    rows = []
    for i, row in tqdm(adult_df.iterrows(), total=len(adult_df), desc='Creando perfiles'):
        img_path = Path(row['image_path'])
        img = Image.open(img_path).convert('RGB')
        visual_description = caption_image_blip(img)

        gender = row['gender']
        name = random.choice(female_names if gender == 'female' else male_names)

        k_interests = random.randint(3, 5)
        interests = random.sample(interests_pool, k=k_interests)
        personality = random.choice(personality_pool)
        lifestyle = random.choice(lifestyle_pool)
        goal = random.choice(relationship_goals)

        profile_id = f'P{i+1:05d}'

        rows.append({
            'profile_id': profile_id,
            'name': name,
            'gender': gender,
            'age_group': row['age_group'],
            'age': int(row['age']),
            'image': str(img_path),
            'visual_description': visual_description,
            'interests': ', '.join(interests),
            'personality': personality,
            'lifestyle': lifestyle,
            'relationship_goal': goal,
            'bio': build_bio(name, int(row['age']), visual_description, interests, personality, lifestyle, goal),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df

profiles_df = create_profiles_csv(adult_df, PROFILES_CSV)
print('CSV creado:', PROFILES_CSV)
print('Perfiles:', len(profiles_df))
profiles_df.head(3)
```

## E) Matching con CLIP

```python
# ==========================================
# E. MATCHING CON CLIP (texto + fotos + gustos)
# ==========================================

from sklearn.metrics.pairwise import cosine_similarity

# Cargar perfiles
profiles_df = pd.read_csv(PROFILES_CSV)

# Reutilizamos clip_model y clip_processor de la celda C

def clip_image_embedding(img: Image.Image):
    inputs = clip_processor(images=img, return_tensors='pt').to(device)
    with torch.no_grad():
        emb = clip_model.get_image_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def clip_text_embedding(text: str):
    inputs = clip_processor(text=[text], return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        emb = clip_model.get_text_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def build_or_load_image_embeddings(df: pd.DataFrame):
    if EMB_NPY.exists() and META_JSON.exists():
        with open(META_JSON, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        if meta.get('num_profiles') == len(df):
            print('Cargando embeddings cacheados...')
            return np.load(EMB_NPY)

    print('Creando embeddings de imágenes desde cero...')
    embs = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc='Embeddings de imagen'):
        img = Image.open(row['image']).convert('RGB')
        embs.append(clip_image_embedding(img))

    embs = np.vstack(embs)
    np.save(EMB_NPY, embs)
    with open(META_JSON, 'w', encoding='utf-8') as f:
        json.dump({'num_profiles': len(df), 'updated_at': datetime.utcnow().isoformat()}, f)
    return embs


image_embs = build_or_load_image_embeddings(profiles_df)


def parse_csv_list(text):
    if pd.isna(text) or not str(text).strip():
        return []
    return [x.strip().lower() for x in str(text).split(',') if x.strip()]


def attribute_score(profile_row, selected_interests, selected_personality, selected_lifestyle):
    # Score simple y explicable para MVP
    profile_interests = set(parse_csv_list(profile_row['interests']))
    user_interests = set([x.lower() for x in selected_interests])

    if len(user_interests) == 0:
        interest_overlap = 0.0
    else:
        interest_overlap = len(profile_interests.intersection(user_interests)) / len(user_interests)

    personality_match = 1.0 if str(profile_row['personality']).lower() == str(selected_personality).lower() else 0.0
    lifestyle_match = 1.0 if str(profile_row['lifestyle']).lower() == str(selected_lifestyle).lower() else 0.0

    # Peso de atributos
    return 0.6 * interest_overlap + 0.2 * personality_match + 0.2 * lifestyle_match


def rank_profiles(
    query_text: str,
    selected_interests: list,
    selected_personality: str,
    selected_lifestyle: str,
    uploaded_type_images: list = None,
    top_k: int = 10,
):
    # 1) Score texto-imagen (CLIP)
    q_text_emb = clip_text_embedding(query_text)
    text_scores = cosine_similarity([q_text_emb], image_embs)[0]  # (N,)

    # 2) Score foto-imagen (CLIP), si el usuario sube fotos
    image_scores = np.zeros(len(profiles_df))
    if uploaded_type_images and len(uploaded_type_images) > 0:
        temp_scores = []
        for path in uploaded_type_images:
            uimg = Image.open(path).convert('RGB')
            uemb = clip_image_embedding(uimg)
            temp_scores.append(cosine_similarity([uemb], image_embs)[0])
        image_scores = np.mean(np.vstack(temp_scores), axis=0)

    # 3) Score atributos (gustos/personality/lifestyle)
    attr_scores = np.array([
        attribute_score(row, selected_interests, selected_personality, selected_lifestyle)
        for _, row in profiles_df.iterrows()
    ])

    # 4) Fusión de scores (ajustable)
    has_user_imgs = uploaded_type_images and len(uploaded_type_images) > 0
    if has_user_imgs:
        final_scores = 0.45 * text_scores + 0.35 * image_scores + 0.20 * attr_scores
    else:
        final_scores = 0.75 * text_scores + 0.25 * attr_scores

    ranked_idx = np.argsort(-final_scores)[:top_k]
    ranked = profiles_df.iloc[ranked_idx].copy().reset_index(drop=True)
    ranked['match_score'] = final_scores[ranked_idx]
    return ranked
```

## F) App Gradio MyType

```python
# ==========================================
# F. APP GRADIO MYTYPE
# ==========================================

import gradio as gr

APP_TITLE = '💗 MyType'

# Catálogos de UI
INTERESTS_OPTIONS = sorted(list(set(interests_pool)))
PERSONALITY_OPTIONS = sorted(list(set(personality_pool)))
LIFESTYLE_OPTIONS = sorted(list(set(lifestyle_pool)))
PLAN_OPTIONS = ['Basic', 'Gold', 'Platinum']

PLAN_TO_K = {'Basic': 1, 'Gold': 3, 'Platinum': 10}


def ensure_user_type_photos(files):
    """Guarda fotos subidas por usuario en Drive y devuelve paths."""
    saved_paths = []
    if not files:
        return saved_paths

    session_tag = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    for i, f in enumerate(files):
        src = Path(f.name)
        dst = TYPE_PHOTOS_DIR / f'{session_tag}_{i}_{src.name}'
        Image.open(src).convert('RGB').save(dst)
        saved_paths.append(str(dst))
    return saved_paths


def render_profile_card(row):
    """Arma texto bonito para card de perfil."""
    return (
        f"### {row['name']}, {row['age']}\n"
        f"**Género:** {row['gender']}  \n"
        f"**Goal:** {row['relationship_goal']}  \n"
        f"**Intereses:** {row['interests']}  \n"
        f"**Personality:** {row['personality']}  \n"
        f"**Lifestyle:** {row['lifestyle']}  \n\n"
        f"**Bio:** {row['bio']}"
    )


def find_matches(query_text, interests, personality, lifestyle, type_images, plan):
    if not query_text or len(query_text.strip()) == 0:
        return None, None, 'Escribe una descripción de tu tipo ideal.', [], 0

    # Guardar fotos en Drive
    uploaded_paths = ensure_user_type_photos(type_images)

    # Aplicar plan
    top_k = PLAN_TO_K.get(plan, 1)

    ranked = rank_profiles(
        query_text=query_text,
        selected_interests=interests or [],
        selected_personality=personality or '',
        selected_lifestyle=lifestyle or '',
        uploaded_type_images=uploaded_paths,
        top_k=top_k
    )

    if len(ranked) == 0:
        return None, None, 'No se encontraron matches.', [], 0

    # Estado interno = lista de dicts + índice + metadata
    state_rows = ranked.to_dict(orient='records')
    idx = 0
    row = state_rows[idx]

    return row['image'], render_profile_card(row), f'Match 1/{len(state_rows)}', state_rows, idx


def next_match(state_rows, idx):
    if not state_rows:
        return None, None, 'Primero pulsa "Buscar matches".', state_rows, idx

    idx = idx + 1
    if idx >= len(state_rows):
        return None, 'No hay más matches en este plan.', 'Fin de resultados', state_rows, len(state_rows)-1

    row = state_rows[idx]
    return row['image'], render_profile_card(row), f'Match {idx+1}/{len(state_rows)}', state_rows, idx


def save_feedback(action, state_rows, idx, query_text, interests, personality, lifestyle):
    if not state_rows:
        return 'No hay perfil activo para feedback.'

    row = state_rows[idx]
    fb = pd.DataFrame([{
        'timestamp': datetime.utcnow().isoformat(),
        'session_id': datetime.utcnow().strftime('%Y%m%d%H%M%S'),
        'profile_id': row['profile_id'],
        'action': action,
        'query_text': query_text,
        'selected_interests': ', '.join(interests or []),
        'selected_personality': personality or '',
        'selected_lifestyle': lifestyle or ''
    }])

    if FEEDBACK_CSV.exists():
        fb.to_csv(FEEDBACK_CSV, mode='a', header=False, index=False)
    else:
        fb.to_csv(FEEDBACK_CSV, index=False)

    return f'Feedback guardado: {action} para {row["name"]} ({row["profile_id"]})'


with gr.Blocks(theme=gr.themes.Soft(primary_hue='rose'), title='MyType') as demo:
    gr.Markdown(
        """
        # 💗 MyType
        ### Define tu tipo ideal con texto + gustos + fotos, y descubre matches sintéticos premium.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            query_text = gr.Textbox(
                label='Describe tu tipo ideal',
                placeholder='Ej: persona segura, elegante, lifestyle activo, amante de viajes...'
            )
            interests = gr.CheckboxGroup(INTERESTS_OPTIONS, label='Intereses')
            personality = gr.Dropdown(PERSONALITY_OPTIONS, label='Personality')
            lifestyle = gr.Dropdown(LIFESTYLE_OPTIONS, label='Lifestyle')
            plan = gr.Radio(PLAN_OPTIONS, value='Basic', label='Plan')
            type_images = gr.File(file_count='multiple', file_types=['image'], label='Sube fotos de tu tipo ideal (opcional)')

            btn_search = gr.Button('Buscar matches', variant='primary')

        with gr.Column(scale=1):
            out_image = gr.Image(label='Match', type='filepath', height=420)
            out_card = gr.Markdown(label='Perfil')
            out_status = gr.Markdown('Esperando búsqueda...')

            with gr.Row():
                btn_like = gr.Button('👍 Like')
                btn_dislike = gr.Button('👎 Dislike')
                btn_next = gr.Button('➡️ Next')

            feedback_status = gr.Markdown('Sin feedback aún.')

    state_rows = gr.State([])
    state_idx = gr.State(0)

    btn_search.click(
        fn=find_matches,
        inputs=[query_text, interests, personality, lifestyle, type_images, plan],
        outputs=[out_image, out_card, out_status, state_rows, state_idx]
    )

    btn_next.click(
        fn=next_match,
        inputs=[state_rows, state_idx],
        outputs=[out_image, out_card, out_status, state_rows, state_idx]
    )

    btn_like.click(
        fn=lambda sr, i, q, it, p, l: save_feedback('like', sr, i, q, it, p, l),
        inputs=[state_rows, state_idx, query_text, interests, personality, lifestyle],
        outputs=[feedback_status]
    )

    btn_dislike.click(
        fn=lambda sr, i, q, it, p, l: save_feedback('dislike', sr, i, q, it, p, l),
        inputs=[state_rows, state_idx, query_text, interests, personality, lifestyle],
        outputs=[feedback_status]
    )

# En Colab, share=True suele funcionar mejor que localtunnel manual
demo.launch(share=True, debug=True)
```

## G) Instrucciones para ejecutar y probar

```python
# ==========================================
# G. CHECKLIST RÁPIDO DE EJECUCIÓN EN COLAB
# ==========================================

print('1) Ejecuta A (setup + Drive).')
print('2) Ejecuta B para generar dataset sintético inicial.')
print('3) Ejecuta C para filtrar adultos y añadir género.')
print('4) Ejecuta D para crear /content/drive/MyDrive/MyType/dating_profiles.csv')
print('5) Ejecuta E para crear embeddings CLIP y cachearlos en Drive.')
print('6) Ejecuta F para lanzar la app Gradio MyType.')
print('7) En la app: completa descripción + filtros + plan y pulsa Buscar matches.')
print('8) Usa Like/Dislike/Next y revisa feedback en: /content/drive/MyDrive/MyType/user_data/feedback.csv')
print('9) Si quieres mejorar calidad, genera más imágenes en B y repite C-D-E.')
```

---

### Notas MVP importantes

- El bloque B ya usa **StyleGAN2-ADA preentrenado (FFHQ)** y persiste el `.pkl` en Google Drive.
- Para reducir sesgos/errores de género y edad en producción, añade revisión humana y/o modelos especializados adicionales.
- Todo se guarda en Google Drive para no perderse al reiniciar Colab.
