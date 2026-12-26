"""
Creador de videos estilo ilustración médica 3D
- Sube imágenes (9:16) + audio de la narración
- Subtítulos automáticos con la palabra actual resaltada
- Zoom suave en cada imagen y sonido al cambiar (swoosh o tu propio sonido)

Instalar (una sola vez):
    pip install streamlit openai-whisper imageio-ffmpeg pillow numpy edge-tts

Iniciar:
    streamlit run video_medico.py
"""
import io
import os
import re
import wave
import tempfile
import subprocess
from bisect import bisect_right

import numpy as np
import streamlit as st
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageOps

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 44100

st.set_page_config(page_title="Creador de videos médicos", page_icon="🎬", layout="centered")

# ---------------------------------------------------------------- utilidades

FONTS = {
    "Arial Negrita": ["C:/Windows/Fonts/arialbd.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "Impact": ["C:/Windows/Fonts/impact.ttf", "/System/Library/Fonts/Supplemental/Impact.ttf"],
    "Segoe UI Negrita": ["C:/Windows/Fonts/segoeuib.ttf"],
    "Verdana Negrita": ["C:/Windows/Fonts/verdanab.ttf", "/System/Library/Fonts/Supplemental/Verdana Bold.ttf"],
}


def find_font(name):
    for p in FONTS.get(name, []):
        if os.path.exists(p):
            return p
    for plist in FONTS.values():
        for p in plist:
            if os.path.exists(p):
                return p
    return None


def load_font(path, size):
    try:
        return ImageFont.truetype(path, size) if path else ImageFont.load_default()
    except Exception:
        return ImageFont.load_default()


def decode_audio(path, sr):
    cmd = [FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def hex_to_rgba(h, a=255):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


@st.cache_resource(show_spinner=False)
def get_whisper(name):
    import whisper
    return whisper.load_model(name)


def transcribe(audio_path, model_name, language):
    model = get_whisper(model_name)
    audio16 = decode_audio(audio_path, 16000)
    res = model.transcribe(audio16, language=language, word_timestamps=True, fp16=False)
    words = []
    for seg in res["segments"]:
        for w in seg.get("words", []):
            t = w["word"].strip()
            if t:
                words.append([t, float(w["start"]), float(w["end"])])
    return words


VOCES = {
    "Dalia (mujer, México)": "es-MX-DaliaNeural",
    "Jorge (hombre, México)": "es-MX-JorgeNeural",
    "Elvira (mujer, España)": "es-ES-ElviraNeural",
    "Álvaro (hombre, España)": "es-ES-AlvaroNeural",
    "Paloma (mujer, EE. UU.)": "es-US-PalomaNeural",
    "Alonso (hombre, EE. UU.)": "es-US-AlonsoNeural",
}


def tts_to_file(text, voice, rate, path):
    import asyncio
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, voice, rate=f"{rate:+d}%").save(path))


# ---------------------------------------------------------------- audio

def make_swoosh(dur=0.4):
    n = int(SR * dur)
    t = np.linspace(0, 1, n)
    x = np.random.randn(n).astype(np.float32)
    a = 0.03 + 0.45 * np.sin(np.pi * t) ** 2
    y = np.zeros(n, dtype=np.float32)
    prev = 0.0
    for i in range(n):  # filtro paso bajo con corte que sube y baja
        prev += a[i] * (x[i] - prev)
        y[i] = prev
    env = (t ** 0.8) * ((1 - t) ** 1.6)
    y = y * env
    return y / (np.max(np.abs(y)) + 1e-9)


def load_custom_sfx(path, max_s=3.0):
    """Carga el sonido que subió el usuario: mono, normalizado y con fade-out corto."""
    s = decode_audio(path, SR)[: int(max_s * SR)]
    if len(s) == 0:
        return s
    s = s / (np.max(np.abs(s)) + 1e-9)
    fade = min(len(s), int(0.05 * SR))
    if fade > 0:
        s[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return s


def build_audio(narr, cuts, swoosh_on, swoosh_vol, music_path, music_vol, total_s, sfx_path=None):
    n = int(total_s * SR)
    mix = np.zeros(n, dtype=np.float32)
    mix[: min(len(narr), n)] += narr[:n]
    if swoosh_on:
        sw = (load_custom_sfx(sfx_path) if sfx_path else make_swoosh()) * swoosh_vol
        for c in cuts:
            s = max(0, int((c - 0.08) * SR))
            e = min(n, s + len(sw))
            mix[s:e] += sw[: e - s]
    if music_path:
        m = decode_audio(music_path, SR)
        if len(m):
            m = np.tile(m, int(np.ceil(n / len(m))))[:n] * music_vol
            mix += m
    mix = np.clip(mix, -1, 1)
    return (mix * 32767).astype(np.int16)


def save_wav(path, data):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


# ---------------------------------------------------------------- subtítulos

class Subs:
    def __init__(self, words, W, H, font_path, size, per_chunk, upper, pos, hi, base):
        self.words = words
        self.starts = [w[1] for w in words]
        self.W, self.H = W, H
        self.font = load_font(font_path, size)
        self.size = size
        self.per = per_chunk
        self.upper = upper
        self.pos = pos
        self.hi = hex_to_rgba(hi)
        self.base = hex_to_rgba(base)
        self.cache = {}
        self.tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))

    def at(self, t):
        wi = bisect_right(self.starts, t) - 1
        if wi < 0:
            return None
        end = self.words[wi][2]
        nxt = self.starts[wi + 1] if wi + 1 < len(self.words) else 1e9
        if t > end + 0.7 and nxt - end > 0.7:
            return None
        key = (wi // self.per, wi)
        if key not in self.cache:
            self.cache[key] = self.render(wi // self.per, wi)
        return self.cache[key]

    def render(self, chunk, active):
        W, H = self.W, self.H
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        idxs = range(chunk * self.per, min((chunk + 1) * self.per, len(self.words)))
        space = self.tmp.textlength(" ", font=self.font)
        max_w = W * 0.86
        lines, cur, cur_w = [], [], 0
        for i in idxs:
            txt = self.words[i][0].upper() if self.upper else self.words[i][0]
            ww = self.tmp.textlength(txt, font=self.font)
            add = ww + (space if cur else 0)
            if cur and cur_w + add > max_w:
                lines.append(cur)
                cur, cur_w = [], 0
                add = ww
            cur.append((i, txt, ww))
            cur_w += add
        if cur:
            lines.append(cur)
        lh = self.size * 1.25
        total = lh * len(lines)
        tall = H > W
        y0 = {"Arriba": H * (0.14 if tall else 0.08), "Centro": (H - total) / 2,
              "Abajo": H * 0.68 if tall else H * 0.88 - total}[self.pos]
        sw = max(2, int(self.size * 0.06))
        for li, line in enumerate(lines):
            tw = sum(x[2] for x in line) + space * (len(line) - 1)
            x = (W - tw) / 2
            y = y0 + li * lh
            for i, txt, ww in line:
                col = self.hi if i == active else self.base
                d.text((x, y), txt, font=self.font, fill=col, stroke_width=sw, stroke_fill=(0, 0, 0, 200))
                x += ww + space
        return img


# ---------------------------------------------------------------- video

def prepare_image(file, W, H):
    im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    s = max(W / im.width, H / im.height)
    return im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.LANCZOS)


def render_video(images, narr, words, opts, progress):
    W, H, fps = opts["W"], opts["H"], opts["fps"]
    total_s = len(narr) / SR + 0.4
    n_img = len(images)
    if opts.get("bounds"):
        starts = list(opts["bounds"])
    else:
        seg = opts["seg"] or total_s / n_img
        starts = [seg * k for k in range(int(np.ceil(total_s / seg)))]
    n_seg = len(starts)
    ends = starts[1:] + [total_s]
    cuts = starts[1:]
    cache = {}

    def get_pre(i):
        if i not in cache:
            cache.clear()
            cache[i] = prepare_image(images[i], W, H)
        return cache[i]

    tmp = tempfile.mkdtemp()
    wav_path = os.path.join(tmp, "audio.wav")
    out_path = os.path.join(tmp, "video.mp4")
    save_wav(wav_path, build_audio(narr, cuts, opts["swoosh"], opts["swoosh_vol"],
                                   opts["music_path"], opts["music_vol"], total_s,
                                   opts.get("sfx_path")))

    subs = Subs(words, W, H, opts["font_path"], int(opts["font_size"] * min(W, H) / 1080),
                opts["per"], opts["upper"], opts["pos"], opts["hi"], opts["base"]) if words else None

    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-i", wav_path, "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
           "-movflags", "+faststart", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open(os.path.join(tmp, "log.txt"), "wb"))

    nf = int(total_s * fps)
    zoom = opts["zoom"]
    for f in range(nf):
        t = f / fps
        k = max(0, bisect_right(starts, t) - 1)
        p = min(1.0, (t - starts[k]) / max(ends[k] - starts[k], 1e-3))
        z = 1 + zoom * (p if k % 2 == 0 else 1 - p)
        im = get_pre(k % n_img)
        cw, ch = W / z, H / z
        drift = (p - 0.5) * 0.04 * im.width * (1 if k % 3 == 0 else -1 if k % 3 == 1 else 0)
        x0 = (im.width - cw) / 2 + drift
        y0 = (im.height - ch) / 2
        x0 = min(max(0, x0), im.width - cw)
        y0 = min(max(0, y0), im.height - ch)
        frame = im.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch)).convert("RGBA")
        if subs:
            ov = subs.at(t)
            if ov is not None:
                frame.alpha_composite(ov)
        proc.stdin.write(frame.convert("RGB").tobytes())
        if f % 15 == 0:
            progress.progress(min(f / nf, 1.0), text=f"Creando video… {int(f / nf * 100)}%")
    proc.stdin.close()
    proc.wait()
    progress.progress(1.0, text="Listo")
    if proc.returncode != 0:
        raise RuntimeError(open(os.path.join(tmp, "log.txt")).read())
    with open(out_path, "rb") as fh:
        return fh.read()


# ---------------------------------------------------------------- interfaz

st.title("🎬 Creador de videos médicos")
st.caption("Imágenes + narración → video vertical con subtítulos de palabra resaltada.")

fmt = st.radio("Formato", ["Vertical 9:16 (Shorts)", "Horizontal 16:9 (video largo)"], horizontal=True)
horizontal = fmt.startswith("Horizontal")

tab_video, tab_prompts = st.tabs(["Crear video", "Prompts de imagen"])

with tab_video:
    imgs = st.file_uploader("1. Imágenes (del mismo formato que el video)", type=["png", "jpg", "jpeg", "webp"],
                            accept_multiple_files=True)
    order_mode = st.radio("Orden de las imágenes",
                          ["Elegir el orden yo", "Por nombre de archivo", "Como las subí"], horizontal=True)
    if imgs and order_mode == "Por nombre de archivo":
        imgs = sorted(imgs, key=lambda f: f.name.lower())
    if imgs and order_mode == "Elegir el orden yo":
        st.caption("Escribe el número de posición de cada imagen (1 = la primera en el video).")
        cols = st.columns(min(len(imgs), 3))
        nums = []
        for k, f in enumerate(imgs):
            with cols[k % len(cols)]:
                st.image(f, width="stretch")
                nums.append(st.number_input("Posición", 1, len(imgs), k + 1,
                                            key=f"pos_{k}_{f.name}_{f.size}"))
        if len(set(nums)) < len(nums):
            st.warning("Hay posiciones repetidas: cada imagen necesita un número distinto.")
        imgs = [f for _, _, f in sorted(zip(nums, range(len(imgs)), imgs), key=lambda x: (x[0], x[1]))]
        st.write("**Orden final en el video:**")
        fcols = st.columns(min(len(imgs), 4))
        for k, f in enumerate(imgs):
            fcols[k % len(fcols)].image(f, caption=str(k + 1), width="stretch")
    elif imgs:
        cols = st.columns(min(len(imgs), 5))
        for k, f in enumerate(imgs):
            cols[k % len(cols)].image(f, caption=str(k + 1), width="stretch")

    mode = st.radio("2. Narración", ["Escribir guion (la página lo narra)", "Subir mi propio audio"])
    use_tts = mode.startswith("Escribir")
    script, audio, voice_name, rate, sync_par = "", None, None, 0, False
    if use_tts:
        script = st.text_area("Guion en español", height=180,
                              placeholder="¿Sabías que en tu cara no hay raíces? Los folículos...")
        vc1, vc2 = st.columns(2)
        voice_name = vc1.selectbox("Voz", list(VOCES.keys()))
        rate = vc2.slider("Velocidad de la voz (%)", -30, 30, 0)
        sync_par = st.checkbox("Una imagen por cada párrafo (separa los párrafos con una línea en blanco)",
                               value=True)
    else:
        audio = st.file_uploader("Audio o video con la narración", type=["mp3", "wav", "m4a", "ogg", "mp4", "mov"])
    music = st.file_uploader("3. Música de fondo (opcional)", type=["mp3", "wav", "m4a", "ogg"])

    st.subheader("Subtítulos")
    c1, c2 = st.columns(2)
    with c1:
        subs_on = st.checkbox("Poner subtítulos", value=True)
        per = st.slider("Palabras por subtítulo", 1, 6, 3)
        upper = st.checkbox("TODO EN MAYÚSCULAS", value=False)
        pos = st.selectbox("Posición", ["Arriba", "Centro", "Abajo"])
        font_name = st.selectbox("Letra", list(FONTS.keys()))
    with c2:
        font_size = st.slider("Tamaño de letra", 50, 160, 100)
        hi = st.color_picker("Color palabra resaltada", "#FFFFFF")
        base = st.color_picker("Color resto del texto", "#A9A9B8")
        whisper_model = st.selectbox("Calidad de escucha", ["tiny", "base", "small"], index=1)
        language = st.selectbox("Idioma del audio", ["es", "en"], index=0)

    st.subheader("Movimiento y sonido")
    c3, c4 = st.columns(2)
    with c3:
        zoom = st.slider("Zoom por imagen (%)", 0, 30, 12) / 100
        res = st.selectbox("Resolución", ["1280x720 (rápido)", "1920x1080 (más calidad)"] if horizontal
                           else ["720x1280 (rápido)", "1080x1920 (más calidad)"])
        fps = st.selectbox("Fotogramas por segundo", [24, 30], index=0 if horizontal else 1)
        seg_mode = st.selectbox("Duración de cada imagen",
                                ["Repartir en partes iguales", "Cambiar cada cierto tiempo"],
                                index=1 if horizontal else 0)
        seg_s = st.slider("Segundos por imagen", 3, 20, 8) if seg_mode.startswith("Cambiar") else None
    with c4:
        sfx_mode = st.radio("Sonido al cambiar de imagen", ["Swoosh", "Mi propio sonido", "Ninguno"])
        sfx_file = None
        if sfx_mode == "Mi propio sonido":
            sfx_file = st.file_uploader("Sube tu sonido (se usa hasta 3 segundos)",
                                        type=["mp3", "wav", "m4a", "ogg"])
        swoosh_vol = st.slider("Volumen del sonido", 0.1, 1.0, 0.5)
        music_vol = st.slider("Volumen música", 0.0, 0.5, 0.12)

    if st.button("Crear video", type="primary", width="stretch"):
        if not imgs or (use_tts and not script.strip()) or (not use_tts and not audio):
            st.error("Sube al menos una imagen y escribe el guion (o sube el audio).")
        elif sfx_mode == "Mi propio sonido" and not sfx_file:
            st.error("Sube tu sonido o elige otra opción de sonido.")
        else:
            try:
                tmpdir = tempfile.mkdtemp()
                bounds = None
                if use_tts and sync_par:
                    paras = [x.strip() for x in re.split(r"\n\s*\n", script) if x.strip()]
                    if len(paras) != len(imgs):
                        st.warning(f"Tienes {len(paras)} párrafos y {len(imgs)} imágenes. "
                                   "Lo ideal es que sean los mismos.")
                    parts, bounds, t_acc = [], [], 0.0
                    gap = np.zeros(int(0.35 * SR), dtype=np.float32)
                    with st.spinner(f"Creando la voz ({len(paras)} párrafos)…"):
                        for j, ptxt in enumerate(paras):
                            pp = os.path.join(tmpdir, f"p{j}.mp3")
                            tts_to_file(ptxt, VOCES[voice_name], rate, pp)
                            a = np.concatenate([decode_audio(pp, SR), gap])
                            bounds.append(t_acc)
                            t_acc += len(a) / SR
                            parts.append(a)
                    full = np.concatenate(parts)
                    apath = os.path.join(tmpdir, "narracion.wav")
                    save_wav(apath, (np.clip(full, -1, 1) * 32767).astype(np.int16))
                elif use_tts:
                    apath = os.path.join(tmpdir, "narracion.mp3")
                    with st.spinner("Creando la voz…"):
                        tts_to_file(script.strip(), VOCES[voice_name], rate, apath)
                else:
                    apath = os.path.join(tmpdir, "narr_" + audio.name)
                    with open(apath, "wb") as fh:
                        fh.write(audio.getbuffer())
                mpath = None
                if music:
                    mpath = os.path.join(tmpdir, "music_" + music.name)
                    with open(mpath, "wb") as fh:
                        fh.write(music.getbuffer())
                spath = None
                if sfx_mode == "Mi propio sonido" and sfx_file:
                    spath = os.path.join(tmpdir, "sfx_" + sfx_file.name)
                    with open(spath, "wb") as fh:
                        fh.write(sfx_file.getbuffer())

                narr = decode_audio(apath, SR)
                words = []
                if subs_on:
                    with st.spinner("Escuchando el audio…"):
                        words = transcribe(apath, whisper_model, language)
                W, H = (int(v) for v in res.split(" ")[0].split("x"))
                opts = dict(W=W, H=H, fps=fps, zoom=zoom, seg=seg_s, bounds=bounds,
                            swoosh=(sfx_mode != "Ninguno"), sfx_path=spath, swoosh_vol=swoosh_vol,
                            music_path=mpath, music_vol=music_vol, font_path=find_font(font_name),
                            font_size=font_size, per=per, upper=upper, pos=pos, hi=hi, base=base)
                bar = st.progress(0.0, text="Creando video…")
                data = render_video(imgs, narr, words, opts, bar)
                st.session_state["video"] = data
            except Exception as e:
                st.error(f"Error: {e}")

    if "video" in st.session_state:
        st.video(st.session_state["video"])
        st.download_button("Descargar video", st.session_state["video"],
                           file_name="video_medico.mp4", mime="video/mp4", width="stretch")

with tab_prompts:
    st.write("Escribe una escena por línea (en inglés). Todas llevan el mismo estilo para que las imágenes combinen.")
    default_style = ("3D medical illustration, cross-section view, dark purple gradient background with soft bokeh "
                     f"particles, clean educational style, soft cinematic lighting, "
                     f"{'horizontal 16:9' if horizontal else 'vertical 9:16'}")
    style = st.text_area("Estilo base", default_style, height=100)
    scenes = st.text_area("Escenas", "human skin cross-section with hair follicles and a red blood vessel\n"
                                     "close-up of a glowing hair bulb with blood supply\n"
                                     "hair shaft growing out of the skin surface", height=140)
    motion = st.text_input("Prompt de animación",
                           "slow cinematic camera push-in, subtle floating particles, soft glow pulsing, no text")
    for line in [s.strip() for s in scenes.splitlines() if s.strip()]:
        st.code(f"{line}, {style}", language=None)
    st.caption("Para animar cada imagen:")
    st.code(motion, language=None)
