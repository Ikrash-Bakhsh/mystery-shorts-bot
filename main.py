"""Automated YouTube Shorts pipeline.

Gemini (script) -> edge-tts (voice + word timings) -> Pixabay (footage)
-> ffmpeg (9:16 render + captions) -> YouTube upload.
"""
import asyncio
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import edge_tts
import requests
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ---------- settings ----------
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
VOICE = os.environ.get("TTS_VOICE", "en-US-AndrewNeural")
# "private" is safest until your API project passes YouTube's audit.
# Change to "public" later (set PRIVACY in the workflow file).
PRIVACY = os.environ.get("PRIVACY", "private")
WORK = Path("work")
TOPICS_FILE = Path("topics_done.json")
MUSIC_DIR = Path("music")

FORMATS = [
    "Case file: tell one well-documented unsolved mystery in a gripping way.",
    "Three theories: present the 3 main theories about one real mystery.",
    "What we know vs. what we don't: split one real mystery into facts and unknowns.",
    "Strange history: one odd, true, well-documented historical event most people never heard of.",
]

FALLBACK_KEYWORDS = ["dark forest fog", "ocean waves night", "old library", "abandoned building"]


def log(msg):
    print(f"[shorts-bot] {msg}", flush=True)


def run(cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


# ---------- 1. script ----------
def generate_script(done_topics):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    fmt = random.choice(FORMATS)
    prompt = f"""You write scripts for YouTube Shorts about unsolved mysteries and strange history.

Format for this video: {fmt}

Rules:
- Pick a REAL, well-documented case. Do not invent facts, dates, names or statistics.
- If unsure about a detail, leave it out. Never accuse real living people of crimes.
- Plain text only: NO asterisks, markdown, bullet points, parentheses or emojis. Write years and numbers as spoken words (e.g. \"nineteen eighty-two\", not 1982).
- Spoken text: 110-130 words in total, short sentences, strong hook in the first sentence, ends with an open question.
- Do NOT reuse these topics: {json.dumps(done_topics[-150:])}

Return ONLY valid JSON with exactly these keys:
"topic": short topic name,
"scenes": list of 6-8 objects in spoken order. Each has "narration" (the next one or two sentences of the spoken text) and "search" (2-4 word English stock-footage search showing what that narration talks about, using concrete visible things such as "old sailing ship" or "man reading letter", never names of people or cases),
"title": under 70 characters, curiosity-driven, no hashtags,
"description": 2-3 sentences summarizing the video,
"tags": list of 6-10 short tags."""
    # your own queue: topics.txt, one topic per line, used top to bottom
    queue = Path("topics.txt")
    lines = queue.read_text(encoding="utf-8-sig").splitlines() if queue.exists() else []
    pending = [t.strip() for t in lines if t.strip() and t.strip() not in done_topics]
    wanted = pending[0] if pending else None
    if wanted:
        prompt += f"\n\nThe video MUST be about this exact topic, even if a similar one is listed above: {wanted}"
    data = None
    for model in (GEMINI_MODEL, "gemini-3.1-flash-lite", GEMINI_MODEL):
        for attempt in range(1, 4):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                raw = resp.text
                found = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
                missing = [k for k in ("topic", "scenes", "title", "description", "tags") if k not in found]
                if missing or not all("narration" in s and "search" in s for s in found["scenes"]):
                    raise ValueError("incomplete response")
                data = found
                break
            except Exception as e:  # server error or broken JSON: try again
                log(f"Gemini {model} attempt {attempt} failed: {type(e).__name__}")
                time.sleep(15 * attempt)
        if data is not None:
            break
    if data is None:
        raise RuntimeError("Gemini unavailable after several retries")
    data["title"] = data["title"][:95]
    if wanted:
        data["topic"] = wanted  # saved exactly, so it is not repeated
    return data


# ---------- 2. voice + word timings ----------
async def make_voice(text, path):
    comm = edge_tts.Communicate(text, VOICE, boundary="WordBoundary")
    words = []
    with open(path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                words.append({"text": chunk["text"], "start": start, "end": start + chunk["duration"] / 1e7})
    if not words:
        raise RuntimeError("No word timings returned by edge-tts")
    return words


PIPER_VOICE = "en_US-ryan-high"
PIPER_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/high/" + PIPER_VOICE


def download_file(url, dest):
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for part in r.iter_content(1 << 20):
                f.write(part)


def make_voice_piper(text, path):
    """Local fallback voice. Word timings are estimated from word length."""
    model = WORK / f"{PIPER_VOICE}.onnx"
    if not model.exists():
        log("Downloading Piper voice model...")
        download_file(PIPER_URL + ".onnx", model)
        download_file(PIPER_URL + ".onnx.json", WORK / f"{PIPER_VOICE}.onnx.json")
    subprocess.run(
        [sys.executable, "-m", "piper", "-m", str(model), "-f", str(path)],
        input=text.encode("utf-8"), check=True,
    )
    total = audio_duration(path)
    tokens = text.split()
    weights = []
    for t in tokens:
        w = len(t) + 1
        if t.endswith((".", "?", "!")):
            w += 6
        elif t.endswith((",", ";", ":")):
            w += 3
        weights.append(w)
    scale = (total - 0.2) / sum(weights)
    words, cur = [], 0.1
    for t, w in zip(tokens, weights):
        words.append({"text": t, "start": cur, "end": cur + w * scale})
        cur += w * scale
    return words


def make_voice_any(text):
    """Try edge-tts first, then fall back to Piper."""
    try:
        path = WORK / "voice.mp3"
        words = asyncio.run(make_voice(text, path))
        log("Voice: edge-tts")
        return path, words
    except Exception as e:
        log(f"edge-tts failed ({type(e).__name__}); using Piper instead")
    path = WORK / "voice.wav"
    words = make_voice_piper(text, path)
    log("Voice: Piper")
    return path, words


ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def two_digits(n):
    if n < 20:
        return ONES[n]
    return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])


def year_to_words(y):
    if y == 2000:
        return "two thousand"
    if 2001 <= y <= 2009:
        return "two thousand " + ONES[y - 2000]
    hi, lo = divmod(y, 100)
    first = two_digits(hi)
    if lo == 0:
        return first + " hundred"
    if lo < 10:
        return first + " oh " + ONES[lo]
    return first + " " + two_digits(lo)


def decade_to_words(y):
    w = year_to_words(y)
    if w.endswith("y"):
        return w[:-1] + "ies"
    return w + "s"


def clean_script(text):
    """Remove markdown symbols and spell out years so the voice reads them naturally."""
    text = re.sub(r"[*_#`~]", "", text)
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"\b(1[1-9]\d\d|20\d\d)s\b", lambda m: decade_to_words(int(m.group(1))), text)
    text = re.sub(r"\b(1[1-9]\d\d|20\d\d)\b", lambda m: year_to_words(int(m.group(1))), text)
    text = text.replace("&", " and ").replace("%", " percent")
    return re.sub(r"\s+", " ", text).strip()


def align_with_whisper(audio_path, fallback_words):
    """Let Whisper listen to the voiceover and time every spoken word."""
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base.en", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(audio_path), word_timestamps=True)
        words = []
        for seg in segments:
            for w in seg.words or []:
                t = w.word.strip()
                if t:
                    words.append({"text": t, "start": w.start, "end": w.end})
        if len(words) >= 20:
            log(f"Captions timed by Whisper ({len(words)} words)")
            return words
        log("Whisper returned too few words; using original timings")
    except Exception as e:
        log(f"Whisper alignment failed ({type(e).__name__}: {e}); using original timings")
    return fallback_words


def audio_duration(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    )
    return float(out.decode().strip())


# ---------- 3. captions (ASS) ----------
def ass_time(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def make_captions(words, path, group=3):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Default,DejaVu Sans,86,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,7,2,5,60,60,0,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    lines = []
    for i in range(0, len(words), group):
        chunk = words[i:i + group]
        start = chunk[0]["start"]
        nxt = words[i + group]["start"] if i + group < len(words) else chunk[-1]["end"] + 0.3
        text = " ".join(w["text"] for w in chunk).upper()
        text = re.sub(r"[{}\\]", "", text)
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(nxt)},Default,,0,0,0,,{text}")
    Path(path).write_text(header + "\n".join(lines) + "\n", encoding="utf-8")


# ---------- 4. footage ----------
def search_clips(keyword, key):
    r = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": key, "q": keyword, "per_page": 10, "safesearch": "true"},
        timeout=30,
    )
    r.raise_for_status()
    hits = [h for h in r.json().get("hits", []) if h.get("duration", 0) >= 4]
    return hits


def download_clip(hit, dest):
    vids = hit["videos"]
    for size in ("large", "medium", "small"):
        url = vids.get(size, {}).get("url")
        if url:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for part in r.iter_content(1 << 20):
                        f.write(part)
            return True
    return False


def get_footage(searches):
    """One clip for each scene, in the same order as the narration."""
    key = os.environ["PIXABAY_API_KEY"]
    clips, used = [], set()
    for i, search in enumerate(searches):
        dest = WORK / f"raw_{i}.mp4"
        found = False
        for kw in [search, " ".join(search.split()[-2:]), random.choice(FALLBACK_KEYWORDS)]:
            try:
                hits = [h for h in search_clips(kw, key) if h.get("id") not in used]
                top = hits[:3]  # most relevant results, with a little variety
                random.shuffle(top)
                for hit in top:
                    if download_clip(hit, dest):
                        used.add(hit.get("id"))
                        found = True
                        break
            except Exception as e:  # try the next keyword
                log(f"Footage search failed for '{kw}': {type(e).__name__}")
            if found:
                log(f"Scene {i + 1}: '{kw}'")
                break
        if found:
            clips.append(dest)
        elif clips:
            clips.append(clips[-1])
        else:
            raise RuntimeError("Could not download any footage from Pixabay")
    return clips


def scene_durations(texts, words, total):
    """How long each scene is on screen, following the voice's word timings."""
    spoken = sum(len(w["text"]) for w in words)
    wanted = sum(len(t) for t in texts)
    cuts, seen, done, k = [0.0], 0, 0, 0
    for t in texts[:-1]:
        done += len(t)
        while k < len(words) - 1 and (seen + len(words[k]["text"]) / 2) / spoken < done / wanted:
            seen += len(words[k]["text"])
            k += 1
        cuts.append(max(words[k]["start"], cuts[-1] + 0.5))
    cuts.append(max(total, cuts[-1] + 0.5))
    return [b - a for a, b in zip(cuts, cuts[1:])]


# ---------- 4b. eerie background sound ----------
def ambience_graph(duration):
    rnd = random
    d = f"{duration:.2f}"
    base = rnd.choice([41.2, 46.2, 49.0, 55.0, 61.7])
    trem = rnd.choice([0.2, 0.3, 0.4])
    shimmer = rnd.choice([740.0, 830.6, 932.3])
    graph = (
        f"sine=f={base:.2f}:d={d}[a0];"
        f"sine=f={base*1.498:.2f}:d={d}[a1];"
        f"sine=f={base*3:.2f}:d={d}[a2];"                 # audible on phone speakers
        f"sine=f={base*4*1.006:.2f}:d={d}[a3];"           # detuned -> slow beating unease
        f"sine=f={base*4*2.378/2:.2f}:d={d}[a4];"         # minor-third dissonance
        f"sine=f={shimmer:.1f}:d={d}[s0];"
        f"sine=f={shimmer*1.004:.1f}:d={d}[s1];"
        f"anoisesrc=c=pink:r=44100:a=0.6:d={d}[n];"
        f"[a0]volume=1.0[b0];[a1]volume=0.45,tremolo=f={trem}:d=0.6[b1];"
        f"[a2]volume=1.0,tremolo=f={trem*1.3:.3f}:d=0.5[b2];[a3]volume=0.8[b3];"
        f"[a4]volume=0.5,tremolo=f={trem*0.8:.3f}:d=0.8[b4];"
        f"[s0]volume=0.12,tremolo=f={trem*0.6:.3f}:d=0.9[c0];[s1]volume=0.12,tremolo=f={trem*0.5:.3f}:d=0.9[c1];"
        f"[n]highpass=f=150,lowpass=f=1100,tremolo=f={trem*0.7:.3f}:d=0.85,volume=1.6[bn];"
        f"[b0][b1][b2][b3][b4][c0][c1][bn]amix=inputs=8:normalize=0,aecho=0.8:0.85:90|180:0.35|0.25,"
        f"volume=BEDVOL,afade=t=in:d=1.5,afade=t=out:st={max(duration-2,0):.2f}:d=2[bed];"
        f"aevalsrc='sin(2*PI*(200*t-55*t*t))*exp(-3.2*t)*0.8':d=1.6:s=44100[hit0];"
        f"anoisesrc=c=brown:r=44100:a=0.9:d=1.2,lowpass=f=1400,afade=t=out:d=1.2[hit1];"
        f"[hit0][hit1]amix=inputs=2:normalize=0,volume=HITVOL[hit];"
        f"[bed][hit]amix=inputs=2:normalize=0:duration=first[out]"
    )
    return graph.replace("BEDVOL", "0.4").replace("HITVOL", "0.8")


def make_ambience(duration, path):
    """Generate an original eerie drone + opening impact hit (no downloads, no copyright)."""
    run(["ffmpeg", "-y", "-loglevel", "error", "-filter_complex", ambience_graph(duration),
         "-map", "[out]", "-ar", "44100", "-ac", "2", str(path)])


# ---------- 5. render ----------
def render(clips, durations, voice_path, captions_path, out_path):
    total = audio_duration(voice_path) + 0.6

    segments = []
    for i, (src, seg_len) in enumerate(zip(clips, durations)):
        seg = WORK / f"seg_{i}.mp4"
        run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1", "-i", str(src), "-t", f"{seg_len:.3f}",
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=30",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            str(seg),
        ])
        segments.append(seg)

    concat_list = WORK / "concat.txt"
    concat_list.write_text("".join(f"file '{s.name}'\n" for s in segments))
    video_only = WORK / "video_only.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", "concat.txt", "-c", "copy", "video_only.mp4"], cwd=WORK)

    music = sorted(MUSIC_DIR.glob("*.mp3")) if MUSIC_DIR.exists() else []
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", "video_only.mp4", "-i", voice_path.name]
    if music:  # your own tracks in the music/ folder take priority
        cmd += ["-stream_loop", "-1", "-i", str(Path("..") / random.choice(music))]
        audio_filter = "[1:a]anull[v];[2:a]volume=0.12[m];[v][m]amix=inputs=2:duration=first:normalize=0[a]"
    else:
        make_ambience(total + 1, WORK / "ambience.wav")
        cmd += ["-i", "ambience.wav"]
        audio_filter = "[1:a]anull[v];[v][2:a]amix=inputs=2:duration=first:normalize=0[a]"
    cmd += [
        "-filter_complex", f"[0:v]ass={captions_path.name}[vout];{audio_filter}",
        "-map", "[vout]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-t", f"{total:.3f}", "-movflags", "+faststart",
        out_path.name,
    ]
    run(cmd, cwd=WORK)


# ---------- 6. upload ----------
def upload(video_path, data):
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"],
        client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)
    description = (
        f"{data['description']}\n\n#Shorts #mystery #unsolved #history\n\n"
        "Narration: AI-generated voice. Footage: Pixabay (free license)."
    )
    body = {
        "snippet": {
            "title": data["title"],
            "description": description,
            "tags": [str(t) for t in data["tags"]][:15],
            "categoryId": "27",
        },
        "status": {"privacyStatus": PRIVACY, "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = req.next_chunk()
    return response["id"]


# ---------- main ----------
def main():
    WORK.mkdir(exist_ok=True)
    done = json.loads(TOPICS_FILE.read_text()) if TOPICS_FILE.exists() else []

    log("Writing script with Gemini...")
    data = generate_script(done)
    log(f"Topic: {data['topic']} | Title: {data['title']}")

    scenes = [(clean_script(s["narration"]), s["search"]) for s in data["scenes"]]
    scenes = [(text, search) for text, search in scenes if text]
    data["script"] = " ".join(text for text, _ in scenes)
    data["title"] = re.sub(r"[*_#`]", "", data["title"]).strip()
    data["description"] = re.sub(r"[*_#`]", "", data["description"]).strip()

    log("Generating voiceover...")
    voice_path, words = make_voice_any(data["script"])
    words = align_with_whisper(voice_path, words)

    captions_path = WORK / "captions.ass"
    make_captions(words, captions_path)

    log("Downloading footage...")
    clips = get_footage([search for _, search in scenes])
    durations = scene_durations([text for text, _ in scenes], words, audio_duration(voice_path) + 0.6)

    log("Rendering video...")
    out_path = WORK / "short.mp4"
    render(clips, durations, voice_path, captions_path, out_path)

    log(f"Uploading to YouTube ({PRIVACY})...")
    video_id = upload(out_path, data)
    log(f"Done: https://youtube.com/shorts/{video_id}")

    done.append(data["topic"])
    TOPICS_FILE.write_text(json.dumps(done, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FAILED: {type(e).__name__}: {e}")
        sys.exit(1)
