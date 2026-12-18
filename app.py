import json
import os
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import torch
import torch.nn as nn
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    import yt_dlp
except ImportError:
    yt_dlp = None


# 載入環境變數
load_dotenv(override=True)

DATA_DB_PATH = os.path.join("data", "songs_db.csv")
MODEL_PATH = os.path.join("model", "mood_mlp.pth")
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash"]

CATEGORY_INFO = {
    0: {
        "name": "🌙 深夜療癒背景音",
        "short": "深夜療癒",
        "color": "#7C5DFA",
        "desc": "低活力、深夜或心情低落時，就讓呆萌小精靈放一首溫柔的歌抱抱你吧 (っ´ω`c)",
    },
    1: {
        "name": "📚 高效率做事 / 專注讀書工作",
        "short": "專注讀書工作",
        "color": "#4EA8DE",
        "desc": "高專注度、平穩不吵雜！小精靈幫你開啟心流結界，一起把事情搞定～ ( •̀ ω •́ )✧",
    },
    2: {
        "name": "⚡ 正能量 / 正面打氣嗨歌",
        "short": "正能量打氣嗨歌",
        "color": "#FF7B54",
        "desc": "活力滿滿、需要動起來或打氣的時候！跟著節奏一起衝鴨！！٩(ˊᗜˋ*)و",
    },
    3: {
        "name": "🛵 騎車放鬆 / 休息後的輕鬆音樂",
        "short": "騎車放鬆",
        "color": "#52B788",
        "desc": "中高心情、微風徐徐～下班騎車或休息放空的愜意時光最適合這區啦 ♪(´▽｀)",
    },
}

QUICK_PRESETS = {
    "🌙 深夜趕報告": {
        "mood": 0.45,
        "energy": 0.45,
        "focus": 0.90,
        "is_workout": False,
        "is_latenight": True,
        "need_rhythm": False,
    },
    "🏃 健身房衝刺": {
        "mood": 0.85,
        "energy": 0.95,
        "focus": 0.20,
        "is_workout": True,
        "is_latenight": False,
        "need_rhythm": True,
    },
    "🛵 下班騎車兜風": {
        "mood": 0.75,
        "energy": 0.50,
        "focus": 0.15,
        "is_workout": False,
        "is_latenight": False,
        "need_rhythm": False,
    },
    "🌧️ 療癒小低落": {
        "mood": 0.20,
        "energy": 0.25,
        "focus": 0.20,
        "is_workout": False,
        "is_latenight": True,
        "need_rhythm": False,
    },
}


class MoodMLP(nn.Module):
    """與 2_train_model.py 相同的 6 -> 32 -> 16 -> 4 PyTorch MLP 模型。"""

    def __init__(self, input_dim: int = 6, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoodAnalysisOutput(BaseModel):
    reply: str = Field(description="呆萌可愛的機器人安慰與回應文字（繁體中文）")
    vector: list[float] = Field(
        description=(
            "長度為 6 的數值陣列：[mood, energy, focus, is_workout, is_latenight, need_rhythm]。"
            "前 3 項為 0.0~1.0 浮點數；後 3 項為 0 或 1。"
        )
    )


class ClassifiedSongItem(BaseModel):
    title: str = Field(description="歌名")
    artist: str = Field(description="歌手")
    category: int = Field(description="情境類別 0, 1, 2, 或 3")
    valence: float = Field(description="正向度 0.0~1.0")
    energy: float = Field(description="活力度 0.0~1.0")


class BatchSongClassificationOutput(BaseModel):
    songs: list[ClassifiedSongItem]


def get_gemini_api_key() -> str:
    """讀取並檢查 GEMINI_API_KEY，忽略空白與範例佔位字串。"""
    load_dotenv(override=True)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        return ""
    return key


@st.cache_resource
def load_mood_model(model_path: str) -> MoodMLP | None:
    if not os.path.exists(model_path):
        return None
    model = MoodMLP()
    state_dict = torch.load(model_path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_songs_db() -> pd.DataFrame:
    if not os.path.exists(DATA_DB_PATH):
        return pd.DataFrame(columns=["title", "artist", "category", "valence", "energy", "youtube_url"])
    df = pd.read_csv(DATA_DB_PATH)
    if not df.empty:
        df["category"] = df["category"].astype(int)
    return df


def save_songs_db(df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(DATA_DB_PATH), exist_ok=True)
    df.to_csv(DATA_DB_PATH, index=False, encoding="utf-8-sig")


def predict_mood_probabilities(model: MoodMLP, vector: list[float]) -> list[float]:
    x_tensor = torch.tensor([vector], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()
    return [float(p) for p in probs]


def sanitize_vector(raw_vector: list[Any]) -> list[float]:
    """確保推斷向量長度為 6 且數值符合定義範圍。"""
    padded = list(raw_vector[:6]) + [0.5, 0.5, 0.5, 0, 0, 0][len(raw_vector):]
    mood = max(0.0, min(1.0, round(float(padded[0]), 2)))
    energy = max(0.0, min(1.0, round(float(padded[1]), 2)))
    focus = max(0.0, min(1.0, round(float(padded[2]), 2)))
    is_workout = 1 if float(padded[3]) >= 0.5 else 0
    is_latenight = 1 if float(padded[4]) >= 0.5 else 0
    need_rhythm = 1 if float(padded[5]) >= 0.5 else 0
    return [mood, energy, focus, is_workout, is_latenight, need_rhythm]


def _generate_with_gemini_fallback(
    client: genai.Client,
    contents: str,
    config: types.GenerateContentConfig,
):
    """優先使用最新模型，若遇到模型 404 則自動嘗試相容的備援模型。"""
    last_exc: Exception | None = None
    for model_name in GEMINI_FALLBACK_MODELS:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("無法取得可用的 Gemini 模型")


def analyze_user_message_with_gemini(api_key: str, user_text: str) -> tuple[str, list[float]]:
    """呼叫 Gemini Structured Outputs 解析呆萌回覆與 6 維向量。"""
    client = genai.Client(api_key=api_key)
    system_prompt = (
        "你是一位名叫「小呆音 (MochiBot)」的呆萌型情境感知音樂推薦 AI 機器人。"
        "你說話溫柔、療癒、有一點呆呆可愛的語氣，會適度使用顏文字（例如 (・ω・)、(っ´ω`c)、( •̀ ω •́ )✧），"
        "但不要過度誇張。請先用溫暖可愛的口吻安慰或回應使用者，並同時根據使用者描述的情境，"
        "精準推斷出 6 維向量 vector = [mood, energy, focus, is_workout, is_latenight, need_rhythm]：\n"
        "1. mood (0.0~1.0): 心情正向度 (0=極度悲傷崩潰, 0.5=平靜普通, 1=開朗愉悅)\n"
        "2. energy (0.0~1.0): 身心活力指數 (0=疲憊想睡, 0.5=中等平和, 1=精力充沛亢奮)\n"
        "3. focus (0.0~1.0): 專注需求度 (0=背景放鬆放空, 1=需要高度專注讀書或寫程式)\n"
        "4. is_workout (0或1): 是否處於運動/健身/跑步狀態\n"
        "5. is_latenight (0或1): 是否處於深夜/睡前時段\n"
        "6. need_rhythm (0或1): 是否需要強節奏律動感\n"
        "請務必以合法 JSON 回傳，包含 reply 與長度為 6 的 vector。"
    )

    response = _generate_with_gemini_fallback(
        client,
        contents=user_text,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=MoodAnalysisOutput,
            temperature=0.6,
        ),
    )

    data = json.loads(response.text)
    reply = str(data.get("reply", "小呆音收到囉！馬上幫你調好音樂頻道～ (・ω・)"))
    vector = sanitize_vector(data.get("vector", [0.5, 0.5, 0.5, 0, 0, 0]))
    return reply, vector


def _extract_tracks_from_serialized_data(obj: Any, results: list[tuple[str, str]]) -> None:
    """遞迴搜尋 Apple Music serialized-server-data 中的曲目與歌手。"""
    if isinstance(obj, dict):
        title = obj.get("title") or obj.get("name")
        artist = obj.get("artistName")
        if isinstance(title, str) and isinstance(artist, str) and title.strip() and artist.strip():
            if len(title) <= 120 and len(artist) <= 100:
                results.append((title.strip(), artist.strip()))
        for val in obj.values():
            _extract_tracks_from_serialized_data(val, results)
    elif isinstance(obj, list):
        for item in obj:
            _extract_tracks_from_serialized_data(item, results)


def parse_apple_music_playlist(url: str) -> tuple[str, list[tuple[str, str]]]:
    """使用 requests + BeautifulSoup 解析公開 Apple Music 歌單標題與曲目。"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    resp = requests.get(url.strip(), headers=headers, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        playlist_title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        playlist_title = soup.title.string.strip()
    else:
        playlist_title = "Apple Music 匯入歌單"

    tracks: list[tuple[str, str]] = []

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            ld = json.loads(raw)
        except json.JSONDecodeError:
            continue
        items = ld if isinstance(ld, list) else [ld]
        for node in items:
            if not isinstance(node, dict):
                continue
            track_list = node.get("track") or []
            if isinstance(track_list, dict):
                track_list = [track_list]
            for tr in track_list:
                if not isinstance(tr, dict):
                    continue
                t_name = str(tr.get("name", "")).strip()
                by_artist = tr.get("byArtist")
                a_name = ""
                if isinstance(by_artist, dict):
                    a_name = str(by_artist.get("name", "")).strip()
                elif isinstance(by_artist, list) and by_artist:
                    first = by_artist[0]
                    a_name = str(first.get("name", "") if isinstance(first, dict) else first).strip()
                elif isinstance(by_artist, str):
                    a_name = by_artist.strip()
                if t_name:
                    tracks.append((t_name, a_name or "Unknown Artist"))

    if not tracks:
        for row in soup.select(".songs-list-row"):
            song_el = row.select_one(".songs-list-row__song-name")
            artist_el = row.select_one(".songs-list-row__by-line")
            if song_el:
                t_name = song_el.get_text(strip=True)
                a_name = artist_el.get_text(strip=True) if artist_el else "Unknown Artist"
                if t_name:
                    tracks.append((t_name, a_name))

    if not tracks:
        server_script = soup.find("script", id="serialized-server-data")
        if server_script:
            raw_json = server_script.string or server_script.get_text()
            try:
                data = json.loads(raw_json)
                found: list[tuple[str, str]] = []
                _extract_tracks_from_serialized_data(data, found)
                tracks.extend(found)
            except json.JSONDecodeError:
                pass

    if not tracks:
        for meta in soup.find_all("meta", attrs={"name": "music:song"}):
            content = meta.get("content", "").strip()
            if content:
                tracks.append((content, "Apple Music"))

    seen: set[tuple[str, str]] = set()
    unique_tracks: list[tuple[str, str]] = []
    for t, a in tracks:
        key = (t.lower(), a.lower())
        if key not in seen:
            seen.add(key)
            unique_tracks.append((t, a))

    return playlist_title, unique_tracks[:40]


def parse_plain_text_playlist(raw_text: str) -> list[tuple[str, str]]:
    """解析多行「歌名 - 歌手」文字清單。"""
    tracks: list[tuple[str, str]] = []
    for line in raw_text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        cleaned = re.sub(r"^(?:\d+[\.\)、]\s*|[-•*]\s+)", "", cleaned).strip()
        if not cleaned:
            continue
        parts = re.split(r"\s+[-—–/]\s+|\s*-\s*", cleaned, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            tracks.append((parts[0].strip(), parts[1].strip()))
        else:
            tracks.append((cleaned, "Unknown Artist"))
    return tracks


def classify_songs_with_gemini(api_key: str, tracks: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """呼叫 Gemini 批次為歌曲標註 category (0~3)、valence、energy。"""
    client = genai.Client(api_key=api_key)
    song_lines = "\n".join(f"- {t} - {a}" for t, a in tracks)
    prompt = (
        "請幫我把以下歌曲批次分類到 4 種情境歌單之一，並估計每首歌的 valence (0.0~1.0 正向度) "
        "與 energy (0.0~1.0 活力度)：\n"
        "類別定義：\n"
        "0 = 深夜療癒背景音（低活力、抒情治癒、深夜安慰）\n"
        "1 = 高效率做事 / 專注讀書工作（平穩不吵雜、純音樂、輕民謠或節奏舒緩）\n"
        "2 = 正能量 / 正面打氣嗨歌（高心情、高活力、運動或強節奏）\n"
        "3 = 騎車放鬆 / 休息後的輕鬆音樂（中高心情、中等活力、輕鬆愜意）\n\n"
        f"歌曲清單：\n{song_lines}"
    )

    response = _generate_with_gemini_fallback(
        client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchSongClassificationOutput,
            temperature=0.3,
        ),
    )

    data = json.loads(response.text)
    items = data.get("songs", [])
    normalized: list[dict[str, Any]] = []
    for item in items:
        cat = int(item.get("category", 3))
        cat = max(0, min(3, cat))
        val = max(0.0, min(1.0, round(float(item.get("valence", 0.5)), 2)))
        ene = max(0.0, min(1.0, round(float(item.get("energy", 0.5)), 2)))
        normalized.append(
            {
                "title": str(item.get("title", "")).strip(),
                "artist": str(item.get("artist", "")).strip() or "Unknown Artist",
                "category": cat,
                "valence": val,
                "energy": ene,
            }
        )
    return normalized


def find_youtube_url(title: str, artist: str) -> str:
    """使用 yt_dlp 搜尋最匹配的 YouTube 影片連結，若失敗則改用網頁搜尋解析。"""
    query = f"{title} {artist}".strip()
    if yt_dlp is not None:
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"ytsearch1:{query}", download=False)
                entries = info.get("entries") if isinstance(info, dict) else None
                if entries:
                    first = entries[0]
                    video_id = first.get("id")
                    webpage_url = first.get("url") or first.get("webpage_url")
                    if video_id and len(str(video_id)) == 11:
                        return f"https://www.youtube.com/watch?v={video_id}"
                    if isinstance(webpage_url, str) and webpage_url.startswith("http"):
                        return webpage_url
        except Exception:
            pass

    try:
        resp = requests.get(
            "https://www.youtube.com/results",
            params={"search_query": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        match = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', resp.text)
        if match:
            return f"https://www.youtube.com/watch?v={match.group(1)}"
    except Exception:
        pass

    return ""


def get_initial_messages() -> list[dict[str, str]]:
    return [
        {
            "role": "assistant",
            "content": (
                "哈囉～我是小呆音 (・ω・)ﾉ 🎧\n"
                "不管今天發生什麼事，都可以跟我說喔！告訴我你現在的心情或正在做什麼，"
                "我會幫你感應情境、調好右邊的六維小儀表板，再放好聽的歌陪你～"
            ),
        }
    ]


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "mood_slider": 0.60,
        "energy_slider": 0.50,
        "focus_slider": 0.30,
        "workout_toggle": False,
        "latenight_toggle": False,
        "rhythm_toggle": False,
        "dark_mode": False,
        "active_preset": None,
        "messages": get_initial_messages(),
        "current_pred_class": None,
        "recommended_songs": [],
        "preview_song": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_name: str) -> None:
    """套用一鍵情境預設數值至 6 維滑桿與開關。"""
    preset = QUICK_PRESETS[preset_name]
    st.session_state["mood_slider"] = preset["mood"]
    st.session_state["energy_slider"] = preset["energy"]
    st.session_state["focus_slider"] = preset["focus"]
    st.session_state["workout_toggle"] = preset["is_workout"]
    st.session_state["latenight_toggle"] = preset["is_latenight"]
    st.session_state["rhythm_toggle"] = preset["need_rhythm"]
    st.session_state["active_preset"] = preset_name
    st.session_state["recommended_songs"] = []


def clear_chat_history() -> None:
    st.session_state["messages"] = get_initial_messages()


def pick_songs_for_category(df: pd.DataFrame, category: int, n: int = 3) -> list[dict[str, Any]]:
    subset = df[df["category"] == category]
    if subset.empty:
        return []
    sample_n = min(n, len(subset))
    sampled = subset.sample(n=sample_n)
    return sampled.to_dict(orient="records")


def build_mood_radar_chart(vector: list[float], dark_mode: bool) -> go.Figure:
    """建立即時 6 維情緒雷達圖（透明背景、治癒系淺紫/柔和配色）。"""
    labels = ["心情", "活力", "專注", "運動", "深夜", "律動"]
    values = [float(v) for v in vector]

    # 閉合多邊形
    closed_labels = labels + [labels[0]]
    closed_values = values + [values[0]]

    text_color = "#ECE7FA" if dark_mode else "#2D2A3E"
    grid_color = "rgba(210, 198, 245, 0.22)" if dark_mode else "rgba(124, 93, 250, 0.16)"
    line_color = "#9F87FF" if dark_mode else "#7C5DFA"
    fill_color = "rgba(159, 135, 255, 0.28)" if dark_mode else "rgba(124, 93, 250, 0.22)"

    fig = go.Figure(
        data=go.Scatterpolar(
            r=closed_values,
            theta=closed_labels,
            fill="toself",
            fillcolor=fill_color,
            line=dict(color=line_color, width=2.5),
            marker=dict(size=6, color=line_color),
            hovertemplate="%{theta}: %{r:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 1.05],
                tickvals=[0.25, 0.5, 0.75, 1.0],
                showticklabels=False,
                gridcolor=grid_color,
                linecolor="rgba(0,0,0,0)",
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color=text_color),
                gridcolor=grid_color,
                linecolor=grid_color,
            ),
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=34, r=34, t=24, b=24),
        height=235,
    )
    return fig


def inject_cute_styles(dark_mode: bool) -> None:
    if dark_mode:
        app_bg = "linear-gradient(155deg, #171422 0%, #201B2E 52%, #261F38 100%)"
        text_color = "#F2EEFA"
        subtext_color = "#C3B9DA"
        card_bg = "#252036"
        card_border = "#3C3556"
        card_shadow = "0 10px 26px rgba(8, 6, 16, 0.42)"
        banner_bg = "linear-gradient(135deg, #2D233D 0%, #232A42 100%)"
        banner_border = "#453A63"
        chat_bg = "rgba(44, 38, 66, 0.90)"
        sidebar_bg = "#1D192B"
        input_bg = "#2D2742"
        pill_bg = "#302A47"
        pill_border = "#4B4170"
        pill_hover = "#3D355C"
        code_bg = "rgba(159, 135, 255, 0.22)"
        code_fg = "#EDE7FF"
        progress_track = "rgba(255, 255, 255, 0.12)"
        toggle_off_bg = "#4A4168"
    else:
        # 溫柔護眼暖調漸層（暖奶油米 -> 淺粉櫻 -> 淺薰衣草紫）
        app_bg = "linear-gradient(155deg, #FFF7EE 0%, #FAF1F4 48%, #F4F1FA 100%)"
        text_color = "#2D2A3E"
        subtext_color = "#68607F"
        card_bg = "#FFFFFF"
        card_border = "#ECE7F6"
        card_shadow = "0 8px 24px rgba(105, 88, 155, 0.08)"
        banner_bg = "linear-gradient(135deg, #FFF0E5 0%, #F4ECFF 100%)"
        banner_border = "#F2D8E6"
        chat_bg = "rgba(255, 252, 248, 0.95)"
        sidebar_bg = "#FFF9F4"
        input_bg = "#FFFFFF"
        pill_bg = "#F7F4FF"
        pill_border = "#DDD5FA"
        pill_hover = "#EAE3FF"
        code_bg = "#F1ECFF"
        code_fg = "#5438B8"
        progress_track = "rgba(124, 93, 250, 0.14)"
        toggle_off_bg = "#DCD6EC"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {app_bg};
            color: {text_color};
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {{
            color: {text_color} !important;
        }}
        [data-testid="stSidebar"] {{
            background: {sidebar_bg};
            color: {text_color};
        }}
        .stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {text_color};
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {subtext_color} !important;
        }}
        /* 行內 code 標籤高對比美化（例如歌庫統計數字） */
        .stApp code, [data-testid="stSidebar"] code {{
            background-color: {code_bg} !important;
            color: {code_fg} !important;
            border-radius: 6px;
            padding: 2px 7px;
            font-weight: 600;
        }}
        /* 圓角陰影卡片容器（套用至 border=True 的 st.container） */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {card_bg};
            border: 1px solid {card_border} !important;
            border-radius: 16px !important;
            box-shadow: {card_shadow};
            padding: 6px 8px;
        }}
        /* 頂部呆萌橫幅 */
        .bot-banner {{
            background: {banner_bg};
            border: 1.5px solid {banner_border};
            border-radius: 20px;
            padding: 18px 24px;
            margin-bottom: 16px;
            box-shadow: {card_shadow};
        }}
        .bot-banner h1 {{
            margin: 0;
            font-size: 1.78rem;
            color: {text_color} !important;
        }}
        .bot-banner p {{
            margin: 6px 0 0 0;
            color: {subtext_color} !important;
            font-size: 0.98rem;
        }}
        /* 聊天氣泡高對比樣式 */
        [data-testid="stChatMessage"] {{
            background-color: {chat_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 10px 14px;
            color: {text_color};
        }}
        [data-testid="stChatMessage"] p, [data-testid="stChatMessage"] span {{
            color: {text_color} !important;
        }}
        /* 聊天輸入框外框與內文完整日夜適配 */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div {{
            background-color: {input_bg} !important;
            border: 1px solid {card_border} !important;
            border-radius: 16px !important;
            color: {text_color} !important;
        }}
        [data-testid="stChatInputTextArea"] {{
            background-color: transparent !important;
            color: {text_color} !important;
        }}
        [data-testid="stChatInputTextArea"]::placeholder {{
            color: {subtext_color} !important;
            opacity: 0.88 !important;
        }}
        [data-testid="stChatInputSubmitButton"] {{
            background-color: {pill_bg} !important;
            border: 1px solid {pill_border} !important;
            border-radius: 10px !important;
            color: {text_color} !important;
        }}
        [data-testid="stChatInputSubmitButton"] svg {{
            fill: {text_color} !important;
            color: {text_color} !important;
        }}
        /* 膠囊按鈕樣式（含 secondary 按鈕高對比修正） */
        div.stButton > button,
        button[data-testid="stBaseButton-secondary"] {{
            border-radius: 999px !important;
            border: 1px solid {pill_border} !important;
            background-color: {pill_bg} !important;
            color: {text_color} !important;
            font-weight: 600;
            transition: all 0.18s ease;
        }}
        div.stButton > button p,
        div.stButton > button span,
        button[data-testid="stBaseButton-secondary"] p,
        button[data-testid="stBaseButton-secondary"] span {{
            color: {text_color} !important;
        }}
        div.stButton > button:hover,
        button[data-testid="stBaseButton-secondary"]:hover {{
            background-color: {pill_hover} !important;
            border-color: #7C5DFA !important;
            transform: translateY(-1px);
        }}
        div.stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {{
            background: linear-gradient(135deg, #7C5DFA 0%, #9A7BFF 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
        }}
        div.stButton > button[kind="primary"] p,
        div.stButton > button[kind="primary"] span,
        button[data-testid="stBaseButton-primary"] p,
        button[data-testid="stBaseButton-primary"] span {{
            color: #FFFFFF !important;
        }}
        /* 滑桿軌道與拇指點美化 */
        [data-testid="stSlider"] [role="slider"] {{
            background-color: #7C5DFA !important;
            border: 2px solid #FFFFFF !important;
            box-shadow: 0 2px 8px rgba(124, 93, 250, 0.45);
        }}
        [data-testid="stSlider"] div[data-baseweb="slider"] > div > div {{
            background: linear-gradient(90deg, #B7A5FF 0%, #7C5DFA 100%) !important;
        }}
        /* 開關樣式 */
        [data-testid="stToggle"] label > div:first-child {{
            background-color: {toggle_off_bg} !important;
        }}
        [data-testid="stToggle"] input:checked + div {{
            background-color: #7C5DFA !important;
        }}
        /* 進度條自訂樣式（避免受 Streamlit 內部 DOM 結構影響） */
        .prob-row-meta {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.86rem;
            margin-bottom: 4px;
            color: {text_color};
        }}
        .prob-track {{
            width: 100%;
            height: 11px;
            border-radius: 999px;
            background-color: {progress_track};
            overflow: hidden;
            margin-bottom: 10px;
        }}
        .prob-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.25s ease;
        }}
        /* Expander 折疊區塊與下拉/文字輸入框日夜適配 */
        [data-testid="stExpander"] details {{
            background-color: {card_bg} !important;
            border: 1px solid {card_border} !important;
            border-radius: 16px !important;
            color: {text_color} !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary svg {{
            color: {text_color} !important;
        }}
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div,
        textarea, input {{
            background-color: {input_bg} !important;
            border-color: {card_border} !important;
            color: {text_color} !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg {{
            color: {text_color} !important;
        }}
        [data-baseweb="popover"] > div,
        [data-baseweb="popover"] ul,
        [role="listbox"],
        [role="option"] {{
            background-color: {card_bg} !important;
            color: {text_color} !important;
        }}
        [role="option"]:hover {{
            background-color: {pill_hover} !important;
        }}
        textarea::placeholder, input::placeholder {{
            color: {subtext_color} !important;
            opacity: 0.85 !important;
        }}
        /* 推薦分類卡片與歌曲卡片 */
        .category-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-left: 6px solid #7C5DFA;
            border-radius: 14px;
            padding: 13px 16px;
            margin: 10px 0 6px 0;
            box-shadow: {card_shadow};
        }}
        .song-card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 16px;
            padding: 14px 16px 10px 16px;
            margin-bottom: 10px;
            box-shadow: {card_shadow};
        }}
        .song-title {{
            font-size: 1.06rem;
            font-weight: 700;
            color: {text_color};
            margin-bottom: 3px;
        }}
        .song-meta {{
            font-size: 0.87rem;
            color: {subtext_color};
        }}
        .library-row {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(api_key: str) -> None:
    with st.sidebar:
        st.header("🎵 匯入我的 Apple Music / 自訂歌單")
        st.caption("把你喜歡的歌交給小呆音，AI 會自動幫你分類並找好 YouTube 播放連結喔！(ﾉ>ω<)ﾉ")

        playlist_input = st.text_area(
            "貼上 Apple Music 公開歌單網址 或 多行「歌名 - 歌手」清單",
            height=175,
            placeholder=(
                "方式 1（網址）：\nhttps://music.apple.com/tw/playlist/...\n\n"
                "方式 2（純文字，一行一首）：\n晴天 - 周杰倫\nFix You - Coldplay\n小幸運 - 田馥甄"
            ),
        )

        if st.button("✨ AI 自動分類並匯入歌庫", width="stretch", type="primary"):
            if not api_key:
                st.warning("尚未設定 GEMINI_API_KEY！請先在專案根目錄的 `.env` 填入 API Key 才能使用 AI 自動分類匯入喔 (´･ω･`)")
                return

            raw = playlist_input.strip()
            if not raw:
                st.warning("請先貼上 Apple Music 公開歌單連結，或輸入「歌名 - 歌手」清單！")
                return

            tracks: list[tuple[str, str]] = []
            playlist_name = "自訂文字歌單"

            with st.spinner("小呆音正在努力讀歌單中... (・ω・)φ"):
                if raw.startswith("http://") or raw.startswith("https://"):
                    try:
                        playlist_name, tracks = parse_apple_music_playlist(raw)
                        if not tracks:
                            st.error("有連上網頁，但沒有抓到曲目列表 (可能是私人歌單或網頁結構較特別)，建議改貼「歌名 - 歌手」文字清單試試！")
                            return
                        st.info(f"成功讀取歌單《{playlist_name}》，共找到 {len(tracks)} 首曲目！")
                    except Exception as exc:
                        st.error(f"讀取 Apple Music 連結失敗：{exc}")
                        return
                else:
                    tracks = parse_plain_text_playlist(raw)
                    if not tracks:
                        st.warning("沒有解析到有效的歌曲列，請確認格式為「歌名 - 歌手」。")
                        return

            with st.spinner(f"正在請 Gemini 分析 {len(tracks)} 首歌的情境並搜尋 YouTube..."):
                try:
                    classified = classify_songs_with_gemini(api_key, tracks)
                except Exception as exc:
                    st.error(f"Gemini 分類失敗：{exc}")
                    return

                existing_df = load_songs_db()
                existing_keys = {
                    (str(r["title"]).strip().lower(), str(r["artist"]).strip().lower())
                    for _, r in existing_df.iterrows()
                }

                new_rows: list[dict[str, Any]] = []
                skipped_no_yt = 0
                skipped_dup = 0

                progress_bar = st.progress(0.0)
                total = max(len(classified), 1)
                for idx, item in enumerate(classified):
                    key = (item["title"].lower(), item["artist"].lower())
                    if key in existing_keys:
                        skipped_dup += 1
                        progress_bar.progress((idx + 1) / total)
                        continue

                    yt_url = find_youtube_url(item["title"], item["artist"])
                    if not yt_url:
                        skipped_no_yt += 1
                        progress_bar.progress((idx + 1) / total)
                        continue

                    existing_keys.add(key)
                    new_rows.append(
                        {
                            "title": item["title"],
                            "artist": item["artist"],
                            "category": item["category"],
                            "valence": item["valence"],
                            "energy": item["energy"],
                            "youtube_url": yt_url,
                        }
                    )
                    progress_bar.progress((idx + 1) / total)

                if new_rows:
                    new_df = pd.DataFrame(new_rows)
                    updated_df = pd.concat([existing_df, new_df], ignore_index=True)
                    save_songs_db(updated_df)
                    st.success(
                        f"叮咚！成功匯入 {len(new_rows)} 首新歌到《{playlist_name}》歌庫囉！"
                        + (f"（略過重複 {skipped_dup} 首" if skipped_dup else "")
                        + (f"、未找到影片 {skipped_no_yt} 首" if skipped_no_yt else "")
                        + ("）" if (skipped_dup or skipped_no_yt) else "")
                    )
                    st.session_state["recommended_songs"] = []
                else:
                    st.info(f"沒有新增歌曲（重複 {skipped_dup} 首、找不到 YouTube 連結 {skipped_no_yt} 首）。")

        st.divider()
        db_df = load_songs_db()
        st.markdown(f"**📦 目前歌庫總數：** `{len(db_df)}` 首")
        if not db_df.empty:
            counts = db_df["category"].value_counts().to_dict()
            for cid in range(4):
                st.caption(f"{CATEGORY_INFO[cid]['name']}：`{counts.get(cid, 0)}` 首")


def render_song_library_section(songs_df: pd.DataFrame) -> None:
    """渲染「📖 瀏覽完整歌庫」區塊，支援分類篩選、修改分類、關鍵字搜尋、試聽與刪除。"""
    st.divider()
    with st.expander(f"📖 瀏覽完整歌庫（共 {len(songs_df)} 首 · 篩選、改分類、試聽與刪除）", expanded=False):
        if songs_df.empty:
            st.info("目前歌庫沒有歌曲，請先執行 `python 1_generate_data.py` 或從左側邊欄匯入歌曲。")
            return

        filter_col1, filter_col2 = st.columns([1.2, 1.5])
        with filter_col1:
            filter_options = ["全部類別"] + [CATEGORY_INFO[i]["name"] for i in range(4)]
            selected_filter = st.selectbox("依情境分類篩選", filter_options, key="lib_cat_filter")
        with filter_col2:
            search_kw = st.text_input("搜尋歌名或歌手", placeholder="輸入關鍵字過濾...", key="lib_search_kw")

        filtered_df = songs_df.copy()
        if selected_filter != "全部類別":
            target_cat = next(cid for cid, info in CATEGORY_INFO.items() if info["name"] == selected_filter)
            filtered_df = filtered_df[filtered_df["category"] == target_cat]

        if search_kw.strip():
            kw = search_kw.strip().lower()
            mask = (
                filtered_df["title"].astype(str).str.lower().str.contains(kw, na=False)
                | filtered_df["artist"].astype(str).str.lower().str.contains(kw, na=False)
            )
            filtered_df = filtered_df[mask]

        st.caption(f"🔍 目前篩選結果：共 `{len(filtered_df)}` 首歌曲（可直接於右側下拉選單修改分類）")

        # 試聽播放器（僅在點擊試聽後出現）
        preview = st.session_state.get("preview_song")
        if preview:
            p_col1, p_col2 = st.columns([5, 1])
            with p_col1:
                st.markdown(f"**🎧 正在試聽：{preview['title']} — {preview['artist']}**")
            with p_col2:
                if st.button("✖️ 關閉試聽", key="close_preview_btn", width="stretch"):
                    st.session_state["preview_song"] = None
                    st.rerun()
            if preview.get("youtube_url"):
                st.video(preview["youtube_url"])

        if filtered_df.empty:
            st.warning("找不到符合條件的歌曲～")
            return

        cat_options = [0, 1, 2, 3]
        cat_display = {
            0: "🌙 深夜療癒",
            1: "📚 專注讀書工作",
            2: "⚡ 正能量打氣嗨歌",
            3: "🛵 騎車放鬆",
        }

        with st.container(height=380):
            for row_idx, row in filtered_df.iterrows():
                cat_id = int(row["category"])
                title = str(row["title"])
                artist = str(row["artist"])
                valence = float(row["valence"])
                energy = float(row["energy"])
                yt_url = str(row.get("youtube_url", "")).strip()
                row_uid = f"{row_idx}_{title}_{artist}"

                c_info, c_cat, c_play, c_del = st.columns([3.0, 1.5, 0.85, 0.85], vertical_alignment="center")
                with c_info:
                    st.markdown(
                        f"**🎵 {title}** — {artist}  \n"
                        f"<span style='font-size:0.83rem; opacity:0.82;'>"
                        f"正向度 `{valence:.2f}` · 活力度 `{energy:.2f}`"
                        f"</span>",
                        unsafe_allow_html=True,
                    )
                with c_cat:
                    new_cat = st.selectbox(
                        "修改分類",
                        options=cat_options,
                        index=cat_options.index(cat_id) if cat_id in cat_options else 0,
                        format_func=lambda cid: cat_display[cid],
                        key=f"lib_cat_{row_uid}",
                        label_visibility="collapsed",
                    )
                    if int(new_cat) != cat_id:
                        updated_df = songs_df.copy()
                        updated_df.at[row_idx, "category"] = int(new_cat)
                        save_songs_db(updated_df)
                        st.session_state["recommended_songs"] = []
                        st.toast(f"已將「{title}」分類更新為「{cat_display[int(new_cat)]}」")
                        st.rerun()
                with c_play:
                    if st.button("▶️ 試聽", key=f"lib_play_{row_uid}", width="stretch", disabled=not yt_url):
                        st.session_state["preview_song"] = {
                            "title": title,
                            "artist": artist,
                            "youtube_url": yt_url,
                        }
                        st.rerun()
                with c_del:
                    if st.button("🗑️ 刪除", key=f"lib_del_{row_uid}", width="stretch"):
                        updated_df = songs_df.drop(index=row_idx).reset_index(drop=True)
                        save_songs_db(updated_df)
                        st.session_state["recommended_songs"] = []
                        if preview and preview.get("title") == title and preview.get("artist") == artist:
                            st.session_state["preview_song"] = None
                        st.toast(f"已從歌庫刪除「{title} - {artist}」")
                        st.rerun()


def _submit_chat_prompt(api_key: str, prompt_text: str) -> None:
    """送出聊天訊息至 Gemini，更新對話與 6 維控制項狀態。"""
    st.session_state["messages"].append({"role": "user", "content": prompt_text})
    try:
        with st.spinner("小呆音正在歪頭感應你的心情電波... (・ω・)⚡"):
            bot_reply, vec = analyze_user_message_with_gemini(api_key, prompt_text)

        st.session_state["mood_slider"] = float(vec[0])
        st.session_state["energy_slider"] = float(vec[1])
        st.session_state["focus_slider"] = float(vec[2])
        st.session_state["workout_toggle"] = bool(vec[3])
        st.session_state["latenight_toggle"] = bool(vec[4])
        st.session_state["rhythm_toggle"] = bool(vec[5])
        st.session_state["active_preset"] = None
        st.session_state["recommended_songs"] = []

        vec_summary = (
            f"\n\n✨ *小呆音幫你感應到的數值：`心情 {vec[0]:.2f}` · `活力 {vec[1]:.2f}` · "
            f"`專注 {vec[2]:.2f}` · `運動 {vec[3]}` · `深夜 {vec[4]}` · `律動 {vec[5]}`*"
        )
        st.session_state["messages"].append(
            {"role": "assistant", "content": bot_reply + vec_summary}
        )
    except Exception as exc:
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": f"嗚哇…我的小天線剛剛卡住了 (´；ω；｀) 錯誤訊息：{exc}",
            }
        )
    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="呆萌心情點歌機 | Mood Music Bot",
        page_icon="🎧",
        layout="wide",
    )
    init_session_state()

    # 頂部橫幅 + 日間/夜間模式切換開關
    banner_col, theme_col = st.columns([6.2, 1.3], vertical_alignment="center")
    with theme_col:
        dark_mode = st.toggle("🌙 夜間模式", key="dark_mode", help="切換溫柔日間暖色調 / 夜間護眼深色模式")

    inject_cute_styles(dark_mode)

    with banner_col:
        st.markdown(
            """
            <div class="bot-banner">
                <h1>🤖 呆萌型情境感知音樂推薦 AI 機器人 · 小呆音</h1>
                <p>跟我說說你的心情、狀態或正在做的事，PyTorch 小腦袋 + Gemini 靈魂感應器會馬上為你端出剛好的好歌！(っ´ω`c) ♪</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    api_key = get_gemini_api_key()
    model = load_mood_model(MODEL_PATH)

    render_sidebar(api_key)

    if model is None:
        st.error(
            f"找不到 PyTorch 模型權重 `{MODEL_PATH}`！請先在終端機依序執行：\n"
            "`python 1_generate_data.py` 與 `python 2_train_model.py`"
        )
        return

    # ==========================================================
    # 主面板：左方 AI 呆萌聊天室 + 右方治癒系手動情境微調卡片
    # ==========================================================
    left_col, right_col = st.columns([1.0, 1.25], gap="large")

    with left_col:
        with st.container(border=True):
            chat_hdr, clear_hdr = st.columns([3.5, 1.2], vertical_alignment="center")
            with chat_hdr:
                st.subheader("💬 AI 呆萌聊天室")
            with clear_hdr:
                st.button("🧹 清空", on_click=clear_chat_history, width="stretch", help="清除聊天室畫面紀錄")

            if not api_key:
                st.info(
                    "💡 溫馨提示：目前尚未偵測到 `GEMINI_API_KEY`（請打開 `.env` 填入並重新整理頁面）。\n\n"
                    "不過別擔心～右邊的 **一鍵情境預設**、**手動微調** 與 **PyTorch 即時推薦** 依然可以 100% 獨立運作喔！(・ω・)b"
                )

            chat_container = st.container(height=470)
            with chat_container:
                for msg in st.session_state["messages"]:
                    avatar = "🤖" if msg["role"] == "assistant" else "🧑"
                    with st.chat_message(msg["role"], avatar=avatar):
                        st.write(msg["content"])

            # 快速範例提問膠囊（有設定 API Key 時可一鍵發話）
            starter_prompts = [
                ("💻 寫扣好崩潰", "今天寫程式寫到快崩潰，想聽點治癒的"),
                ("☕ 午後想放空", "剛忙完想休息一下，來點輕鬆舒服的歌"),
                ("🔥 去夜跑衝刺", "準備去健身房夜跑爆汗，需要超燃節奏！"),
            ]
            st.caption("💬 不知道說什麼嗎？試試一鍵點選範例對話：")
            chip_cols = st.columns(3, gap="small")
            selected_chip_prompt = ""
            for col, (chip_label, chip_text) in zip(chip_cols, starter_prompts):
                with col:
                    if st.button(
                        chip_label,
                        key=f"chip_{chip_label}",
                        width="stretch",
                        disabled=not bool(api_key),
                    ):
                        selected_chip_prompt = chip_text

            user_prompt = st.chat_input(
                "告訴小呆音你現在的狀態（例：今天寫程式寫到快崩潰，想聽點治癒的）...",
                disabled=not bool(api_key),
            )

            final_prompt = selected_chip_prompt or (user_prompt or "")
            if final_prompt and api_key:
                _submit_chat_prompt(api_key, final_prompt)

    with right_col:
        with st.container(border=True):
            st.subheader("🎛️ 情境心情調色盤")
            st.caption("點選下方一鍵情境快速切換，或自由微調 6 維心情與狀態～")

            # 一鍵情境預設膠囊按鈕 (Quick Presets)
            preset_cols = st.columns(4, gap="small")
            for col, preset_name in zip(preset_cols, QUICK_PRESETS.keys()):
                with col:
                    is_active = st.session_state.get("active_preset") == preset_name
                    st.button(
                        preset_name,
                        key=f"preset_{preset_name}",
                        on_click=apply_preset,
                        args=(preset_name,),
                        type="primary" if is_active else "secondary",
                        width="stretch",
                    )

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

            # 滑桿與狀態開關
            ctrl_left, ctrl_right = st.columns([1.15, 0.95], gap="medium")
            with ctrl_left:
                mood = st.slider(
                    "😊 心情正向度",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key="mood_slider",
                    help="0.0 = 極度悲傷低落，1.0 = 開朗愉悅",
                )
                energy = st.slider(
                    "⚡ 身心活力指數",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key="energy_slider",
                    help="0.0 = 平靜想睡，1.0 = 精力充沛",
                )
                focus = st.slider(
                    "🎯 專注需求度",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key="focus_slider",
                    help="0.0 = 背景放鬆，1.0 = 高度專注讀書或工作",
                )

            with ctrl_right:
                st.markdown("**🧩 目前生活狀態**")
                is_workout = 1 if st.toggle("🏃 正在運動狀態", key="workout_toggle") else 0
                is_latenight = 1 if st.toggle("🌃 現在是深夜時段", key="latenight_toggle") else 0
                need_rhythm = 1 if st.toggle("🥁 需要節奏律動感", key="rhythm_toggle") else 0

                current_vector = [mood, energy, focus, is_workout, is_latenight, need_rhythm]
                # 即時 6 維情緒雷達圖
                radar_fig = build_mood_radar_chart(current_vector, dark_mode)
                st.plotly_chart(radar_fig, width="stretch", config={"displayModeBar": False})

            probs = predict_mood_probabilities(model, current_vector)
            pred_class = int(max(range(4), key=lambda i: probs[i]))

            st.markdown("#### 🧠 PyTorch AI 情境感應分布")
            for cid in range(4):
                info = CATEGORY_INFO[cid]
                prob_pct = max(0.0, min(100.0, probs[cid] * 100.0))
                is_winner = cid == pred_class
                prefix = "👑 " if is_winner else ""
                bar_color = info["color"] if is_winner else "#9B87F5"
                weight_style = "700" if is_winner else "500"
                st.markdown(
                    f"""
                    <div class="prob-row-meta">
                        <span style="font-weight: {weight_style};">{prefix}{info['name']}</span>
                        <span style="font-weight: {weight_style};">{prob_pct:.1f}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill" style="width: {prob_pct:.1f}%; background: {bar_color};"></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            pred_info = CATEGORY_INFO[pred_class]
            st.markdown(
                f"""
                <div class="category-card" style="border-left-color: {pred_info['color']};">
                    <div style="font-size: 1.06rem; font-weight: 700;">
                        目前推薦情境：{pred_info['name']}（信心度 {probs[pred_class]*100:.1f}%）
                    </div>
                    <div style="font-size: 0.91rem; opacity: 0.85; margin-top: 4px;">
                        {pred_info['desc']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ==========================================================
    # 歌單推薦與「網頁內嵌完整播放」
    # ==========================================================
    st.divider()
    header_col, btn_col = st.columns([4, 1], vertical_alignment="center")
    with header_col:
        st.subheader(f"🎧 小呆音精選推薦：{CATEGORY_INFO[pred_class]['name']}")
    with btn_col:
        refresh_clicked = st.button("🔄 換一批", width="stretch")

    songs_df = load_songs_db()
    if not songs_df.empty:
        if (
            refresh_clicked
            or st.session_state["current_pred_class"] != pred_class
            or not st.session_state["recommended_songs"]
        ):
            st.session_state["current_pred_class"] = pred_class
            st.session_state["recommended_songs"] = pick_songs_for_category(songs_df, pred_class, n=3)

        picked = st.session_state["recommended_songs"]
        if picked:
            song_cols = st.columns(len(picked), gap="medium")
            for col, song in zip(song_cols, picked):
                with col:
                    st.markdown(
                        f"""
                        <div class="song-card">
                            <div class="song-title">🎵 {song['title']}</div>
                            <div class="song-meta">
                                🎤 {song['artist']} &nbsp;|&nbsp;
                                正向度 `{float(song['valence']):.2f}` · 活力度 `{float(song['energy']):.2f}`
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    yt_url = str(song.get("youtube_url", "")).strip()
                    if yt_url:
                        st.video(yt_url)
                    else:
                        st.caption("此歌曲暫無 YouTube 連結")
        else:
            st.info("這個分類暫時還沒有歌曲，快從側邊欄匯入幾首你喜歡的歌吧～")
    else:
        st.warning(f"歌庫 `{DATA_DB_PATH}` 目前是空的，請先執行 `python 1_generate_data.py` 或從左側邊欄匯入歌單。")

    # ==========================================================
    # 「📖 瀏覽完整歌庫」區塊（篩選、試聽、刪除）
    # ==========================================================
    render_song_library_section(songs_df)


if __name__ == "__main__":
    main()
