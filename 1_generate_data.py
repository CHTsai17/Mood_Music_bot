import os
import numpy as np
import pandas as pd


DATA_DIR = "data"
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_data.csv")
SONGS_DB_PATH = os.path.join(DATA_DIR, "songs_db.csv")


def assign_label(
    mood: float,
    energy: float,
    focus: float,
    is_workout: int,
    is_latenight: int,
    need_rhythm: int,
) -> int:
    """依據直覺情境規則 (if-else) 將 6 維向量對應至 0~3 類別。"""
    # 2: 正能量 / 正面打氣嗨歌（高心情、高活力、運動或需要強節奏）
    if is_workout == 1 and energy >= 0.45:
        return 2
    if energy >= 0.72 and (mood >= 0.48 or need_rhythm == 1) and focus < 0.72:
        return 2
    if mood >= 0.72 and energy >= 0.55 and need_rhythm == 1 and focus < 0.65:
        return 2

    # 1: 高效率做事 / 專注讀書工作（高專注度、平穩不吵雜）
    if focus >= 0.65 and is_workout == 0 and energy <= 0.78:
        return 1
    if focus >= 0.55 and need_rhythm == 0 and 0.25 <= energy <= 0.65 and is_latenight == 0:
        return 1

    # 0: 深夜療癒背景音（低活力、深夜或低落安慰）
    if mood <= 0.38 and energy <= 0.60:
        return 0
    if is_latenight == 1 and energy <= 0.55:
        return 0
    if energy <= 0.32:
        return 0

    # 3: 騎車放鬆 / 休息後的輕鬆音樂（中高心情、中等活力、輕鬆愜意）
    return 3


def generate_train_data(total_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """使用 NumPy 生成樣本均衡（每類 500 筆，共 2,000 筆）的 6 維特徵訓練資料。"""
    rng = np.random.default_rng(seed)
    per_class = total_samples // 4
    buckets: dict[int, list[dict[str, float | int]]] = {0: [], 1: [], 2: [], 3: []}

    while any(len(buckets[c]) < per_class for c in range(4)):
        mood = round(float(rng.uniform(0.0, 1.0)), 4)
        energy = round(float(rng.uniform(0.0, 1.0)), 4)
        focus = round(float(rng.uniform(0.0, 1.0)), 4)
        is_workout = int(rng.integers(0, 2))
        is_latenight = int(rng.integers(0, 2))
        need_rhythm = int(rng.integers(0, 2))

        label = assign_label(mood, energy, focus, is_workout, is_latenight, need_rhythm)
        if len(buckets[label]) < per_class:
            buckets[label].append(
                {
                    "mood": mood,
                    "energy": energy,
                    "focus": focus,
                    "is_workout": is_workout,
                    "is_latenight": is_latenight,
                    "need_rhythm": need_rhythm,
                    "label": label,
                }
            )

    rows = buckets[0] + buckets[1] + buckets[2] + buckets[3]
    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def build_initial_songs_db() -> pd.DataFrame:
    """初始化 32 首精選經典華語與歐美歌庫（每類別各 8 首：4 華語 + 4 歐美）。"""
    songs = [
        # 類別 0: 深夜療癒背景音 (4 華語 + 4 歐美)
        ("安靜", "周杰倫 Jay Chou", 0, 0.25, 0.25, "https://www.youtube.com/watch?v=1hI-7vj2FhE"),
        ("十年", "陳奕迅 Eason Chan", 0, 0.28, 0.30, "https://www.youtube.com/watch?v=5EWIh3msNdU"),
        ("刻在我心底的名字", "盧廣仲 Crowd Lu", 0, 0.32, 0.30, "https://www.youtube.com/watch?v=2sX45Oyd1n0"),
        ("披星戴月的想你", "告五人 Accusefive", 0, 0.35, 0.35, "https://www.youtube.com/watch?v=VpwAq7hiij0"),
        ("Someone Like You", "Adele", 0, 0.22, 0.30, "https://www.youtube.com/watch?v=hLQl3WQQoQ0"),
        ("Fix You", "Coldplay", 0, 0.30, 0.38, "https://www.youtube.com/watch?v=k4V3Mo61fJM"),
        ("lovely", "Billie Eilish & Khalid", 0, 0.20, 0.28, "https://www.youtube.com/watch?v=V1Pl8CzNzCw"),
        ("Someone You Loved", "Lewis Capaldi", 0, 0.25, 0.35, "https://www.youtube.com/watch?v=zABLecsR5UE"),

        # 類別 1: 高效率做事 / 專注讀書工作 (4 華語 + 4 歐美/純音樂)
        ("旅行的意義", "陳綺貞 Cheer Chen", 1, 0.55, 0.40, "https://www.youtube.com/watch?v=tv95k0zqnaA"),
        ("魚仔", "盧廣仲 Crowd Lu", 1, 0.58, 0.42, "https://www.youtube.com/watch?v=ybfWYpYhTQQ"),
        ("慢慢喜歡你", "莫文蔚 Karen Mok", 1, 0.65, 0.40, "https://www.youtube.com/watch?v=kqqraGvoqVs"),
        ("Secret (不能說的秘密 鋼琴版)", "周杰倫 Jay Chou", 1, 0.50, 0.45, "https://www.youtube.com/watch?v=HtT_F5IQUEY"),
        ("River Flows in You", "Yiruma", 1, 0.55, 0.35, "https://www.youtube.com/watch?v=7maJOI3QMu0"),
        ("Nuvole Bianche", "Ludovico Einaudi", 1, 0.52, 0.32, "https://www.youtube.com/watch?v=VUCI-1vIbUo"),
        ("1 A.M Study Session", "Lofi Girl", 1, 0.55, 0.30, "https://www.youtube.com/watch?v=lTRiuFIWV54"),
        ("Anchor", "Novo Amor", 1, 0.50, 0.35, "https://www.youtube.com/watch?v=OmKAn8rNbKg"),

        # 類別 2: 正能量 / 正面打氣嗨歌 (4 華語 + 4 歐美)
        ("倔強", "五月天 Mayday", 2, 0.85, 0.88, "https://www.youtube.com/watch?v=R2s-H_crYkc"),
        ("離開地球表面", "五月天 Mayday", 2, 0.92, 0.95, "https://www.youtube.com/watch?v=d3JVkes8o4k"),
        ("日不落", "蔡依林 Jolin Tsai", 2, 0.90, 0.88, "https://www.youtube.com/watch?v=1GA8z-Wliew"),
        ("愛你", "王心凌 Cyndi Wang", 2, 0.92, 0.85, "https://www.youtube.com/watch?v=NAODcPQcy9U"),
        ("Believer", "Imagine Dragons", 2, 0.78, 0.92, "https://www.youtube.com/watch?v=7wtfhZwyrcc"),
        ("Uptown Funk", "Mark Ronson ft. Bruno Mars", 2, 0.94, 0.94, "https://www.youtube.com/watch?v=OPf0YbXqDm0"),
        ("Happy", "Pharrell Williams", 2, 0.96, 0.88, "https://www.youtube.com/watch?v=ZbZSe6N_BXs"),
        ("Firework", "Katy Perry", 2, 0.88, 0.90, "https://www.youtube.com/watch?v=QGJuMBdaqIw"),

        # 類別 3: 騎車放鬆 / 休息後的輕鬆音樂 (4 華語 + 4 歐美)
        ("稻香", "周杰倫 Jay Chou", 3, 0.82, 0.62, "https://www.youtube.com/watch?v=sHD_z90ZKV0"),
        ("告白氣球", "周杰倫 Jay Chou", 3, 0.86, 0.58, "https://www.youtube.com/watch?v=bu7nU9Mhpyo"),
        ("愛人錯過", "告五人 Accusefive", 3, 0.68, 0.60, "https://www.youtube.com/watch?v=6D79CYTxvOM"),
        ("不是因為天氣晴朗才愛你", "理想混蛋 Bestards", 3, 0.84, 0.52, "https://www.youtube.com/watch?v=9_068Ekk_fs"),
        ("I'm Yours", "Jason Mraz", 3, 0.85, 0.55, "https://www.youtube.com/watch?v=EkHTsc9PU2A"),
        ("Sunday Morning", "Maroon 5", 3, 0.80, 0.58, "https://www.youtube.com/watch?v=S2Cti12XBw4"),
        ("I Like Me Better", "Lauv", 3, 0.78, 0.62, "https://www.youtube.com/watch?v=BcqxLCWn-CE"),
        ("Just the Way You Are", "Bruno Mars", 3, 0.86, 0.64, "https://www.youtube.com/watch?v=LjhCEhWiKXk"),
    ]

    return pd.DataFrame(
        songs,
        columns=["title", "artist", "category", "valence", "energy", "youtube_url"],
    )


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    train_df = generate_train_data(total_samples=2000, seed=42)
    train_df.to_csv(TRAIN_DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"已生成訓練資料集: {TRAIN_DATA_PATH}（共 {len(train_df)} 筆）")
    print("各類別樣本分佈：")
    print(train_df["label"].value_counts().sort_index().to_string())

    songs_df = build_initial_songs_db()
    songs_df.to_csv(SONGS_DB_PATH, index=False, encoding="utf-8-sig")
    print(f"\n已初始化精選歌庫: {SONGS_DB_PATH}（共 {len(songs_df)} 首）")
    print("各類別歌曲數量：")
    print(songs_df["category"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
