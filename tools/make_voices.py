"""Синтез русских реплик ElevenLabs v4 для обучения и проверки.

Без --generate только считает расход. Готовые файлы пропускаются. Каждый ключ
тратится не дальше 10 000 кредитов, даже если у него включена оплата по факту.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import threading
import time

import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "references"
MANIFEST = DEST / "voices.json"
API = "https://api.elevenlabs.io/v1"
KEY_CAP = 10_000

TRAIN = {
    "Sarah": "EXAVITQu4vr4xnSDxMaL", "George": "JBFqnCBsd6RMkjVDRZzb",
    "Laura": "FGY2WhTYpPnrIDTdsKH5", "Liam": "TX3LPaxmHKxFdv7VOQHJ",
    "Alice": "Xb7hH8MSUJpSbSDYk0k2", "Chris": "iP95p4xoKVk53GoZ742B",
    "Matilda": "XrExE9yKIg1WjnnlVkGX", "Charlie": "IKne3meq5aSn9XLyUdCD",
    "Callum": "N2lVS1w4EtoT3dr4eOWO", "River": "SAz9YHcvj6GT2YYXdXww",
    "Brian": "nPczCjzI2devNBz1zQrb", "Adam": "pNInz6obpgDQGcFmaJgB",
    "Bill": "pqHfZKP75CvOlQylNhV4",
}
# Эти голоса и тексты в обучение не попадают никогда.
TEST = {
    "Eric": "cjVigY5qzO86Huf0OWal", "Jessica": "cgSgspJ2msm6clMCkdW9",
    "Daniel": "onwK4e9ZLuTAKqWW03F9", "Roger": "CwhRBWXzGAHq8TQ4Fs17",
    "Bella": "hpp4J3VqNfWAUOO0d1Us", "Harry": "SOYHLrjzK2X1ezoPC6cr",
    "Lily": "pFZP5JQG7iQjIQuC4Bku", "Will": "bIHbv24MWmeRgasZH58o",
}
TAGS = {
    "neutral": ("calm", "casual", "neutral", "relaxed"),
    "angry": ("angry", "annoyed", "shouting", "furious"),
    "sad": ("sad", "disappointed", "crying", "depressed"),
    "positive": ("happy", "cheerful", "smiling", "playful"),
    "enthusiasm": ("excited", "thrilled", "ecstatic", "amazed"),
}
# Сдержанная подача: на ней модель ошибалась чаще всего. Раздражения и восторга здесь больше.
MILD = {
    "angry": ("irritated but calm", "quietly angry", "annoyed, low voice", "impatient", "displeased"),
    "enthusiasm": ("eager", "quietly thrilled", "pleasantly surprised", "excited whisper", "inspired"),
    "positive": ("gentle smile", "friendly", "content"),
    "neutral": ("ordinary tone", "thoughtful", "even tone"),
    "sad": ("slightly sad", "tired and low"),
}
# Одинаковые слова с пятью интонациями: модель обязана слушать голос, а не смысл.
SAME = [
    "Ну вот, он опять зашёл в комнату.", "Ты вчера во сколько отсюда ушёл?",
    "Я сейчас включу другую музыку.", "Они сказали, что будут через час.",
    "Смотри, у меня новый аватар.", "Значит, теперь нас тут пятеро.",
    "Мне только что написал Серёжа.", "Там за углом есть ещё одна дверь.",
    "Я три часа это собирал.", "Он сказал, что больше не придёт.",
    "Ты же видел, что там случилось.", "Давай я тебе всё покажу.",
    "Я даже не знаю, что сказать.", "Это тот самый мир, помнишь?",
    "Вот так всё и закончилось.", "Мы с ней знакомы два года.",
    "Подойди сюда на минуту.", "У меня опять шлем разрядился.",
    "Да, это был мой микрофон.", "Они все стоят возле зеркала.",
    "Он прислал мне приглашение.", "Я нашёл это совсем случайно.",
    "Завтра мне рано вставать.", "Сейчас загрузится, подождите.",
    "Ты первый, кто мне это говорит.", "Я уже слышал эту историю.",
]
OWN = {
    "neutral": [
        "Я обычно захожу по вечерам, после работы.", "Настройки звука вон там, слева в меню.",
        "Вчера часа два просидели и разошлись.", "У меня шлем третий, проводной.",
        "Ну, в целом нормально, работаю помаленьку.", "Можно зайти через вкладку друзей.",
        "Я сейчас отойду, минут через пять буду.", "Тут обычно человек десять бывает.",
        "Я из Караганды, а ты откуда?", "Обновление вроде в среду выходило.",
        "Мне кажется, лучше поставить средние настройки.", "Он учится на втором курсе.",
        "Чай себе налил, сижу, слушаю.",
    ],
    "angry": [
        "Да хватит уже орать мне в микрофон!", "Ты вообще слышишь, что я тебе говорю?",
        "Сколько можно, я же просил не трогать!", "Опять этот придурок зашёл, бесит!",
        "Отстань от меня, я серьёзно говорю!", "Какого чёрта ты меня выкинул?",
        "Меня достало, что вы всё время врёте!", "Убери от меня руки, быстро!",
        "Да ты издеваешься надо мной, что ли?", "Я тебе сто раз это объяснял!",
        "Замолчи хоть на секунду, а!", "Нормально общайся, понял меня?",
        "Всё, я его в блок кидаю, надоел!",
    ],
    "sad": [
        "Она со мной уже месяц не разговаривает.", "Мне сегодня как-то совсем плохо.",
        "Я думал, мы с ним правда друзья.", "Знаешь, я просто очень устал от всего.",
        "Никто даже не вспомнил про мой день рождения.", "Кот у меня умер на прошлой неделе.",
        "Раньше тут было столько людей, а теперь никого.", "Наверное, я сам во всём виноват.",
        "Мне так её не хватает, если честно.", "Опять один весь вечер сижу.",
        "Ладно, забудь, это уже неважно.", "Меня вчера с работы уволили.",
        "Я так надеялся, что она придёт.",
    ],
    "positive": [
        "Ой, привет, как я рада тебя слышать!", "Слушай, мне с вами так хорошо тут.",
        "Ха, ну ты смешной, конечно!", "Спасибо тебе, очень приятно, правда.",
        "Какой у тебя классный аватар, милый такой.", "Мы вчера так хорошо посидели.",
        "Я сегодня наконец-то выспался, красота.", "Да ладно, всё отлично получилось!",
        "Обожаю, когда мы вот так собираемся.", "Ну ты молодец, у тебя здорово выходит.",
        "Хорошо, что ты зашёл, мы тебя ждали.", "Смешно вышло, я до сих пор улыбаюсь.",
        "Вот это другое дело, мне нравится.",
    ],
    "enthusiasm": [
        "Да ладно, мы выиграли, мы выиграли!", "Офигеть, ты видел это? Просто бомба!",
        "Ребята, срочно сюда, тут такое!", "Это лучший мир, который я видел!",
        "Ура, наконец-то! Я так этого ждал!", "Вау, как ты это сделал? Покажи ещё!",
        "Погнали, погнали, сейчас начнётся!", "Мне подарили шлем, представляешь!",
        "Боже, это просто невероятно, смотри!", "Да! Да! Получилось с первого раза!",
        "Я сейчас взорвусь от счастья, честно!", "Нас взяли, прикинь, нас взяли!",
        "Это самое крутое, что со мной было!",
    ],
}
TEST_SAME = [
    "Мы тут уже второй час стоим.", "Он вышел и сразу зашёл обратно.",
    "Я это видео вчера посмотрел.", "Она теперь живёт в другом городе.",
    "У тебя музыка играет, слышно.", "Там написано, что мест больше нет.",
    "Так я же тебе вчера звонил.", "Вот, теперь все в сборе.",
]
TEST_OWN = {
    "neutral": ["Я в основном с друзьями захожу, по выходным.", "Ну да, там надо в настройках галочку снять.",
                "Мы обычно в девять собираемся, тут же.", "Я слышал, что сервер завтра обновят."],
    "angry": ["Слышь, ты зачем это сделал, нормальный вообще?", "Всё, хватит, я больше не буду это терпеть!",
              "Опять двадцать пять, да сколько можно уже!", "Не лезь ко мне, я тебя последний раз прошу!"],
    "sad": ["Да просто настроения нет, всё навалилось как-то.", "Мы расстались, вот и сижу тут один.",
            "Жалко, конечно, я так старался, а толку нет.", "Скучаю я по тем временам, если честно."],
    "positive": ["О, какие люди, заходи, рад тебя видеть!", "Хорошо сидим, душевно так, мне нравится.",
                 "Ха-ха, ну ты даёшь, насмешил меня!", "Спасибо, ты мне прямо настроение поднял."],
    "enthusiasm": ["Народ, вы не поверите, я сдал, я всё сдал!", "Вот это да, смотри, смотри, какая красота!",
                   "Есть! Я наконец-то прошёл это, ура!", "Срочно заходи, тут просто нереально круто!"],
}


def plan():
    tones = list(TAGS)
    for i, (voice, voice_id) in enumerate(TRAIN.items()):
        for k in range(4):
            line = SAME[(2 * i + k * 7) % len(SAME)]
            for tone in tones:
                yield row("train", voice, voice_id, tone, f"same{k}", line, TAGS[tone][k], 5000 + 20 * i + k)
            for tone in tones:
                yield row("train", voice, voice_id, tone, f"own{k}", OWN[tone][(i + 3 * k) % 13],
                          TAGS[tone][(k + i) % 4], 6000 + 20 * i + k)
        for tone, tags in MILD.items():
            for k, tag in enumerate(tags):
                yield row("train", voice, voice_id, tone, f"mild{k}", SAME[(2 * i + 5 * k + 1) % len(SAME)],
                          tag, 8000 + 20 * i + k)
    for i, (voice, voice_id) in enumerate(TEST.items()):
        for tone in tones:
            yield row("test", voice, voice_id, tone, "same", TEST_SAME[i], TAGS[tone][i % 4], 7000 + i)
            yield row("test", voice, voice_id, tone, "own", TEST_OWN[tone][i % 4], TAGS[tone][(i + 1) % 4], 7100 + i)


def row(split, voice, voice_id, tone, name, text, tag, seed):
    return dict(path=f"{split}/{tone}/{voice}_{name}.mp3", split=split, voice=voice, voice_id=voice_id,
                label=tone, text=text, tag=tag, model_id="eleven_v4", seed=seed)


def read_key(n):
    for line in (ROOT / "env.local").read_text(encoding="utf-8-sig").splitlines():
        name, _, value = line.partition("=")
        if name == f"ELEVENLABS_API_KEY_{n}" and value.strip():
            return value.strip()
    raise SystemExit(f"В env.local нет ключа №{n}")


def prompt(item):
    return f"[{item['tag']}] {item['text']}"


def left(headers):
    r = requests.get(API + "/user/subscription", headers=headers, timeout=20, allow_redirects=False)
    r.raise_for_status()
    info = r.json()
    return min(KEY_CAP, info["character_limit"]) - info["character_count"]


def synthesize(item, headers, stop):
    path = DEST / item["path"]
    payload = dict(text=prompt(item), model_id=item["model_id"], language_code="ru",
                   seed=item["seed"], voice_settings={"stability": 0.5})
    for attempt in range(6):
        if stop.is_set():
            return
        r = requests.post(f"{API}/text-to-speech/{item['voice_id']}", params={"output_format": "mp3_44100_128"},
                          json=payload, headers=headers, timeout=(10, 90), allow_redirects=False)
        if r.status_code not in (429, 500, 502, 503):
            break
        time.sleep(2 ** attempt)
    if r.status_code != 200:
        stop.set()
        raise RuntimeError(f"ElevenLabs HTTP {r.status_code}: {r.text[:200]}")
    if sf.info(io.BytesIO(r.content)).duration < 0.4:
        raise ValueError(f"Пустой синтез: {item['path']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_bytes(r.content)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="разрешить запросы и расход кредитов")
    parser.add_argument("--keys", type=int, nargs="+", default=[1, 3, 2])
    args = parser.parse_args()
    new = list(plan())
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    known = {r["path"] for r in new}
    rows = [r for r in old if r["path"] not in known] + new
    # Проверочные записи важнее: если кредитов не хватит, сократится обучающая часть.
    todo = sorted((r for r in rows if not (DEST / r["path"]).exists()), key=lambda r: r["split"] != "test")
    print(f"Всего {len(rows)}, осталось создать {len(todo)}, кредитов около {sum(len(prompt(r)) for r in todo)}")
    if not args.generate or not todo:
        return
    MANIFEST.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    # Каждому ключу достаётся своя часть списка в пределах остатка.
    jobs, stop = [], threading.Event()
    for n in args.keys:
        headers = {"xi-api-key": read_key(n)}
        room, part = left(headers) - 60, []
        while todo and room >= len(prompt(todo[0])):
            room -= len(prompt(todo[0]))
            part.append(todo.pop(0))
        print(f"Ключ {n}: {len(part)} реплик, запас после них {room}", flush=True)
        jobs.append((headers, part))

    def run(job):
        headers, part = job
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda r: synthesize(r, headers, stop), part))

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run, jobs))
    print("Готово. Не хватило кредитов на", len(todo))


if __name__ == "__main__":
    main()
