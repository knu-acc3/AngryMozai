"""Страница для прослушивания всех реплик ElevenLabs рядом с ответом модели."""
from html import escape
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from angrymozai.emotion import Emotion
from angrymozai.tracker import TONES, WORDS
from vr_sound import load, trim

DEST = ROOT / "references"
TITLE = {"train": "Обучение", "test": "Проверка"}


def answer(model, path):
    """Голосование по окнам 3 с, как их видит программа."""
    audio = trim(load(path))
    ends = range(min(len(audio), 48000), len(audio) + 1, 8000)
    return TONES[int(np.mean([model.predict(audio[max(0, e - 48000):e]) for e in ends], axis=0).argmax())]


def build():
    model = Emotion("gpu")
    rows = [r for r in json.loads((DEST / "voices.json").read_text(encoding="utf-8")) if (DEST / r["path"]).is_file()]
    groups, hits = {}, {"train": [], "test": []}
    for row in rows:
        row["answer"] = answer(model, DEST / row["path"])
        hits[row["split"]].append(row["answer"] == row["label"])
        name = Path(row["path"]).stem
        groups.setdefault((row["split"], row["voice"], name), {})[row["label"]] = row
    for split, marks in hits.items():
        print(f"{TITLE[split]}: совпало {sum(marks)} из {len(marks)}")
    blocks = []
    for (split, voice, _), items in sorted(groups.items(), key=lambda x: (x[0][0] != "test", x[0])):
        cards, same = [], len({r["text"] for r in items.values()}) == 1
        for key in TONES:
            if key not in items:
                continue
            item, ok = items[key], items[key]["answer"] == key
            text = "" if same else f"<em>{escape(item['text'])}</em>"
            cards.append(f"""<div class="cell">{text}
                <button data-src="{escape(item['path'])}" aria-pressed="false">
                <span aria-hidden="true">▶</span> {WORDS[key].capitalize()}</button>
                <small class="{'ok' if ok else 'diff'}">{WORDS[item['answer']].capitalize()}</small></div>""")
        title = escape(next(iter(items.values()))["text"]) if same else "Разные слова под каждую интонацию"
        blocks.append(f"""<section data-set="{split}"><header>
          <strong>{escape(voice)}</strong><i>{TITLE[split]}</i></header>
          <h2>{title}</h2><div class="grid">{''.join(cards)}</div></section>""")
    page = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AngryMozai · Сравнение интонаций</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#11151c;color:#edf2fb;font:16px/1.5 'Segoe UI',sans-serif}
main{max-width:1100px;margin:36px auto;padding:0 20px}h1{margin:4px 0 8px;font-size:clamp(28px,5vw,42px);letter-spacing:-1px}
p{color:#c0cbe0;max-width:760px;margin:8px 0 20px}
nav{display:flex;gap:8px;flex-wrap:wrap;position:sticky;top:0;background:#11151c;padding:12px 0;z-index:1}
button{cursor:pointer;background:#242e3e;color:#ecf3ff;border:1px solid #3a465b;border-radius:9px;font:inherit;padding:10px 14px}
button:hover{border-color:#97d6c4}button[aria-pressed=true]{background:#a1efd1;color:#102921}
section{margin:12px 0;background:#191f2b;border-radius:14px;padding:22px}
h2{margin:8px 0 20px;font-size:21px;font-weight:500}i{font-style:normal;color:#b7c3d5;margin-left:16px;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
.cell{display:flex;flex-direction:column;justify-content:flex-end}.cell em{font-style:normal;font-size:14px;color:#c0cbe0;margin-bottom:8px}.cell button{width:100%;text-align:left}.cell span{margin-right:6px;font-size:12px}
small{display:block;margin:6px 0 0 14px;font-size:14px}.ok,strong{color:#99e4c8}.diff{color:#ffc682}
</style><main><strong>AngryMozai · ElevenLabs v4</strong><h1>Как звучит одна фраза</h1>
<p>На кнопке указана заданная интонация. Под кнопкой показан ответ модели на чистую запись.
Зелёный значит, что ответ совпал с заданием, оранжевый значит, что нет. Голоса из раздела «Проверка» в обучение не входили.</p>
<nav><button data-filter="all" aria-pressed="true">Все фразы</button>
<button data-filter="test">Проверка</button><button data-filter="train">Обучение</button></nav>"""
    page += "".join(blocks)
    page += """</main><script>
const player=new Audio();
let active=null;
function stop(){
 player.pause();
 if(active){active.setAttribute('aria-pressed','false'); active.firstElementChild.textContent='▶'}
 active=null;
}
player.onended=stop;
document.querySelectorAll('[data-src]').forEach(b=>b.onclick=()=>{
 const same=active===b; stop(); if(same)return;
 active=b; b.setAttribute('aria-pressed','true'); b.firstElementChild.textContent='Ⅱ';
 player.src=b.dataset.src; player.play().catch(()=>{if(active===b)stop()});
});
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{
 stop();
 document.querySelectorAll('[data-filter]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
 document.querySelectorAll('section').forEach(s=>s.hidden=b.dataset.filter!=='all'&&s.dataset.set!==b.dataset.filter);
 window.scrollTo(0,0);
});
</script></html>"""
    (DEST / "index.html").write_text(page, encoding="utf-8")
    print(f"Страница references/index.html: {len(rows)} реплик")


if __name__ == "__main__":
    build()
