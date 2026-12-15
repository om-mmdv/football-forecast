"""Шаг 2. Ищем, какие коды событий соответствуют голам и угловым.
Для каждой ленты считаем корреляцию числа событий (код, сторона) с известными голами/угловыми в core_matches.
Результат печатается и сохраняется в work/decode_out.txt
Запуск: python 02_decode_events.py
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np

DATA, WORK = "data", "work"
core = pd.read_parquet(f"{DATA}/core_matches.parquet")
targets = ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]
lines = []
def log(s=""):
    print(s); lines.append(str(s))

for n in (1, 2, 3):
    try:
        c = pd.read_parquet(f"{WORK}/feed{n}_counts.parquet")
    except FileNotFoundError:
        continue
    c["key"] = c["event"] + "|" + c["side"]
    wide = c.pivot_table(index="match_id", columns="key", values="n", aggfunc="sum", fill_value=0)
    d = core.merge(wide, left_on="match_id", right_index=True, how="inner")
    log(f"\n===== feed{n}: матчей из core с событиями = {len(d)} из {len(core)}; кодов (код|сторона) = {wide.shape[1]}")
    log("доля матчей по годам: " + str(d.groupby(d.kickoff_utc.dt.year).size().to_dict()))
    # сколько всего разных событий и самые частые
    top = c.groupby("event")["n"].sum().sort_values(ascending=False).head(10)
    log("самые частые события: " + ", ".join(f"{k}:{v:,}" for k, v in top.items()))
    for y in targets:
        dd = d.dropna(subset=[y])
        if len(dd) < 100: continue
        cor = dd[list(wide.columns)].apply(lambda s: s.corr(dd[y])).dropna().sort_values(ascending=False)
        log(f"\n-- {y}: топ-6 по корреляции")
        for k, v in cor.head(6).items():
            # точное совпадение с целью?
            exact = (dd[k] == dd[y]).mean()
            log(f"   {k:28s} corr={v:.3f}  точное совпадение={exact:.1%}")

open(f"{WORK}/decode_out.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\nсохранено в work/decode_out.txt")
