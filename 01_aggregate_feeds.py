"""Шаг 1. Сжимаем большие ленты событий до счётчиков: (match_id, event, side) -> число событий.
Читаем лентами по частям, чтобы не забивать память. Результат: work/feedN_counts.parquet
Запуск: python 01_aggregate_feeds.py
"""
import os, sys, time
import pandas as pd
import pyarrow.parquet as pq

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
WORK = "work"
os.makedirs(WORK, exist_ok=True)

for n in (1, 2, 3):
    path = f"{DATA}/feed{n}_events.parquet"
    if not os.path.exists(path):
        print("нет файла", path); continue
    out = f"{WORK}/feed{n}_counts.parquet"
    if os.path.exists(out):
        print("уже есть", out); continue
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    parts, done, t0 = [], 0, time.time()
    for batch in pf.iter_batches(batch_size=2_000_000, columns=["match_id", "event", "side"]):
        df = batch.to_pandas()
        df["side"] = df["side"].fillna("none")
        g = df.groupby(["match_id", "event", "side"], observed=True).size().rename("n").reset_index()
        parts.append(g)
        done += len(df)
        print(f"feed{n}: {done:,}/{total:,}  {time.time()-t0:.0f}s", flush=True)
    res = pd.concat(parts).groupby(["match_id", "event", "side"], as_index=False)["n"].sum()
    res.to_parquet(out, index=False)
    print("записано", out, res.shape)
