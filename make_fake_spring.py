"""Только для проверки ноутбука у себя: делает ПОДДЕЛЬНУЮ папку data/spring из двух последних месяцев данных.
Метрики по ней ничего не значат (модель уже видела эти матчи), нужна лишь проверка, что ноутбук доходит до конца
и пишет predictions_spring.parquet. Запуск: python make_fake_spring.py
"""
import os, pandas as pd
os.makedirs("data/spring", exist_ok=True)
core = pd.read_parquet("data/core_matches.parquet")
hist = pd.read_parquet("data/open_matches.parquet")
cut = hist.kickoff_utc.max() - pd.Timedelta(days=60)
hist[hist.kickoff_utc > cut].to_parquet("data/spring/open_matches.parquet", index=False)
core[core.kickoff_utc > cut].to_parquet("data/spring/core_matches.parquet", index=False)
print("готово:", (core.kickoff_utc > cut).sum(), "матчей в поддельной весне")
