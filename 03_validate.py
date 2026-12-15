"""Шаг 3. Проверка модели на нескольких месяцах: обучаемся до даты, замораживаем, тестируем на целевых матчах месяца.
Запуск: python 03_validate.py            (данные в data/)
Результат: таблица в консоли и work/val_results.csv
"""
import sys, os, time, warnings
import pandas as pd
warnings.filterwarnings("ignore")
from forecast_lib import *

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
os.makedirs("work", exist_ok=True)
core = pd.read_parquet(f"{DATA}/core_matches.parquet")
hist = pd.read_parquet(f"{DATA}/open_matches.parquet")
t0 = time.time()
M = build_matrix(hist)
feats = feature_list(M)
FEED = "work/feed1_counts.parquet"
M_f = None
if os.path.exists(FEED):
    counts = pd.read_parquet(FEED)
    kick = hist.drop_duplicates("match_id").set_index("match_id").kickoff_utc
    pcs = feed_pcs(counts, kick, fit_before="2025-09-01")
    M_f = build_matrix(hist, pcs)
    feats_f = feature_list(M_f)
    print(f"с лентой: признаков {len(feats_f)}", flush=True)
print(f"матрица признаков: {M.shape}, признаков: {len(feats)}, {time.time()-t0:.0f}s", flush=True)

folds = [("2025-09-01", "2025-10-01"), ("2025-10-01", "2025-11-01"),
         ("2025-11-01", "2025-12-01"), ("2025-12-01", "2026-01-01")]
rows = []
for start, end in folds:
    train = M[M.kickoff_utc < start]
    test = M[M.match_id.isin(core.match_id) & (M.kickoff_utc >= start) & (M.kickoff_utc < end)]
    levels = sorted(train.league_id.unique())
    mdl = fit_lgb(train, feats, levels)
    for name, p in (("league_mean", league_mean_pred(test)),
                    ("lgbm", predict_lgb(mdl, test, feats, levels))):
        r = score(test, p); r.update(fold=start, model=name, n=len(test)); rows.append(r)
    if M_f is not None:
        tr_f = M_f[M_f.kickoff_utc < start]
        te_f = M_f[M_f.match_id.isin(core.match_id) & (M_f.kickoff_utc >= start) & (M_f.kickoff_utc < end)]
        mdl_f = fit_lgb(tr_f, feats_f, levels)
        r = score(te_f, predict_lgb(mdl_f, te_f, feats_f, levels)); r.update(fold=start, model="lgbm_feed", n=len(te_f)); rows.append(r)
    print(f"фолд {start} готов, {time.time()-t0:.0f}s", flush=True)

R = pd.DataFrame(rows)
R.to_csv("work/val_results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nСреднее по фолдам:")
print(R.groupby("model").mean(numeric_only=True).round(4).T.to_string())
print("\nПо фолдам (LGBM и лига-среднее, суммы MAE и deviance):")
print(R[["fold", "model", "n", "sumgoals_MAE", "sumcorn_MAE"] + [y + "_dev" for y in Y]].round(4).to_string(index=False))
