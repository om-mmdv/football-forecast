"""Признаки и модели для прогноза голов и угловых (прематч).
Все признаки по команде считаются ТОЛЬКО по её прошлым матчам (shift(1)), поэтому утечки будущего нет.
"""
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

Y = ["home_goals_90", "away_goals_90", "home_corners_90", "away_corners_90"]
STATS = ["xg", "shots", "sot", "sbox", "bigc", "poss", "acrs", "offs", "foul", "yc", "tack", "intc", "clr"]
BASE = ["gf", "ga", "cf", "ca"]
HALF_LIVES = (4, 15)


def team_table(m):
    """По строке на (матч, команда): что команда сделала (_f) и что пропустила/допустила (_a)."""
    parts = []
    for side, opp in (("h", "a"), ("a", "h")):
        t = pd.DataFrame({
            "match_id": m.match_id.values, "kickoff": m.kickoff_utc.values,
            "team": m[("home" if side == "h" else "away") + "_team_id"].values,
            "home": 1 if side == "h" else 0,
            "gf": m[("home" if side == "h" else "away") + "_goals_90"].values,
            "ga": m[("away" if side == "h" else "home") + "_goals_90"].values,
            "cf": m[("home" if side == "h" else "away") + "_corners_90"].values,
            "ca": m[("away" if side == "h" else "home") + "_corners_90"].values,
        })
        for s in STATS:
            t[s + "_f"] = m[f"{s}_{side}"].values if f"{s}_{side}" in m else np.nan
            t[s + "_a"] = m[f"{s}_{opp}"].values if f"{s}_{opp}" in m else np.nan
        parts.append(t)
    T = pd.concat(parts, ignore_index=True)
    return T.sort_values(["team", "kickoff", "match_id"]).reset_index(drop=True)


def rolling_team_features(T):
    cols = BASE + [s + "_f" for s in STATS] + [s + "_a" for s in STATS]
    g = T.groupby("team", sort=False)
    sh = g[cols].shift(1)                      # только прошлое
    out = {}
    for hl in HALF_LIVES:
        e = sh.groupby(T["team"]).ewm(halflife=hl, ignore_na=True).mean()
        e = e.reset_index(level=0, drop=True).reindex(T.index)
        for c in cols:
            out[f"{c}_e{hl}"] = e[c].values
    pcs = [c for c in T.columns if c.startswith("pc")]       # сжатые признаки из ленты событий
    if pcs:
        shp = g[pcs].shift(1)
        e = shp.groupby(T["team"]).ewm(halflife=8, ignore_na=True).mean().reset_index(level=0, drop=True).reindex(T.index)
        for c in pcs:
            out[f"{c}_e8"] = e[c].values
    F = pd.DataFrame(out, index=T.index)
    F["n_prev"] = g.cumcount().values
    prev_k = g["kickoff"].shift(1)
    F["rest_days"] = ((T["kickoff"] - prev_k).dt.total_seconds() / 86400).clip(upper=30).values
    F["match_id"] = T["match_id"].values; F["team"] = T["team"].values; F["home"] = T["home"].values
    return F


def league_features(m, lag_hours=3):
    """Уровень лиги до матча: экспоненциальное среднее по матчам лиги, которые НАЧАЛИСЬ не позже чем за lag_hours
    до данного матча (то есть к его старту уже сыграны и результат известен)."""
    lm = m.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    kick = lm.kickoff_utc.values.astype("datetime64[ns]")
    lag = np.timedelta64(int(lag_hours * 3600), "s")
    n = len(lm)
    out = {"lg_" + y: np.full(n, np.nan) for y in Y}
    cnt = np.zeros(n)
    for _, idx in lm.groupby("league_id", sort=False).indices.items():
        k = kick[idx]                                        # по возрастанию
        pos = np.searchsorted(k, k - lag, side="right") - 1  # последний уже сыгранный матч лиги
        ok = pos >= 0
        cnt[idx] = np.where(ok, pos + 1, 0)
        for y in Y:
            e = pd.Series(lm[y].values[idx]).ewm(halflife=150, ignore_na=True).mean().values
            out["lg_" + y][idx] = np.where(ok, e[np.maximum(pos, 0)], np.nan)
    res = pd.DataFrame(out); res.insert(0, "match_id", lm.match_id.values); res["lg_n"] = cnt
    return res


def build_matrix(hist, feed_pcs_df=None):
    """Матрица признаков для всех матчей из hist (open_matches, возможно с весной).
    feed_pcs_df: необязательно, сжатые признаки лент событий (см. feed_pcs)."""
    hist = hist.drop_duplicates("match_id").copy()
    T = team_table(hist)
    if feed_pcs_df is not None:
        T = T.merge(feed_pcs_df, on=["match_id", "home"], how="left")
    F = rolling_team_features(T)
    fcols = [c for c in F.columns if c not in ("match_id", "team", "home")]
    H = F[F.home == 1].set_index("match_id")[fcols].add_prefix("h_")
    A = F[F.home == 0].set_index("match_id")[fcols].add_prefix("a_")
    base_cols = ["match_id", "kickoff_utc", "league_id", "league_type", "round", "home_team_id", "away_team_id"] + Y
    M = hist[base_cols].merge(league_features(hist), on="match_id").merge(H, left_on="match_id", right_index=True, how="left") \
            .merge(A, left_on="match_id", right_index=True, how="left")
    # разности сил: атака хозяев против защиты гостей и наоборот (для всех полуволн)
    for hl in HALF_LIVES:
        M[f"d_goals_h_e{hl}"] = (M[f"h_gf_e{hl}"] + M[f"a_ga_e{hl}"]) / 2
        M[f"d_goals_a_e{hl}"] = (M[f"a_gf_e{hl}"] + M[f"h_ga_e{hl}"]) / 2
        M[f"d_corn_h_e{hl}"] = (M[f"h_cf_e{hl}"] + M[f"a_ca_e{hl}"]) / 2
        M[f"d_corn_a_e{hl}"] = (M[f"a_cf_e{hl}"] + M[f"h_ca_e{hl}"]) / 2
    M["month"] = M.kickoff_utc.dt.month
    M = M.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    return add_ratings(M)


# ------------------- онлайн-рейтинги с поправкой на соперника -------------------
import math
LG_FALLBACK = {"home_goals_90": 1.5, "away_goals_90": 1.2, "home_corners_90": 5.3, "away_corners_90": 4.5}


def _ratings(hid, aid, lh, la, yh, ya, k, decay, nt):
    """Пуассоновский онлайн-рейтинг: атака и защита каждой команды обновляются после каждого матча.
    Ожидание: lam_home = средний_уровень_лиги * exp(att[home] + de[away]). Признаки пишутся ДО обновления."""
    att = np.zeros(nt); de = np.zeros(nt); n = len(hid)
    o = np.empty((n, 4))
    for i in range(n):
        h, a = hid[i], aid[i]
        o[i, 0] = att[h]; o[i, 1] = de[h]; o[i, 2] = att[a]; o[i, 3] = de[a]
        y1, y2 = yh[i], ya[i]
        if y1 == y1 and y2 == y2:                       # результат известен
            eh = y1 - lh[i] * math.exp(att[h] + de[a])
            ea = y2 - la[i] * math.exp(att[a] + de[h])
            att[h] = max(-1.5, min(1.5, (1 - decay) * att[h] + k * eh))
            de[a] = max(-1.5, min(1.5, (1 - decay) * de[a] + k * eh))
            att[a] = max(-1.5, min(1.5, (1 - decay) * att[a] + k * ea))
            de[h] = max(-1.5, min(1.5, (1 - decay) * de[h] + k * ea))
    return o


def add_ratings(M):
    n = len(M)
    codes = pd.factorize(np.concatenate([M.home_team_id.values, M.away_team_id.values]))[0]
    hid, aid, nt = codes[:n], codes[n:], codes.max() + 1
    for tag, (yh, ya), k in (("g", (Y[0], Y[1]), 0.05), ("c", (Y[2], Y[3]), 0.012)):
        lh = M["lg_" + yh].fillna(LG_FALLBACK[yh]).values
        la = M["lg_" + ya].fillna(LG_FALLBACK[ya]).values
        o = _ratings(hid, aid, lh, la, M[yh].values, M[ya].values, k, 0.01, nt)
        M[f"rt_{tag}_att_h"], M[f"rt_{tag}_def_h"], M[f"rt_{tag}_att_a"], M[f"rt_{tag}_def_a"] = o.T
        M[f"rt_{tag}_exp_h"] = lh * np.exp(o[:, 0] + o[:, 3])
        M[f"rt_{tag}_exp_a"] = la * np.exp(o[:, 2] + o[:, 1])
    return M


# ------------------------- ленты событий (feed1) -------------------------
import os, time
import pyarrow.parquet as pq
from sklearn.decomposition import PCA


def aggregate_feed(path, cache=None, batch=2_000_000, verbose=True):
    """Сжимает ленту событий до счётчиков (match_id, event, side) -> n. Читает по частям, память почти не растёт."""
    if cache and os.path.exists(cache):
        return pd.read_parquet(cache)
    pf = pq.ParquetFile(path); total = pf.metadata.num_rows; parts, done, t0 = [], 0, time.time()
    for b in pf.iter_batches(batch_size=batch, columns=["match_id", "event", "side"]):
        df = b.to_pandas(); df["side"] = df["side"].fillna("none")
        parts.append(df.groupby(["match_id", "event", "side"], observed=True).size().rename("n").reset_index())
        done += len(df)
        if verbose: print(f"  {os.path.basename(path)}: {done:,}/{total:,}  {time.time()-t0:.0f}s", flush=True)
    res = pd.concat(parts).groupby(["match_id", "event", "side"], as_index=False)["n"].sum()
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True); res.to_parquet(cache, index=False)
    return res


def feed_pcs(counts, kickoff, fit_before, k=24, min_cov=0.02, max_rows=150_000, seed=0):
    """Счётчики событий -> k главных компонент на (матч, команда).
    Для команды: события своей стороны, события соперника и нейтральные. Компоненты обучаются
    ТОЛЬКО на матчах до fit_before (без разметки, без целей), потом применяются ко всем матчам.
    kickoff: Series match_id -> время начала."""
    mids = pd.Index(np.sort(counts.match_id.unique()))
    cov = counts.groupby("event").match_id.nunique() / len(mids)
    events = cov[cov >= min_cov].index.tolist()
    ev_ix = {e: i for i, e in enumerate(events)}; C = len(events)
    c = counts[counts.event.isin(ev_ix)]
    r = mids.get_indexer(c.match_id)
    col = c.side.map({"home": 0, "away": 1}).fillna(2).to_numpy().astype(int) * C + c.event.map(ev_ix).to_numpy().astype(int)
    X = np.zeros((len(mids), 3 * C), np.float32)
    X[r, col] = c["n"].to_numpy(np.float32)
    X = np.log1p(X)
    swap = np.r_[np.arange(C, 2 * C), np.arange(0, C), np.arange(2 * C, 3 * C)]
    views = {1: X, 0: X[:, swap]}                              # 1: хозяева, 0: гости
    fit_mask = (kickoff.reindex(mids).values < np.datetime64(fit_before))
    rng = np.random.default_rng(seed)
    fit_idx = np.flatnonzero(fit_mask)
    fit_idx = rng.choice(fit_idx, min(len(fit_idx), max_rows // 2), replace=False)
    Xfit = np.vstack([views[1][fit_idx], views[0][fit_idx]])
    mu, sd = Xfit.mean(0), Xfit.std(0); sd[sd == 0] = 1
    pca = PCA(n_components=k, random_state=seed).fit((Xfit - mu) / sd)
    out = []
    for home, V in views.items():
        P = pca.transform((V - mu) / sd).astype(np.float32)
        d = pd.DataFrame(P, columns=[f"pc{j}" for j in range(k)]); d.insert(0, "home", home); d.insert(0, "match_id", mids.values)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def feature_list(M):
    drop = {"match_id", "kickoff_utc", "league_type", "round", "home_team_id", "away_team_id"} | set(Y)
    return [c for c in M.columns if c not in drop]


# ------------------------------- модели ---------------------------------
def fit_lgb(train, feats, cat_levels):
    models = {}
    for y in Y:
        d = train.dropna(subset=[y]).sort_values("kickoff_utc")
        X = _prep(d, feats, cat_levels)
        cut = int(len(d) * 0.92)                    # хвост по времени только для подбора числа деревьев
        params = dict(objective="poisson", learning_rate=0.06, num_leaves=31, min_child_samples=200,
                      colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_lambda=10,
                      n_estimators=800, verbose=-1, n_jobs=-1, random_state=42)
        m0 = lgb.LGBMRegressor(**params).fit(X.iloc[:cut], d[y].iloc[:cut],
                                             eval_set=[(X.iloc[cut:], d[y].iloc[cut:])],
                                             callbacks=[lgb.early_stopping(50, verbose=False)])
        best = max(100, int((m0.best_iteration_ or 300) * 1.05))
        params["n_estimators"] = best
        models[y] = lgb.LGBMRegressor(**params).fit(X, d[y])
    return models


def _prep(d, feats, cat_levels):
    X = d[feats].copy()
    X["league_id"] = pd.Categorical(d["league_id"], categories=cat_levels)
    return X


def predict_lgb(models, d, feats, cat_levels):
    X = _prep(d, feats, cat_levels)
    return pd.DataFrame({y: models[y].predict(X) for y in Y}, index=d.index)


def fit_glm(train, feats):
    models = {}
    for y in Y:
        d = train.dropna(subset=[y])
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PoissonRegressor(alpha=1e-2, max_iter=500))
        models[y] = pipe.fit(d[feats], d[y])
    return models


def predict_glm(models, d, feats):
    return pd.DataFrame({y: models[y].predict(d[feats]) for y in Y}, index=d.index)


def league_mean_pred(d):
    return pd.DataFrame({y: d["lg_" + y].fillna(d["lg_" + y].mean()).values for y in Y}, index=d.index)


# ------------------------------- метрики --------------------------------
def score(test, p):
    res = {}
    for y in Y:
        ok = test[y].notna().to_numpy()
        res[y + "_MAE"] = mean_absolute_error(test[y][ok], p[y][ok])
        res[y + "_dev"] = mean_poisson_deviance(test[y][ok], p[y][ok].clip(lower=0.01))
    okg = test[Y[0]].notna() & test[Y[1]].notna()
    okc = test[Y[2]].notna() & test[Y[3]].notna()
    res["sumgoals_MAE"] = mean_absolute_error((test[Y[0]] + test[Y[1]])[okg], (p[Y[0]] + p[Y[1]])[okg])
    res["sumcorn_MAE"] = mean_absolute_error((test[Y[2]] + test[Y[3]])[okc], (p[Y[2]] + p[Y[3]])[okc])
    return res
