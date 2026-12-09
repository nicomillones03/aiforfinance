import json, numpy as np, pandas as pd
nb = json.load(open('MA_target_prediction.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
g = {'display': print}
for i in [0, 1, 2, 3, 4]:
    s = src[i].replace('plt.show()', 'plt.close()')
    exec(s, g)
panel, X, y, folds, score, summary, EXAM = (g[k] for k in ['panel', 'X', 'y', 'folds', 'score', 'summary', 'EXAM'])
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
COLS_A = g['CLUES_A'] + ['mismatch']
P = dict(learning_rate=0.05, max_iter=150, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=1.0, random_state=0)
out = {}
# R&D coverage and takeover rate by band, test years
E = panel[panel.year.isin(EXAM)]
r = E.rd_assets
band = np.where(r.isna(), 'none reported', np.where(r <= 0, 'zero',
       pd.cut(E.groupby('year').rd_assets.rank(pct=True), [0, 1/3, 2/3, 1], labels=['low', 'mid', 'high']).astype(str)))
out['coverage_all'] = float(panel.rd_assets.notna().mean()); out['coverage_test'] = float(r.notna().mean())
out['bands_test'] = E.groupby(band).y.agg(['mean', 'size']).round(4).reset_index().values.tolist()
# variants: no R&D / only "reports R&D" flag / full R&D
Xf = X.copy(); Xf['rd_flag'] = np.where(panel.rd_assets.notna(), 1.0, np.nan)
variants = {'no R&D': COLS_A, 'reports-R&D flag only': COLS_A + ['rd_flag'], 'full R&D (frozen)': COLS_A + ['rd_assets']}
rng = np.random.default_rng(0)
res = {k: [] for k in variants}; perm = {'shuffle all (incl. missing)': [], 'shuffle among reporters only': []}
for T, tr, te in folds(EXAM):
    for k, cols in variants.items():
        m = HistGradientBoostingClassifier(**P).fit(Xf.loc[tr, cols], y[tr])
        res[k].append(dict(year=T, **score(m.predict_proba(Xf.loc[te, cols])[:, 1], te)))
        if k == 'full R&D (frozen)':
            base = roc_auc_score(y[te], m.predict_proba(Xf.loc[te, cols])[:, 1])
            for name in perm:
                drops = []
                for rep in range(3):
                    Z = Xf.loc[te, cols].copy(); v = Z.rd_assets.values.copy()
                    if name.startswith('shuffle all'): v = rng.permutation(v)
                    else:
                        idx = np.where(~np.isnan(v))[0]; v[idx] = v[rng.permutation(idx)]
                    Z['rd_assets'] = v
                    drops.append(base - roc_auc_score(y[te], m.predict_proba(Z)[:, 1]))
                perm[name].append(np.mean(drops))
out['variants'] = {k: {kk: round(vv, 4) for kk, vv in summary(pd.DataFrame(v)).items() if kk in ('hits100', 'auc', 'top10')} for k, v in res.items()}
out['perm_auc_drop'] = {k: round(float(np.mean(v)), 4) for k, v in perm.items()}
print(json.dumps(out, indent=1))
json.dump(out, open('results/rd_missing_check.json', 'w'), indent=1)
