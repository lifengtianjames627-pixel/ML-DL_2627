import json
from pathlib import Path

p = Path(__file__).with_name("Ch.4_datapreprocessing.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))


def L(text):
    lines = [x + "\n" for x in text.split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": L(t)}


def code(t):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": L(t),
    }


cells_43 = [
    md(
        r"""## 4.3 Feature scaling

Different columns can live on very different scales (cm vs millimeters). k-NN, SVM, and logistic regression then listen mostly to the **big** column. **Trees** only care about **order** inside a column, so they usually skip scaling.

Like imputation (§4.1.3): learn scale numbers on **train**, `transform` test.

- **4.3.1** Min–max → squeeze each column into $[0,1]$.
- **4.3.2** Standardization → mean 0, std 1 ($z$-scores).
- **4.3.3** Compare the two.
- **4.3.4** Robust scaling when outliers mess up min/max or mean/std."""
    ),
    md(
        r"""### 4.3.1 Min–max scaling

On **train**, for column $j$ let $m_j=\min_i x_{ij}$, $M_j=\max_i x_{ij}$:

$$x'_{ij}=\frac{x_{ij}-m_j}{M_j-m_j}$$

Each feature gets the **same length** on the number line (sklearn default $[0,1]$). That matters for k-NN distances and for optimizers that share one learning rate across coordinates.

Downside: one wild train point moves $m_j$ or $M_j$ and **squashes** everyone else."""
    ),
    code(
        r"""import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

X_iris, y_iris = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=0, stratify=y_iris
)

mm = MinMaxScaler()
X_tr_mm = mm.fit_transform(X_tr)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
raw_span = X_tr.max(axis=0) - X_tr.min(axis=0)
ax[0].bar(np.arange(4), raw_span, color='steelblue')
ax[0].set_xticks(np.arange(4))
ax[0].set_xticklabels(['sl', 'sw', 'pl', 'pw'])
ax[0].set_title('Raw train: range per feature')
ax[1].bar(np.arange(4), X_tr_mm.max(0) - X_tr_mm.min(0), color='coral')
ax[1].set_xticks(np.arange(4))
ax[1].set_xticklabels(['sl', 'sw', 'pl', 'pw'])
ax[1].set_title('After MinMaxScaler (≈ 1 each)')
plt.tight_layout()
plt.show()
print('fit on train, transform test — row 0:', np.round(X_te[0], 2), '->', np.round(mm.transform(X_te)[0], 2))"""
    ),
    md(
        r"""### 4.3.2 Standardization

Train mean $\mu_j$ and std $\sigma_j$:

$$z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}$$

If two features are **uncorrelated** but one has much larger variance, a Gaussian cloud looks like a **long ellipse**. Dividing by $\sigma_j$ makes the marginals unit scale; in that diagonal case the cloud looks **round**, and a quadratic loss is less of a **narrow valley** along one axis (easier gradient descent).

Correlated features can still look tilted after $z$-scaling — full whitening needs $\Sigma^{-1/2}$ (later chapters)."""
    ),
    code(
        r"""from matplotlib.patches import Ellipse

X2 = X_tr[:, [0, 1]]


def add_cov_ellipse(ax, pts, n_std=2.0):
    m = pts.mean(axis=0)
    c = np.cov(pts, rowvar=False)
    vals, vecs = np.linalg.eigh(c)
    i = vals.argsort()[::-1]
    vals, vecs = vals[i], vecs[:, i]
    ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * n_std * np.sqrt(vals)
    ax.add_patch(Ellipse(m, w, h, angle=ang, fill=False, lw=2, ec='crimson'))

X2_z = StandardScaler().fit_transform(X2)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, pts, title in zip(ax, [X2, X2_z], ['Raw sepal L/W', 'StandardScaler']):
    a.scatter(pts[:, 0], pts[:, 1], s=16, alpha=0.55)
    add_cov_ellipse(a, pts)
    a.set_title(title)
    a.set_aspect('equal', adjustable='datalim')
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()

sc = StandardScaler().fit(X_tr)
print('column means after (≈0):', sc.transform(X_tr).mean(0).round(2))
print('column stds  after (≈1):', sc.transform(X_tr).std(0, ddof=0).round(2))"""
    ),
    md(
        r"""### 4.3.3 Min–max vs standardization

| | Min–max | Standardization |
|--|---------|-----------------|
| Uses | $m_j, M_j$ | $\mu_j, \sigma_j$ |
| Output | bounded $[0,1]$ | unbounded $z$ |
| Outliers | hurt badly | still sensitive |
| Typical models | bounded activations | linear / SVM / PCA |

Both are **diagonal** maps: subtract something per column, divide by something per column. Neither removes correlation between columns."""
    ),
    code(
        r"""# One outlier in sepal length shows how summaries differ
X_out = X_tr.copy()
X_out[0, 0] = 100.0
col = 0
inliers = slice(1, None)

fig, ax = plt.subplots(figsize=(7, 3.2))
data = [
    X_out[inliers, col],
    MinMaxScaler().fit(X_out).transform(X_out)[inliers, col],
    StandardScaler().fit(X_out).transform(X_out)[inliers, col],
    RobustScaler().fit(X_out).transform(X_out)[inliers, col],
]
ax.boxplot(data, labels=['raw', 'min-max', 'standard', 'robust'])
ax.set_title('Inliers only — train col 0 with one spike at 100')
ax.set_ylabel('value after fit on full train')
plt.tight_layout()
plt.show()"""
    ),
    md(
        r"""### 4.3.4 Robust scaling

When tails are messy, use **median** and **IQR** instead of min/max or mean/std:

$$x'_{ij}=\frac{x_{ij}-\mathrm{median}_j}{\mathrm{IQR}_j}$$

The middle half of the data sets the scale; the spike stays large instead of crushing everyone into a tiny band. Same `fit` / `transform` on train only."""
    ),
    code(
        r"""rob = RobustScaler()
X_rob = rob.fit_transform(X_out)
print('Robust center_ (median):', np.round(rob.center_, 2))
print('Robust scale_ (IQR):', np.round(rob.scale_, 2))
print('outlier value:', X_rob[0, 0].round(2), '| median |x\'| inliers:',
      np.median(np.abs(X_rob[1:, 0])).round(2))"""
    ),
]

cells_45 = [
    md(
        r"""## 4.5 Feature selection and regularization

Scaling (§4.3) fixes units. We may still have **too many columns** or **collinear** inputs. Two fixes:

a) **Regularization** — keep all features but penalize big weights (L1 / L2).

b) **Feature selection** — drop columns and keep a subset (RFE, backward SFS).

Pick $\lambda$ or subset size with **CV on train**; do not peek at test."""
    ),
    md(
        r"""### 4.5.1 L1 (Lasso) — sparse weights

When $d$ is large and only a few columns really matter, OLS chases noise. Lasso adds $\lambda\sum_j|\beta_j|$ to the squared error. The **diamond** constraint in $(\beta_1,\beta_2)$ space often hits a **corner**, so some $\beta_j$ become **exactly zero**.

**Standardize first** (§4.3.2) so the penalty treats every feature fairly."""
    ),
    code(
        r"""from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(0)
n, d, k = 120, 200, 8
X = rng.standard_normal((n, d))
beta = np.zeros(d)
beta[:k] = rng.uniform(1, 3, k) * rng.choice([-1, 1], k)
y = X @ beta + 0.5 * rng.standard_normal(n)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

pipe = Pipeline([('sc', StandardScaler()), ('lasso', LassoCV(cv=5, max_iter=8000, random_state=0))])
pipe.fit(X_tr, y_tr)
w = pipe.named_steps['lasso'].coef_
nz = (np.abs(w) > 1e-6).sum()

fig, ax = plt.subplots(figsize=(8, 2.8))
ax.stem(np.arange(40), np.abs(w[:40]), linefmt='C0-', markerfmt='C0o', basefmt=' ')
ax.set_title(f'|Lasso coef| (first 40 dims) — {nz}/{d} nonzero, true signal uses {k}')
ax.set_xlabel('feature index')
plt.tight_layout()
plt.show()
print('test MSE:', mean_squared_error(y_te, pipe.predict(X_te)).round(4))"""
    ),
    md(
        r"""### 4.5.2 L2 (Ridge) — stable weights

If columns are **correlated**, OLS coefficients **swing** and test error gets noisy. Ridge minimizes $\|\mathbf{y}-\mathbf{X}\beta\|^2+\lambda\|\beta\|^2$. Adding $\lambda I$ to $\mathbf{X}^\top\mathbf{X}$ **shrinks** weights instead of zeroing them — correlated groups **share** credit.

Use **`RidgeCV`** to pick `alpha` ($\lambda$)."""
    ),
    code(
        r"""from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.datasets import load_diabetes

Xd, yd = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(Xd, yd, test_size=0.25, random_state=0)
X_trs = StandardScaler().fit_transform(X_tr)
X_tes = StandardScaler().transform(X_te)

ols = LinearRegression().fit(X_trs, y_tr)
ridge = RidgeCV(alphas=np.logspace(-2, 3, 40), cv=5).fit(X_trs, y_tr)
idx = [2, 3]

fig, ax = plt.subplots(figsize=(5, 3))
xpos = np.arange(2)
ax.bar(xpos - 0.15, ols.coef_[idx], width=0.3, label='OLS')
ax.bar(xpos + 0.15, ridge.coef_[idx], width=0.3, label='Ridge')
ax.set_xticks(xpos)
ax.set_xticklabels(['feat 2', 'feat 3'])
ax.set_title(f'Correlated pair (rho={np.corrcoef(X_tr[:,2], X_tr[:,3])[0,1]:.2f})')
ax.legend()
plt.tight_layout()
plt.show()
print('test MSE  OLS:', mean_squared_error(y_te, ols.predict(X_tes)).round(1),
      '| Ridge:', mean_squared_error(y_te, ridge.predict(X_tes)).round(1))"""
    ),
    md(
        r"""### 4.5.3 Wrappers — RFE and backward SFS

Sometimes we want a **named subset** of columns (report, deployment). **RFE**: fit model → drop weakest features → repeat. **SequentialFeatureSelector** (backward): remove the column that hurts CV score least.

Put selection **inside** a `Pipeline` so test rows never steer the choice (§4.4)."""
    ),
    code(
        r"""from sklearn.feature_selection import RFE, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

Xi, yi = load_iris(return_X_y=True)
names = load_iris().feature_names
X_tr, X_te, y_tr, y_te = train_test_split(Xi, yi, test_size=0.25, stratify=yi, random_state=0)
clf = LogisticRegression(max_iter=500, random_state=0)

rfe = RFE(clf, n_features_to_select=2).fit(X_tr, y_tr)
sfs = SequentialFeatureSelector(clf, n_features_to_select=2, direction='backward', cv=5).fit(X_tr, y_tr)

picked = {
    'RFE': [names[i] for i, k in enumerate(rfe.support_) if k],
    'SBS': [names[i] for i, k in enumerate(sfs.get_support()) if k],
}
print(picked)

fig, ax = plt.subplots(figsize=(5, 2.5))
ax.barh(names, rfe.ranking_, color=['C0' if k else 'lightgray' for k in rfe.support_])
ax.set_title('RFE rank (1 = kept)')
ax.invert_yaxis()
plt.tight_layout()
plt.show()

pipe = Pipeline([
    ('sc', StandardScaler()),
    ('sel', RFE(LogisticRegression(max_iter=500), n_features_to_select=2)),
    ('clf', LogisticRegression(max_iter=500)),
])
print('pipeline test acc:', pipe.fit(X_tr, y_tr).score(X_te, y_te).round(3))"""
    ),
    md(
        r"""**§4.5 recap**

| Tool | When |
|------|------|
| **Lasso** | Many weak/noisy columns → sparse $\beta$ |
| **Ridge** | Correlated columns → small stable $\beta$ |
| **RFE / SFS** | Need an explicit feature subset |
| **Pipeline** | scale → select → model, one `fit` on train |

Chapter 5: **PCA** builds new coordinates instead of subsetting."""
    ),
]

nb["cells"] = nb["cells"][:30] + cells_43 + nb["cells"][40:42] + cells_45 + nb["cells"][50:]
p.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print("cells", len(nb["cells"]))
