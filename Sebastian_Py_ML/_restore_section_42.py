"""Replace stub §4.2 with full markdown + code + recap."""
import json
from pathlib import Path

NOTEBOOK = Path(__file__).with_name("Ch.4_datapreprocessing.ipynb")

MD_42 = r"""## 4.2 Categorical features and labels: nominal vs ordinal

Most models need **numbers**, not strings. **Features** in $X$ and **labels** $y$ must be encoded before `fit` / `predict`.

### 4.2.1 Nominal, ordinal, and labels

| Kind | Meaning | Example | Pitfall |
|------|---------|---------|---------|
| **Nominal** | No natural order | `city` A/B/C | Integers 1,2,3 imply false ordering—use **one-hot** for $X$. |
| **Ordinal** | Meaningful order | `size` S $\prec$ M $\prec$ L | Integer codes assume equal steps; declare order explicitly. |
| **Label** ($y$) | Class to predict | species name | Map to $0..K-1$ with `LabelEncoder`; use `classes_` to decode predictions. |

### 4.2.2 Encoding mechanism

**Nominal (one-hot).** For categories $c_1,\ldots,c_K$, row $x$ becomes $(I[x=c_1],\ldots,I[x=c_K])$—no rank implied.

**Ordinal.** Order levels $c_{(1)} \prec \cdots \prec c_{(K)}$ and map $c_{(k)} \to k-1$ via `OrdinalEncoder(categories=[[...]])`.

**Labels.** Bijection between class names and indices learned on **training** $y$ only.

**Fit on train, transform test** (§4.1.3). Use `handle_unknown='ignore'` on one-hot when test may show unseen categories.

### 4.2.3 Inverse mapping (numbers $\to$ literals)

| Tool | Forward | Inverse |
|------|---------|--------|
| `OneHotEncoder` | category $\to$ 0/1 columns | `inverse_transform` |
| `OrdinalEncoder` | ordered category $\to$ integer | `inverse_transform` |
| `LabelEncoder` | name $\to$ index | `inverse_transform` |
| `pandas.Series.map(dict)` | manual | reverse dictionary |

Run the cell below for **nominal** (`city`), **ordinal** (`size`), and **labels** (`species`), including **unseen** city at transform time."""

CODE_42 = r"""import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, LabelEncoder

df_cat = pd.DataFrame({
    'city': ['A', 'B', 'A', 'C', 'B'],
    'size': ['S', 'M', 'L', 'M', 'S'],
    'species': ['setosa', 'versicolor', 'setosa', 'virginica', 'versicolor'],
})
print('Original:')
print(df_cat.to_string())

train = df_cat.iloc[[0, 1, 3, 4]].copy()  # all three species; cities A,B,C
test = df_cat.iloc[[2]].copy()

ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_city = ohe.fit_transform(train[['city']])
X_test_city = ohe.transform(test[['city']])
print('\nOneHot categories:', ohe.categories_[0])
print('train one-hot:\n', X_train_city)
print('inverse train ->', ohe.inverse_transform(X_train_city).ravel())
print('inverse test  ->', ohe.inverse_transform(X_test_city).ravel())

ord_enc = OrdinalEncoder(categories=[['S', 'M', 'L']])
X_train_size = ord_enc.fit_transform(train[['size']])
X_test_size = ord_enc.transform(test[['size']])
print('\nOrdinal train:', X_train_size.ravel(), '->', ord_enc.inverse_transform(X_train_size).ravel())
print('Ordinal test:', X_test_size.ravel(), '->', ord_enc.inverse_transform(X_test_size).ravel())

le = LabelEncoder()
y_train = le.fit_transform(train['species'])
y_test = le.transform(test['species'])
print('\nclasses_:', list(le.classes_))
print('y_train', y_train, '->', le.inverse_transform(y_train))
print('y_test', y_test, '->', le.inverse_transform(y_test))

city_map = {'A': 0, 'B': 1, 'C': 2}
city_inv = {v: k for k, v in city_map.items()}
print('\nPandas map/inverse:', [city_inv[c] for c in train['city'].map(city_map)])

train_nb = df_cat.iloc[[0, 1, 2, 4]].copy()
ohe2 = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(train_nb[['city']])
row_c = ohe2.transform(df_cat.iloc[[3]][['city']])
print('\nUnseen city C (not in train fit): one-hot', row_c, 'inverse', ohe2.inverse_transform(row_c).ravel())"""

MD_42B = r"""**§4.2 takeaway:** nominal $\to$ one-hot; ordinal $\to$ ordered `OrdinalEncoder`; labels $\to$ `LabelEncoder` + `classes_`. Always **`inverse_transform`** (or a reverse dict) when you need human-readable categories again."""


def md(text: str) -> dict:
    lines = [line + "\n" for line in text.split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(text: str) -> dict:
    lines = [line + "\n" for line in text.split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def main() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb["cells"]

    idx_42 = None
    for i, c in enumerate(cells):
        s = "".join(c.get("source", []))
        if s.strip().startswith("## 4.2"):
            idx_42 = i
            break
    if idx_42 is None:
        idx_42 = next(i for i, c in enumerate(cells) if "§4.1 recap" in "".join(c.get("source", []))) + 1

    # Remove stub-only 4.2 and any empty following markdown if no code yet
    while idx_42 < len(cells):
        s = "".join(cells[idx_42].get("source", [])).strip()
        if s.startswith("## 4.2") and len(s) < 120:
            cells.pop(idx_42)
            continue
        if s.startswith("## 4.2") and "4.2.1" in s:
            # already full — replace in place + ensure code follows
            cells[idx_42] = md(MD_42)
            if idx_42 + 1 >= len(cells) or cells[idx_42 + 1]["cell_type"] != "code":
                cells.insert(idx_42 + 1, code(CODE_42))
                cells.insert(idx_42 + 2, md(MD_42B))
            NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
            print("updated existing full §4.2")
            return
        break

    cells.insert(idx_42, md(MD_42))
    cells.insert(idx_42 + 1, code(CODE_42))
    cells.insert(idx_42 + 2, md(MD_42B))

    nb["cells"] = cells
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    exec(CODE_42)
    print("Restored §4.2 at index", idx_42, "total cells", len(cells))


if __name__ == "__main__":
    main()
