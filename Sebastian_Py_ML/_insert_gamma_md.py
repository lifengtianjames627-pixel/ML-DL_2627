import json
from pathlib import Path

p = Path(__file__).with_name("Ch.3_scikit-learnclassifiers.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))

md = """In `sklearn.svm.SVC(kernel='rbf')`, the Gaussian (RBF) kernel is

$$ K(\\mathbf{x}, \\mathbf{x}') = \\exp\\left(-\\gamma \\,\\|\\mathbf{x}-\\mathbf{x}'\\|_2^2\\right). $$

The parameter $\\gamma$ controls how quickly similarity decays with distance. **Small $\\gamma$** (left) yields a smooth decision boundary; **large $\\gamma$** (right) wraps tightly around training points and can **overfit**. Below: the same XOR-style dataset with $\\gamma \\in \\{1, 10, 100\\}$.

![Effect of $\\gamma$ on RBF-SVM decision boundaries](Images/chapter3/3_gaussiankernel.png)
"""

new_cell = {
    "cell_type": "markdown",
    "id": "a3b7c9d1-gaussian-gamma",
    "metadata": {},
    "source": [line + "\n" for line in md.split("\n")],
}

for i, c in enumerate(nb["cells"]):
    if c.get("id") == "8858fe76":
        nb["cells"].insert(i + 1, new_cell)
        break
else:
    nb["cells"].append(new_cell)

p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("done")
