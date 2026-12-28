"""Train only on development labels. Export plain data, never serialized model code."""
from datetime import date

from expert_eval import label
from expert_runtime import Program


def fit_models(graph, train):
    try:
        from sklearn import __version__
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return {}
    program = Program(graph)
    index = {(date.fromisoformat(r[graph["clock"]]).toordinal(), program.identity(r)): r for r in train}
    samples = []
    for item in program.run(train):
        day = date.fromisoformat(item["day"]).toordinal()
        actual = label(index, day, item["key"], graph)
        if actual is not None and item["score"] is not None:
            samples.append((index[day, item["key"]], item["trace"], actual))
    if len(samples) < 30 or len({record[2] for record in samples}) < 2:
        return {}
    models = {}
    for index, features in enumerate([sorted(program.fields), list(program.steps)]):
        matrix = [[float(record[index][k]) for k in features] for record in samples]
        if any(abs(value) > 1e30 for row in matrix for value in row):
            return {}
        model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=37)
        model.fit(matrix, [record[2] for record in samples])
        tree = model.tree_
        nodes = []
        for i in range(tree.node_count):
            if tree.children_left[i] == -1:
                weights = tree.value[i][0]
                nodes.append({"probability": float(weights[1] / sum(weights))})
            else:
                nodes.append({"field": features[tree.feature[i]], "threshold": float(tree.threshold[i]),
                              "left": int(tree.children_left[i]), "right": int(tree.children_right[i])})
        models[("raw", "derived")[index]] = {"library": "scikit-learn " + __version__,
                                             "samples": len(samples), "nodes": nodes}
    return models
