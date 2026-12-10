"""Canonical fitted-state fingerprints; ignore harmless estimator caches/pickle layout."""
import hashlib,json
import numpy as np

def classical_state_digest(model,kind):
    h=hashlib.sha256()
    def add(value):
        if isinstance(value,np.ndarray):
            h.update(str(value.shape).encode());h.update(str(value.dtype).encode())
            if value.dtype.names:
                for name in value.dtype.names:h.update(name.encode());add(value[name])
            else:h.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value,(list,tuple)):
            h.update(str(len(value)).encode())
            for v in value:add(v)
        elif isinstance(value,dict):
            for k in sorted(value):h.update(str(k).encode());add(value[k])
        else:h.update(json.dumps(value,sort_keys=True,default=str).encode())
    add(model.get_params(deep=False))
    names={'mahalanobis':['location_','covariance_','precision_'],
           'lof':['_fit_X','_lrd','_distances_fit_X_','negative_outlier_factor_','n_neighbors_','effective_metric_','effective_metric_params_','offset_'],
           'isolation_forest':['max_samples_','offset_','estimators_features_','_average_path_length_per_tree','_decision_path_lengths']}[kind]
    for name in names:
        if hasattr(model,name):h.update(name.encode());add(getattr(model,name))
    if kind=='isolation_forest':
        for estimator in model.estimators_:
            tree=estimator.tree_
            for name in ['children_left','children_right','feature','threshold','value','n_node_samples','weighted_n_node_samples']:add(getattr(tree,name))
    return h.hexdigest()
