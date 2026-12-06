from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.baseline_week_out import N_FOLDS, N_SUB, POINTS
from src.config import PROCESSED, RESULTS, SEED, TRAIN_YEAR
from src.models import MODELS, make_model
from src.refit import chosen_params


def main():
    point = 'two_hours_out_wx'
    spec = POINTS[point]
    features = spec['cat'] + spec['num']
    source = PROCESSED / spec['table'].format(year=TRAIN_YEAR)
    rows = pd.read_parquet(source, columns=features + ['FlightDate', 'week', 'y'])
    sub = rows.sample(n=N_SUB, random_state=SEED).reset_index(drop=True)
    y = sub['y'].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(sub, y, groups=sub['week']))
    fold_ids = np.empty(N_SUB, dtype=np.int8)
    for fold, (_, validation) in enumerate(folds):
        fold_ids[validation] = fold


    def replay(model):
        path = RESULTS / f'oof_{point}.parquet' if model == 'logistic' else RESULTS / f'oof_{model}_{point}.parquet'
        original = pd.read_parquet(path)
        for column in ['FlightDate', 'week', 'y']:
            assert original[column].equals(sub[column]), (model, column)
        assert np.array_equal(original['fold'].to_numpy(), fold_ids), model
        predictions = np.full(N_SUB, np.nan, dtype=np.float32)
        params = chosen_params(model, point)
        for fold, (train, validation) in enumerate(folds):
            estimator = make_model(model, params, spec['cat'], spec['num'], n_jobs=3)
            estimator.fit(sub.iloc[train][features], y[train])
            predictions[validation] = estimator.predict_proba(sub.iloc[validation][features])[:, 1]
            print(f'{model} fold {fold + 1}/{N_FOLDS} completed', flush=True)
        assert not np.isnan(predictions).any(), model
        original['p'] = predictions
        temporary = path.with_suffix('.tmp.parquet')
        original.to_parquet(temporary, index=False)
        temporary.replace(path)


    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(replay, MODELS))


if __name__ == '__main__':
    main()
