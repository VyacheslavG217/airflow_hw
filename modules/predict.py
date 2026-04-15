# <YOUR_IMPORTS>
import os
import dill
import json
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline


path = os.environ.get('PROJECT_PATH', '.')
print(os.path.abspath(path))
path_to_models = Path(f'{path}/data/models')
print(path_to_models)
print(os.listdir(path_to_models))
test_data_path = Path(f'{path}/data/test')
predictions_path = Path(f'{path}/data/predictions')

def predict():
    # <YOUR_CODE>

    model_files = list(path_to_models.glob("cars_pipe_*.pkl"))
    model_file = sorted(model_files)[-1]

    with open(model_file, 'rb') as f:
        model = dill.load(f)

    all_predictions = []

    test_files = list(test_data_path.glob("*.json"))

    for file_path in test_files:
        with open(file_path, 'r') as fin:
            form = json.load(fin)

        df = pd.DataFrame.from_dict([form])

        predictions = model.predict(df)

        result_df = pd.DataFrame([{
            'id': form['id'],
            'prediction': predictions[0]
        }])
        all_predictions.append(result_df)

    if all_predictions:
        final_predictions = pd.concat(all_predictions, ignore_index=True)

        output_path = predictions_path / 'predictions.csv'
        final_predictions.to_csv(output_path, index=False)
    else:
        print('No predictions found')


if __name__ == '__main__':
    predict()

