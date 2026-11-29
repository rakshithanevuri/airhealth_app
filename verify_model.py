import joblib
import pandas as pd

FEATURES = ['PM10', 'PM2_5', 'NO2', 'SO2', 'O3', 'Temperature', 'Humidity', 'WindSpeed']
model = joblib.load('ensemble_model.pkl')
scaler = joblib.load('scaler.pkl')
cases = {
    'default': [100.0, 50.0, 40.0, 10.0, 20.0, 30.0, 60.0, 2.0],
    'low_pollution': [5.0, 3.0, 2.0, 1.0, 5.0, 20.0, 40.0, 1.0],
    'high_pollution': [450.0, 450.0, 180.0, 180.0, 290.0, 50.0, 95.0, 1.0],
}
for name, values in cases.items():
    frame = pd.DataFrame([values], columns=FEATURES)
    transformed = pd.DataFrame(scaler.transform(frame), columns=FEATURES)
    first = model.predict(transformed)[0]
    second = model.predict(transformed)[0]
    assert first == second, f'Non-deterministic prediction: {name}'
    print(f'{name}: class={first}; probabilities={model.predict_proba(transformed)[0].round(6).tolist()}')
print('Baseline repeatability checks passed.')
