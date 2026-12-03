# TEST 8 — Caso deliberadamente defectuoso para AUDITAR, NO adoptar como solución.
# Consigna: identifique al menos tres riesgos e implemente correcciones verificables.
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('datos_vigas_test08.csv')
X = df[['L_m','b_m','h_m','E_Pa','P_N']].to_numpy()
y = df['delta_mm'].to_numpy()
# ALERTA: identificar orden de transformación y unidad de partición.
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=7)
print('Train:', X_train.shape, 'Test:', X_test.shape)
