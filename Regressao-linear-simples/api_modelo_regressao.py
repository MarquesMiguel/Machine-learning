from pydantic import BaseModel
from fastapi import FastAPI
import uvicorn
import joblib

# criar uma instancia do FastAPI
app = FastAPI()

# Criar classe que tera os dados do requesr body para API
class request_body(BaseModel):
    horas_estudo : float

# Criar modelo para realizar a predicao

modelo_pontuacao = joblib.load('./modelo_regressao.pkl')

@app.post('/predict')
def predict(data: request_body):
    # Preparar os dados
    input_feature = [[data.horas_estudo]]

    # Realizar predicao
    y_pred = modelo_pontuacao.predict(input_feature)[0].astype(int)

    return {'pontuacao_test': y_pred.tolist()}