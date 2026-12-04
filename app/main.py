import os
import shutil
import logging
from contextlib import asynccontextmanager
from typing import List
from datetime import datetime

import pandas as pd
import mlflow
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Configuração de logs estruturados
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("boiler-inference-api")

# Configurações via variáveis de ambiente (definidas no Dockerfile)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_URI = os.getenv("MODEL_URI", "models:/caldeira-manutencao-preditiva/Production")
LOCAL_CACHE_DIR = os.getenv("LOCAL_CACHE_DIR", "/app/model_cache")
ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.75"))

# Estado global da aplicação
model_state = {
    "pipeline": None,
    "source": None,
    "loaded_at": None
}


def load_resilient_model():
    """
    Tenta baixar o modelo do MLflow Registry e atualizar o cache local.
    Em caso de falha de rede (modo offline), faz fallback para o cache em disco.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    temp_download_dir = f"{LOCAL_CACHE_DIR}_tmp"

    try:
        logger.info(f"Tentando baixar modelo de {MODEL_URI}...")
        if os.path.exists(temp_download_dir):
            shutil.rmtree(temp_download_dir)

        # Baixa os artefatos do MLflow para um diretório temporário
        local_path = mlflow.artifacts.download_artifacts(
            artifact_uri=MODEL_URI,
            dst_path=temp_download_dir
        )

        # Carrega o pyfunc para validar integridade antes de substituir o cache oficial
        pipeline = mlflow.pyfunc.load_model(local_path)

        # Substituição atômica do cache local
        if os.path.exists(LOCAL_CACHE_DIR):
            shutil.rmtree(LOCAL_CACHE_DIR)
        shutil.move(local_path, LOCAL_CACHE_DIR)
        shutil.rmtree(temp_download_dir, ignore_errors=True)

        model_state["pipeline"] = pipeline
        model_state["source"] = f"MLflow Registry ({MODEL_URI})"
        model_state["loaded_at"] = datetime.utcnow().isoformat()
        logger.info("Modelo carregado do MLflow e cache local atualizado com sucesso.")

    except Exception as e:
        logger.warning(f"Falha ao conectar ao MLflow ({e}). Tentando fallback local...")
        if os.path.exists(LOCAL_CACHE_DIR) and os.listdir(LOCAL_CACHE_DIR):
            pipeline = mlflow.pyfunc.load_model(LOCAL_CACHE_DIR)
            model_state["pipeline"] = pipeline
            model_state["source"] = "Local Disk Cache (Offline Fallback)"
            model_state["loaded_at"] = datetime.utcnow().isoformat()
            logger.info("Modelo carregado com sucesso via cache offline!")
        else:
            logger.critical("Nenhum modelo disponível no MLflow nem no cache local!")
            raise RuntimeError("Falha crítica na inicialização do modelo.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Executa no startup do container
    load_resilient_model()
    yield
    # Executa no shutdown do container
    model_state["pipeline"] = None


app = FastAPI(
    title="Refinaria - API de Manutenção Preditiva de Caldeira",
    version="1.0.0",
    lifespan=lifespan
)

#SCHEMAS DE ENTRADA E SAÍDA (Pydantic) 

class SensorReading(BaseModel):
    window_id: str = Field(..., example="caldeira_01_20261204_1100")
    timestamp: datetime = Field(..., example="2026-12-04T11:00:00Z")
    sensor_id: str = Field(..., example="PT_101")
    value: float = Field(..., example=42.5)


class PredictionRequest(BaseModel):
    readings: List[SensorReading]


class PredictionResponse(BaseModel):
    window_id: str
    failure_probability: float
    maintenance_alert: bool
    model_source: str

 #ENDPOINTS 
@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Usado pelo Docker HEALTHCHECK e orquestradores para monitorar saúde."""
    if model_state["pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo não carregado."
        )
    return {
        "status": "healthy",
        "model_source": model_state["source"],
        "loaded_at": model_state["loaded_at"]
    }


@app.post("/predict", response_model=List[PredictionResponse])
def predict_failure(payload: PredictionRequest):
    """Recebe uma janela de leituras de sensores e retorna o risco de falha."""
    if not payload.readings:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A lista de leituras de sensores está vazia."
        )

    try:
        # Converte payload Pydantic para DataFrame esperado pelo mlflow.pyfunc
        df_input = pd.DataFrame([r.model_dump() for r in payload.readings])

        # Executa extração tsfresh + scaler + inferência ONNX
        result_df = model_state["pipeline"].predict(df_input)

        responses = []
        for _, row in result_df.iterrows():
            prob = float(row["failure_probability"])
            responses.append(
                PredictionResponse(
                    window_id=str(row["window_id"]),
                    failure_probability=round(prob, 

                    maintenance_alert=prob >= ALERT_THRESHOLD,
                    model_source=model_state["source"]
                )
            )
        return responses

    except Exception as e:
        logger.error(f"Erro durante inferência: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro interno no processamento da janela temporal: {str(e)}"
        )

