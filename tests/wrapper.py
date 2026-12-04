import json
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler

# Importa o wrapper criado anteriormente
from mlflow_wrapper import BoilerPredictiveMaintenanceWrapper


class DummyBoilerNet(nn.Module):
    """Rede neural simples simulando o modelo treinado para o teste."""
    def __init__(self, num_features: int):
        super().__init__()
        self.linear = nn.Linear(num_features, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.linear(x))


@pytest.fixture
def mock_mlflow_context(tmp_path):
    """
    Cria artefatos reais temporários (JSON, Joblib, ONNX) para testar o pyfunc
    exatamente como ele rodará dentro do container Docker.
    """
    # 1. Define 2 features congeladas do tsfresh
    kind_to_fc = {
        "PT_101": {"mean": None, "standard_deviation": None},
        "TT_204": {"maximum": None}
    }
    feature_columns = [
        "PT_101__mean",
        "PT_101__standard_deviation",
        "TT_204__maximum"
    ]

    tsfresh_path = tmp_path / "kind_to_fc_parameters.json"
    cols_path = tmp_path / "feature_columns.json"
    scaler_path = tmp_path / "scaler.joblib"
    onnx_path = tmp_path / "model.onnx"

    tsfresh_path.write_text(json.dumps(kind_to_fc))
    cols_path.write_text(json.dumps(feature_columns))

    # 2. Cria e salva um RobustScaler ajustado
    scaler = RobustScaler()
    scaler.fit(np.array([[10.0, 1.0, 100.0], [20.0, 2.0, 120.0]]))
    joblib.dump(scaler, scaler_path)

    # 3. Exporta modelo PyTorch dummy para ONNX
    model = DummyBoilerNet(num_features=len(feature_columns))
    model.eval()
    dummy_input = torch.randn(1, len(feature_columns), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["sensor_features"],
        output_names=["failure_probability"],
        dynamic_axes={"sensor_features": {0: "batch_size"}}
    )

    # Simula o objeto context do MLflow
    class MockContext:
        artifacts = {
            "tsfresh_params": str(tsfresh_path),
            "feature_columns": str(cols_path),
            "scaler": str(scaler_path),
            "onnx_model": str(onnx_path)
        }

    return MockContext()


def test_normal_operation_prediction(mock_mlflow_context):
    """Testa se o wrapper processa uma janela normal e retorna probabilidade válida [0, 1]."""
    wrapper = BoilerPredictiveMaintenanceWrapper()
    wrapper.load_context(mock_mlflow_context)

    df_normal = pd.DataFrame({
        "window_id": ["win_01"] * 6,
        "timestamp":,
        "sensor_id": ["PT_101", "PT_101", "PT_101", "TT_204", "TT_204", "TT_204"],
        "value": [15.0, 16.5, 14.8, 110.0, 112.0, 111.5]
    })

    result = wrapper.predict(mock_mlflow_context, df_normal)

    assert len(result) == 1
    assert result["window_id"].iloc[0] == "win_01"
    prob = result["failure_probability"].iloc[0]
    assert 0.0 <= prob <= 1.0


def test_stuck_sensor_zero_variance(mock_mlflow_context):
    """
    Cenário industrial real: Sensor PT_101 trava em valor constante (desvio padrão = 0).
    O wrapper deve imputar e inferir sem lançar exceção de NaN/Inf.
    """
    wrapper = BoilerPredictiveMaintenanceWrapper()
    wrapper.load_context(mock_mlflow_context)

    df_stuck = pd.DataFrame({
        "window_id": ["win_stuck"] * 6,
        "timestamp":,
        "sensor_id": ["PT_101", "PT_101", "PT_101", "TT_204", "TT_204", "TT_204"],
        "value": [42.0, 42.0, 42.0, 115.0, 116.0, 114.0]  # PT_101 travado
    })

    result = wrapper.predict(mock_mlflow_context, df_stuck)

    assert not np.isnan(result["failure_probability"].iloc[0])
    assert 0.0 <= result["failure_probability"].iloc[0] <= 1.0


def test_missing_sensor_in_window(mock_mlflow_context):
    """
    Cenário industrial real: O sensor TT_204 sofre queda de comunicação e não envia
    nenhuma leitura na janela. O reindex(fill_value=0.0) deve evitar quebra de schema.
    """
    wrapper = BoilerPredictiveMaintenanceWrapper()
    wrapper.load_context(mock_mlflow_context)

    # Apenas PT_101 presente; TT_204 completamente ausente
    df_missing_sensor = pd.DataFrame({
        "window_id": ["win_partial"] * 3,
        "timestamp":,
        "sensor_id": ["PT_101", "PT_101", "PT_101"],
        "value": [18.0, 19.0, 17.5]
    })

    result = wrapper.predict(mock_mlflow_context, df_missing_sensor)

    assert len(result) == 1
    assert not np.isnan(result["failure_probability"].iloc[0])




