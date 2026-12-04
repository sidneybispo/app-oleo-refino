import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort
import mlflow.pyfunc
from tsfresh import extract_features
from tsfresh.utilities.dataframe_functions import impute


class BoilerPredictiveModel(mlflow.pyfunc.PythonModel):
    """
    Wrapper customizado do MLflow que encapsula:
    1. Extração determinística de features temporais via tsfresh (parâmetros congelados)
    2. Imputação e normalização (Scaler treinado)
    3. Inferência de alta performance via ONNX Runtime
    """

    def load_context(self, context):
        """
        Executado uma única vez quando o container Docker sobe e carrega o modelo.
        """
        # 1. Carrega o dicionário congelado de features selecionadas (kind_to_fc_parameters)
        with open(context.artifacts["tsfresh_params"], "r", encoding="utf-8") as f:
            self.kind_to_fc_parameters = json.load(f)

        # 2. Carrega a lista ordenada exata das colunas esperadas pelo modelo
        with open(context.artifacts["feature_columns"], "r", encoding="utf-8") as f:
            self.feature_columns = json.load(f)

        # 3. Carrega o RobustScaler ajustado no treino
        self.scaler = joblib.load(context.artifacts["scaler"])

        # 4. Inicializa a sessão do ONNX Runtime otimizada para CPU
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.ort_session = ort.InferenceSession(
            context.artifacts["onnx_model"],
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.ort_session.get_inputs()[0].name

    def predict(self, context, model_input: pd.DataFrame) -> np.ndarray:
        """
        Recebe um DataFrame no formato longo (long format) contendo a janela temporal:
        Colunas obrigatórias: ['window_id', 'timestamp', 'sensor_id', 'value']
        Retorna: Array com a probabilidade de falha para cada window_id.
        """
        # 1. Extrai apenas as features congeladas (extremamente rápido em produção)
        extracted_df = extract_features(
            model_input,
            column_id="window_id",
            column_sort="timestamp",
            column_kind="sensor_id",
            column_value="value",
            kind_to_fc_parameters=self.kind_to_fc_parameters,
            n_jobs=2,
            disable_progressbar=True
        )

        # 2. Trata eventuais NaNs/Infs gerados por sensores travados (variância zero)
        impute(extracted_df)

        # 3. Garante que as colunas estejam exatamente na mesma ordem do treino
        # Caso alguma feature falhe na extração, preenche com 0.0 para evitar quebra
        aligned_df = extracted_df.reindex(columns=self.feature_columns, fill_value=0.0)

        # 4. Aplica normalização
        scaled_features = self.scaler.transform(aligned_df.values).astype(np.float32)

        # 5. Executa inferência no ONNX Runtime
        ort_inputs = {self.input_name: scaled_features}
        ort_outputs = self.ort_session.run(None, ort_inputs)

        # Retorna a probabilidade da classe positiva (falha iminente)
        failure_probabilities = ort_outputs[0]
        return failure_probabilities

#EXEMPLO DE COMO REGISTRAR ESSE MODELO NO MLFLOW AO FINAL DO TREINAMENTO

def log_boiler_model_to_mlflow(
    onnx_path: str,
    scaler_path: str,
    tsfresh_params_path: str,
    feature_columns_path: str,
    input_example: pd.DataFrame
):
    artifacts = {
        "onnx_model": onnx_path,
        "scaler": scaler_path,
        "tsfresh_params": tsfresh_params_path,
        "feature_columns": feature_columns_path,
    }

    with mlflow.start_run(run_name="boiler_predictive_maintenance_v1") as run:
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=BoilerPredictiveModel(),
            artifacts=artifacts,
            input_example=input_example,
            registered_model_name="caldeira-manutencao-preditiva"
        )
        print(f"Modelo registrado com sucesso! Run ID: {run.info.run_id}")
