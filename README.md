# app-oleo-refino
Dados fictícios de um projeto real criado por mim para treinamentos de modelos para manutenção em caldeira de refino de petróleo e derivados.

Treinamentos de modelos para manutenção em caldeira de refino
Pipeline de dados para manutenção preditiva em caldeiras industriais utilizando tsfresh, PyTorch/TensorFlow, MLflow e Docker
Arquitetura do Pipeline de Dados e Séries Temporais
Em cenários de caldeiras de refinaria, os dados vêm de sensores IoT (pressão, temperatura, vazão, vibração) com alta frequência e ruído. A estruturação do pipeline geralmente segue estas etapas:
1. Ingestão e Pré-processamento
Alinhamento Temporal (Resampling): Sensores operam em taxas diferentes. O primeiro passo é padronizar a frequência (ex.: reamostrar para janelas de 1 minuto usando a média ou mediana).
Tratamento de Falhas de Leitura: Aplicação de forward-fill limitado para pequenas quedas de sinal e descarte de janelas com perda crítica de dados para evitar distorções.
Remoção de Estados Inativos: Filtragem de períodos em que a caldeira estava parada para manutenção programada, evitando que o modelo confunda "caldeira desligada" com "anomalia".

2. Estratégia de Janelamento (Sliding Windows)
Para transformar séries temporais contínuas em um problema tabular ou sequencial supervisionado, utiliza-se o conceito de janelas deslizantes com três parâmetros críticos:
Janela de Observação (\(W_{obs}\)): O histórico recente analisado (ex.: últimas 24 horas de operação).
Horizonte de Previsão (\(H_{prev}\)): O tempo de antecedência necessário para a equipe agir (ex.: prever falha com 6 horas de antecedência).
Passo (Stride): O deslocamento da janela (ex.: a cada 1 hora) para gerar novas amostras de treino sem causar data leakage.

3. Feature Engineering com tsfresh
O tsfresh extrai centenas de características estatísticas, espectrais e de entropia automaticamente. Em produção, o maior desafio é o custo computacional e a dimensionalidade. A abordagem recomendada envolve:
Seleção de Parâmetros (FCParameters): Em vez de usar o conjunto completo (ComprehensiveFCParameters), que é lento demais para inferência em tempo real, utiliza-se o EfficientFCParameters ou um dicionário customizado focado em métricas relevantes para termodinâmica e vibração (ex.: transformada de Fourier, autocorrelação, entropia aproximada e picos).
Filtragem de Relevância: Durante o treinamento, usa-se a função select_features() (baseada em testes de hipóteses como Benjamini-Hochberg) para descartar variáveis sem significância estatística em relação ao target de falha.
Congelamento para Produção: O dicionário exato das features selecionadas (kind_to_fc_parameters) é salvo como um artefato no MLflow. Na inferência (dentro do container Docker), o tsfresh calcula apenas aquelas variáveis específicas, reduzindo o tempo de processamento de minutos para milissegundos.

4. Validação sem Vazamento de Dados (Data Leakage)
Time-Series Split: Nunca se usa K-Fold aleatório. A divisão entre treino, validação e teste deve ser estritamente cronológica, garantindo um intervalo de segurança (gap) equivalente ao tamanho da janela de observação entre os conjuntos.





Agora, um ponto crítico: após extrair centenas de features com tsfresh, como lidei com a seleção de features em produção. Foi usado técnica de redução de dimensionalidade (PCA, SelectKBest, importância de árvores) e, mais importante, garantindo que as features selecionadas no treino permanecessem estáveis e relevantes no re-treinamento contínuo com MLflow.


Para lidar com a explosão de dimensionalidade do tsfresh e garantir estabilidade em produção durante ciclos de re-treinamento contínuo (CT), a estratégia ideal combina filtragem estatística em cascata, rastreamento de artefatos no MLflow e monitoramento de deriva (drift).
1. Funil de Seleção de Features e Redução de Dimensionalidade
Em ambientes industriais (como refinarias), interpretabilidade é um requisito de segurança. Engenheiros de confiabilidade precisam saber qual sensor e qual comportamento físico dispararam um alerta. Por isso, técnicas que criam combinações lineares abstratas (como PCA) costumam ser evitadas como etapa final, dando lugar a um funil de seleção em três estágios:
Estágio 1: Filtro Estatístico Univariado (tsfresh.select_features):
Aplica testes de hipóteses (como Mann-Whitney U ou Kendall Tau) controlados pelo procedimento de Benjamini-Hochberg (FDR). Isso elimina ruído puro e reduz, por exemplo, de 800 para ~150 features estatisticamente ligadas à falha.

Estágio 2: Remoção de Colinearidade:
Sensores de uma caldeira são fisicamente acoplados (ex.: aumento de temperatura eleva a pressão). Calcula-se a matriz de correlação de Spearman e remove-se features com correlação acima de 0.90, mantendo apenas a de maior poder preditivo. Isso evita que a importância seja diluída entre variáveis redundantes.

Estágio 3: Seleção Baseada em Modelo (SHAP / Permutation Importance):
Treina-se um modelo leve (como LightGBM) ou analisa-se os gradientes/SHAP values da rede neural (PyTorch/TensorFlow) para ranquear as top K variáveis (geralmente entre 20 e 40 features finais).

2. Estabilidade e Governança no Re-treinamento Contínuo com MLflow
O maior risco do re-treinamento automático com tsfresh é a instabilidade de esquema (schema drift): se o pipeline rodar a seleção estatística do zero a cada semana, o conjunto de features selecionadas pode mudar sutilmente, quebrando contratos de dados ou oscilando o comportamento do modelo.
Para evitar isso, gerencia-se o ciclo de vida no MLflow da seguinte forma:
A. Separação entre Descoberta e Re-treinamento de Pesos
Re-treinamento Rotineiro (Frequente): Mantém o conjunto de features congelado. O dicionário kind_to_fc_parameters (extraído via tsfresh.feature_extraction.settings.from_columns) é baixado do MLflow Model Registry da versão em produção. O pipeline apenas atualiza os pesos da rede neural/modelo com os dados novos, garantindo velocidade e previsibilidade.
Re-descoberta de Features (Periódica ou sob Demanda): Roda o funil completo de seleção apenas quando ocorre uma mudança física na planta (ex.: troca de um trocador de calor, recalibração de sensores) ou queda persistente nas métricas.

B. Versionamento como Artefato Único (Custom PyFunc)
No MLflow, o extrator de features e o modelo preditivo são empacotados juntos usando mlflow.pyfunc.PythonModel.
O arquivo JSON contendo os parâmetros exatos do tsfresh, o scaler (ex.: RobustScaler) e os pesos do modelo ficam vinculados ao mesmo run_id.
Isso garante que o container Docker em produção execute exatamente a mesma transformação matemática usada no treino.

C. Monitoramento de Feature Drift e Estabilidade (PSI)
Antes de promover um novo modelo retreinado no MLflow (Staging → Production), executa-se uma validação automatizada:
Population Stability Index (PSI): Compara a distribuição das top features selecionadas no novo janela de treino contra a baseline histórica. Se o PSI > 0.25, o pipeline emite um alerta de drift de sensor antes mesmo do deploy.
Jaccard Similarity (em re-descobertas): Caso a seleção de features seja rodada novamente, calcula-se o índice de Jaccard entre as features antigas e as novas. Se a sobreposição for baixa, o modelo exige aprovação manual (human-in-the-loop) de um engenheiro de processos antes de ir para produção.

Como foi monitorado o  data drift e model drift no MLflow, especificamente, usando  métricas  para detectar quando o modelo começava a degradar e quando era necessário re-treinar ou re-descobrir features.

Em um ambiente industrial crítico como uma caldeira de refinaria, o monitoramento em produção precisa lidar com uma restrição fundamental: o atraso nos rótulos (delayed ground truth). Como falhas reais são raras (e o objetivo do modelo é justamente evitá-las), não é possível depender apenas de métricas tradicionais de erro (como F1-Score ou AUC) em tempo real.
A estratégia operacional divide o monitoramento em três camadas progressivas, utilizando o MLflow como repositório central de métricas, artefatos de referência e gatilhos de ciclo de vida:
Camada 1: Detecção de Data Drift (Sem necessidade de rótulos)
Como os dados dos sensores e as features do tsfresh chegam continuamente, o primeiro sinal de degradação é a mudança na distribuição das entradas. Um job agendado (ex.: diário ou por turno) compara a janela recente de inferência contra os dados de referência salvos como artefato no MLflow durante o treino:
Population Stability Index (PSI) e Distância de Wasserstein: Aplicados sobre as top 10 features mais importantes (definidas pelo SHAP). O PSI detecta deslocamentos graduais (ex.: incrustação térmica nos tubos da caldeira alterando o padrão de troca de calor), enquanto Wasserstein captura mudanças na escala física do sensor.
Gatilho: PSI > 0.20 em mais de 30% das features principais gera um alerta de investigação.
Erro de Reconstrução (Autoencoder Auxiliar): Um pequeno Autoencoder treinado em conjunto no PyTorch/TensorFlow sobre os dados normais de operação. Se o erro de reconstrução (MSE) dos dados de entrada subir abruptamente, indica que a caldeira entrou em um regime operacional inédito (ex.: mudança na qualidade do combustível ou carga atípica), alertando que as previsões do modelo principal têm baixa confiança.
Camada 2: Detecção de Prediction Drift (Saída do Modelo)
Antes mesmo de confirmar se houve falha, observa-se o comportamento das probabilidades emitidas pelo modelo:
Divergência KL (Kullback-Leibler) / Teste KS (Kolmogorov-Smirnov): Compara a distribuição dos scores de risco preditos na última semana contra a distribuição de validação do modelo em produção.
Taxa de Alarmes (Alert Rate): Monitora a porcentagem de janelas classificadas acima do threshold de manutenção. Se a taxa histórica de alertas era de 2% e salta para 15% sem paradas reais, há um claro drift operacional gerando fadiga de alarme nos operadores.
Camada 3: Model Drift Real (Com Ground Truth Atrasado)
Quando os registros de ordens de serviço (OS) do ERP (ex.: SAP PM) e os logs de manutenção são consolidados, fechamos o ciclo calculando métricas orientadas ao negócio:
PR-AUC (Precision-Recall AUC): Preferida em relação à ROC-AUC devido ao desbalanceamento extremo das falhas.
Lead Time Médio Efetivo: Mede com quantas horas de antecedência real o modelo alertou antes de uma intervenção corretiva. Se o lead time cair abaixo do tempo mínimo necessário para a equipe mobilizar peças (ex.: cair de 8h para 2h), o modelo degradou operacionalmente, mesmo que sua acurácia pareça estável.
Taxa de Falsos Positivos por Semana (FP/Semana): Métrica direta de custo operacional para evitar paradas desnecessárias.

Matriz de Decisão: Re-treinar Pesos vs. Re-descobrir Features
Todas essas métricas são logadas periodicamente em um experimento dedicado de monitoramento no MLflow (vinculado ao run_id do modelo em Production). A árvore de decisão automatizada segue estas regras:
Sintoma Observado	Diagnóstico Provável	Ação Disparada no Pipeline
Data Drift alto (PSI > 0.25), mas PR-AUC estável	Mudança sazonal ou de carga operacional já conhecida pela física do sistema.	Apenas monitoramento
ou ajuste fino do threshold de decisão.
Data Drift moderado/alto + Queda no PR-AUC / Lead Time	Concept Drift: a relação entre os sinais dos sensores e a degradação mudou (ex.: desgaste natural de componentes).	Re-treinamento de Pesos: Mantém as features do tsfresh congeladas e atualiza os pesos da rede com janelas recentes.
Erro de Reconstrução alto + Queda severa de performance após manutenção física na planta	Mudança estrutural na caldeira (troca de válvula, sensor recalibrado) invalidou as variáveis antigas.	Re-descoberta de Features: Roda novamente o funil completo do tsfresh + seleção estatística, exige aprovação humana (Staging → Production).

Infraestrutura e Docker
Para rodar esse pipeline de manutenção preditiva em uma refinaria (onde há restrições severas de segurança de rede, baixa latência e risco de perda de conexão com a nuvem), a infraestrutura deve ser projetada para operação híbrida ou On-Premises (Edge Computing), utilizando containers Docker leves, imutáveis e resilientes.
Abaixo está a arquitetura técnica para empacotar e operar o tsfresh + PyTorch/TensorFlow + MLflow em produção:
________________________________________
1. Arquitetura de Containers (Separação de Responsabilidades)
Em vez de um container monolítico pesado, divide-se a solução em três serviços desacoplados orquestrados via Docker Compose (em servidores industriais locais) ou Kubernetes / K3s (na borda da planta):
•	Container 1: Buffer e Ingestão (Apache Kafka / Redis Streams): Recebe telemetria dos sistemas SCADA/PI Historian via protocolos industriais (OPC-UA / MQTT). Garante que, se o modelo reiniciar, nenhum dado de sensor seja perdido.
•	Container 2: Motor de Inferência (ml-inference-service): Contém a API (FastAPI), o extrator tsfresh com os parâmetros congelados e o modelo compilado. Lê janelas do buffer, calcula o risco de falha e publica o resultado.
•	Container 3: Monitoramento Assíncrono (drift-worker): Roda em paralelo sem bloquear a inferência em tempo real, calculando PSI/Wasserstein e enviando métricas para o servidor MLflow.
________________________________________
2. Otimização da Imagem Docker
Imagens padrão de Deep Learning com tsfresh podem facilmente passar de 5 GB, tornando o deploy lento na rede industrial. Para resolver isso, aplica-se:
Multi-Stage Build e Imagens Base Enxutas
•	Estágio de Build: Usa uma imagem completa para compilar dependências C/C++ (necessárias para numba e scipy, usados pelo tsfresh).
•	Estágio Final (Runtime): Copia apenas o ambiente virtual compilado para uma imagem limpa (python:3.11-slim ou nvidia/cuda:12.1.0-runtime-ubuntu22.04 caso use GPU).
•	Exportação do Modelo (ONNX / TorchScript): Em vez de carregar todo o framework de treino dentro do container de produção, converte-se a rede neural do PyTorch/TensorFlow para ONNX Runtime, reduzindo o tamanho da imagem em até 70% e acelerando a inferência em CPU.
Imutabilidade e Desacoplamento de Artefatos
•	Código na Imagem, Modelo no Registry: A imagem Docker contém apenas o código de execução (predict.py, features.py). Ao iniciar (ENTRYPOINT), o container autentica no MLflow Model Registry, baixa a versão marcada como Production (o modelo ONNX + o JSON kind_to_fc_parameters do tsfresh) e mantém em cache local.
•	Vantagem: Permite fazer rollback instantâneo para uma versão anterior do modelo apenas alterando a tag no MLflow e reiniciando o container, sem precisar reconstruir a imagem Docker.
________________________________________
3. Desempenho e Resiliência em Tempo Real
O tsfresh pode ser um gargalo de CPU se não for bem configurado dentro do container:
•	Controle de Paralelismo (n_jobs): O tsfresh usa multiprocessing por padrão. Dentro do Docker, isso pode causar CPU throttling se exceder os limites do container (--cpus). Define-se explicitamente n_jobs igual ao número de núcleos alocados ao container e desativa-se a barra de progresso (disable_progressbar=True) para não poluir os logs.
•	Cache de Janela Deslizante (Statefulness em Memória): Em vez de reconsultar o banco histórico inteiro a cada minuto para montar uma janela de 24h, o container mantém um ring buffer (array circular) em memória RAM (via collections.deque ou NumPy) com as últimas 24h de dados. A cada novo minuto, apenas descarta o dado mais antigo e insere o novo.
•	Tolerância a Falhas e Offline-First:
o	Healthchecks: Endpoint /health monitorado pelo Docker que verifica não apenas se a API está de pé, mas se os sensores críticos estão enviando dados recentes (detectando sensores travados ou stale data).
o	Modo Degradado: Se a conexão entre a planta industrial (rede OT) e o servidor central do MLflow (rede IT) cair, o container continua operando normalmente usando os artefatos em cache no disco local (volume persistente Docker) e enfileira os logs de previsão para sincronizar quando a rede voltar.
