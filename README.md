# BalatroCam — Setup & Quickstart

Este repositório contém um pipeline simples para capturar, treinar e reconhecer cartas a partir de vídeo/câmera.

Este documento descreve como configurar o ambiente em Windows (PowerShell) e como rodar os scripts principais.

## Requisitos
- Python 3.8–3.11 (recomendado)
- Espaço em disco suficiente para imagens e modelos
- (Opcional) GPU com drivers CUDA/CUDNN compatíveis se desejar treinar com aceleração — siga a documentação oficial do TensorFlow para instalar a versão de `tensorflow` compatível com sua GPU.

## Instalação (PowerShell)
1. Abra PowerShell.
2. (Opcional) clone o repositório ou navegue até a pasta do projeto.
3. Criar e ativar um virtualenv e instalar dependências:

```powershell
python -m venv .venv
# Ativar o ambiente (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Se preferir, existe um script de conveniência em `scripts/setup_env.ps1` (você pode precisar executar PowerShell com `-ExecutionPolicy Bypass` para permitir execução do script):

```powershell
# executar apenas se confiar no script
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
```

## Rodando os scripts principais
- Coletar imagens rotuladas (webcam):

```powershell
python src\collect_labeled.py
```

- Detectar e visualizar warps (debug):

```powershell
python src\detect_and_warp.py
```

- Treinar o modelo:

```powershell
python src\train_model.py
```

O treino salvará modelos em `models/`:
- `card_classifier_model_best.h5` — melhor modelo (salvo pelo callback durante o treino)
- `card_classifier_model.h5` — modelo final salvo ao término
- `training_log.csv` e `training_history.json` — logs de treino

- Teste de inferência com imagem:

```powershell
python src\test_inference.py --image path\to\image.png --show
```

- Reconhecimento em tempo real (webcam):

```powershell
python src\recognize_camera.py
```

## Notas e recomendações rápidas
- Se usar GPU, instale a versão correta do `tensorflow` conforme as instruções da documentação oficial e verifique compatibilidade de CUDA/CUDNN.
- Se encontrar erros de import (ex: `tensorflow`), verifique se o virtualenv está ativo e se as dependências foram instaladas com sucesso.
- Para melhores resultados de treino, use Transfer Learning (MobileNet/EfficientNet) ou aumente o dataset com mais imagens e albumentations.

## Problemas comuns
- "ImportError: DLL load failed" ao importar TensorFlow: geralmente problemas de compatibilidade com CUDA/cuDNN ou arquitetura do Python (use Python 64-bit).
- Câmera não abre: verifique se outra aplicação não está usando a webcam.

## Contato
Se quiser, posso automatizar outras melhorias (suavização temporal no `recognize_camera.py`, substituição por Transfer Learning no `train_model.py`, etc.).
